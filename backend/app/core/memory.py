"""对话记忆服务 —— 基于 LlamaIndex ChatSummaryMemoryBuffer

每个对话独立一个 Memory 实例，自动实现:
    - 滑动窗口截断（token_limit）
    - LLM 摘要压缩（超限时自动触发）
    - 增量摘要合并

多对话管理（创建/列表/删除/重命名）+ JSON 文件持久化 由外层 MemoryService 负责。

选择 LlamaIndex 而非 LangChain 的原因：LangChain memory 模块已迁移到 LangGraph，
继续使用 LangChain 会产生额外依赖。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from llama_index.core.base.llms.types import ChatMessage as LiChatMessage, MessageRole
from llama_index.core.memory import ChatSummaryMemoryBuffer

from app.config import MemoryConfig
from app.models.schemas import ChatMessage, ChatRequest

logger = logging.getLogger(__name__)

TITLE_SYSTEM_PROMPT = """你是会话标题生成器，负责为用户咨询生成简洁标题。

根据下方用户问题，生成一个概括性标题。

输出要求：
1. 直接输出标题文本，不添加引号、序号、前缀、解释说明
2. 长度限制：不超过 30 个中文字符
3. 内容准确：仅基于用户问题中的实际内容
4. 风格规范：使用陈述或疑问句式，避免冗余词汇

用户问题：
{question}"""


class ConversationMemoryService:
    """对话记忆服务 —— 多对话管理 + LlamaIndex 单对话记忆

    LlamaIndex 的 ChatSummaryMemoryBuffer 自动管理:
    - 对话历史（最近 N 轮，token_limit 控制）
    - LLM 摘要压缩（超出 token_limit 时触发）
    """

    def __init__(
        self,
        llm_client,
        config: MemoryConfig,
        persist_path: str = "./storage/conversations",
    ):
        self._config = config
        self._persist_path = persist_path
        self._raw_llm = llm_client  # 用于标题生成（chat 调用）

        self._conversations: dict[str, dict[str, Any]] = {}
        self._memories: dict[str, ChatSummaryMemoryBuffer] = {}
        self._load()

    # ==================== 公开 API ====================

    def load_history(self, conversation_id: str) -> list[ChatMessage]:
        """加载对话历史，摘要由 ChatSummaryMemoryBuffer 自动注入"""
        mem = self._get_or_create_memory(conversation_id)
        if not mem:
            return []

        try:
            li_messages = mem.get()
            if not li_messages:
                return []

            messages: list[ChatMessage] = []
            for msg in li_messages:
                role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
                content = msg.content or ""
                if role in ("user", "human"):
                    messages.append(ChatMessage.user(content))
                elif role in ("assistant", "ai"):
                    messages.append(ChatMessage.assistant(content))
                elif role == "system":
                    messages.append(ChatMessage.system(content))
            return messages
        except Exception as e:
            logger.warning("加载对话历史失败: %s", e)
            return []

    def append(self, conversation_id: str, message: ChatMessage) -> None:
        """追加消息到元数据和 JSON 文件

        注意：不走 Memory.put()，因为此时 Memory 可能还没创建（懒加载），
        通过 _append_message_to_file 直接写 JSON，避免空覆盖已有消息。
        """
        from datetime import datetime

        if conversation_id not in self._conversations:
            self._conversations[conversation_id] = {
                "title": "",
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "message_count": 0,
            }

        conv = self._conversations[conversation_id]
        conv["message_count"] = conv.get("message_count", 0) + 1
        conv["updated_at"] = datetime.now().isoformat()

        self._append_message_to_file(conversation_id, message)

    def save_exchange(
        self, conversation_id: str, user_input: str, assistant_output: str,
    ) -> None:
        """保存一轮完整对话到 LlamaIndex Memory，自动触发摘要压缩"""
        mem = self._get_or_create_memory(conversation_id)
        if not mem:
            return
        try:
            mem.put(LiChatMessage(role=MessageRole.USER, content=user_input))
            mem.put(LiChatMessage(role=MessageRole.ASSISTANT, content=assistant_output))
            self._save_conv(conversation_id)
        except Exception as e:
            logger.warning("保存对话交换失败: %s", e)

    def get_history_messages(self, conversation_id: str) -> list[ChatMessage]:
        """获取原始历史消息"""
        return self.load_history(conversation_id)

    def create_conversation(self, title: str = "") -> str:
        """创建新对话"""
        import uuid
        from datetime import datetime
        conv_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        self._conversations[conv_id] = {
            "title": title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }
        self._save_conv(conv_id)
        return conv_id

    def delete_conversation(self, conversation_id: str) -> None:
        """删除对话"""
        self._conversations.pop(conversation_id, None)
        self._memories.pop(conversation_id, None)
        self._delete_conv_file(conversation_id)

    def rename_conversation(self, conversation_id: str, title: str) -> bool:
        """重命名对话"""
        conv = self._conversations.get(conversation_id)
        if not conv:
            return False
        conv["title"] = title
        conv["updated_at"] = __import__("datetime").datetime.now().isoformat()
        self._save_conv(conversation_id)
        return True

    def list_conversations(self, limit: int = 50) -> list[dict]:
        """列出所有对话"""
        convs = []
        for cid, data in self._conversations.items():
            convs.append({
                "id": cid,
                "title": data.get("title", ""),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "message_count": data.get("message_count", 0),
            })
        convs.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return convs[:limit]

    def get_conversation(self, conversation_id: str) -> dict | None:
        """获取单个对话信息"""
        data = self._conversations.get(conversation_id)
        if not data:
            return None
        return {
            "id": conversation_id,
            "title": data.get("title", ""),
            "created_at": data.get("created_at", ""),
            "updated_at": data.get("updated_at", ""),
            "message_count": data.get("message_count", 0),
        }

    async def generate_title(self, question: str) -> str:
        """使用 LLM 生成会话标题"""
        try:
            request = ChatRequest(
                messages=[
                    ChatMessage.system(TITLE_SYSTEM_PROMPT.format(question=question[:200])),
                    ChatMessage.user("请生成标题"),
                ],
                temperature=0.7,
                max_tokens=60,
            )
            resp = await self._raw_llm.chat(request)
            title = resp.strip().strip('"').strip("'").strip("「").strip("」")
            if not title:
                return question[:20]
            if len(title) > 30:
                title = title[:30]
            return title
        except Exception as e:
            logger.warning("生成会话标题失败: %s", e)
            return question[:20]

    # ==================== LlamaIndex Memory 管理 ====================

    def _get_or_create_memory(
        self, conversation_id: str,
    ) -> ChatSummaryMemoryBuffer | None:
        """获取或创建 LlamaIndex ChatSummaryMemoryBuffer 实例, 自动从磁盘恢复消息"""
        if conversation_id in self._memories:
            return self._memories[conversation_id]

        if conversation_id not in self._conversations:
            return None

        try:
            conv_data = self._conversations[conversation_id]

            # 从 JSON 文件恢复已有消息
            chat_history = None
            if conv_data.get("messages"):
                chat_history = [
                    LiChatMessage(role=MessageRole(m["role"]), content=m["content"])
                    for m in conv_data["messages"]
                ]

            token_limit = self._config.max_turns * 200
            mem = ChatSummaryMemoryBuffer.from_defaults(
                llm=self._raw_llm._llm,
                token_limit=token_limit,
                chat_history=chat_history,
            )
            self._memories[conversation_id] = mem
            return mem
        except Exception as e:
            logger.warning("创建 LlamaIndex Memory 失败: %s", e)
            return None

    # ==================== 持久化 ====================

    @staticmethod
    def _sanitize_name(name: str, max_len: int = 40) -> str:
        if not name:
            return ""
        safe = "".join(c if c.isalnum() or c in "._- " else "_" for c in name)
        return safe.strip().replace(" ", "_")[:max_len]

    def _conv_dir_for(self, conv_id: str) -> str:
        data = self._conversations.get(conv_id, {})
        title = data.get("title", "")
        created = data.get("created_at", "")[:10]
        if title:
            folder = f"{self._sanitize_name(title)}_{created}" if created else self._sanitize_name(title)
        else:
            folder = f"untitled_{conv_id[:8]}"
        return os.path.join(self._persist_path, folder)

    def _find_conv_file(self, conv_id: str) -> str | None:
        folder = self._conv_dir_for(conv_id)
        path = os.path.join(folder, f"{conv_id}.json")
        if os.path.exists(path):
            return path
        if os.path.exists(self._persist_path):
            for subdir in os.listdir(self._persist_path):
                dp = os.path.join(self._persist_path, subdir)
                if os.path.isdir(dp):
                    p = os.path.join(dp, f"{conv_id}.json")
                    if os.path.exists(p):
                        return p
        return None

    def _append_message_to_file(self, conv_id: str, message: ChatMessage) -> None:
        """直接追加消息到 JSON 文件（不经过 Memory，避免空覆盖）

        这是修复历史会话丢失的关键：
        append() 调用时 Memory 可能还没创建，如果经过 mem.get() 再写文件，
        空 Memory 会把 JSON 里已有的 messages 字段清空。
        """
        try:
            path = self._find_conv_file(conv_id)
            if not path:
                new_folder = self._conv_dir_for(conv_id)
                path = os.path.join(new_folder, f"{conv_id}.json")
                os.makedirs(new_folder, exist_ok=True)
                data = self._conversations.get(conv_id, {})
                data["messages"] = []
            else:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

            data["messages"] = data.get("messages", []) + [message.model_dump()]

            conv = self._conversations.get(conv_id)
            if conv:
                data["title"] = conv.get("title", data.get("title", ""))
                data["updated_at"] = conv.get("updated_at", data.get("updated_at", ""))
                data["message_count"] = conv.get("message_count", len(data["messages"]))

            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("追加消息到文件失败: %s", e)

    def _save_conv(self, conv_id: str) -> None:
        """保存会话元数据到 JSON，如果有 Memory 则从中同步消息"""
        try:
            data = dict(self._conversations.get(conv_id, {}))

            # 从 Memory 同步消息（Memory 有消息时才覆盖，防止空覆盖）
            mem = self._memories.get(conv_id)
            if mem:
                try:
                    li_messages = mem.get()
                    if li_messages:  # 关键：只在有消息时才覆盖
                        data["messages"] = [
                            {"role": m.role.value if hasattr(m.role, "value") else str(m.role),
                             "content": m.content}
                            for m in li_messages
                        ]
                except Exception:
                    pass

            old_path = self._find_conv_file(conv_id)
            new_folder = self._conv_dir_for(conv_id)
            new_path = os.path.join(new_folder, f"{conv_id}.json")

            if old_path and old_path != new_path:
                try:
                    os.remove(old_path)
                except OSError:
                    pass

            os.makedirs(new_folder, exist_ok=True)
            with open(new_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("持久化对话 %s 失败: %s", conv_id, e)

    def _delete_conv_file(self, conv_id: str) -> None:
        try:
            path = self._find_conv_file(conv_id)
            if path and os.path.exists(path):
                os.remove(path)
            folder = self._conv_dir_for(conv_id)
            if os.path.isdir(folder) and not os.listdir(folder):
                os.rmdir(folder)
        except Exception:
            pass

    def _load(self) -> None:
        if not os.path.exists(self._persist_path):
            return
        try:
            raw: dict[str, dict] = {}

            old_file = f"{self._persist_path}.json"
            if os.path.exists(old_file):
                try:
                    with open(old_file, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    for key in ["knowledge_bases", "documents"]:
                        raw.pop(key, None)
                    os.remove(old_file)
                except Exception:
                    pass

            for subdir in os.listdir(self._persist_path):
                dp = os.path.join(self._persist_path, subdir)
                if not os.path.isdir(dp):
                    continue
                for fname in os.listdir(dp):
                    if not fname.endswith(".json"):
                        continue
                    conv_id = fname[:-5]
                    try:
                        with open(os.path.join(dp, fname), "r", encoding="utf-8") as f:
                            data = json.load(f)
                        raw[conv_id] = data
                    except Exception:
                        pass

            for cid, data in raw.items():
                for field, default in [
                    ("title", ""), ("created_at", ""), ("updated_at", ""),
                ]:
                    if field not in data:
                        data[field] = default

            self._conversations = raw
            logger.info("已从 %s 加载 %d 个对话", self._persist_path, len(raw))
        except Exception as e:
            logger.warning("加载对话失败: %s", e)
            self._conversations = {}
