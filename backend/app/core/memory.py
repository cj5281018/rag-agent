"""对话记忆服务 —— 对应 Java 的 ConversationMemoryService + ConversationMemoryStore + SummaryService

存储对话历史并通过 LLM 管理摘要压缩。

相比 Java 版的简化:
    - 使用内存字典代替 JDBC 数据库
    - 通过 asyncio 实现异步摘要压缩
    - 没有分布式锁（单实例）
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

from app.config import MemoryConfig
from app.core.llm import LLMClient
from app.models.schemas import ChatMessage, MessageRole

logger = logging.getLogger(__name__)

SUMMARY_SYSTEM_PROMPT = """请总结以下对话的核心内容，保留关键信息（用户的问题和助手的回答要点），
生成一段简洁的摘要（不超过200字）。"""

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
    """对话记忆服务 —— 对应 Java 的 DefaultConversationMemoryService + JdbcConversationMemoryStore

    管理对话历史，当对话超过最大轮次时自动进行摘要压缩。

    每个对话的数据结构:
        {
            "conversation_id": {
                "title": "年假计算",
                "created_at": "2026-07-09T12:00:00",
                "updated_at": "2026-07-09T12:00:00",
                "messages": [ChatMessage, ...],
                "summary": "之前的对话摘要（来自压缩）",
            }
        }
    """

    def __init__(
        self,
        llm: LLMClient,
        config: MemoryConfig,
        persist_path: str = "./storage/conversations.json",
    ):
        """初始化对话记忆服务"""
        self._llm = llm
        self._config = config
        self._persist_path = persist_path
        self._conversations: dict[str, dict[str, Any]] = {}
        # 目录结构: storage/conversations/{conv_id[:2]}/{conv_id}.json
        self._conv_dir = persist_path
        self._load()

    # ==================== 公开 API ====================

    def load_history(self, conversation_id: str) -> list[ChatMessage]:
        """加载对话历史

        对应 Java 的 DefaultConversationMemoryService.load()
        如果存在摘要，将其作为系统消息前置。
        """
        conv = self._conversations.get(conversation_id)
        if not conv:
            return []

        messages: list[ChatMessage] = []
        summary = conv.get("summary", "")
        if summary:
            messages.append(ChatMessage.system(f"对话历史摘要：{summary}"))

        raw_history = conv.get("messages", [])
        max_turns = self._config.max_turns
        if len(raw_history) > max_turns * 2:
            raw_history = raw_history[-(max_turns * 2):]

        for msg in raw_history:
            messages.append(ChatMessage(**msg))

        return messages

    def append(self, conversation_id: str, message: ChatMessage) -> None:
        """将消息追加到对话历史

        对应 Java 的 loadAndAppend() 中的追加部分
        """
        from datetime import datetime

        if conversation_id not in self._conversations:
            self._conversations[conversation_id] = {
                "title": "",
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "messages": [],
                "summary": "",
                "message_count": 0,
            }

        self._conversations[conversation_id]["messages"].append(
            message.model_dump()
        )
        self._conversations[conversation_id]["updated_at"] = datetime.now().isoformat()

        self._save_conv(conversation_id)

        # 如果需要，触发异步压缩
        if self._config.summary_enabled:
            asyncio.ensure_future(self._compress_if_needed(conversation_id))

    def get_history_messages(self, conversation_id: str) -> list[ChatMessage]:
        """获取原始历史消息（不包含前置摘要）"""
        conv = self._conversations.get(conversation_id)
        if not conv:
            return []
        return [ChatMessage(**m) for m in conv.get("messages", [])]

    def create_conversation(self, title: str = "") -> str:
        """创建新对话并返回其 ID"""
        import uuid
        from datetime import datetime
        conv_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        self._conversations[conv_id] = {
            "title": title,
            "created_at": now,
            "updated_at": now,
            "messages": [],
            "summary": "",
            "message_count": 0,
        }
        self._save_conv(conv_id)
        return conv_id

    def delete_conversation(self, conversation_id: str) -> None:
        """删除对话"""
        self._conversations.pop(conversation_id, None)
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
        import datetime as dt
        convs = []
        for cid, data in self._conversations.items():
            convs.append({
                "id": cid,
                "title": data.get("title", ""),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "message_count": len(data.get("messages", [])),
            })
        # 按更新时间降序排列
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
            "message_count": len(data.get("messages", [])),
        }

    async def generate_title(self, question: str) -> str:
        """使用 LLM 根据用户问题生成会话标题"""
        try:
            prompt = TITLE_SYSTEM_PROMPT.format(question=question[:200])
            request = type("Req", (), {
                "messages": [ChatMessage.user(prompt)],
                "temperature": 0.7,
                "top_p": 0.3,
                "max_tokens": 60,
                "stream": False,
            })()
            title = await self._llm.chat(request)
            title = title.strip().strip('"').strip("'").strip("「").strip("」")
            if not title:
                return question[:20]
            # 限制最大 30 字
            if len(title) > 30:
                title = title[:30]
            return title
        except Exception as e:
            logger.warning("生成会话标题失败: %s", e)
            return question[:20]

    # ==================== 摘要压缩 ====================

    async def _compress_if_needed(self, conversation_id: str) -> None:
        """检查是否需要压缩，如需则触发

        对应 Java 的 compressIfNeeded()
        """
        conv = self._conversations.get(conversation_id)
        if not conv:
            return

        messages = conv.get("messages", [])
        assistant_count = sum(
            1 for m in messages if m.get("role") == "assistant"
        )

        if assistant_count < self._config.summary_start_turns:
            return

        try:
            await self._compress(conversation_id)
        except Exception as e:
            logger.warning("对话 %s 摘要压缩失败: %s", conversation_id, e)

    async def _compress(self, conversation_id: str) -> None:
        """生成旧消息的摘要

        对应 Java 的 JdbcConversationMemorySummaryService
        """
        conv = self._conversations.get(conversation_id)
        if not conv:
            return

        messages = conv.get("messages", [])
        if len(messages) < 4:
            return

        # 只保留最近 4 条消息；其余的需要摘要
        keep = messages[-4:]
        to_summarize = messages[:-4]

        old_summary = conv.get("summary", "")
        text_to_summarize = self._format_for_summary(to_summarize, old_summary)

        request = type("Req", (), {
            "messages": [
                ChatMessage.system(SUMMARY_SYSTEM_PROMPT),
                ChatMessage.user(text_to_summarize),
            ],
            "temperature": 0.3,
            "top_p": None,
            "max_tokens": 400,
            "stream": False,
        })()

        summary_text = await self._llm.chat(request)

        # 如果摘要太长则截断
        max_chars = self._config.summary_max_chars
        if len(summary_text) > max_chars:
            summary_text = summary_text[:max_chars] + "..."

        conv["summary"] = summary_text
        conv["messages"] = keep
        self._save_conv(conversation_id)

        logger.info("已压缩对话 %s: 保留 %d 条消息, 摘要=%d 字符",
                     conversation_id, len(keep), len(summary_text))

    @staticmethod
    def _format_for_summary(
        messages: list[dict], old_summary: str,
    ) -> str:
        """将消息格式化为摘要输入文本"""
        parts = []
        if old_summary:
            parts.append(f"【之前的对话摘要】\n{old_summary}\n")
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            label = "用户" if role == "user" else "助手" if role == "assistant" else role
            parts.append(f"{label}: {content}")
        return "\n\n".join(parts)

    # ==================== 持久化 ====================
    # 目录结构: storage/conversations/{conv_id[:2]}/{conv_id}.json

    @staticmethod
    def _sanitize_name(name: str, max_len: int = 40) -> str:
        """将标题转为合法的文件夹名"""
        if not name:
            return ""
        safe = "".join(c if c.isalnum() or c in "._- " else "_" for c in name)
        return safe.strip().replace(" ", "_")[:max_len]

    def _conv_dir_for(self, conv_id: str) -> str:
        """根据会话标题和日期生成可读的文件夹路径"""
        data = self._conversations.get(conv_id, {})
        title = data.get("title", "")
        created = data.get("created_at", "")[:10]  # YYYY-MM-DD
        if title:
            folder = f"{self._sanitize_name(title)}_{created}" if created else self._sanitize_name(title)
        else:
            folder = f"untitled_{conv_id[:8]}"
        return os.path.join(self._conv_dir, folder)

    def _find_conv_file(self, conv_id: str) -> str | None:
        """在目录结构中查找会话文件"""
        # 先检查当前已知目录
        folder = self._conv_dir_for(conv_id)
        path = os.path.join(folder, f"{conv_id}.json")
        if os.path.exists(path):
            return path
        # 扫描所有目录查找
        if os.path.exists(self._conv_dir):
            for subdir in os.listdir(self._conv_dir):
                dp = os.path.join(self._conv_dir, subdir)
                if os.path.isdir(dp):
                    p = os.path.join(dp, f"{conv_id}.json")
                    if os.path.exists(p):
                        return p
        return None

    def _save_conv(self, conv_id: str) -> None:
        """保存单个会话到独立文件"""
        try:
            data = self._conversations.get(conv_id)
            if not data:
                return
            # 移动到正确的目录（如果标题变了）
            old_path = self._find_conv_file(conv_id)
            new_folder = self._conv_dir_for(conv_id)
            new_path = os.path.join(new_folder, f"{conv_id}.json")

            if old_path and old_path != new_path:
                os.remove(old_path)  # 删除旧位置的文件

            os.makedirs(new_folder, exist_ok=True)
            with open(new_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("持久化对话 %s 失败: %s", conv_id, e)

    def _delete_conv_file(self, conv_id: str) -> None:
        """删除单个会话文件"""
        try:
            path = self._find_conv_file(conv_id)
            if path and os.path.exists(path):
                os.remove(path)
            # 清理空目录
            folder = self._conv_dir_for(conv_id)
            if os.path.isdir(folder) and not os.listdir(folder):
                os.rmdir(folder)
        except Exception:
            pass

    def _save(self) -> None:
        """保存当前会话（向后兼容，实际只保存最近修改的）"""
        pass  # 各方法内部已实时保存单个文件

    def _load(self) -> None:
        """从目录结构加载所有会话"""
        if not os.path.exists(self._conv_dir):
            return
        try:
            raw: dict[str, dict] = {}
            # 先尝试加载旧的单文件格式进行迁移
            old_file = f"{self._conv_dir}.json"
            if os.path.exists(old_file):
                with open(old_file, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                # 迁移旧的 key 常量
                for key in ["knowledge_bases", "documents"]:
                    raw.pop(key, None)
                # 迁移后删除旧文件
                try:
                    os.remove(old_file)
                except Exception:
                    pass

            # 扫描目录结构加载（遍历所有子文件夹中的 .json 文件）
            for subdir in os.listdir(self._conv_dir):
                dp = os.path.join(self._conv_dir, subdir)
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

            # 合并已加载的旧数据
            for cid, data in raw.items():
                for field, default in [
                    ("title", ""), ("created_at", ""), ("updated_at", ""),
                ]:
                    if field not in data:
                        data[field] = default

            self._conversations = raw
            logger.info("已从 %s 加载 %d 个对话", self._conv_dir, len(raw))
        except Exception as e:
            logger.warning("加载对话失败: %s", e)
            self._conversations = {}
