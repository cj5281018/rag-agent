"""DeepSeek API 客户端 —— 基于 LlamaIndex OpenAI LLM

标准 chat/stream_chat 走 LlamaIndex 路径（获得 token counting、callback 集成等能力）；
stream_chat_with_thinking 保留原始 AsyncOpenAI 路径处理 DeepSeek 特有的 reasoning_content。
"""

from __future__ import annotations

import json
import logging
from typing import AsyncIterator

from llama_index.core.base.llms.base import LLMMetadata
from llama_index.core.base.llms.types import ChatMessage as LiChatMessage, MessageRole
from llama_index.llms.openai import OpenAI as LlamaIndexOpenAI
from openai import AsyncOpenAI

from app.config import DeepSeekConfig
from app.models.schemas import ChatMessage, ChatRequest

logger = logging.getLogger(__name__)

# DeepSeek-V2 / V3 / R1 的已知参数
DEEPSEEK_CONTEXT_WINDOW = 131072      # 128K tokens
DEEPSEEK_NUM_OUTPUT = 8192            # 最大输出 tokens


class DeepSeekLLM(LlamaIndexOpenAI):
    """DeepSeek 优化的 LLM，支持 reasoning_content 流式返回。

    标准 API（achat / astream_chat）由 LlamaIndex OpenAI 基类处理。
    astream_chat_with_thinking 使用原始 AsyncOpenAI 客户端访问非标准 reasoning_content 字段。
    """

    @property
    def metadata(self) -> LLMMetadata:
        """返回 DeepSeek 模型元数据，绕过 OpenAI 的模型名 → context_window 查找。

        llama_index OpenAI 基类的 metadata 会调用
        ``openai_modelname_to_contextsize()``，但 DeepSeek 模型名不在其白名单中，
        因此直接覆盖。
        """
        return LLMMetadata(
            context_window=DEEPSEEK_CONTEXT_WINDOW,
            num_output=DEEPSEEK_NUM_OUTPUT,
            is_chat_model=True,
            is_function_calling_model=True,
            model_name=self.model,
            system_role="system",
        )

    def __init__(self, config: DeepSeekConfig):
        super().__init__(
            model=config.chat_model,
            api_key=config.api_key,
            api_base=config.base_url,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
        )
        # 保留原始客户端用于 reasoning_content（非标准 OpenAI 字段）
        self._raw_client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )

    async def astream_chat_with_thinking(
        self, messages: list[LiChatMessage], **kwargs,
    ) -> AsyncIterator[tuple[str, bool]]:
        """流式聊天，返回 (content, is_thinking) 元组。

        is_thinking=True 表示推理过程内容，is_thinking=False 表示最终文本。
        """
        # 将 LiChatMessage 对象转回 plain dict（原始 OpenAI 客户端只接受 dict）
        raw_messages = [
            {"role": m.role.value, "content": m.content} for m in messages
        ]
        response = await self._raw_client.chat.completions.create(
            model=self.model,
            messages=raw_messages,
            stream=True,
            **kwargs,
        )
        async for chunk in response:
            delta = chunk.choices[0].delta if chunk.choices else None
            if not delta:
                continue
            if getattr(delta, "reasoning_content", None):
                yield (delta.reasoning_content, True)
            elif delta.content:
                yield (delta.content, False)


class LLMClient:
    """OpenAI 兼容的 LLM 客户端（基于 LlamaIndex + DeepSeek）

    内部使用 DeepSeekLLM（LlamaIndex OpenAI 子类）。
    标准操作走 LlamaIndex 路径，thinking 模式保留原始客户端。
    """

    def __init__(self, config: DeepSeekConfig):
        """初始化 LLM 客户端"""
        if not config.api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY 未设置。"
                "请在 config.yaml 或环境变量中设置它。"
            )
        self._config = config
        self._llm = DeepSeekLLM(config)

    # ==================== 内部转换 ====================

    @staticmethod
    def _to_li_messages(messages: list[ChatMessage]) -> list[LiChatMessage]:
        """将内部 ChatMessage 转为 LlamaIndex ChatMessage 对象"""
        role_map = {
            "user": MessageRole.USER,
            "assistant": MessageRole.ASSISTANT,
            "system": MessageRole.SYSTEM,
        }
        return [
            LiChatMessage(
                role=role_map.get(m.role.value, MessageRole.USER),
                content=m.content,
            )
            for m in messages
        ]

    def _build_kwargs(self, request: ChatRequest) -> dict:
        """构建额外的调用参数"""
        kwargs = {}
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.top_p is not None:
            kwargs["top_p"] = request.top_p
        return kwargs

    # ==================== 公开 API ====================

    async def chat(self, request: ChatRequest) -> str:
        """非流式聊天 —— 返回完整响应文本

        用于：查询改写、意图分类、摘要生成。
        """
        li_messages = self._to_li_messages(request.messages)
        kwargs = self._build_kwargs(request)
        try:
            response = await self._llm.achat(li_messages, **kwargs)
            return response.message.content or ""
        except Exception as e:
            logger.error("LLM 聊天调用失败: %s", e)
            raise

    async def stream_chat(
        self, request: ChatRequest,
    ) -> AsyncIterator[str]:
        """流式聊天 —— 逐块产出内容 token

        用于：RAG 答案生成。
        """
        li_messages = self._to_li_messages(request.messages)
        kwargs = self._build_kwargs(request)
        try:
            async for chunk in await self._llm.astream_chat(li_messages, **kwargs):
                if chunk.delta:
                    yield chunk.delta
        except Exception as e:
            logger.error("LLM 流式聊天失败: %s", e)
            raise

    async def stream_chat_with_thinking(
        self, request: ChatRequest,
    ) -> AsyncIterator[str]:
        """带有思考过程的流式聊天 —— 产出 SSE 格式的 JSON 行

        用于支持思维链（深度思考）的模型。
        产出: {"type": "thinking", "content": "..."} 或 {"type": "text", "content": "..."}
        """
        li_messages = self._to_li_messages(request.messages)
        kwargs = self._build_kwargs(request)
        try:
            async for content, is_thinking in self._llm.astream_chat_with_thinking(
                li_messages, **kwargs,
            ):
                if is_thinking:
                    yield json.dumps({"type": "thinking", "content": content}, ensure_ascii=False)
                else:
                    yield json.dumps({"type": "text", "content": content}, ensure_ascii=False)
        except Exception as e:
            logger.error("LLM 带思考的流式聊天失败: %s", e)
            raise
