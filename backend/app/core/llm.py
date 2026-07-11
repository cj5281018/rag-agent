"""DeepSeek API 客户端 —— 对应 Java 的 LLMService + AbstractOpenAIStyleChatClient

使用 OpenAI 兼容 SDK 调用 DeepSeek API（支持自部署 vLLM 或云端）。
支持同步聊天和 SSE 流式输出。
"""

from __future__ import annotations

import json
import logging
from typing import AsyncIterator

from openai import AsyncOpenAI

from app.config import DeepSeekConfig
from app.models.schemas import ChatMessage, ChatRequest

logger = logging.getLogger(__name__)


class LLMClient:
    """OpenAI 兼容的 LLM 客户端（对应 Java 的 LLMService + AbstractOpenAIStyleChatClient）

    单供应商：DeepSeek API（或任何兼容 OpenAI 的端点）。
    没有多供应商路由/故障转移 —— 简化了 Java 的 RoutingLLMService
    """

    def __init__(self, config: DeepSeekConfig):
        """初始化 LLM 客户端"""
        if not config.api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY 未设置。"
                "请在 config.yaml 或环境变量中设置它。"
            )
        self._config = config
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )

    # ==================== 公开 API ====================

    async def chat(self, request: ChatRequest) -> str:
        """非流式聊天 —— 返回完整响应文本

        对应 Java 的 LLMService.chat(ChatRequest)。
        用于：查询改写、意图分类、摘要生成。
        """
        kwargs = self._build_kwargs(request, stream=False)
        try:
            response = await self._client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error("LLM 聊天调用失败: %s", e)
            raise

    async def stream_chat(
        self, request: ChatRequest,
    ) -> AsyncIterator[str]:
        """流式聊天 —— 逐块产出内容 token

        对应 Java 的 LLMService.streamChat(ChatRequest, StreamCallback)。
        用于：RAG 答案生成。
        """
        kwargs = self._build_kwargs(request, stream=True)
        try:
            async for chunk in await self._client.chat.completions.create(**kwargs):
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    yield delta.content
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
        kwargs = self._build_kwargs(request, stream=True)
        try:
            async for chunk in await self._client.chat.completions.create(**kwargs):
                delta = chunk.choices[0].delta if chunk.choices else None
                if not delta:
                    continue
                if getattr(delta, "reasoning_content", None):
                    yield json.dumps({"type": "thinking", "content": delta.reasoning_content}, ensure_ascii=False)
                elif delta.content:
                    yield json.dumps({"type": "text", "content": delta.content}, ensure_ascii=False)
        except Exception as e:
            logger.error("LLM 带思考的流式聊天失败: %s", e)
            raise

    # ==================== 内部辅助方法 ====================

    def _build_kwargs(self, request: ChatRequest, stream: bool) -> dict:
        """构建 OpenAI API 请求参数"""
        return dict(
            model=self._config.chat_model,
            messages=[self._to_openai_msg(m) for m in request.messages],
            temperature=request.temperature if request.temperature is not None else self._config.temperature,
            max_tokens=request.max_tokens or self._config.max_tokens,
            top_p=request.top_p,
            stream=stream,
        )

    @staticmethod
    def _to_openai_msg(msg: ChatMessage) -> dict:
        """将内部 ChatMessage 转为 OpenAI API 格式"""
        return {"role": msg.role.value, "content": msg.content}
