"""流式聊天管线 —— RAG 对话流程的中央编排器

管线阶段:
    1. load_memory()     — 加载对话历史
    2. rewrite_query()   — LLM 改写 + 子问题拆分
    3. resolve_intent()  — 基于嵌入的知识库路由
    4. [短路] handle_system_only() — 无需检索
    5. retrieve()        — 多通道检索 + 重排序
    6. stream_response() — Prompt 组装 + LLM 流式输出
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from app.core.intent import IntentRouter
from app.core.llm import LLMClient
from app.core.memory import ConversationMemoryService
from app.core.prompt import RAGPromptService
from app.core.retrieval.engine import RetrievalEngine
from app.core.rewrite import QueryRewriteService
from app.models.schemas import ChatMessage, ChatRequest

logger = logging.getLogger(__name__)


@dataclass
class StreamChatContext:
    """流式聊天上下文 —— 在管线阶段间传递的可变上下文"""
    question: str = ""
    conversation_id: str = ""
    user_id: str = "default"
    history: list[ChatMessage] = field(default_factory=list)
    rewrite_result: "RewriteResult | None" = None
    target_kbs: list[str] = field(default_factory=list)
    retrieval_context: "RetrievalContext | None" = None
    kb_context: str = ""
    callback: "StreamCallback | None" = None
    task_id: str = ""
    kb_names: list[str] | None = None


class StreamCallback:
    """SSE 流式回调 —— 由传输层实现"""

    async def on_content(self, content: str) -> None: ...
    async def on_thinking(self, content: str) -> None: ...
    async def on_sources(self, sources: list[dict]) -> None: ...
    async def on_complete(self) -> None: ...
    async def on_error(self, error: str) -> None: ...


class SSECallback(StreamCallback):
    """将事件推送到 asyncio.Queue 供 SSE 消费"""

    def __init__(self, queue: asyncio.Queue):
        self._queue = queue

    async def on_content(self, content: str) -> None:
        await self._queue.put(json.dumps({"type": "text", "content": content}, ensure_ascii=False))

    async def on_thinking(self, content: str) -> None:
        await self._queue.put(json.dumps({"type": "thinking", "content": content}, ensure_ascii=False))

    async def on_sources(self, sources: list[dict]) -> None:
        await self._queue.put(json.dumps({"type": "sources", "sources": sources}, ensure_ascii=False))

    async def on_complete(self) -> None:
        await self._queue.put(json.dumps({"type": "done"}))

    async def on_error(self, error: str) -> None:
        await self._queue.put(json.dumps({"type": "error", "content": error}, ensure_ascii=False))


class StreamChatPipeline:
    """流式聊天管线 —— 编排 6 阶段 RAG 对话流程"""

    def __init__(
        self,
        llm: LLMClient,
        rewrite: QueryRewriteService,
        intent_router: IntentRouter,
        retrieval: RetrievalEngine,
        memory: ConversationMemoryService,
        prompt: RAGPromptService,
    ):
        self._llm = llm
        self._rewrite = rewrite
        self._intent_router = intent_router
        self._retrieval = retrieval
        self._memory = memory
        self._prompt = prompt

    async def execute(self, ctx: StreamChatContext) -> None:
        """执行完整管线"""
        callback = ctx.callback
        if not callback:
            logger.error("未提供回调")
            return

        try:
            # 阶段 1: 加载记忆
            await self._stage_load_memory(ctx)
            logger.debug("阶段1完成: 已加载 %d 条历史消息", len(ctx.history))

            # 阶段 2: 改写查询
            await self._stage_rewrite(ctx)
            logger.debug("阶段2完成: %s", ctx.rewrite_result.rewritten_question if ctx.rewrite_result else "无")

            # 阶段 3: 意图路由
            await self._stage_intent(ctx)
            logger.debug("阶段3完成: target_kbs=%s", ctx.target_kbs)

            # 阶段 4: 短路 — 无匹配知识库
            if not ctx.target_kbs:
                await self._stream_system_only(ctx)
                return

            # 阶段 5: 检索
            await self._stage_retrieve(ctx)
            chunk_count = 0
            if ctx.retrieval_context:
                chunk_count = sum(len(v) for v in ctx.retrieval_context.intent_chunks.values())
            logger.debug("阶段5完成: %d chunks", chunk_count)

            # 阶段 6: 流式输出
            await self._stream_rag_response(ctx)

        except Exception as e:
            logger.exception("管线失败")
            await callback.on_error(str(e))

    # ==================== 各阶段实现 ====================

    async def _stage_load_memory(self, ctx: StreamChatContext) -> None:
        history = self._memory.load_history(ctx.conversation_id)
        ctx.history = history
        self._memory.append(ctx.conversation_id, ChatMessage.user(ctx.question))

    async def _stage_rewrite(self, ctx: StreamChatContext) -> None:
        history = self._memory.get_history_messages(ctx.conversation_id)
        ctx.rewrite_result = await self._rewrite.rewrite_with_split(ctx.question, history)

    async def _stage_intent(self, ctx: StreamChatContext) -> None:
        if ctx.kb_names:
            ctx.target_kbs = ctx.kb_names
            return
        if not ctx.rewrite_result:
            return
        ctx.target_kbs = self._intent_router.get_all_target_kbs(ctx.rewrite_result)

    async def _stage_retrieve(self, ctx: StreamChatContext) -> None:
        query = ctx.rewrite_result.rewritten_question if ctx.rewrite_result else ctx.question
        ctx.retrieval_context = await self._retrieval.retrieve(query=query, target_kbs=ctx.target_kbs)
        ctx.kb_context = ctx.retrieval_context.kb_context if ctx.retrieval_context else ""

    # ==================== 响应流式输出 ====================

    async def _stream_system_only(self, ctx: StreamChatContext) -> None:
        """无检索的流式响应"""
        messages = self._prompt.build_system_messages(question=ctx.question, history=ctx.history)

        request = ChatRequest(messages=messages, temperature=0.7, max_tokens=4096, stream=True)

        full_response = ""
        async for token in self._llm.stream_chat(request):
            await ctx.callback.on_content(token)
            full_response += token

        if full_response:
            self._memory.append(ctx.conversation_id, ChatMessage.assistant(full_response))
            self._memory.save_exchange(ctx.conversation_id, ctx.question, full_response)

        await ctx.callback.on_complete()

    async def _stream_rag_response(self, ctx: StreamChatContext) -> None:
        """RAG 增强的流式响应"""
        if not ctx.rewrite_result:
            return

        # 发送来源引用
        if ctx.retrieval_context:
            sources = []
            for kb, chunks in ctx.retrieval_context.intent_chunks.items():
                for chunk in chunks[:3]:
                    sources.append({
                        "kb": kb,
                        "text": chunk.text[:200],
                        "score": round(chunk.score, 3),
                    })
            await ctx.callback.on_sources(sources[:5])

        # 构建消息
        messages = self._prompt.build_kb_messages(
            question=ctx.rewrite_result.rewritten_question,
            kb_context=ctx.kb_context,
            history=ctx.history,
        )

        request = ChatRequest(messages=messages, temperature=0.0, max_tokens=4096, stream=True)

        full_response = ""
        async for token in self._llm.stream_chat(request):
            await ctx.callback.on_content(token)
            full_response += token

        if full_response:
            self._memory.append(ctx.conversation_id, ChatMessage.assistant(full_response))
            self._memory.save_exchange(ctx.conversation_id, ctx.question, full_response)

        await ctx.callback.on_complete()
