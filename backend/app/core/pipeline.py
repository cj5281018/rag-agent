"""流式聊天管线 —— 对应 Java 的 StreamChatPipeline

RAG 对话流程的中央编排器。

管线阶段:
    1. load_memory()     — 加载对话历史
    2. rewrite_query()   — LLM 改写 + 子问题拆分
    3. resolve_intent()  — 基于嵌入的知识库路由
    4. [短路] handle_system_only() — 无需检索
    5. retrieve()        — 多通道检索 + 重排序
    6. stream_response() — Prompt 组装 + LLM 流式输出

相比 Java 版的简化:
    - 没有 handleGuidance()（去除了歧义检测）
    - 没有 MCP 上下文
    - 没有深度思考切换
    - 没有 IntentGroup / 意图节点合并
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from app.config import Config
from app.core.embedding import EmbeddingService
from app.core.intent import IntentRouter
from app.core.llm import LLMClient
from app.core.memory import ConversationMemoryService
from app.core.prompt import RAGPromptService
from app.core.retrieval.engine import RetrievalEngine
from app.core.rewrite import QueryRewriteService
from app.models.schemas import ChatMessage, ChatRequest, RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass
class StreamChatContext:
    """流式聊天上下文 —— 在管线阶段间传递的可变上下文

    对应 Java 的 StreamChatContext
    """
    question: str = ""                                                   # 用户问题
    conversation_id: str = ""                                            # 对话 ID
    user_id: str = "default"                                             # 用户 ID
    history: list[ChatMessage] = field(default_factory=list)             # 对话历史
    rewrite_result: "RewriteResult | None" = None                        # 改写结果
    target_kbs: list[str] = field(default_factory=list)                  # 目标知识库列表
    retrieval_context: "RetrievalContext | None" = None                  # 检索上下文
    kb_context: str = ""                                                 # 知识库上下文文本
    callback: "StreamCallback | None" = None                             # 流式回调
    task_id: str = ""                                                    # 任务 ID
    kb_names: list[str] | None = None                                    # 用户指定的知识库（前端选择器）


class StreamCallback:
    """SSE 流式回调 —— 对应 Java 的 StreamCallback

    由传输层（SSE、WebSocket 等）实现
    """

    async def on_content(self, content: str) -> None:
        """每次收到内容 token/片段时调用"""
        ...

    async def on_thinking(self, content: str) -> None:
        """收到思考/推理 token 时调用"""
        ...

    async def on_sources(self, sources: list[dict]) -> None:
        """检索完成后发送来源引用"""
        ...

    async def on_complete(self) -> None:
        """流式输出完成时调用"""
        ...

    async def on_error(self, error: str) -> None:
        """出错时调用"""
        ...


class SSECallback(StreamCallback):
    """将事件推送到 asyncio.Queue 供 SSE 消费的 StreamCallback

    事件结构:
        {"type": "text", "content": "..."}
        {"type": "thinking", "content": "..."}
        {"type": "sources", "sources": [...]}
        {"type": "done"}
        {"type": "error", "content": "..."}
    """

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
    """流式聊天管线 —— 对应 Java 的 StreamChatPipeline

    编排包含 6 个阶段的 RAG 对话流程
    """

    def __init__(
        self,
        llm: LLMClient,
        rewrite: QueryRewriteService,
        intent_router: IntentRouter,
        retrieval: RetrievalEngine,
        memory: ConversationMemoryService,
        prompt: RAGPromptService,
        tracer: "TraceManager | None" = None,
    ):
        """初始化聊天管线"""
        self._llm = llm
        self._rewrite = rewrite
        self._intent_router = intent_router
        self._retrieval = retrieval
        self._memory = memory
        self._prompt = prompt
        self._tracer = tracer

    async def execute(self, ctx: StreamChatContext) -> None:
        """执行完整管线（含自动埋点追踪）

        对应 Java 的 StreamChatPipeline.execute()
        """
        callback = ctx.callback
        if not callback:
            logger.error("未提供回调")
            return

        tracer = self._tracer
        trace_id = ""
        if tracer:
            # 用问题前 40 字作为 trace_name（过长截断加 ...）
            q = ctx.question.strip()
            short_name = (q[:15] + "…") if len(q) > 40 else q
            trace_id = tracer.start_run(
                question=ctx.question,
                kb_names=ctx.target_kbs,
                conversation_id=ctx.conversation_id,
                trace_name=short_name,
            )

        def _t(name: str, node_type: str, cls: str = ""):
            return tracer.start_node(trace_id, name, node_type, class_name=cls) if tracer else ""

        def _e(nid: str, status: str = "success", summary: str = ""):
            if tracer and nid:
                tracer.end_node(trace_id, nid, status, extra_data={"summary": summary} if summary else None)

        try:
            # 阶段 1: 加载记忆
            n1 = _t("加载记忆", "memory")
            await self._stage_load_memory(ctx)
            _e(n1, "success")

            # 阶段 2: 改写查询
            n2 = _t("查询改写", "rewrite")
            await self._stage_rewrite(ctx)
            rewritten = ctx.rewrite_result.rewritten_question if ctx.rewrite_result else ""
            _e(n2, "success", rewritten[:100])

            # 阶段 3: 意图路由
            n3 = _t("意图路由", "intent")
            await self._stage_intent(ctx)
            _e(n3, "success", ", ".join(ctx.target_kbs[:5]) if ctx.target_kbs else "全部")

            # 阶段 4: 检查是否需要检索
            if not ctx.target_kbs:
                _e(n3, "success", "无匹配知识库")
                await self._stream_system_only(ctx)
                if tracer and trace_id:
                    tracer.end_run(trace_id, "success")
                return

            # 阶段 5: 检索
            n5 = _t("多通道检索", "retrieve")
            await self._stage_retrieve(ctx)
            chunk_count = 0
            if ctx.retrieval_context:
                chunk_count = sum(len(v) for v in ctx.retrieval_context.intent_chunks.values())
            _e(n5, "success", f"{chunk_count} chunks")

            # 阶段 6: 流式输出响应
            n6 = _t("LLM 生成", "llm")
            await self._stream_rag_response(ctx)
            _e(n6, "success")

            if tracer and trace_id:
                tracer.end_run(trace_id, "success")

        except Exception as e:
            logger.exception("管线失败")
            if tracer and trace_id:
                tracer.error_run(trace_id, str(e))
            await callback.on_error(str(e))

    # ==================== 各阶段实现 ====================

    async def _stage_load_memory(self, ctx: StreamChatContext) -> None:
        """加载对话历史"""
        history = self._memory.load_history(ctx.conversation_id)
        ctx.history = history

        # 追加用户消息
        self._memory.append(
            ctx.conversation_id,
            ChatMessage.user(ctx.question),
        )

    async def _stage_rewrite(self, ctx: StreamChatContext) -> None:
        """改写查询 + 拆分子问题"""
        history = self._memory.get_history_messages(ctx.conversation_id)
        ctx.rewrite_result = await self._rewrite.rewrite_with_split(
            ctx.question, history,
        )

    async def _stage_intent(self, ctx: StreamChatContext) -> None:
        """路由到知识库

        如果用户在前端选择了特定知识库（ctx.kb_names），
        则直接使用用户选择，跳过意图路由。
        """
        # 用户已在前端指定知识库 → 直接使用
        if ctx.kb_names:
            ctx.target_kbs = ctx.kb_names
            return

        # 否则使用意图路由自动匹配
        if not ctx.rewrite_result:
            return
        ctx.target_kbs = self._intent_router.get_all_target_kbs(ctx.rewrite_result)

    async def _stage_retrieve(self, ctx: StreamChatContext) -> None:
        """多通道检索 + 重排序"""
        query = ctx.rewrite_result.rewritten_question if ctx.rewrite_result else ctx.question
        ctx.retrieval_context = await self._retrieval.retrieve(
            query=query,
            target_kbs=ctx.target_kbs,
        )
        ctx.kb_context = ctx.retrieval_context.kb_context if ctx.retrieval_context else ""

    # ==================== 响应流式输出 ====================

    async def _stream_system_only(self, ctx: StreamChatContext) -> None:
        """无检索的流式响应（纯 LLM 聊天）"""
        messages = self._prompt.build_system_messages(
            question=ctx.question,
            history=ctx.history,
        )

        request = ChatRequest(
            messages=messages,
            temperature=0.7,
            max_tokens=4096,
            stream=True,
        )

        full_response = ""
        async for token in self._llm.stream_chat(request):
            await ctx.callback.on_content(token)
            full_response += token

        # 保存助手响应到记忆
        if full_response:
            self._memory.append(
                ctx.conversation_id,
                ChatMessage.assistant(full_response),
            )

        await ctx.callback.on_complete()

    async def _stream_rag_response(self, ctx: StreamChatContext) -> None:
        """流式输出 RAG 增强的响应"""
        if not ctx.rewrite_result:
            return

        # 先发送来源
        if ctx.retrieval_context:
            sources = []
            for kb, chunks in ctx.retrieval_context.intent_chunks.items():
                for chunk in chunks[:3]:  # 每个知识库最多 3 条
                    sources.append({
                        "kb": kb,
                        "text": chunk.text[:200],
                        "score": round(chunk.score, 3),
                    })
            await ctx.callback.on_sources(sources[:5])  # 最多 5 个来源

        # 构建消息
        messages = self._prompt.build_kb_messages(
            question=ctx.rewrite_result.rewritten_question,
            kb_context=ctx.kb_context,
            history=ctx.history,
        )

        request = ChatRequest(
            messages=messages,
            temperature=0.0,
            max_tokens=4096,
            stream=True,
        )

        # 流式输出响应 + 收集完整文本
        full_response = ""
        async for token in self._llm.stream_chat(request):
            await ctx.callback.on_content(token)
            full_response += token

        # 保存助手响应到记忆
        if full_response:
            self._memory.append(
                ctx.conversation_id,
                ChatMessage.assistant(full_response),
            )

        await ctx.callback.on_complete()
