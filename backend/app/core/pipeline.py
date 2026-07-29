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
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import AsyncIterator

from app.core.intent import IntentRouter
from app.core.llm import LLMClient
from app.core.memory import ConversationMemoryService
from app.core.prompt import RAGPromptService
from app.core.retrieval.engine import RetrievalEngine
from app.core.rewrite import HyDe, QueryRewriteService
from app.core.trace import TraceRun, build_node
from app.models.schemas import ChatMessage, ChatRequest, RetrievedChunk, RetrievalContext

logger = logging.getLogger(__name__)


@dataclass
class StreamChatContext:
    """流式聊天上下文 —— 在管线阶段间传递的可变上下文"""
    question: str = ""
    conversation_id: str = ""
    user_id: str = "default"
    history: list[ChatMessage] = field(default_factory=list)
    rewrite_result: "RewriteResult | None" = None
    hyde_embedding: list[float] | None = None  # HyDE 假设文档的 embedding
    target_kbs: list[str] = field(default_factory=list)
    retrieval_context: "RetrievalContext | None" = None
    kb_context: str = ""
    callback: "StreamCallback | None" = None
    task_id: str = ""
    kb_names: list[str] | None = None
    trace_id: str = ""
    start_time: float = 0.0
    trace_nodes: list[dict] = field(default_factory=list)


class StreamCallback:
    """SSE 流式回调 —— 由传输层实现"""

    async def on_content(self, content: str) -> None: ...
    async def on_sources(self, sources: list[dict]) -> None: ...
    async def on_complete(self) -> None: ...
    async def on_error(self, error: str) -> None: ...


class SSECallback(StreamCallback):
    """将事件推送到 asyncio.Queue 供 SSE 消费"""

    def __init__(self, queue: asyncio.Queue):
        self._queue = queue

    async def on_content(self, content: str) -> None:
        await self._queue.put(json.dumps({"type": "text", "content": content}, ensure_ascii=False))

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
        hyde: HyDe,
        embedding_service,
        vector_store,
        rewrite: QueryRewriteService,
        intent_router: IntentRouter,
        retrieval: RetrievalEngine,
        memory: ConversationMemoryService,
        prompt: RAGPromptService,
        trace_store: "TraceStore | None" = None,
    ):
        self._llm = llm
        self._hyde = hyde
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._rewrite = rewrite
        self._intent_router = intent_router
        self._retrieval = retrieval
        self._memory = memory
        self._prompt = prompt
        self._trace_store = trace_store

    async def execute(self, ctx: StreamChatContext) -> None:
        """执行完整管线，每阶段计时并生成 TraceRun"""
        callback = ctx.callback
        if not callback:
            logger.error("未提供回调")
            return

        ctx.trace_id = str(uuid.uuid4())
        ctx.start_time = time.perf_counter()
        ctx.trace_nodes = []

        try:
            # 阶段 1: 加载记忆
            t0 = time.perf_counter()
            await self._stage_load_memory(ctx)
            ctx.trace_nodes.append(self._make_node(
                "memory", "加载记忆", t0,
                extra={"history_count": len(ctx.history)},
            ))
            logger.debug("阶段1完成: 已加载 %d 条历史消息", len(ctx.history))

            # 阶段 2: 改写查询
            t0 = time.perf_counter()
            await self._stage_rewrite(ctx)
            ctx.trace_nodes.append(self._make_node(
                "rewrite", "查询改写", t0,
                extra={"rewritten": ctx.rewrite_result.rewritten_question if ctx.rewrite_result else ""},
            ))
            logger.debug("阶段2完成: %s", ctx.rewrite_result.rewritten_question if ctx.rewrite_result else "无")

            # 阶段 3: 意图路由
            t0 = time.perf_counter()
            await self._stage_intent(ctx)
            ctx.trace_nodes.append(self._make_node(
                "intent", "意图路由", t0,
                extra={"target_kbs": ctx.target_kbs},
            ))
            logger.debug("阶段3完成: target_kbs=%s", ctx.target_kbs)

            # 阶段 4: 短路 — 无匹配知识库
            if not ctx.target_kbs:
                t0 = time.perf_counter()
                await self._stream_system_only(ctx)
                ctx.trace_nodes.append(self._make_node("llm", "LLM 生成", t0))
                self._save_trace(ctx, "success")
                return

            # 阶段 5: HyDE 假设文档生成（提高检索精度）
            t0 = time.perf_counter()
            await self._stage_hyde(ctx)
            ctx.trace_nodes.append(self._make_node(
                "hyde", "HyDE 假设文档", t0,
                extra={"has_hyde": ctx.hyde_embedding is not None},
            ))
            logger.debug("阶段5完成: HyDE embedding=%s", "有" if ctx.hyde_embedding else "无")

            # 阶段 6: 检索
            t0 = time.perf_counter()
            await self._stage_retrieve(ctx)
            chunk_count = 0
            retrieval_sub_nodes: list[dict] = []
            if ctx.retrieval_context:
                chunk_count = sum(len(v) for v in ctx.retrieval_context.intent_chunks.values())
                retrieval_sub_nodes = ctx.retrieval_context.trace_sub_nodes if hasattr(ctx.retrieval_context, "trace_sub_nodes") else []
            logger.debug("阶段5完成: %d chunks", chunk_count)
            ctx.trace_nodes.append(self._make_node(
                "retrieve", "多通道检索", t0,
                extra={"chunk_count": chunk_count},
                children=retrieval_sub_nodes,
            ))

            # 阶段 7: 流式输出
            t0 = time.perf_counter()
            await self._stream_rag_response(ctx)
            ctx.trace_nodes.append(self._make_node("llm", "LLM 生成", t0))

            self._save_trace(ctx, "success")

        except Exception as e:
            logger.exception("管线失败")
            ctx.trace_nodes.append(self._make_node(
                "error", "管线错误", ctx.start_time, extra={"error": str(e)},
            ))
            self._save_trace(ctx, "error", str(e))
            await callback.on_error(str(e))

    # ==================== Trace 辅助 ====================

    @staticmethod
    def _make_node(
        node_type: str,
        node_name: str,
        t0: float,
        status: str = "success",
        extra: dict | None = None,
        children: list[dict] | None = None,
    ) -> dict:
        """构建 trace node 用于延迟持久化"""
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "node_type": node_type,
            "node_name": node_name,
            "status": status,
            "duration_ms": duration_ms,
            "extra": extra,
            "children": children or [],
        }

    def _save_trace(self, ctx: StreamChatContext, status: str, error: str = "") -> None:
        """构建 TraceRun 并写入 TraceStore"""
        if not self._trace_store:
            return
        try:
            total_ms = round((time.perf_counter() - ctx.start_time) * 1000, 2)
            now = datetime.now().isoformat()

            nodes = []
            for i, n in enumerate(ctx.trace_nodes):
                node = build_node(
                    node_type=n["node_type"],
                    node_name=n["node_name"],
                    duration_ms=n["duration_ms"],
                    status=n.get("status", "success"),
                    extra_data=n.get("extra"),
                    depth=i + 1,
                )
                node.trace_id = ctx.trace_id
                nodes.append(node)
                # 添加子节点
                for j, child in enumerate(n.get("children", [])):
                    child_node = build_node(
                        node_type=child["node_type"],
                        node_name=child["node_name"],
                        duration_ms=child["duration_ms"],
                        status=child.get("status", "success"),
                        extra_data=child.get("extra"),
                        depth=i + 2,
                        parent_node_id=node.node_id,
                    )
                    child_node.trace_id = ctx.trace_id
                    nodes.append(child_node)

            trace = TraceRun(
                trace_id=ctx.trace_id,
                conversation_id=ctx.conversation_id,
                question=ctx.question,
                kb_names=ctx.target_kbs,
                status=status,
                error_message=error,
                duration_ms=total_ms,
                start_time=now,
                end_time=now,
                created_at=now,
                node_count=len(nodes),
                nodes=nodes,
            )
            self._trace_store.save(trace)
        except Exception as e:
            logger.warning("Trace 持久化失败: %s", e)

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

    async def _stage_hyde(self, ctx: StreamChatContext) -> None:
        """HyDE 阶段：生成假设文档并计算 embedding

        用 LLM 生成一段假设性回答 → 做 embedding → 后续检索用这个 embedding
        代替原始查询，因为假设文档的语义与目标 chunk 更接近。
        """
        if not ctx.rewrite_result or not ctx.rewrite_result.rewritten_question:
            return
        hyde_doc = await self._hyde.generate(ctx.rewrite_result.rewritten_question)
        if hyde_doc and hyde_doc != ctx.rewrite_result.rewritten_question:
            ctx.hyde_embedding = self._embedding_service.embed_query(hyde_doc)
        else:
            ctx.hyde_embedding = None

    async def _stage_retrieve(self, ctx: StreamChatContext) -> None:
        """检索阶段：主问题（HyDE 增强） + 子问题多路检索，合并结果"""
        if not ctx.rewrite_result:
            ctx.retrieval_context = await self._retrieval.retrieve(query=ctx.question, target_kbs=ctx.target_kbs)
            ctx.kb_context = ctx.retrieval_context.kb_context if ctx.retrieval_context else ""
            return

        # 主问题（用 HyDE embedding 替换原始 query_embedding，提高检索精度）
        queries = [ctx.rewrite_result.rewritten_question]

        # 子问题也加入检索（覆盖不同角度，扩大召回）
        for sq in ctx.rewrite_result.sub_questions:
            sq = sq.strip()
            if sq and sq != ctx.rewrite_result.rewritten_question:
                queries.append(sq)

        # 多路检索，合并结果（去重保留高分）
        all_chunks: dict[str, RetrievedChunk] = {}
        for i, q in enumerate(queries):
            try:
                # 主问题（第一个）如果有 HyDE 则使用 HyDE embedding 增强检索
                if i == 0 and ctx.hyde_embedding is not None:
                    # 用 HyDE embedding + 原文 text（供 BM25）直接搜索
                    chunks = self._vector_store.search_multi(
                        kb_names=ctx.target_kbs,
                        query_embedding=ctx.hyde_embedding,
                        query_text=q,  # 原文用于 BM25 全文检索
                        top_k=self._retrieval._top_k * self._retrieval._vector_multiplier,
                    )
                    for c in chunks:
                        key = c.id
                        if key not in all_chunks or c.score > all_chunks[key].score:
                            all_chunks[key] = c
                else:
                    # 子问题走标准检索流程（含 reranker）
                    rc = await self._retrieval.retrieve(query=q, target_kbs=ctx.target_kbs)
                    if rc and rc.intent_chunks:
                        for kb, chunks in rc.intent_chunks.items():
                            for c in chunks:
                                key = c.id
                                if key not in all_chunks or c.score > all_chunks[key].score:
                                    all_chunks[key] = c
            except Exception as e:
                logger.warning("检索失败 '%s': %s", q[:30], e)

        if not all_chunks:
            ctx.retrieval_context = None
            ctx.kb_context = ""
            return

        # 按分数降序排列，截断
        merged = sorted(all_chunks.values(), key=lambda c: c.score, reverse=True)
        merged = merged[:self._retrieval._candidate_limit]

        # 重新运行 reranker（如果有）
        if self._retrieval._reranker and len(merged) > self._retrieval._top_k:
            merged = self._retrieval._reranker.rerank(
                ctx.rewrite_result.rewritten_question, merged,
                top_n=self._retrieval._top_k,
            )

        # 构造返回
        intent_chunks: dict[str, list[RetrievedChunk]] = {}
        for c in merged:
            kb = c.kb_name or "default"
            intent_chunks.setdefault(kb, []).append(c)

        kb_context = self._retrieval._format_context(merged)

        ctx.retrieval_context = RetrievalContext(
            kb_context=kb_context,
            intent_chunks=intent_chunks,
            target_kbs=ctx.target_kbs,
        )
        ctx.kb_context = kb_context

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
