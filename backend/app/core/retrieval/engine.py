"""检索模块 —— 多通道并行检索 + RRF 融合 + 重排序

管线:
    1. asyncio.gather 并行执行向量检索 + BM25 关键词检索
    2. 按 ID 去重（冲突时保留高分）
    3. RRF（倒数排名融合）合并双通道分数
    4. Cross-Encoder（BGE-Reranker）精排
    5. 格式化为 LLM 上下文

重排序使用 LlamaIndex SentenceTransformerRerank（封装 BGE-Reranker-v2-m3）。
融合使用标准 RRF 公式（k=60），与 LlamaIndex QueryFusionRetriever 一致。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.core.retrieval.rerank import CrossEncoderReranker
from app.core.vector_store import ChromaVectorStore
from app.core.embedding import EmbeddingService
from app.ingestion.pipeline import BM25IndexManager
from app.models.schemas import RetrievedChunk, RetrievalContext

logger = logging.getLogger(__name__)


class RetrievalEngine:
    """检索引擎 —— 并行多通道 + RRF 融合 + 重排序 + 上下文格式化"""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_service: EmbeddingService,
        bm25_index: BM25IndexManager | None = None,
        reranker: CrossEncoderReranker | None = None,
        top_k: int = 10,
        vector_multiplier: int = 3,
        bm25_multiplier: int = 2,
        rrf_k: int = 60,
        candidate_limit: int = 30,
    ):
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        self._bm25_index = bm25_index
        self._reranker = reranker
        self._top_k = top_k
        self._vector_multiplier = vector_multiplier
        self._bm25_multiplier = bm25_multiplier
        self._rrf_k = rrf_k
        self._candidate_limit = candidate_limit

    async def retrieve(self, query: str, target_kbs: list[str]) -> RetrievalContext:
        """执行完整检索管线"""
        if not target_kbs:
            return RetrievalContext(kb_context="", target_kbs=[])

        # 1. 并行双通道检索
        vector_task = self._vector_search(query, target_kbs)
        bm25_task = self._bm25_search(query, target_kbs) if self._bm25_index else None

        if bm25_task:
            vector_chunks, bm25_chunks = await asyncio.gather(vector_task, bm25_task)
        else:
            vector_chunks = await vector_task
            bm25_chunks = []

        all_chunks = vector_chunks + bm25_chunks
        if not all_chunks:
            return RetrievalContext(kb_context="", target_kbs=target_kbs)

        # 2. 去重（按 ID，冲突时保留高分）
        all_chunks = self._deduplicate(all_chunks)

        # 3. RRF 融合（多通道时）
        if vector_chunks and bm25_chunks:
            all_chunks = self._rrf_fusion(all_chunks, [vector_chunks, bm25_chunks])

        # 4. 截断候选集
        all_chunks = all_chunks[:self._candidate_limit]

        # 5. Cross-Encoder 重排序
        if self._reranker and len(all_chunks) > self._top_k:
            all_chunks = self._reranker.rerank(query, all_chunks, top_n=self._top_k)
        else:
            all_chunks = all_chunks[:self._top_k]

        # 6. 按知识库分组
        intent_chunks: dict[str, list[RetrievedChunk]] = {}
        for chunk in all_chunks:
            kb = chunk.kb_name or "default"
            intent_chunks.setdefault(kb, []).append(chunk)

        # 7. 格式化上下文
        kb_context = self._format_context(all_chunks)

        return RetrievalContext(
            kb_context=kb_context,
            intent_chunks=intent_chunks,
            target_kbs=target_kbs,
        )

    # ── 通道搜索 ──────────────────────────

    async def _vector_search(self, query: str, kbs: list[str]) -> list[RetrievedChunk]:
        """向量语义检索（ChromaDB + BGE-M3）"""
        try:
            embedding = self._embedding_service.embed_query(query)
            chunks = self._vector_store.search_multi(
                kb_names=kbs,
                query_embedding=embedding,
                top_k=self._top_k * self._vector_multiplier,
            )
            return chunks
        except Exception as e:
            logger.warning("向量检索失败: %s", e)
            return []

    async def _bm25_search(self, query: str, kbs: list[str]) -> list[RetrievedChunk]:
        """BM25 关键词检索"""
        chunks: list[RetrievedChunk] = []
        for kb_name in kbs:
            try:
                results = self._bm25_index.search(
                    kb_name, query, top_k=self._top_k * self._bm25_multiplier,
                )
                for cid, text, score in results:
                    chunks.append(RetrievedChunk(
                        id=cid, text=text, score=score, kb_name=kb_name,
                    ))
            except Exception as e:
                logger.warning("知识库 '%s' BM25 检索失败: %s", kb_name, e)
        return chunks

    # ── 后处理 ──────────────────────────

    @staticmethod
    def _deduplicate(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        seen: dict[str, RetrievedChunk] = {}
        for chunk in chunks:
            key = chunk.id if chunk.id else str(hash(chunk.text))
            if key not in seen or chunk.score > seen[key].score:
                seen[key] = chunk
        return list(seen.values())

    def _rrf_fusion(
        self, chunks: list[RetrievedChunk],
        channel_results: list[list[RetrievedChunk]],
    ) -> list[RetrievedChunk]:
        """RRF 倒数排名融合: score = sum(1 / (k + rank))"""
        k = self._rrf_k

        rrf_scores: dict[str, float] = {}
        for channel_chunks in channel_results:
            for rank, chunk in enumerate(channel_chunks):
                key = chunk.id if chunk.id else str(hash(chunk.text))
                rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank + 1)

        chunk_map: dict[str, RetrievedChunk] = {}
        for chunk in chunks:
            key = chunk.id if chunk.id else str(hash(chunk.text))
            if key not in chunk_map or chunk.score > chunk_map[key].score:
                chunk_map[key] = chunk

        for key, chunk in chunk_map.items():
            chunk.score = rrf_scores.get(key, 0.0)

        result = sorted(chunk_map.values(), key=lambda c: c.score, reverse=True)
        return result

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return ""
        parts: list[str] = []
        for i, chunk in enumerate(chunks):
            source = f"[来源 {i + 1}]"
            if chunk.kb_name:
                source += f" (知识库: {chunk.kb_name})"
            parts.append(f"{source}\n{chunk.text}")
        return "\n\n".join(parts)
