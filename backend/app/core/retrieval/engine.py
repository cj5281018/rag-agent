"""检索模块 —— Milvus 混合检索 + 句子窗口 + 元数据过滤 + 重排序

管线流程:
    1. Embed query → Milvus hybrid_search（稠密向量 + BM25 + RRF 融合）
    2. 句子窗口后处理：如果有 prev_window/next_window 元数据，用窗口文本替换孤立 chunk
    3. Cross-Encoder（BGE-Reranker-v2-m3）精排
    4. 格式化为 LLM 上下文文本

Phase 2 新增：句子窗口检索（检索后用前后窗口文本替换，保证上下文完整）
Phase 3 新增：元数据过滤（检索时通过 expr 参数缩小范围）
"""

from __future__ import annotations

import logging
import time

from app.config import MetadataFilterConfig, SentenceWindowConfig
from app.core.retrieval.rerank import CrossEncoderReranker
from app.core.vector_store import MilvusVectorStore
from app.core.embedding import EmbeddingService
from app.models.schemas import RetrievedChunk, RetrievalContext

logger = logging.getLogger(__name__)


class SentenceWindowPostProcessor:
    """句子窗口后处理器

    将检索到的孤立 chunk 替换为包含前后窗口的完整文本。
    窗口文本存储在 chunk 的 metadata 中：
      - prev_window: 前 N 段文本
      - next_window: 后 N 段文本

    替换规则：
      prev_window + "\n\n" + 原文 + "\n\n" + next_window
    """

    def __init__(self, window_size: int = 3):
        self._window_size = window_size

    def process(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """对检索结果应用句子窗口扩展

        遍历每个 chunk，检查是否有 prev_window/next_window 元数据。
        如果有，将 chunk.text 替换为扩展后的完整上下文文本
        """
        for chunk in chunks:
            meta = chunk.metadata or {}
            prev_win = meta.get("prev_window", "")
            next_win = meta.get("next_window", "")
            if prev_win or next_win:
                parts = []
                if prev_win:
                    parts.append(prev_win)
                parts.append(chunk.text)
                if next_win:
                    parts.append(next_win)
                chunk.text = "\n\n".join(parts)
        return chunks


class MetadataFilterExtractor:
    """元数据过滤条件提取器

    从用户查询中提取结构化过滤条件（如作者、年份等），
    用于缩小检索范围。目前支持简单的关键词匹配模式，
    后续可替换为 LLM 解析。
    """

    def __init__(self, config: MetadataFilterConfig | None = None):
        self._enabled = config.enabled if config else False

    def extract(self, query: str) -> str | None:
        """从查询中提取 Milvus 过滤表达式

        支持的提取模式：
          - 年份："2024 年的论文" → doc_year == "2024"
          - 作者："Yifan Yang 的论文" → doc_authors like "%Yifan%"

        Returns:
            Milvus 表达式字符串，如 doc_year == "2024"，
            无可提取条件时返回 None
        """
        if not self._enabled or not query:
            return None

        import re
        filters: list[str] = []

        # 提取年份：匹配 4 位数字年份
        year_match = re.search(r"(19\d{2}|20\d{2})", query)
        if year_match:
            filters.append(f'doc_year == "{year_match.group(1)}"')

        # 提取作者：匹配 "xxx 的论文"、"xxx 的方法" 等模式
        author_match = re.search(
            r'([\w\s]+(?:Yan|Yang|Li|Zhang|Liu|Wang|Chen|Zhao|Huang|Wu|Zhou|Xu|Sun|Ma|Zhu|Hu|Guo|He|Lin|Gao|Luo|Song|Qin|Tian|Shao|Yu|Jin|Cao|Dai|Peng|Xu|Su|Lu|Ding|Xie|Tang|Feng|Pan|Yuan|Dong|Cheng|Ren|Yao|Niu|Xiao|Song))(?:\s*等)?\s*(?:的\s*)?(?:论文|方法|工作|研究|方案|算法)',
            query,
        )
        if author_match:
            name = author_match.group(1).strip()
            filters.append(f'doc_authors like "%{name}%"')

        if not filters:
            return None

        return " and ".join(filters)


class RetrievalEngine:
    """检索引擎 —— 协调向量检索 + 句子窗口 + 元数据过滤 + 重排序 + 上下文格式化

    职责链:
      1. （可选）从查询中提取元数据过滤条件
      2. 调用 MilvusVectorStore.search_multi() 执行混合检索
      3. 应用句子窗口后处理（替换为窗口文本）
      4. 对候选结果做 Cross-Encoder 精排
      5. 按知识库分组并格式化为 LLM 上下文
    """

    def __init__(
        self,
        vector_store: MilvusVectorStore,
        embedding_service: EmbeddingService,
        reranker: CrossEncoderReranker | None = None,
        top_k: int = 10,
        vector_multiplier: int = 3,
        rrf_k: int = 60,
        candidate_limit: int = 30,
        sentence_window: SentenceWindowConfig | None = None,
        metadata_filter: MetadataFilterConfig | None = None,
    ):
        """初始化检索引擎

        Args:
            vector_store: Milvus 向量存储实例
            embedding_service: 嵌入服务
            reranker: Cross-Encoder 重排序器（可选）
            top_k: 最终返回给 LLM 的结果数
            vector_multiplier: 向量检索的候选集倍数
            rrf_k: RRF 融合参数 k
            candidate_limit: 候选结果截断数
            sentence_window: 句子窗口配置（Phase 2，可选）
            metadata_filter: 元数据过滤配置（Phase 3，可选）
        """
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        self._reranker = reranker
        self._top_k = top_k
        self._vector_multiplier = vector_multiplier
        self._rrf_k = rrf_k
        self._candidate_limit = candidate_limit

        # Phase 2：句子窗口后处理器
        self._window_processor = SentenceWindowPostProcessor(
            window_size=sentence_window.window_size if sentence_window else 3,
        ) if sentence_window and sentence_window.enabled else None

        # Phase 3：元数据过滤提取器
        self._metadata_filter = MetadataFilterExtractor(
            config=metadata_filter,
        ) if metadata_filter else None

    async def retrieve(self, query: str, target_kbs: list[str]) -> RetrievalContext:
        """执行完整检索管线

        步骤:
          1. （可选）从查询中提取元数据过滤条件
          2. Milvus 混合检索（稠密向量 + BM25，内置 RRF 融合）
          3. 句子窗口后处理（如果启用）
          4. 截断候选集
          5. Cross-Encoder 精排（如果配置）
          6. 按知识库分组
          7. 格式化为带来源标注的上下文文本

        Args:
            query: 用户原始查询文本
            target_kbs: 目标知识库列表

        Returns:
            RetrievalContext: 包含格式化后的上下文和各知识库的分块列表
        """
        trace_sub_nodes: list[dict] = []

        if not target_kbs:
            return RetrievalContext(kb_context="", target_kbs=[])

        # ── 0. 元数据过滤表达式提取（Phase 3） ──
        filter_expr = None
        if self._metadata_filter:
            filter_expr = self._metadata_filter.extract(query)
            if filter_expr:
                logger.info("元数据过滤表达式: %s", filter_expr)

        # ── 1. Milvus 混合检索 ──
        t0 = time.perf_counter()
        chunks = await self._vector_search(query, target_kbs, expr=filter_expr)
        trace_sub_nodes.append({
            "node_type": "hybrid", "node_name": "Milvus 混合检索",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "status": "success", "extra": {"count": len(chunks)},
        })

        if not chunks:
            return RetrievalContext(kb_context="", target_kbs=target_kbs)

        # ── 2. 句子窗口后处理（Phase 2） ──
        if self._window_processor:
            t0 = time.perf_counter()
            chunks = self._window_processor.process(chunks)
            trace_sub_nodes.append({
                "node_type": "sentence_window", "node_name": "句子窗口扩展",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "status": "success", "extra": {"count": len(chunks)},
            })

        # ── 3. Section 关联扩展（语义递归分块） ──
        # 如果命中 chunk 含 section_id，自动拉取同 section 的全部 chunk
        expanded = self._expand_by_section(chunks, target_kbs)
        if expanded:
            logger.info("Section 扩展: %d → %d chunks", len(chunks), len(expanded))
            chunks = expanded

        # ── 4. 截断候选集 ──
        all_chunks = chunks[:self._candidate_limit]

        # ── 5. Cross-Encoder 精排 ──
        t0 = time.perf_counter()
        if self._reranker and len(all_chunks) > self._top_k:
            all_chunks = self._reranker.rerank(query, all_chunks, top_n=self._top_k)
        else:
            all_chunks = all_chunks[:self._top_k]
        trace_sub_nodes.append({
            "node_type": "rerank", "node_name": "Cross-Encoder 精排",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            "status": "success", "extra": {"output_count": len(all_chunks)},
        })

        # ── 5. 按知识库分组 ──
        intent_chunks: dict[str, list[RetrievedChunk]] = {}
        for chunk in all_chunks:
            kb = chunk.kb_name or "default"
            intent_chunks.setdefault(kb, []).append(chunk)

        # ── 6. 格式化上下文 ──
        kb_context = self._format_context(all_chunks)

        result = RetrievalContext(
            kb_context=kb_context,
            intent_chunks=intent_chunks,
            target_kbs=target_kbs,
        )
        result.trace_sub_nodes = trace_sub_nodes
        return result

    # ── Section 关联扩展 ──────────────────────────

    def _expand_by_section(
        self, chunks: list[RetrievedChunk], target_kbs: list[str],
    ) -> list[RetrievedChunk] | None:
        """按 section_id 扩展检索结果

        当检索结果中存在带 section_id 的 chunk 时，
        统计哪个 section 命中最多，然后自动拉取该 section 的全部 chunk，
        确保 LLM 能看到完整的章节内容（如完整的方法部分）。

        Args:
            chunks: 当前检索结果
            target_kbs: 目标知识库

        Returns:
            扩展后的 chunk 列表（去重后），或 None（无扩展）
        """
        # 统计各 section 命中数
        section_counts: dict[str, int] = {}
        section_kb: dict[str, str] = {}
        for c in chunks:
            meta = c.metadata or {}
            sid = meta.get("section_id", "")
            if sid:
                section_counts[sid] = section_counts.get(sid, 0) + 1
                section_kb[sid] = c.kb_name or ""

        if not section_counts:
            return None

        # 找到命中最多 chunk 的 section
        best_section = max(section_counts, key=section_counts.get)
        if section_counts[best_section] < 2:
            return None  # 只命中 1 个，说明不是连续章节，不扩展

        # 从 Milvus 查询该 section 的全部 chunk
        kb = section_kb.get(best_section, "")
        if not kb:
            return None

        # 只在相关 KB 中搜索 section_id
        # 注意：MilvusClient.query 不支持跨 collection，所以按 KB 分别查
        try:
            all_extras: list[RetrievedChunk] = []
            for kb_name in [kb] if kb in target_kbs else target_kbs:
                collection_name = self._vector_store._collection_name(kb_name)
                client = self._vector_store._get_client()
                results = client.query(
                    collection_name=collection_name,
                    filter=f'section_id == "{best_section}"',
                    output_fields=["*"],
                    limit=100,
                )
                for r in results:
                    # 跳过已在结果中的
                    rid = r.get("chunk_id", "")
                    if rid in {c.id for c in chunks}:
                        continue
                    all_extras.append(RetrievedChunk(
                        id=rid,
                        text=r.get("content", ""),
                        score=0.0,
                        metadata=dict(r),
                        kb_name=kb_name,
                        doc_id=r.get("doc_id", ""),
                    ))

            if not all_extras:
                return None

            # 合并：原结果 + 扩展结果
            merged = {c.id: c for c in chunks}
            for c in all_extras:
                if c.id not in merged:
                    merged[c.id] = c
            return list(merged.values())

        except Exception as e:
            logger.warning("Section 扩展查询失败: %s", e)
            return None

    # ── 混合搜索 ──────────────────────────

    async def _vector_search(
        self, query: str, kbs: list[str], expr: str | None = None,
    ) -> list[RetrievedChunk]:
        """Milvus 混合检索

        将查询文本转为稠密向量，然后调用 MilvusVectorStore.search_multi()。
        如果提供了过滤表达式（Phase 3 元数据过滤），会传给 Milvus 做前置过滤。

        Args:
            query: 查询文本
            kbs: 目标知识库名称列表
            expr: 可选的 Milvus 过滤表达式

        Returns:
            混合检索后的 RetrievedChunk 列表
        """
        try:
            query_embedding = self._embedding_service.embed_query(query)
            chunks = self._vector_store.search_multi(
                kb_names=kbs,
                query_embedding=query_embedding,
                query_text=query,
                top_k=self._top_k * self._vector_multiplier,
                expr=expr,  # 元数据过滤表达式（Phase 3）
            )
            return chunks
        except Exception as e:
            logger.warning("混合检索失败: %s", e)
            return []

    # ── 后处理 ──────────────────────────

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        """将检索结果格式化为 LLM 可读的上下文文本"""
        if not chunks:
            return ""
        parts: list[str] = []
        for i, chunk in enumerate(chunks):
            source = f"[来源 {i + 1}]"
            if chunk.kb_name:
                source += f" (知识库: {chunk.kb_name})"
            parts.append(f"{source}\n{chunk.text}")
        return "\n\n".join(parts)
