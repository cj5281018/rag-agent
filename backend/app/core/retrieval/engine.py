"""检索引擎 —— 对应 Java 的 MultiChannelRetrievalEngine + RetrievalEngine

协调以下流程:
    1. 多通道并行搜索（向量 + 关键词）
    2. 后处理器链：去重 → RRF 融合 → 交叉编码器重排序
    3. 为 LLM Prompt 组装上下文

相比 Java 版的简化:
    - 没有 MCP 工具执行
    - 没有意图树评分（基于嵌入的路由已替代）
    - 没有子问题扇出（将单个查询作为一个整体处理）
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.core.retrieval.channels import (
    SearchChannel, SearchChannelResult, SearchChannelType, SearchContext,
)
from app.core.retrieval.fusion import RRFFusion
from app.core.retrieval.rerank import CrossEncoderReranker
from app.models.schemas import RetrievalContext, RetrievedChunk

logger = logging.getLogger(__name__)


class DeduplicationPostProcessor:
    """去重后处理器 —— 对应 Java 的 DeduplicationPostProcessor (order=1)

    按 ID 去重跨通道的块。冲突时保留分数最高的那个
    """

    def process(
        self,
        chunks: list[RetrievedChunk],
        _results: list[SearchChannelResult] | None = None,
    ) -> list[RetrievedChunk]:
        """执行去重"""
        seen: dict[str, RetrievedChunk] = {}
        for chunk in chunks:
            key = chunk.id if chunk.id else str(hash(chunk.text))
            if key not in seen or chunk.score > seen[key].score:
                seen[key] = chunk
        return list(seen.values())


class RetrievalEngine:
    """检索引擎 —— 对应 Java 的 MultiChannelRetrievalEngine + RetrievalEngine

    管线:
        1. 并行执行搜索通道
        2. 合并结果（去重）
        3. RRF 融合（多通道）
        4. 交叉编码器重排序
        5. 为 LLM 格式化上下文
    """

    def __init__(
        self,
        channels: list[SearchChannel],
        fusion: RRFFusion,
        reranker: CrossEncoderReranker | None = None,
        top_k: int = 10,
    ):
        """初始化检索引擎"""
        self._channels = channels              # 搜索通道列表
        self._fusion = fusion                  # RRF 融合器
        self._reranker = reranker              # 重排序器
        self._top_k = top_k                    # 最终返回条数

    # ==================== 主入口 ====================

    async def retrieve(self, query: str, target_kbs: list[str]) -> RetrievalContext:
        """对单个查询运行完整检索管线

        参数:
            query: 用户的问题（已改写）
            target_kbs: 要搜索的知识库名称列表

        返回:
            包含 kb_context 字符串和元数据的 RetrievalContext
        """
        if not target_kbs:
            return RetrievalContext(kb_context="", target_kbs=[])

        context = SearchContext(
            original_question=query,
            rewritten_question=query,
            target_kbs=target_kbs,
            top_k=self._top_k,
        )

        # 1. 多通道并行检索
        channel_results = await self._execute_channels(context)
        if not channel_results:
            return RetrievalContext(kb_context="", target_kbs=target_kbs)

        # 2. 合并所有通道的结果（在后处理器之前，为了获取元数据）
        all_chunks = self._merge_channel_results(channel_results)

        # 3. 去重
        deduper = DeduplicationPostProcessor()
        all_chunks = deduper.process(all_chunks, channel_results)

        if not all_chunks:
            return RetrievalContext(kb_context="", target_kbs=target_kbs)

        # 4. RRF 融合（如果是多通道）
        all_chunks = self._fusion.fuse(all_chunks, channel_results, context)

        # 5. 交叉编码器重排序
        if self._reranker:
            all_chunks = self._reranker.rerank(query, all_chunks, top_n=self._top_k)

        # 6. 为 LLM 格式化上下文
        kb_context = self._format_context(all_chunks)

        # 按 kb_name 分组作为 intentChunks
        intent_chunks: dict[str, list[RetrievedChunk]] = {}
        for chunk in all_chunks:
            kb = chunk.kb_name or "default"
            if kb not in intent_chunks:
                intent_chunks[kb] = []
            intent_chunks[kb].append(chunk)

        return RetrievalContext(
            kb_context=kb_context,
            intent_chunks=intent_chunks,
            target_kbs=target_kbs,
        )

    # ==================== 通道执行 ====================

    async def _execute_channels(
        self, context: SearchContext,
    ) -> list[SearchChannelResult]:
        """并行运行所有已启用的通道

        对应 Java 的 MultiChannelRetrievalEngine.executeSearchChannels()
        """
        enabled = [c for c in self._channels if c.is_enabled(context)]
        if not enabled:
            return []

        logger.info("并行运行 %d 个通道: %s",
                     len(enabled), [c.get_name() for c in enabled])

        tasks = [self._run_channel(c, context) for c in enabled]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        channel_results: list[SearchChannelResult] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.warning("通道 %s 失败: %s", enabled[i].get_name(), result)
            elif result and not result.is_empty:
                channel_results.append(result)

        logger.info("通道完成: %d 个返回了结果", len(channel_results))
        return channel_results

    @staticmethod
    async def _run_channel(
        channel: SearchChannel, context: SearchContext,
    ) -> SearchChannelResult | None:
        """运行单个通道并处理错误"""
        try:
            return await channel.search(context)
        except Exception as e:
            logger.warning("通道 %s 错误: %s", channel.get_name(), e)
            return None

    # ==================== 合并与格式化 ====================

    @staticmethod
    def _merge_channel_results(
        results: list[SearchChannelResult],
    ) -> list[RetrievedChunk]:
        """合并所有通道的所有块（去重前）"""
        all_chunks: list[RetrievedChunk] = []
        for r in results:
            all_chunks.extend(r.chunks)
        return all_chunks

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        """将检索到的块格式化为 LLM 提示的上下文字符串

        对应 Java 的 ContextFormatter.formatKbContext()
        """
        if not chunks:
            return ""

        parts: list[str] = []
        for i, chunk in enumerate(chunks):
            source = f"[来源 {i + 1}]"
            if chunk.kb_name:
                source += f" (知识库: {chunk.kb_name})"
            if chunk.doc_id:
                source += f" (文档: {chunk.doc_id[:8]}...)"
            parts.append(f"{source}\n{chunk.text}")

        return "\n\n".join(parts)
