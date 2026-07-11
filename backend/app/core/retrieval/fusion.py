"""RRF 融合 —— 对应 Java 的 FusionPostProcessor

倒数排序融合（Reciprocal Rank Fusion）通过排名合并多个搜索通道的结果，
在分数空间不兼容的通道间进行归一化。
"""

from __future__ import annotations

import logging
from typing import Any

from app.core.retrieval.channels import SearchChannelResult, SearchContext
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class RRFFusion:
    """RRF 融合处理器 —— 对应 Java 的 FusionPostProcessor

    RRF 公式: score(chunk) = sum_over_channels(1 / (k + rank_in_channel))

    仅当多个通道返回结果时激活（单通道直接透传）。
    融合后截断到 candidate_limit，供下游重排序器使用。
    """

    def __init__(self, rrf_k: int = 60, candidate_limit: int = 30):
        """初始化 RRF 融合器"""
        self._rrf_k = rrf_k               # RRF 常数
        self._candidate_limit = candidate_limit  # 候选集上限

    def fuse(
        self,
        chunks: list[RetrievedChunk],
        channel_results: list[SearchChannelResult],
        _context: SearchContext | None = None,
    ) -> list[RetrievedChunk]:
        """使用 RRF 融合多通道结果

        对应 Java 的 FusionPostProcessor.process() + fuseByRrf() + truncateForRerank()
        """
        if not chunks:
            return chunks

        filtered = [r for r in channel_results if not r.is_empty]

        # 单通道：仅截断后透传
        if len(filtered) <= 1:
            return self._truncate(chunks)

        # 多通道：RRF 融合
        fused = self._fuse_by_rrf(chunks, filtered)

        # 截断给下游重排序器
        return self._truncate(fused)

    def _fuse_by_rrf(
        self,
        chunks: list[RetrievedChunk],
        channel_results: list[SearchChannelResult],
    ) -> list[RetrievedChunk]:
        """对所有通道结果应用 RRF 评分

        RRF 分数 = sum(1 / (k + rank)) 对所有通道中该块 ID 的排名求和
        """
        k = self._rrf_k

        # 按块键构建 RRF 分数
        rrf_scores: dict[str, float] = {}
        for result in channel_results:
            for rank, chunk in enumerate(result.chunks):
                key = self._chunk_key(chunk)
                delta = 1.0 / (k + rank + 1)
                rrf_scores[key] = rrf_scores.get(key, 0.0) + delta

        # 对去重的块应用分数
        chunk_map: dict[str, RetrievedChunk] = {}
        for chunk in chunks:
            key = self._chunk_key(chunk)
            if key not in chunk_map or chunk.score > chunk_map[key].score:
                chunk_map[key] = chunk

        for key, chunk in chunk_map.items():
            chunk.score = rrf_scores.get(key, 0.0)

        # 按分数降序排列
        result = sorted(chunk_map.values(), key=lambda c: c.score, reverse=True)
        return result

    def _truncate(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """截断到 candidate_limit 供下游重排序器用

        对应 Java 的 truncateForRerank()
        """
        if self._candidate_limit <= 0 or len(chunks) <= self._candidate_limit:
            return chunks
        return chunks[:self._candidate_limit]

    @staticmethod
    def _chunk_key(chunk: RetrievedChunk) -> str:
        """用于去重的唯一键"""
        return chunk.id if chunk.id else str(hash(chunk.text))
