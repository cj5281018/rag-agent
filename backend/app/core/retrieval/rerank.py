"""交叉编码器重排序器 —— 对应 Java 的 RerankPostProcessor + RerankService + BaiLianRerankClient

使用本地 BGE-Reranker-v2-m3 模型，通过 sentence-transformers CrossEncoder 进行重排序。
没有外部 API —— 在本地 CPU/GPU 上运行。
"""

from __future__ import annotations

import logging
import math
from typing import Any

from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """交叉编码器重排序器 —— 对应 Java 的 RerankPostProcessor + RerankService

    使用本地 Cross-Encoder 模型（BGE-Reranker）进行相关性评分。
    为每条（查询，块文本）对打分，返回 top_n 结果。

    初始化是延迟的 —— 模型在首次调用时加载。
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cpu"):
        """初始化重排序器"""
        self._model_name = model_name
        self._device = device
        self._model: Any = None  # 延迟加载的 CrossEncoder

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int = 5,
    ) -> list[RetrievedChunk]:
        """按查询相关性对候选块重新排序

        对应 Java 的 RerankService.rerank()
        """
        if not candidates:
            return []
        if len(candidates) <= top_n:
            return candidates

        self._ensure_model()

        # 构建（查询，文档）对
        pairs = [(query, c.text) for c in candidates]

        try:
            scores = self._model.predict(pairs)
        except Exception as e:
            logger.warning("交叉编码器重排序失败: %s，回退到原始顺序", e)
            return candidates[:top_n]

        # 应用分数（sigmoid 归一化到 0-1）并重新排序
        for chunk, score in zip(candidates, scores):
            s = float(score)
            chunk.score = 1.0 / (1.0 + math.exp(-s))  # sigmoid → 0~1

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_n]

    def _ensure_model(self) -> None:
        """延迟加载 CrossEncoder 模型"""
        if self._model is not None:
            return

        logger.info("正在加载交叉编码器模型: %s 在 %s 上", self._model_name, self._device)
        from sentence_transformers import CrossEncoder
        self._model = CrossEncoder(self._model_name, device=self._device)
        logger.info("交叉编码器已加载: %s", self._model_name)
