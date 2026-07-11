"""BGE-M3 嵌入服务 —— 对应 Java 的 EmbeddingService + RoutingEmbeddingService

使用 sentence-transformers 进行本地 BGE-M3 推理。
没有外部 API / 多供应商路由 —— 仅单个本地模型。
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EmbeddingConfig

logger = logging.getLogger(__name__)


class EmbeddingService:
    """本地 BGE-M3 嵌入服务（对应 Java 的 EmbeddingService + RoutingEmbeddingService）

    每个进程单例 —— 启动时只加载一次模型。
    批量嵌入用于索引；单条嵌入用于查询。
    """

    def __init__(self, config: EmbeddingConfig):
        """初始化嵌入服务"""
        self._config = config
        self._dimension: int = config.dimension
        logger.info("正在加载嵌入模型: %s 在 %s 上", config.model_name, config.device)
        self._model = SentenceTransformer(
            config.model_name,
            device=config.device,
        )
        # 用小型推理预热模型
        _ = self._model.encode("预热", normalize_embeddings=True)
        logger.info("嵌入模型已加载。维度: %d", self._dimension)

    # ==================== 公开 API ====================

    def embed(self, text: str) -> list[float]:
        """单条文本嵌入（对应 Java 的 EmbeddingService.embed()）"""
        vec = self._model.encode(text, normalize_embeddings=True)
        return self._to_list(vec)

    def embed_query(self, text: str) -> list[float]:
        """查询嵌入 —— 与 embed() 相同，但语义上有区分

        BGE-M3 对查询和文档使用相同的编码路径，
        因此不需要前缀（不同于 BGE-v1 需要 query: 前缀）
        """
        return self.embed(text)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """批量嵌入（对应 Java 的 EmbeddingService.embedBatch()）

        在摄取期间用于批量块嵌入。
        自动按 config.batch_size 分批处理。
        """
        all_vectors: list[list[float]] = []
        batch_size = self._config.batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            vecs = self._model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
            for v in vecs:
                all_vectors.append(self._to_list(v))

        return all_vectors

    @property
    def dimension(self) -> int:
        """返回嵌入维度（对应 Java 的 EmbeddingService.dimension()）"""
        return self._dimension

    # ==================== 辅助方法 ====================

    @staticmethod
    def _to_list(vec: np.ndarray) -> list[float]:
        """将 numpy 数组转为 Python 列表"""
        return vec.tolist() if isinstance(vec, np.ndarray) else list(vec)
