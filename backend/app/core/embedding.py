"""BGE-M3 嵌入服务 —— 基于 LlamaIndex HuggingFaceEmbedding

使用 llama-index-embeddings-huggingface 进行本地 BGE-M3 推理。
底层仍是 sentence-transformers，接口变为 LlamaIndex BaseEmbedding。
"""

from __future__ import annotations

import logging
from typing import Sequence

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from app.config import EmbeddingConfig

logger = logging.getLogger(__name__)


class EmbeddingService:
    """本地 BGE-M3 嵌入服务（基于 LlamaIndex HuggingFaceEmbedding）

    每个进程单例 —— 启动时只加载一次模型。
    批量嵌入用于索引；单条嵌入用于查询。
    """

    def __init__(self, config: EmbeddingConfig):
        """初始化嵌入服务"""
        self._config = config
        self._dimension: int = config.dimension
        logger.info("正在加载嵌入模型: %s 在 %s 上", config.model_name, config.device)
        self._model = HuggingFaceEmbedding(
            model_name=config.model_name,
            device=config.device,
            embed_batch_size=config.batch_size,
            normalize=True,
        )
        # 用小型推理预热模型
        _ = self._model.get_text_embedding("预热")
        logger.info("嵌入模型已加载。维度: %d", self._dimension)

    # ==================== 公开 API ====================

    def embed(self, text: str) -> list[float]:
        """单条文本嵌入"""
        return self._model.get_text_embedding(text)

    def embed_query(self, text: str) -> list[float]:
        """查询嵌入 —— 与 embed() 相同，但语义上有区分

        BGE-M3 对查询和文档使用相同的编码路径，
        因此不需要前缀（不同于 BGE-v1 需要 query: 前缀）
        """
        return self._model.get_query_embedding(text)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """批量嵌入

        在摄取期间用于批量块嵌入。
        自动按 config.batch_size 分批处理。
        """
        return self._model.get_text_embedding_batch(list(texts))

    @property
    def dimension(self) -> int:
        """返回嵌入维度"""
        return self._dimension
