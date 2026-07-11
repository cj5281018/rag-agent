"""简化版意图路由 —— 替代 Java 的 DefaultIntentClassifier + IntentResolver

Java 版：基于 LLM 的树形评分，针对完整意图树进行评分。
Python 版：基于嵌入相似度的知识库描述匹配路由。

对于每个子问题，计算问题嵌入与每个知识库描述嵌入之间的余弦相似度。
路由到相似度高于阈值的知识库。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from app.core.embedding import EmbeddingService
from app.models.schemas import RewriteResult

logger = logging.getLogger(__name__)


class IntentRouter:
    """简化版意图路由器 —— 基于嵌入相似度的知识库路由

    替代 Java 的 DefaultIntentClassifier + IntentResolver + IntentTreeFactory
    （13+ 个类） 为单个类。

    每个知识库有一个描述。路由器计算问题与每个知识库描述之间的
    相似度，找到最佳匹配。
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        similarity_threshold: float = 0.3,
    ):
        """初始化意图路由器"""
        self._embedding_service = embedding_service
        self._threshold = similarity_threshold
        # kb_name → 预计算的描述嵌入
        self._kb_embeddings: dict[str, list[float]] = {}
        self._kb_descriptions: dict[str, str] = {}

    def register_kb(self, kb_name: str, description: str) -> None:
        """注册或更新知识库用于路由

        预计算描述嵌入以便快速匹配。
        """
        self._kb_descriptions[kb_name] = description
        self._kb_embeddings[kb_name] = self._embedding_service.embed_query(description)
        logger.info("已注册知识库 '%s': %s", kb_name, description[:50])

    def unregister_kb(self, kb_name: str) -> None:
        """从路由中移除知识库"""
        self._kb_descriptions.pop(kb_name, None)
        self._kb_embeddings.pop(kb_name, None)

    def route(self, query: str, top_k: int = 3) -> list[str]:
        """将查询路由到最相关的知识库

        参数:
            query: 用户的问题或子问题
            top_k: 最多返回的知识库数量

        返回:
            按相关性排序的知识库名称列表（最相关在前）
        """
        if not self._kb_embeddings:
            logger.warning("没有注册的知识库可供路由")
            return []

        # 如果只有一个知识库，直接返回
        if len(self._kb_embeddings) == 1:
            return list(self._kb_embeddings.keys())

        # 对查询进行嵌入
        query_embedding = self._embedding_service.embed_query(query)

        # 计算相似度
        scores: list[tuple[str, float]] = []
        for kb_name, desc_emb in self._kb_embeddings.items():
            similarity = self._cosine_similarity(query_embedding, desc_emb)
            scores.append((kb_name, similarity))

        # 按相似度降序排列
        scores.sort(key=lambda x: x[1], reverse=True)

        # 过滤低于阈值的，取 top_k
        result = [name for name, score in scores if score >= self._threshold]
        result = result[:top_k]

        if not result:
            # 回退：即使低于阈值也返回最匹配的
            result = [scores[0][0]] if scores else []

        logger.debug("意图路由: '%s' → %s (分数: %s)",
                     query[:50], result,
                     {n: round(s, 3) for n, s in scores[:3]})
        return result

    def route_sub_questions(
        self,
        rewrite_result: RewriteResult,
        top_k: int = 3,
    ) -> dict[str, list[str]]:
        """将每个子问题路由到最佳知识库

        返回:
            子问题 → 目标知识库名称列表 的字典
        """
        routing: dict[str, list[str]] = {}

        for sub_q in rewrite_result.sub_questions:
            kbs = self.route(sub_q, top_k=top_k)
            routing[sub_q] = kbs

        return routing

    def get_all_target_kbs(self, rewrite_result: RewriteResult) -> list[str]:
        """获取所有子问题涉及的知识库的并集"""
        kbs: set[str] = set()
        for sub_q in rewrite_result.sub_questions:
            kbs.update(self.route(sub_q))
        return list(kbs)

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """计算两个向量之间的余弦相似度"""
        a_arr = np.array(a, dtype=np.float32)
        b_arr = np.array(b, dtype=np.float32)
        norm_a = np.linalg.norm(a_arr)
        norm_b = np.linalg.norm(b_arr)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))
