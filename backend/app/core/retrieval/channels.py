"""搜索通道 —— 对应 Java 的 SearchChannel 及其实现

通道:
    - VectorSearchChannel: ChromaDB 向量相似度搜索
    - KeywordSearchChannel: BM25 关键词搜索（rank_bm25）

每个通道通过 asyncio.gather 并行运行
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.core.embedding import EmbeddingService
from app.core.vector_store import ChromaVectorStore
from app.ingestion.pipeline import BM25IndexManager
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class SearchChannelType(str, Enum):
    """搜索通道类型枚举 —— 对应 Java 的 SearchChannelType"""
    VECTOR = "VECTOR"          # 向量搜索
    KEYWORD = "KEYWORD"        # 关键词搜索
    INTENT = "INTENT"          # 意图搜索


@dataclass
class SearchContext:
    """搜索上下文 —— 对应 Java 的 SearchContext，搜索请求的不可变上下文"""
    original_question: str = ""                                            # 原始问题
    rewritten_question: str = ""                                           # 改写后的问题
    target_kbs: list[str] = field(default_factory=list)                    # 目标知识库列表
    top_k: int = 10                                                        # 返回条数


@dataclass
class SearchChannelResult:
    """搜索通道结果 —— 对应 Java 的 SearchChannelResult"""
    channel_type: SearchChannelType = SearchChannelType.VECTOR              # 通道类型
    channel_name: str = ""                                                 # 通道名称
    chunks: list[RetrievedChunk] = field(default_factory=list)             # 检索结果块

    @property
    def is_empty(self) -> bool:
        """判断结果是否为空"""
        return len(self.chunks) == 0


class SearchChannel(ABC):
    """搜索通道接口 —— 对应 Java 的 SearchChannel"""

    @abstractmethod
    def get_name(self) -> str:
        """获取通道名称"""
        ...

    @abstractmethod
    def get_priority(self) -> int:
        """获取通道优先级"""
        ...

    @abstractmethod
    def get_type(self) -> SearchChannelType:
        """获取通道类型"""
        ...

    def is_enabled(self, context: SearchContext) -> bool:
        """检查此通道是否应该运行。子类可重写"""
        return True

    @abstractmethod
    async def search(self, context: SearchContext) -> SearchChannelResult:
        """执行搜索"""
        ...


class VectorSearchChannel(SearchChannel):
    """向量搜索通道 —— 对应 Java 的 VectorGlobalSearchChannel

    跨所有目标知识库进行 ChromaDB 向量搜索
    """

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_service: EmbeddingService,
        multiplier: int = 3,
    ):
        """初始化向量搜索通道"""
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        self._multiplier = multiplier

    def get_name(self) -> str:
        return "VectorSearch"

    def get_priority(self) -> int:
        return 10

    def get_type(self) -> SearchChannelType:
        return SearchChannelType.VECTOR

    async def search(self, context: SearchContext) -> SearchChannelResult:
        """执行向量搜索"""
        if not context.target_kbs:
            logger.warning("向量搜索通道：没有目标知识库")
            return SearchChannelResult(channel_type=self.get_type(), channel_name=self.get_name())

        query = context.rewritten_question or context.original_question
        query_embedding = self._embedding_service.embed_query(query)
        candidate_k = context.top_k * self._multiplier

        chunks = self._vector_store.search_multi(
            kb_names=context.target_kbs,
            query_embedding=query_embedding,
            top_k=candidate_k,
        )

        return SearchChannelResult(
            channel_type=self.get_type(),
            channel_name=self.get_name(),
            chunks=chunks,
        )


class KeywordSearchChannel(SearchChannel):
    """关键词搜索通道 —— 对应 Java 的 KeywordSearchChannel

    使用每个知识库的 rank_bm25 索引进行搜索
    """

    def __init__(
        self,
        bm25_index: BM25IndexManager,
        multiplier: int = 2,
    ):
        """初始化关键词搜索通道"""
        self._bm25_index = bm25_index
        self._multiplier = multiplier

    def get_name(self) -> str:
        return "KeywordSearch"

    def get_priority(self) -> int:
        return 5

    def get_type(self) -> SearchChannelType:
        return SearchChannelType.KEYWORD

    async def search(self, context: SearchContext) -> SearchChannelResult:
        """执行 BM25 关键词搜索"""
        if not context.target_kbs:
            return SearchChannelResult(channel_type=self.get_type(), channel_name=self.get_name())

        query = context.rewritten_question or context.original_question
        candidate_k = context.top_k * self._multiplier

        all_chunks: list[RetrievedChunk] = []
        for kb_name in context.target_kbs:
            try:
                results = self._bm25_index.search(kb_name, query, top_k=candidate_k)
                for cid, text, score in results:
                    all_chunks.append(RetrievedChunk(
                        id=cid,
                        text=text,
                        score=score,
                        kb_name=kb_name,
                    ))
            except Exception as e:
                logger.warning("知识库 '%s' 的 BM25 搜索失败: %s", kb_name, e)

        return SearchChannelResult(
            channel_type=self.get_type(),
            channel_name=self.get_name(),
            chunks=all_chunks,
        )
