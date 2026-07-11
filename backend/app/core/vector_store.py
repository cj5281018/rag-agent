"""ChromaDB 向量存储封装 —— 对应 Java 的 VectorStoreService + MilvusVectorStoreService

提供:
    - 集合管理（按知识库名称 获取/创建/删除）
    - 带嵌入的块插入
    - 带元数据过滤的向量搜索
    - 跨多个集合的全局搜索
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Sequence

import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

from app.config import ChromaDBConfig, EmbeddingConfig
from app.core.embedding import EmbeddingService
from app.models.chunk import VectorChunk
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class _BgeM3EmbeddingFunction(EmbeddingFunction):
    """适配器：将 EmbeddingService 包装为 ChromaDB 的 EmbeddingFunction 接口"""

    def __init__(self, embedding_service: EmbeddingService):
        self._service = embedding_service

    def __call__(self, input: Documents) -> Embeddings:
        """将文档列表转为嵌入向量"""
        texts = list(input)
        return self._service.embed_batch(texts)


class ChromaVectorStore:
    """ChromaDB 向量存储 —— 对应 Java 的 VectorStoreService + MilvusVectorStoreService / PgVectorStoreService

    使用 ChromaDB + BGE-M3 嵌入。
    每个知识库拥有一个集合（以 kb_ 为前缀）。
    """

    def __init__(
        self,
        chroma_config: ChromaDBConfig,
        embedding_service: EmbeddingService,
        client: chromadb.ClientAPI,
    ):
        """初始化向量存储"""
        self._config = chroma_config
        self._client = client
        self._ef = _BgeM3EmbeddingFunction(embedding_service)

    # ==================== 集合管理 ====================

    def _collection_name(self, kb_name: str) -> str:
        """将知识库名称转为 ChromaDB 兼容的集合名称

        ChromaDB 要求名称仅包含 [a-zA-Z0-9._-]，3-512 字符。
        中文等字符会被编码为十六进制确保兼容。
        """
        import hashlib
        prefix = self._config.collection_prefix
        # 先尝试直接使用（纯 ASCII 且长度达标）
        safe = re.sub(r'[^a-zA-Z0-9._-]', '_', kb_name).strip('._-')
        if len(safe) >= 3 and safe == kb_name:
            return f"{prefix}{safe}"
        # 有特殊字符：用 hash 保证唯一性和兼容性
        short_hash = hashlib.md5(kb_name.encode()).hexdigest()[:12]
        return f"{prefix}kb_{short_hash}"

    def _parse_kb_name(self, collection_name: str) -> str:
        """从集合名称解析出知识库名称"""
        prefix = self._config.collection_prefix
        return collection_name[len(prefix):] if collection_name.startswith(prefix) else collection_name

    def get_or_create_collection(self, kb_name: str) -> chromadb.Collection:
        """获取或创建知识库对应的集合"""
        name = self._collection_name(kb_name)
        return self._client.get_or_create_collection(
            name=name,
            embedding_function=self._ef,
            metadata={"kb_name": kb_name},
        )

    def delete_collection(self, kb_name: str) -> None:
        """删除集合及其所有数据"""
        name = self._collection_name(kb_name)
        try:
            self._client.delete_collection(name)
            logger.info("已删除集合: %s", name)
        except ValueError:
            logger.warning("集合未找到: %s", name)

    def list_collections(self) -> list[str]:
        """列出所有有集合的知识库名称"""
        return [
            self._parse_kb_name(c.name)
            for c in self._client.list_collections()
            if c.name.startswith(self._config.collection_prefix)
        ]

    # ==================== 数据操作 ====================

    def add_chunks(
        self,
        kb_name: str,
        chunks: Sequence[VectorChunk],
    ) -> None:
        """向集合中插入块

        每个块的嵌入由 ChromaDB 自动计算（通过 _ef）。
        存储的元数据字段用于过滤：kb_name, doc_id, block_type, chunk_index
        """
        if not chunks:
            return

        collection = self.get_or_create_collection(kb_name)

        ids = [c.chunk_id for c in chunks]
        texts = [c.embedding_text or c.content for c in chunks]
        metadatas = [
            {
                "kb_name": c.kb_name or kb_name,
                "doc_id": c.doc_id or "",
                "block_type": c.block_type,
                "chunk_index": c.index,
                "section_context": c.section_context or "",
                "enabled": True,
                **c.metadata,
            }
            for c in chunks
        ]

        # ChromaDB 通过注册的 EF 自动计算嵌入
        collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info("已向集合 '%s' 添加 %d 个块", kb_name, len(chunks))

    def delete_chunks(self, kb_name: str, chunk_ids: list[str]) -> None:
        """按 ID 删除指定块"""
        collection = self.get_or_create_collection(kb_name)
        collection.delete(ids=chunk_ids)
        logger.info("已从 '%s' 删除 %d 个块", kb_name, len(chunk_ids))

    def delete_document_chunks(self, kb_name: str, doc_id: str) -> None:
        """删除指定文档的所有块"""
        collection = self.get_or_create_collection(kb_name)
        collection.delete(where={"doc_id": doc_id})
        logger.info("已从 '%s' 删除文档 '%s' 的所有块", kb_name, doc_id)

    # ==================== 搜索 ====================

    def search(
        self,
        kb_name: str,
        query_embedding: list[float] | None = None,
        query_text: str | None = None,
        top_k: int = 10,
        where_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """在单个知识库中搜索

        必须提供 query_embedding 或 query_text 其中之一。
        使用 query_text 时由 ChromaDB 的 EF 处理编码。
        """
        if not query_embedding and not query_text:
            raise ValueError("必须提供 query_embedding 或 query_text")

        collection = self.get_or_create_collection(kb_name)

        # 默认只搜索已启用的分块（兼容没有 enabled 字段的老数据）
        base_filter = {"$or": [{"enabled": True}, {"enabled": {"$exists": False}}]}
        if where_filter:
            base_filter = {"$and": [base_filter, where_filter]}

        kwargs: dict[str, Any] = dict(
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
            where=base_filter,
        )
        if query_text:
            kwargs["query_texts"] = [query_text]
        if query_embedding and not query_text:
            kwargs["query_embeddings"] = [query_embedding]

        results = collection.query(**kwargs)

        return self._to_retrieved_chunks(results, kb_name)

    def search_multi(
        self,
        kb_names: list[str],
        query_embedding: list[float] | None = None,
        query_text: str | None = None,
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """跨多个知识库搜索并合并结果

        每个知识库获取 top_k 条结果，然后按分数合并。
        对应 Java 的 MilvusRetrieverService.retrieveGlobal()
        """
        if not kb_names:
            return []

        all_chunks: list[RetrievedChunk] = []
        for kb_name in kb_names:
            try:
                chunks = self.search(
                    kb_name=kb_name,
                    query_text=query_text,
                    query_embedding=query_embedding,
                    top_k=top_k,
                )
                all_chunks.extend(chunks)
            except Exception as e:
                logger.warning("知识库 '%s' 搜索失败: %s", kb_name, e)

        # 按分数升序排列（ChromaDB 返回 L2 距离 —— 越低越好 → 取倒数）
        all_chunks.sort(key=lambda c: c.score, reverse=False)
        return all_chunks[:top_k]

    def get_chunk_count(self, kb_name: str) -> int:
        """获取知识库的块总数"""
        try:
            collection = self.get_or_create_collection(kb_name)
            return collection.count()
        except Exception:
            return 0

    def list_chunks(
        self, kb_name: str, limit: int = 50, offset: int = 0,
    ) -> tuple[list[dict], int]:
        """列出知识库中的分块（带分页）

        返回: (chunks_list, total_count)
        """
        try:
            collection = self.get_or_create_collection(kb_name)
            total = collection.count()
            results = collection.get(limit=limit, offset=offset)

            chunks = []
            ids = results.get("ids", []) or []
            docs = results.get("documents", []) or []
            metas = results.get("metadatas", []) or []

            for i in range(len(ids)):
                meta = metas[i] if i < len(metas) else {}
                chunks.append({
                    "chunk_id": ids[i],
                    "content": docs[i] if i < len(docs) else "",
                    "block_type": meta.get("block_type", ""),
                    "doc_id": meta.get("doc_id", ""),
                    "kb_name": meta.get("kb_name", kb_name),
                    "chunk_index": meta.get("chunk_index", 0),
                    "enabled": meta.get("enabled", True),
                    "score": 0.0,
                })

            return chunks, total
        except Exception as e:
            logger.warning("列出分块失败: %s", e)
            return [], 0

    def toggle_chunk(self, kb_name: str, chunk_id: str, enabled: bool) -> bool:
        """启用/禁用一个分块"""
        try:
            collection = self.get_or_create_collection(kb_name)
            collection.update(
                ids=[chunk_id],
                metadatas=[{"enabled": enabled}],
            )
            logger.info("已%s分块: %s", "启用" if enabled else "禁用", chunk_id)
            return True
        except Exception as e:
            logger.warning("切换分块状态失败: %s", e)
            return False

    # ==================== 辅助方法 ====================

    @staticmethod
    def _to_retrieved_chunks(
        results: dict,
        kb_name: str,
    ) -> list[RetrievedChunk]:
        """将 ChromaDB 查询结果转为 RetrievedChunk 列表

        ChromaDB 返回距离（默认为 L2）。值越低表示越相似。
        我们取倒数得到 0-1 的分数。
        """
        chunks: list[RetrievedChunk] = []

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        dists = results.get("distances", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        if not ids:
            return chunks

        for i in range(len(ids)):
            # 将 L2 距离转为相似度分数 (1 / (1 + dist))
            dist = float(dists[i]) if dists and i < len(dists) else 0.0
            score = 1.0 / (1.0 + dist)

            meta = metas[i] if metas and i < len(metas) else {}
            chunks.append(RetrievedChunk(
                id=ids[i],
                text=docs[i] if docs and i < len(docs) else "",
                score=score,
                metadata=meta,
                kb_name=meta.get("kb_name", kb_name),
                doc_id=meta.get("doc_id", ""),
            ))

        return chunks
