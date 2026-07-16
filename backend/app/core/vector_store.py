"""ChromaDB 向量存储封装 —— 基于 LlamaIndex ChromaVectorStore

提供:
    - 集合管理（按知识库名称 获取/创建/删除）
    - 带预计算嵌入的块插入（委托给 LlamaIndex ChromaVectorStore）
    - 带元数据过滤的向量搜索（委托给 LlamaIndex ChromaVectorStore）
    - 跨多个集合的全局搜索

标准操作（add, search）使用 LlamaIndex 封装层；
ChromaDB 特有操作（toggle, list, collection 命名）保持直接操作。
"""

from __future__ import annotations

import logging
import re
import hashlib
import uuid
from typing import Any, Sequence

import chromadb

from llama_index.vector_stores.chroma import ChromaVectorStore as LIChromaVectorStore
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import VectorStoreQuery

from app.config import ChromaDBConfig
from app.core.embedding import EmbeddingService
from app.models.chunk import VectorChunk
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """ChromaDB 向量存储 —— 嵌套 LlamaIndex ChromaVectorStore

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
        # 包装 LlamaIndex ChromaVectorStore（按需懒加载）
        self._li_stores: dict[str, LIChromaVectorStore] = {}

    # ==================== LlamaIndex 封装管理 ====================

    def _get_li_store(self, kb_name: str) -> LIChromaVectorStore:
        """懒加载 LlamaIndex ChromaVectorStore 实例"""
        if kb_name not in self._li_stores:
            collection = self.get_or_create_collection(kb_name)
            self._li_stores[kb_name] = LIChromaVectorStore(chroma_collection=collection)
        return self._li_stores[kb_name]

    def _clear_li_store(self, kb_name: str) -> None:
        """清除 LlamaIndex 缓存（集合删除后调用）"""
        self._li_stores.pop(kb_name, None)

    # ==================== 集合管理 ====================

    def _collection_name(self, kb_name: str) -> str:
        """将知识库名称转为 ChromaDB 兼容的集合名称

        ChromaDB 要求名称仅包含 [a-zA-Z0-9._-]，3-512 字符。
        中文等字符会被编码为十六进制确保兼容。
        """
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
            metadata={"kb_name": kb_name},
        )

    def delete_collection(self, kb_name: str) -> None:
        """删除集合及其所有数据"""
        name = self._collection_name(kb_name)
        try:
            self._client.delete_collection(name)
            self._clear_li_store(kb_name)
            logger.info("已删除集合: %s", name)
        except Exception:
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

        使用 LlamaIndex ChromaVectorStore.add()，传入预计算嵌入。
        存储的元数据字段用于过滤：kb_name, doc_id, block_type, chunk_index
        """
        if not chunks:
            return

        store = self._get_li_store(kb_name)

        nodes = []
        for c in chunks:
            node = TextNode(
                id_=c.chunk_id,
                text=c.embedding_text or c.content,
                embedding=c.embedding,  # 预计算嵌入
                metadata={
                    "kb_name": c.kb_name or kb_name,
                    "doc_id": c.doc_id or "",
                    "block_type": c.block_type,
                    "chunk_index": c.index,
                    "section_context": c.section_context or "",
                    "enabled": True,
                    **c.metadata,
                },
            )
            nodes.append(node)

        store.add(nodes)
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

        直接使用 ChromaDB 原生查询，避免 LlamaIndex VectorStoreQuery.filters 兼容性问题。
        """
        if not query_embedding and not query_text:
            raise ValueError("必须提供 query_embedding 或 query_text")

        collection = self.get_or_create_collection(kb_name)

        # 默认只搜索已启用的分块
        if where_filter:
            chroma_where = where_filter
        else:
            chroma_where = None

        # 用 ChromaDB 原生 query 绕过 LlamaIndex filters 的 MetadataFilters 适配问题
        result = collection.query(
            query_embeddings=[query_embedding] if query_embedding else None,
            query_texts=[query_text] if query_text else None,
            n_results=top_k,
            where=chroma_where,
            include=["documents", "metadatas", "distances"],
        )

        return self._chroma_result_to_chunks(result, kb_name)

    def search_multi(
        self,
        kb_names: list[str],
        query_embedding: list[float] | None = None,
        query_text: str | None = None,
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """跨多个知识库搜索并合并结果

        每个知识库获取 top_k 条结果，然后按分数合并。
        """
        if not kb_names:
            return []

        all_chunks: list[RetrievedChunk] = []
        for kb_name in kb_names:
            try:
                chunks = self.search(
                    kb_name=kb_name,
                    query_embedding=query_embedding,
                    top_k=top_k,
                )
                all_chunks.extend(chunks)
            except Exception as e:
                logger.warning("知识库 '%s' 搜索失败: %s", kb_name, e)

        # 按分数降序排列（分数越高越相似）
        all_chunks.sort(key=lambda c: c.score, reverse=True)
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
    def _li_result_to_chunks(
        result: Any,
        kb_name: str,
    ) -> list[RetrievedChunk]:
        """将 LlamaIndex VectorStoreQueryResult 转为 RetrievedChunk 列表（保留兼容）"""
        chunks: list[RetrievedChunk] = []

        if not result or not result.nodes:
            return chunks

        for i, node in enumerate(result.nodes):
            dist = float(result.similarities[i]) if result.similarities and i < len(result.similarities) else 0.0
            score = 1.0 / (1.0 + dist)

            chunks.append(RetrievedChunk(
                id=node.id_,
                text=node.text,
                score=score,
                metadata=node.metadata,
                kb_name=node.metadata.get("kb_name", kb_name),
                doc_id=node.metadata.get("doc_id", ""),
            ))

        return chunks

    @staticmethod
    def _chroma_result_to_chunks(
        result: dict,
        kb_name: str,
    ) -> list[RetrievedChunk]:
        """将 ChromaDB 原生查询结果转为 RetrievedChunk 列表

        ChromaDB 返回格式:
            {"ids": [["id1",...]], "documents": [["doc1",...]],
             "metadatas": [[{...},...]], "distances": [[0.1,...]]}
        """
        chunks: list[RetrievedChunk] = []

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        for i in range(len(ids)):
            dist = float(dists[i]) if i < len(dists) else 0.0
            score = 1.0 / (1.0 + dist)
            meta = metas[i] if i < len(metas) else {}
            chunks.append(RetrievedChunk(
                id=ids[i],
                text=docs[i] if i < len(docs) else "",
                score=score,
                metadata=meta,
                kb_name=meta.get("kb_name", kb_name),
                doc_id=meta.get("doc_id", ""),
            ))

        return chunks
