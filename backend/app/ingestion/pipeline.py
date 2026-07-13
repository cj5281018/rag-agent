"""线性摄取管线 —— 对应 Java 的 IngestionEngine（从 DAG 简化而来）

Java 的 IngestionEngine 编排一个动态 DAG 节点:
    FetcherNode → ParserNode → ChunkerNode → EnricherNode → EnhancerNode → IndexerNode
Python 版：不带 DAG 分支的线性顺序执行相同阶段。

流程:
    解析 → 分块 → 嵌入 → 存储（向量） → 索引（BM25）
"""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from typing import Any

from app.config import ChunkingConfig, EmbeddingConfig, IngestionConfig
from app.core.chunking.base import ChunkingMode, ChunkingOptions, ChunkingStrategyFactory
from app.core.chunking.block_aware import BlockAwareChunkerDispatcher, BlockChunkConfig
from app.core.chunking.service import StructuredChunkingService
from app.core.embedding import EmbeddingService
from app.core.vector_store import ChromaVectorStore
from app.ingestion.loader import FileLoader
from app.ingestion.parsers import DocumentParser, ParserRegistry
from app.models.chunk import Block, ParsedDocument, VectorChunk
from app.models.schemas import IngestionResult

logger = logging.getLogger(__name__)


class BM25IndexManager:
    """基于知识库的 BM25 索引 —— 对应 Java 的 EsKeywordRetrieverService + KeywordIndexService

    使用 rank_bm25 库。索引以 pickle 文件形式按知识库持久化
    """

    def __init__(self, storage_dir: str = "./storage/bm25"):
        """初始化 BM25 索引管理器"""
        self._storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)
        self._indexes: dict[str, Any] = {}          # kb_name → BM25Okapi 索引
        self._corpora: dict[str, list[str]] = {}     # kb_name → 文本语料库
        self._chunk_ids: dict[str, list[str]] = {}   # kb_name → 块 ID 列表

    def add_documents(self, kb_name: str, chunks: list[VectorChunk]) -> None:
        """向知识库的 BM25 索引添加块"""
        from rank_bm25 import BM25Okapi

        texts = [c.embedding_text or c.content for c in chunks]
        tokenized = [self._tokenize(t) for t in texts]

        if kb_name not in self._indexes:
            self._indexes[kb_name] = BM25Okapi(tokenized)
            self._corpora[kb_name] = texts
            self._chunk_ids[kb_name] = [c.chunk_id for c in chunks]
        else:
            # 追加到现有索引（rank_bm25 需要重建）
            self._corpora[kb_name].extend(texts)
            self._chunk_ids[kb_name].extend(c.chunk_id for c in chunks)
            self._indexes[kb_name] = BM25Okapi(
                [self._tokenize(t) for t in self._corpora[kb_name]]
            )

        self._save(kb_name)
        logger.info("BM25: 已向知识库 '%s' 添加 %d 个块", kb_name, len(chunks))

    def search(
        self, kb_name: str, query: str, top_k: int = 10,
    ) -> list[tuple[str, str, float]]:
        """搜索知识库的 BM25 索引

        返回:
            (块 ID, 文本, 分数) 元组列表
        """
        if kb_name not in self._indexes:
            self._load(kb_name)
        if kb_name not in self._indexes:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._indexes[kb_name].get_scores(tokenized_query)

        # 取 top_k 结果
        indexed = list(enumerate(scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        top = indexed[:top_k]

        results: list[tuple[str, str, float]] = []
        for idx, score in top:
            if score <= 0:
                continue
            cid = self._chunk_ids[kb_name][idx] if idx < len(self._chunk_ids[kb_name]) else ""
            text = self._corpora[kb_name][idx] if idx < len(self._corpora[kb_name]) else ""
            results.append((cid, text, float(score)))

        return results

    def remove_documents(self, kb_name: str, chunk_ids: list[str]) -> None:
        """从 BM25 索引中移除指定块（触发重建）"""
        if kb_name not in self._corpora:
            return

        # 过滤掉已移除的块
        remaining: list[tuple[str, str]] = []
        for i, cid in enumerate(self._chunk_ids.get(kb_name, [])):
            if cid not in chunk_ids:
                remaining.append((cid, self._corpora[kb_name][i]))

        self._chunk_ids[kb_name] = [r[0] for r in remaining]
        self._corpora[kb_name] = [r[1] for r in remaining]
        self._rebuild(kb_name)

    def delete_kb(self, kb_name: str) -> None:
        """删除整个知识库的索引"""
        self._indexes.pop(kb_name, None)
        self._corpora.pop(kb_name, None)
        self._chunk_ids.pop(kb_name, None)

        import pickle
        path = os.path.join(self._storage_dir, f"{kb_name}.pkl")
        if os.path.exists(path):
            os.remove(path)

    def list_kbs(self) -> list[str]:
        """列出所有有索引的知识库"""
        return list(self._corpora.keys())

    def _rebuild(self, kb_name: str) -> None:
        """重建指定知识库的 BM25 索引"""
        from rank_bm25 import BM25Okapi
        if kb_name in self._corpora and self._corpora[kb_name]:
            self._indexes[kb_name] = BM25Okapi(
                [self._tokenize(t) for t in self._corpora[kb_name]]
            )
            self._save(kb_name)

    def _save(self, kb_name: str) -> None:
        """持久化 BM25 索引到磁盘"""
        import pickle
        path = os.path.join(self._storage_dir, f"{kb_name}.pkl")
        with open(path, "wb") as f:
            pickle.dump({
                "corpus": self._corpora.get(kb_name, []),
                "chunk_ids": self._chunk_ids.get(kb_name, []),
            }, f)

    def _load(self, kb_name: str) -> None:
        """从磁盘加载 BM25 索引"""
        import pickle
        path = os.path.join(self._storage_dir, f"{kb_name}.pkl")
        if not os.path.exists(path):
            return
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            from rank_bm25 import BM25Okapi
            self._corpora[kb_name] = data["corpus"]
            self._chunk_ids[kb_name] = data["chunk_ids"]
            if self._corpora[kb_name]:
                self._indexes[kb_name] = BM25Okapi(
                    [self._tokenize(t) for t in self._corpora[kb_name]]
                )
        except Exception as e:
            logger.warning("加载知识库 '%s' 的 BM25 索引失败: %s", kb_name, e)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """简易分词器：转小写 + 按非字母数字字符拆分

        中文感知：连续的 CJK 字符作为 token 保留
        """
        import re
        # 保留 CJK 字符（每段连续区域作为一个 token）
        tokens: list[str] = []
        for part in re.split(r"([一-鿿㐀-䶿豈-﫿]+)", text.lower()):
            if re.match(r"[一-鿿㐀-䶿豈-﫿]", part):
                # CJK：每个字符作为 BM25 的一个 token
                tokens.extend(list(part))
            else:
                # 非 CJK：按非字母数字拆分
                tokens.extend(re.findall(r"[a-z0-9]+", part))
        return [t for t in tokens if t]


class MetadataStore:
    """基于 JSON 文件的元数据存储（替代 Java 的 MySQL + MyBatis）

    存储知识库和文档的元数据
    """

    def __init__(self, path: str = "./storage/metadata"):
        """初始化元数据存储"""
        self._path = path
        self._data: dict[str, Any] = {
            "knowledge_bases": {},
            "documents": {},
        }
        self._load()

    def _kbs_path(self) -> str:
        return os.path.join(self._path, "knowledge_bases.json")

    def _docs_dir(self) -> str:
        return os.path.join(self._path, "documents")

    def _load(self) -> None:
        """加载元数据（含旧单文件格式迁移）"""
        import json as _json
        # 优先加载新格式
        kbs_path = self._kbs_path()
        if os.path.exists(kbs_path):
            try:
                with open(kbs_path, "r", encoding="utf-8") as f:
                    self._data["knowledge_bases"] = _json.load(f)
            except Exception:
                pass
        # 迁移旧格式: metadata.json → 新目录结构
        old = f"{self._path}.json"
        if os.path.exists(old):
            try:
                with open(old, "r", encoding="utf-8") as f:
                    raw = _json.load(f)
                self._data["knowledge_bases"] = raw.get("knowledge_bases", {})
                self._data["documents"] = raw.get("documents", {})
                self._save()
                os.remove(old)
            except Exception:
                pass

        # 加载分目录文档
        docs_dir = self._docs_dir()
        if os.path.exists(docs_dir):
            for fname in os.listdir(docs_dir):
                if fname.endswith(".json"):
                    try:
                        with open(os.path.join(docs_dir, fname), "r", encoding="utf-8") as f:
                            self._data["documents"].update(_json.load(f))
                    except Exception:
                        pass

    def _save(self) -> None:
        """保存元数据为目录结构"""
        import json as _json
        os.makedirs(self._path, exist_ok=True)
        # 保存 KBs
        with open(self._kbs_path(), "w", encoding="utf-8") as f:
            _json.dump(self._data["knowledge_bases"], f, ensure_ascii=False, indent=2)
        # 按知识库分组保存文档
        docs_dir = self._docs_dir()
        os.makedirs(docs_dir, exist_ok=True)
        # 按 kb_name 分组
        by_kb: dict[str, dict] = {}
        for did, doc in self._data["documents"].items():
            kb = doc.get("kb_name", "_unknown")
            by_kb.setdefault(kb, {})[did] = doc
        for kb, docs in by_kb.items():
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in kb)
            with open(os.path.join(docs_dir, f"{safe}.json"), "w", encoding="utf-8") as f:
                _json.dump(docs, f, ensure_ascii=False, indent=2)

    def create_kb(self, kb_name: str, description: str = "", owner: str = "") -> dict:
        """创建新的知识库"""
        if kb_name in self._data["knowledge_bases"]:
            raise ValueError(f"知识库 '{kb_name}' 已存在")
        now = __import__("datetime").datetime.now().isoformat()
        entry = {
            "name": kb_name,
            "description": description,
            "owner": owner,
            "collection": f"kb_{kb_name}",
            "document_count": 0,
            "chunk_count": 0,
            "created_at": now,
            "updated_at": now,
        }
        self._data["knowledge_bases"][kb_name] = entry
        self._save()
        return entry

    def update_kb(self, kb_name: str, **kwargs) -> dict | None:
        """更新知识库属性（description、owner 等），支持局部更新"""
        kb = self._data["knowledge_bases"].get(kb_name)
        if not kb:
            return None
        allowed = {"description", "owner"}
        changed = False
        for key, value in kwargs.items():
            if key in allowed and value is not None:
                kb[key] = value
                changed = True
        if changed:
            kb["updated_at"] = __import__("datetime").datetime.now().isoformat()
            self._save()
        return kb

    def get_kb(self, kb_name: str) -> dict | None:
        """获取知识库信息"""
        return self._data["knowledge_bases"].get(kb_name)

    def list_kbs(self) -> list[dict]:
        """列出所有知识库"""
        return list(self._data["knowledge_bases"].values())

    def delete_kb(self, kb_name: str) -> None:
        """删除知识库及其关联的文档"""
        self._data["knowledge_bases"].pop(kb_name, None)
        # 同时移除关联的文档
        self._data["documents"] = {
            k: v for k, v in self._data["documents"].items()
            if v.get("kb_name") != kb_name
        }
        self._save()

    def add_document(self, kb_name: str, file_path: str, original_name: str,
                     content_hash: str = "") -> str:
        """添加文档记录"""
        doc_id = str(uuid.uuid4())
        import os as _os
        file_size = _os.path.getsize(file_path) if _os.path.exists(file_path) else 0
        self._data["documents"][doc_id] = {
            "doc_id": doc_id,
            "kb_name": kb_name,
            "file_path": file_path,
            "original_name": original_name,
            "file_size": file_size,
            "content_hash": content_hash,
            "chunk_count": 0,
            "created_at": __import__("datetime").datetime.now().isoformat(),
        }
        kb = self._data["knowledge_bases"].get(kb_name)
        if kb:
            kb["document_count"] = kb.get("document_count", 0) + 1
            kb["updated_at"] = __import__("datetime").datetime.now().isoformat()
        self._save()
        return doc_id

    def update_chunk_count(self, kb_name: str, doc_id: str, count: int) -> None:
        """更新文档和知识库的块计数"""
        doc = self._data["documents"].get(doc_id)
        if doc:
            doc["chunk_count"] = count
        kb = self._data["knowledge_bases"].get(kb_name)
        if kb:
            kb["chunk_count"] = kb.get("chunk_count", 0) + count
            kb["updated_at"] = __import__("datetime").datetime.now().isoformat()
        self._save()

    def get_document_by_id(self, doc_id: str) -> dict | None:
        """根据文档 ID 获取文档信息"""
        return self._data["documents"].get(doc_id)

    def get_documents(self, kb_name: str) -> list[dict]:
        """获取知识库中的所有文档"""
        return [
            v for v in self._data["documents"].values()
            if v.get("kb_name") == kb_name
        ]

    def find_document_by_hash(self, kb_name: str, content_hash: str) -> dict | None:
        """根据内容哈希查找知识库中是否已存在相同文档"""
        for doc in self._data["documents"].values():
            if doc.get("kb_name") == kb_name and doc.get("content_hash") == content_hash:
                return doc
        return None

    def delete_document(self, doc_id: str) -> None:
        """删除文档记录"""
        doc = self._data["documents"].pop(doc_id, None)
        if doc:
            kb = self._data["knowledge_bases"].get(doc.get("kb_name", ""))
            if kb:
                kb["document_count"] = max(0, kb.get("document_count", 0) - 1)
                kb["updated_at"] = __import__("datetime").datetime.now().isoformat()
        self._save()


class IngestionPipeline:
    """线性摄取管线 —— 从 Java 的 DAG IngestionEngine 简化而来

    管线阶段（线性，无 DAG 分支）:
        1. Parse: 文件 → ParsedDocument（块 + 回退文本）
        2. Chunk: 块/文本 → VectorChunk 列表
        3. Embed: 块文本 → 嵌入向量
        4. Store: 块 + 嵌入 → ChromaDB
        5. Index: 块文本 → BM25 索引
    """

    def __init__(
        self,
        parser_registry: ParserRegistry,
        chunking_service: StructuredChunkingService,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
        bm25_index: BM25IndexManager,
        metadata_store: MetadataStore,
        chunking_config: ChunkingConfig,
        embedding_config: EmbeddingConfig,
    ):
        """初始化摄取管线"""
        self._parser_registry = parser_registry
        self._chunking_service = chunking_service
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._metadata_store = metadata_store
        self._chunking_config = chunking_config
        self._embedding_config = embedding_config

    def find_document_by_hash(self, kb_name: str, content_hash: str) -> dict | None:
        """根据内容哈希查找（代理到 MetadataStore）"""
        return self._metadata_store.find_document_by_hash(kb_name, content_hash)

    def get_document_by_id(self, doc_id: str) -> dict | None:
        """根据文档 ID 获取文档信息（代理到 MetadataStore）"""
        return self._metadata_store.get_document_by_id(doc_id)

    async def ingest(
        self,
        file_path: str,
        kb_name: str,
        original_name: str | None = None,
        chunk_mode: str | None = None,
        content_hash: str = "",
    ) -> IngestionResult:
        """对单个文件运行完整摄取管线

        参数:
            file_path: 文件的绝对路径
            kb_name: 目标知识库名称
            original_name: 原始文件名（用于元数据）
            chunk_mode: 覆盖分块模式
            content_hash: 文件内容的 MD5 哈希（用于去重）

        返回:
            包含块数量和文档 ID 的 IngestionResult
        """
        logger.info("正在摄取: %s 到知识库 '%s'", file_path, kb_name)

        mode = ChunkingMode(chunk_mode) if chunk_mode else ChunkingMode(self._chunking_config.default_mode)

        # 1. 解析
        parser = self._parser_registry.get_parser(file_path)
        if not parser:
            raise ValueError(f"未找到文件的解析器: {file_path}")

        doc = parser.parse(file_path)
        logger.info("已解析: %d 个块, %d 个字符的回退文本",
                     len(doc.blocks), len(doc.fallback_text))

        # 2. 分块
        options = self._build_chunking_options(mode)
        rows_per_chunk = self._chunking_config.block_aware.rows_per_chunk
        chunks = self._chunking_service.chunk(
            blocks=doc.blocks,
            fallback_text=doc.fallback_text,
            mode=mode,
            options=options,
            rows_per_chunk=rows_per_chunk,
        )
        logger.info("已分块: %d 个块", len(chunks))

        if not chunks:
            return IngestionResult(chunk_count=0, kb_name=kb_name, status="ok")

        # 3. 在元数据中注册文档
        original_name = original_name or os.path.basename(file_path)
        doc_id = self._metadata_store.add_document(kb_name, file_path, original_name, content_hash)

        # 为每个块设置 kb_name 和 doc_id
        for chunk in chunks:
            chunk.kb_name = kb_name
            chunk.doc_id = doc_id

        # 4. 批量嵌入
        texts_to_embed = [c.embedding_text or c.content for c in chunks]
        embeddings = self._embedding_service.embed_batch(texts_to_embed)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        logger.info("已嵌入: %d 个向量 (维度=%d)", len(embeddings), self._embedding_service.dimension)

        # 5. 存储到 ChromaDB
        self._vector_store.add_chunks(kb_name, chunks)
        logger.info("已存储: %d 个块到 ChromaDB", len(chunks))

        # 6. 索引到 BM25
        self._bm25_index.add_documents(kb_name, chunks)
        logger.info("已索引: %d 个块到 BM25", len(chunks))

        # 7. 更新元数据
        self._metadata_store.update_chunk_count(kb_name, doc_id, len(chunks))

        return IngestionResult(
            chunk_count=len(chunks),
            doc_id=doc_id,
            kb_name=kb_name,
            status="ok",
        )

    def delete_document(self, kb_name: str, doc_id: str) -> None:
        """从所有存储中删除文档及其块"""
        # 从 ChromaDB 移除
        self._vector_store.delete_document_chunks(kb_name, doc_id)
        # BM25：删除整个索引 → 下次上传时重建
        self._bm25_index.delete_kb(kb_name)
        # 从元数据移除
        self._metadata_store.delete_document(doc_id)
        logger.info("已从知识库 '%s' 删除文档 %s", kb_name, doc_id)

    def delete_kb(self, kb_name: str) -> None:
        """删除整个知识库"""
        self._vector_store.delete_collection(kb_name)
        self._bm25_index.delete_kb(kb_name)
        self._metadata_store.delete_kb(kb_name)
        logger.info("已删除知识库 '%s'", kb_name)

    def _build_chunking_options(self, mode: ChunkingMode) -> ChunkingOptions:
        """根据分块模式从配置构建 ChunkingOptions"""
        if mode == ChunkingMode.FIXED_SIZE:
            cfg = self._chunking_config.fixed_size
            return ChunkingOptions(
                mode=mode,
                chunk_size=cfg.chunk_size,
                overlap_size=cfg.overlap,
            )
        elif mode == ChunkingMode.STRUCTURE_AWARE:
            cfg = self._chunking_config.structure_aware
            return ChunkingOptions(
                mode=mode,
                chunk_size=cfg.target_chars,
                target_chars=cfg.target_chars,
                min_chars=cfg.min_chars,
                max_chars=cfg.max_chars,
                overlap_size=cfg.overlap,
            )
        else:
            cfg = self._chunking_config.block_aware
            return ChunkingOptions(
                mode=mode,
                chunk_size=cfg.max_chars,
                overlap_size=cfg.overlap,
                max_chars=cfg.max_chars,
            )
