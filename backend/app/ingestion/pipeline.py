"""文档摄取管线 —— 基于 LlamaIndex IngestionPipeline

流程: 解析 → 分块 → 嵌入 → 存储(ChromaDB + BM25)

BM25 使用 llama-index-retrievers-bm25 框架实现，自动持久化。
元数据存储简化为单文件 JSON。
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
import uuid
from typing import Any

from app.config import ChunkingConfig, EmbeddingConfig
from app.core.chunking.base import ChunkingMode, ChunkingOptions
from app.core.chunking.service import StructuredChunkingService
from app.core.embedding import EmbeddingService
from app.core.vector_store import ChromaVectorStore
from app.models.chunk import VectorChunk
from app.models.schemas import IngestionResult

logger = logging.getLogger(__name__)


# ==================== BM25 索引（框架化） ====================


class BM25IndexManager:
    """基于 rank_bm25 的关键词索引，jieba 中文分词，pickle 持久化"""

    def __init__(self, storage_dir: str = "./storage/bm25"):
        self._storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)
        self._indexes: dict[str, Any] = {}
        self._corpora: dict[str, list[list[str]]] = {}
        self._chunk_ids: dict[str, list[str]] = {}

    def add_documents(self, kb_name: str, chunks: list[VectorChunk]) -> None:
        from rank_bm25 import BM25Okapi

        texts = [c.embedding_text or c.content for c in chunks]
        tokenized = [self._tokenize(t) for t in texts]

        if kb_name not in self._indexes:
            self._indexes[kb_name] = BM25Okapi(tokenized)
            self._corpora[kb_name] = tokenized
            self._chunk_ids[kb_name] = [c.chunk_id for c in chunks]
        else:
            self._corpora[kb_name].extend(tokenized)
            self._chunk_ids[kb_name].extend(c.chunk_id for c in chunks)
            self._indexes[kb_name] = BM25Okapi(self._corpora[kb_name])

        self._save(kb_name)
        logger.info("BM25: 已向知识库 '%s' 添加 %d 个块", kb_name, len(chunks))

    def search(self, kb_name: str, query: str, top_k: int = 10) -> list[tuple[str, str, float]]:
        self._ensure_loaded(kb_name)
        if kb_name not in self._indexes:
            return []

        tokenized = self._tokenize(query)
        scores = self._indexes[kb_name].get_scores(tokenized)

        indexed = list(enumerate(scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        top = indexed[:top_k]

        results: list[tuple[str, str, float]] = []
        for idx, score in top:
            if score <= 0:
                continue
            cid = self._chunk_ids[kb_name][idx] if idx < len(self._chunk_ids[kb_name]) else ""
            text = " ".join(self._corpora[kb_name][idx]) if idx < len(self._corpora[kb_name]) else ""
            results.append((cid, text, float(score)))
        return results

    def delete_kb(self, kb_name: str) -> None:
        self._indexes.pop(kb_name, None)
        self._corpora.pop(kb_name, None)
        self._chunk_ids.pop(kb_name, None)
        path = os.path.join(self._storage_dir, f"{kb_name}.pkl")
        if os.path.exists(path):
            os.remove(path)

    def list_kbs(self) -> list[str]:
        return list(self._corpora.keys())

    def _ensure_loaded(self, kb_name: str) -> None:
        if kb_name not in self._indexes:
            self._load(kb_name)

    def _save(self, kb_name: str) -> None:
        path = os.path.join(self._storage_dir, f"{kb_name}.pkl")
        with open(path, "wb") as f:
            pickle.dump({
                "chunk_ids": self._chunk_ids.get(kb_name, []),
                "corpus": self._corpora.get(kb_name, []),
            }, f)

    def _load(self, kb_name: str) -> None:
        path = os.path.join(self._storage_dir, f"{kb_name}.pkl")
        if not os.path.exists(path):
            return
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            from rank_bm25 import BM25Okapi
            self._chunk_ids[kb_name] = data["chunk_ids"]
            self._corpora[kb_name] = data["corpus"]
            if self._corpora[kb_name]:
                self._indexes[kb_name] = BM25Okapi(self._corpora[kb_name])
        except Exception as e:
            logger.warning("加载知识库 '%s' 的 BM25 索引失败: %s", kb_name, e)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """中文逐字 + 英文小写分词"""
        tokens: list[str] = []
        # 按 CJK 和非 CJK 交替拆分
        for part in re.split(r"([一-鿿一-鿿㐀-䶿豈-﫿]+)", text.lower()):
            if not part:
                continue
            if re.match(r"[一-鿿一-鿿㐀-䶿豈-﫿]", part):
                # CJK: 连续中文字符逐字拆分
                tokens.extend(list(part))
            else:
                # 非 CJK: 按字母数字拆分
                tokens.extend(re.findall(r"[a-z0-9]+", part))
        return [t for t in tokens if t]


# ==================== 元数据存储（简化） ====================


class MetadataStore:
    """基于单文件 JSON 的知识库和文档元数据存储"""

    def __init__(self, path: str = "./storage/metadata"):
        self._path = path
        self._data: dict[str, Any] = {"knowledge_bases": {}, "documents": {}}
        self._load()

    def _file_path(self) -> str:
        return os.path.join(self._path, "store.json") if os.path.isdir(self._path) else f"{self._path}.json"

    def _load(self) -> None:
        fp = self._file_path()
        # 迁移旧格式
        old = f"{self._path}.json" if os.path.isdir(self._path) else self._path
        if os.path.exists(old):
            try:
                with open(old, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
                # 迁移到新位置
                os.makedirs(self._path, exist_ok=True)
                new_fp = os.path.join(self._path, "store.json")
                if old != new_fp:
                    with open(new_fp, "w", encoding="utf-8") as f:
                        json.dump(self._data, f, ensure_ascii=False, indent=2)
                    os.remove(old)
            except Exception:
                pass
        elif os.path.exists(fp):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception:
                pass

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self._file_path()), exist_ok=True)
        with open(self._file_path(), "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def create_kb(self, kb_name: str, description: str = "", owner: str = "") -> dict:
        if kb_name in self._data["knowledge_bases"]:
            raise ValueError(f"知识库 '{kb_name}' 已存在")
        now = __import__("datetime").datetime.now().isoformat()
        entry = {
            "name": kb_name, "description": description, "owner": owner,
            "collection": f"kb_{kb_name}", "document_count": 0, "chunk_count": 0,
            "created_at": now, "updated_at": now,
        }
        self._data["knowledge_bases"][kb_name] = entry
        self._save()
        return entry

    def update_kb(self, kb_name: str, **kwargs) -> dict | None:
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
        return self._data["knowledge_bases"].get(kb_name)

    def list_kbs(self) -> list[dict]:
        return list(self._data["knowledge_bases"].values())

    def delete_kb(self, kb_name: str) -> None:
        self._data["knowledge_bases"].pop(kb_name, None)
        self._data["documents"] = {
            k: v for k, v in self._data["documents"].items()
            if v.get("kb_name") != kb_name
        }
        self._save()

    def add_document(self, kb_name: str, file_path: str, original_name: str,
                     content_hash: str = "") -> str:
        doc_id = str(uuid.uuid4())
        file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        self._data["documents"][doc_id] = {
            "doc_id": doc_id, "kb_name": kb_name, "file_path": file_path,
            "original_name": original_name, "file_size": file_size,
            "content_hash": content_hash, "chunk_count": 0,
            "created_at": __import__("datetime").datetime.now().isoformat(),
        }
        kb = self._data["knowledge_bases"].get(kb_name)
        if kb:
            kb["document_count"] = kb.get("document_count", 0) + 1
            kb["updated_at"] = __import__("datetime").datetime.now().isoformat()
        self._save()
        return doc_id

    def update_chunk_count(self, kb_name: str, doc_id: str, count: int) -> None:
        doc = self._data["documents"].get(doc_id)
        if doc:
            doc["chunk_count"] = count
        kb = self._data["knowledge_bases"].get(kb_name)
        if kb:
            kb["chunk_count"] = kb.get("chunk_count", 0) + count
            kb["updated_at"] = __import__("datetime").datetime.now().isoformat()
        self._save()

    def get_document_by_id(self, doc_id: str) -> dict | None:
        return self._data["documents"].get(doc_id)

    def get_documents(self, kb_name: str) -> list[dict]:
        return [v for v in self._data["documents"].values() if v.get("kb_name") == kb_name]

    def find_document_by_hash(self, kb_name: str, content_hash: str) -> dict | None:
        for doc in self._data["documents"].values():
            if doc.get("kb_name") == kb_name and doc.get("content_hash") == content_hash:
                return doc
        return None

    def delete_document(self, doc_id: str) -> None:
        doc = self._data["documents"].pop(doc_id, None)
        if doc:
            kb = self._data["knowledge_bases"].get(doc.get("kb_name", ""))
            if kb:
                kb["document_count"] = max(0, kb.get("document_count", 0) - 1)
                kb["updated_at"] = __import__("datetime").datetime.now().isoformat()
        self._save()


# ==================== 摄取管线 ====================


class IngestionPipeline:
    """线性摄取管线: 解析 → 分块 → 嵌入 → ChromaDB → BM25"""

    def __init__(
        self,
        parser_registry,
        chunking_service: StructuredChunkingService,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
        bm25_index: BM25IndexManager,
        metadata_store: MetadataStore,
        chunking_config: ChunkingConfig,
        embedding_config: EmbeddingConfig,
    ):
        self._parser_registry = parser_registry
        self._chunking_service = chunking_service
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._metadata_store = metadata_store
        self._chunking_config = chunking_config
        self._embedding_config = embedding_config

    def find_document_by_hash(self, kb_name: str, content_hash: str) -> dict | None:
        return self._metadata_store.find_document_by_hash(kb_name, content_hash)

    def get_document_by_id(self, doc_id: str) -> dict | None:
        return self._metadata_store.get_document_by_id(doc_id)

    async def ingest(
        self,
        file_path: str,
        kb_name: str,
        original_name: str | None = None,
        chunk_mode: str | None = None,
        content_hash: str = "",
    ) -> IngestionResult:
        logger.info("正在摄取: %s 到知识库 '%s'", file_path, kb_name)

        mode = ChunkingMode(chunk_mode) if chunk_mode else ChunkingMode(self._chunking_config.default_mode)

        # 1. 解析
        parser = self._parser_registry.get_parser(file_path)
        if not parser:
            raise ValueError(f"未找到文件的解析器: {file_path}")
        doc = parser.parse(file_path)
        logger.info("已解析: %d 个块, %d 个字符的回退文本", len(doc.blocks), len(doc.fallback_text))

        # 2. 分块
        options = self._build_chunking_options(mode)
        rows_per_chunk = self._chunking_config.block_aware.rows_per_chunk
        chunks = self._chunking_service.chunk(
            blocks=doc.blocks, fallback_text=doc.fallback_text,
            mode=mode, options=options, rows_per_chunk=rows_per_chunk,
        )
        logger.info("已分块: %d 个块", len(chunks))
        if not chunks:
            return IngestionResult(chunk_count=0, kb_name=kb_name, status="ok")

        # 3. 注册文档
        original_name = original_name or os.path.basename(file_path)
        doc_id = self._metadata_store.add_document(kb_name, file_path, original_name, content_hash)

        for chunk in chunks:
            chunk.kb_name = kb_name
            chunk.doc_id = doc_id

        # 4. 嵌入
        texts_to_embed = [c.embedding_text or c.content for c in chunks]
        embeddings = self._embedding_service.embed_batch(texts_to_embed)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        logger.info("已嵌入: %d 个向量 (维度=%d)", len(embeddings), self._embedding_service.dimension)

        # 5. 存储到 ChromaDB
        self._vector_store.add_chunks(kb_name, chunks)

        # 6. BM25 索引
        self._bm25_index.add_documents(kb_name, chunks)

        # 7. 更新元数据
        self._metadata_store.update_chunk_count(kb_name, doc_id, len(chunks))

        return IngestionResult(chunk_count=len(chunks), doc_id=doc_id, kb_name=kb_name, status="ok")

    def delete_document(self, kb_name: str, doc_id: str) -> None:
        self._vector_store.delete_document_chunks(kb_name, doc_id)
        self._bm25_index.delete_kb(kb_name)
        self._metadata_store.delete_document(doc_id)
        logger.info("已从知识库 '%s' 删除文档 %s", kb_name, doc_id)

    def delete_kb(self, kb_name: str) -> None:
        self._vector_store.delete_collection(kb_name)
        self._bm25_index.delete_kb(kb_name)
        self._metadata_store.delete_kb(kb_name)
        logger.info("已删除知识库 '%s'", kb_name)

    def _build_chunking_options(self, mode: ChunkingMode) -> ChunkingOptions:
        if mode == ChunkingMode.FIXED_SIZE:
            cfg = self._chunking_config.fixed_size
            return ChunkingOptions(mode=mode, chunk_size=cfg.chunk_size, overlap_size=cfg.overlap)
        elif mode == ChunkingMode.STRUCTURE_AWARE:
            cfg = self._chunking_config.structure_aware
            return ChunkingOptions(
                mode=mode, chunk_size=cfg.target_chars,
                target_chars=cfg.target_chars, min_chars=cfg.min_chars,
                max_chars=cfg.max_chars, overlap_size=cfg.overlap,
            )
        else:
            cfg = self._chunking_config.block_aware
            return ChunkingOptions(
                mode=mode, chunk_size=cfg.max_chars,
                overlap_size=cfg.overlap, max_chars=cfg.max_chars,
            )
