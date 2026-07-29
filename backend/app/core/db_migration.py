"""ChromaDB + JSON → Milvus + SQLite 数据迁移脚本

功能：
  一次性工具，将旧版 ChromaDB 中的向量数据和 JSON 元数据
  迁移到新的存储架构（Milvus Lite + SQLite）。

用法（在 backend 目录下运行）:
    python -m app.core.db_migration

处理内容：
  1. 元数据：从 JSON（store.json 或 knowledge_bases.json + documents/）
     迁移到 SQLite（storage/metadata/metadata.db）
  2. 向量数据：从 ChromaDB（storage/chroma/）
     迁移到 Milvus Lite（storage/milvus/milvus.db）
     包括稠密向量 + BM25 Function Schema 创建 + 索引建立

注意事项：
  - 迁移后旧数据不会被删除，确认新系统运行正常后可手动清理
  - Milvus 集合命名与 production 代码保持一致（前缀 kb_）
  - ChromaDB 返回的 numpy embedding 会自动转为 Python list
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

# 将项目根目录加入 sys.path，确保能导入 app.* 模块
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("db_migration")

# 尝试导入 pymilvus，若未安装则跳过向量迁移
MILVUS_AVAILABLE = False
try:
    from pymilvus import MilvusClient, DataType, Function, FunctionType
    MILVUS_AVAILABLE = True
except ImportError:
    logger.warning("pymilvus 未安装，跳过向量迁移")


def migrate_metadata(json_path: str, sqlite_path: str) -> None:
    """将 JSON 元数据迁移到 SQLite

    支持两种旧格式（按优先级尝试）:
      1. store.json 格式:
         {"knowledge_bases": {"kb1": {...}, ...}, "documents": {"id1": {...}, ...}}
      2. knowledge_bases.json + documents/ 目录格式:
         storage/metadata/knowledge_bases.json  → KB 列表
         storage/metadata/documents/{kb_name}.json  → 每个 KB 的文档列表

    Args:
        json_path: 旧 store.json 文件路径（如果存在优先使用）
        sqlite_path: 目标 SQLite 数据库文件路径
    """
    from app.core.metadata import SQLiteMetadataStore

    store = SQLiteMetadataStore(sqlite_path)

    def _migrate_store_json(fp: str) -> bool:
        """尝试从 store.json 格式迁移"""
        if not os.path.exists(fp):
            return False
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        kbs = data.get("knowledge_bases", {})
        for kb_name, kb_info in kbs.items():
            try:
                store.create_kb(kb_name=kb_name, description=kb_info.get("description", ""), owner=kb_info.get("owner", ""))
            except ValueError:
                pass  # 已存在则跳过
        docs = data.get("documents", {})
        for doc_id, doc_info in docs.items():
            try:
                new_id = store.add_document(kb_name=doc_info.get("kb_name", ""), file_path=doc_info.get("file_path", ""),
                                            original_name=doc_info.get("original_name", ""), content_hash=doc_info.get("content_hash", ""))
                store.update_chunk_count(doc_info.get("kb_name", ""), new_id, doc_info.get("chunk_count", 0))
            except Exception as e:
                logger.warning("迁移文档 %s 失败: %s", doc_id, e)
        logger.info("从 store.json 迁移: %d 个知识库, %d 个文档", len(kbs), len(docs))
        return True

    def _migrate_kb_json(dir_path: str) -> bool:
        """尝试从 knowledge_bases.json + documents/ 格式迁移"""
        kb_file = os.path.join(dir_path, "knowledge_bases.json")
        if not os.path.exists(kb_file):
            return False
        with open(kb_file, "r", encoding="utf-8") as f:
            kbs = json.load(f)
        docs_dir = os.path.join(dir_path, "documents")
        for kb_name, kb_info in kbs.items():
            try:
                store.create_kb(kb_name=kb_name, description=kb_info.get("description", ""), owner=kb_info.get("owner", ""))
            except ValueError:
                pass
            # 尝试读取对应 KB 的文档文件
            doc_file = os.path.join(docs_dir, f"{kb_name}.json") if os.path.isdir(docs_dir) else None
            if doc_file and os.path.exists(doc_file):
                with open(doc_file, "r", encoding="utf-8") as f:
                    docs_data = json.load(f)
                # 支持 dict(doc_id→doc) 和 list[doc] 两种格式
                docs_items = docs_data.items() if isinstance(docs_data, dict) else [(d.get("doc_id", ""), d) for d in (docs_data if isinstance(docs_data, list) else [])]
                for doc_id, doc in docs_items:
                    try:
                        _ = store.add_document(kb_name=kb_name, file_path=doc.get("file_path", ""),
                                               original_name=doc.get("original_name", ""),
                                               content_hash=doc.get("content_hash", ""))
                    except Exception as e:
                        logger.warning("迁移文档 %s 失败: %s", doc_id, e)
        logger.info("从 knowledge_bases.json 迁移: %d 个知识库", len(kbs))
        return True

    # 按优先级尝试两种格式
    if not _migrate_store_json(json_path):
        metadata_dir = os.path.dirname(json_path) if json_path else "storage/metadata"
        if not _migrate_kb_json(metadata_dir):
            logger.info("未找到元数据文件，跳过元数据迁移")


def create_bm25_schema(dim: int):
    """创建 Milvus 集合的 Schema（含 BM25 Function）

    与 vector_store.py 中的 Schema 保持一致，确保迁移后的集合命名和结构
    与 production 代码完全兼容。

    Args:
        dim: 嵌入向量维度（BGE-M3 = 1024）

    Returns:
        MilvusClient Schema 对象
    """
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, max_length=64, is_primary=True)
    schema.add_field("content", DataType.VARCHAR, max_length=8192, enable_analyzer=True)
    schema.add_field("embedding_text", DataType.VARCHAR, max_length=8192)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("kb_name", DataType.VARCHAR, max_length=256)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
    schema.add_field("block_type", DataType.VARCHAR, max_length=32)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("section_context", DataType.VARCHAR, max_length=1024)
    schema.add_field("enabled", DataType.BOOL, default_value=True)
    # 句子窗口字段（Phase 2）
    schema.add_field("prev_window", DataType.VARCHAR, max_length=8192)
    schema.add_field("next_window", DataType.VARCHAR, max_length=8192)
    # 文档元数据字段（Phase 3）
    schema.add_field("doc_title", DataType.VARCHAR, max_length=512)
    schema.add_field("doc_authors", DataType.VARCHAR, max_length=512)
    schema.add_field("doc_year", DataType.VARCHAR, max_length=16)

    # BM25 Function: 自动将 content 文本转为 sparse_embedding 稀疏向量
    fn = Function(
        name="bm25_fn",
        function_type=FunctionType.BM25,
        input_field_names=["content"],
        output_field_names=["sparse_embedding"],
    )
    schema.add_function(fn)
    return schema


def migrate_chromadb_to_milvus(
    chroma_persist_dir: str,
    milvus_uri: str,
    collection_prefix: str,
    embedding_dim: int = 1024,
) -> None:
    """将 ChromaDB 中的向量数据迁移到 Milvus

    逐集合读取 ChromaDB 数据（ID、文本、嵌入向量、元数据），
    在 Milvus 中创建同名集合并插入数据，最后建立向量和 BM25 索引。

    注意事项:
      - ChromaDB 返回的 embeddings 是 numpy.ndarray，需要转为 Python list
      - sparse_embedding 由 BM25 Function 自动生成，不需要提供
      - 迁移前会检查 Milvus 中是否已有同名集合，避免重复迁移

    Args:
        chroma_persist_dir: ChromaDB 数据目录
        milvus_uri: Milvus Lite 数据文件路径
        collection_prefix: 集合名称前缀（默认 kb_）
        embedding_dim: 嵌入向量维度
    """
    if not MILVUS_AVAILABLE:
        logger.error("pymilvus 未安装，无法迁移向量数据")
        return

    try:
        import chromadb
    except ImportError:
        logger.error("chromadb 未安装，无法读取旧数据")
        return

    os.makedirs(os.path.dirname(milvus_uri), exist_ok=True)

    chroma_sqlite = os.path.join(chroma_persist_dir, "chroma.sqlite3")
    if not os.path.exists(chroma_sqlite):
        logger.info("ChromaDB 数据不存在: %s，跳过向量迁移", chroma_sqlite)
        return

    logger.info("正在从 ChromaDB 迁移向量数据: %s → Milvus", chroma_persist_dir)

    client = MilvusClient(milvus_uri)
    chroma_client = chromadb.PersistentClient(path=chroma_persist_dir)
    collections = chroma_client.list_collections()

    if not collections:
        logger.info("ChromaDB 中没有集合，跳过")
        return

    total_chunks = 0
    for chroma_collection in collections:
        coll_name = chroma_collection.name
        # 只迁移带前缀的集合（如 kb_xxx）
        if not coll_name.startswith(collection_prefix):
            continue

        kb_name = coll_name[len(collection_prefix):]

        try:
            # 读取 ChromaDB 集合中的所有数据
            # 注意：ChromaDB 的 get() 返回的 embeddings 是 numpy.ndarray！
            all_data = chroma_collection.get(include=["documents", "metadatas", "embeddings"])
            ids = all_data.get("ids", []) or []
            docs = all_data.get("documents", []) or []
            metas = all_data.get("metadatas", []) or []
            embs_raw = all_data.get("embeddings")
            embs = embs_raw if embs_raw is not None else []

            if not ids:
                logger.info("集合 '%s' 为空，跳过", coll_name)
                continue

            # 创建 Milvus 集合
            milvus_name = f"{collection_prefix}{kb_name}"
            if client.has_collection(milvus_name):
                logger.info("Milvus 集合 '%s' 已存在，跳过", milvus_name)
                continue

            schema = create_bm25_schema(embedding_dim)
            client.create_collection(milvus_name, schema=schema)

            # 构建实体数据
            # 注意：sparse_embedding 由 BM25 Function 自动生成，不需要提供
            entities = []
            for i in range(len(ids)):
                meta = metas[i] if i < len(metas) else {}
                emb_raw = embs[i] if i < len(embs) else None
                if emb_raw is not None:
                    # numpy.ndarray → Python list 转换
                    emb = emb_raw.tolist() if hasattr(emb_raw, "tolist") else list(emb_raw)
                else:
                    emb = [0.0] * embedding_dim

                entities.append({
                    "chunk_id": ids[i],
                    "content": docs[i] if i < len(docs) else "",
                    "embedding_text": meta.get("section_context", "") or docs[i] if i < len(docs) else "",
                    "embedding": emb,
                    "kb_name": meta.get("kb_name", kb_name),
                    "doc_id": meta.get("doc_id", ""),
                    "block_type": meta.get("block_type", ""),
                    "chunk_index": meta.get("chunk_index", 0),
                    "section_context": meta.get("section_context", ""),
                    "enabled": meta.get("enabled", True),
                    # 句子窗口字段（旧数据为空字符串）
                    "prev_window": "",
                    "next_window": "",
                    # 文档元数据字段（旧数据为空字符串）
                    "doc_title": "",
                    "doc_authors": "",
                    "doc_year": "",
                })

            # 批量插入
            client.insert(milvus_name, entities)

            # 创建向量索引和 BM25 索引
            index_p = MilvusClient.prepare_index_params()
            index_p.add_index("embedding", index_type="IVF_FLAT", metric_type="IP", params={"nlist": 128})
            index_p.add_index("sparse_embedding", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
            client.create_index(milvus_name, index_p)

            total_chunks += len(ids)
            logger.info("已迁移集合 '%s': %d 个分块", milvus_name, len(ids))

        except Exception as e:
            logger.error("迁移集合 '%s' 失败: %s", coll_name, e)

    client.close()
    logger.info("向量迁移完成: 共迁移 %d 个分块", total_chunks)


def main():
    """主入口：解析配置并按顺序执行元数据 + 向量迁移"""
    backend_dir = Path(__file__).resolve().parents[2]
    os.chdir(backend_dir)

    config_path = backend_dir / "config.yaml"
    if not config_path.exists():
        logger.error("config.yaml 不存在，请确认运行目录")
        return

    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 读取配置（兼容新旧两种格式）
    chroma_dir = "storage/chroma"  # ChromaDB 数据始终在 storage/chroma
    milvus_cfg = cfg.get("milvus", {})
    milvus_uri = milvus_cfg.get("uri", "storage/milvus/milvus.db")
    collection_prefix = milvus_cfg.get("collection_prefix", "kb_")

    json_metadata = Path("storage/metadata/store.json")
    sqlite_metadata = "storage/metadata/metadata.db"

    print("=" * 60)
    print("数据迁移工具: ChromaDB + JSON → Milvus + SQLite")
    print("=" * 60)
    print()

    print("[1/2] 迁移元数据: JSON → SQLite")
    migrate_metadata(str(json_metadata), sqlite_metadata)
    print()

    print("[2/2] 迁移向量数据: ChromaDB → Milvus")
    migrate_chromadb_to_milvus(
        chroma_persist_dir=chroma_dir,
        milvus_uri=milvus_uri,
        collection_prefix=collection_prefix,
        embedding_dim=cfg.get("embedding", {}).get("dimension", 1024),
    )
    print()

    print("=" * 60)
    print("迁移完成！")
    print("=" * 60)
    print()
    print("新数据位置:")
    print(f"  Milvus:  {milvus_uri}")
    print(f"  SQLite:  {sqlite_metadata}")
    print()
    print("旧数据已保留，可在确认运行正常后删除:")
    print(f"  ChromaDB: {chroma_dir}/")
    print(f"  JSON:     {json_metadata}")
    print(f"  BM25:     storage/bm25/")


if __name__ == "__main__":
    main()
