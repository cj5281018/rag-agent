"""SQLite 元数据存储 —— 替代 JSON-based MetadataStore

功能：
  - 存储知识库和文档的结构化元数据（原来存储在 JSON 文件中）
  - 提供线程安全的读写操作，支持事务
  - 与旧版 MetadataStore 保持 API 兼容，方便替换

数据表：
  - knowledge_bases：知识库基本信息（名称、描述、文档数、分块数等）
  - documents：文档信息（所属知识库、文件路径、内容哈希、分块数等）
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import uuid
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


class SQLiteMetadataStore:
    """基于 SQLite 的知识库和文档元数据存储

    使用 WAL 模式支持并发读，threading.Lock 保证写入串行化。
    数据文件位于：storage/metadata/metadata.db
    """

    def __init__(self, db_path: str = "./storage/metadata/metadata.db"):
        """初始化 SQLite 元数据存储

        Args:
            db_path: SQLite 数据库文件路径，默认 storage/metadata/metadata.db
        """
        self._db_path = db_path
        self._lock = threading.Lock()  # 写操作锁，防止并发写入导致数据不一致
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    # ── 数据库初始化 ──────────────────────────

    def _get_conn(self) -> sqlite3.Connection:
        """获取 SQLite 连接（每次调用创建新连接，避免线程间共享）"""
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row  # 让查询结果支持按列名访问
        conn.execute("PRAGMA journal_mode=WAL")     # WAL 模式：读不阻塞写
        conn.execute("PRAGMA foreign_keys=ON")      # 开启外键约束
        return conn

    def _init_db(self) -> None:
        """初始化数据库表结构（幂等，重复调用安全）"""
        with self._get_conn() as conn:
            conn.executescript("""
                -- 知识库主表
                CREATE TABLE IF NOT EXISTS knowledge_bases (
                    name TEXT PRIMARY KEY,              -- 知识库名称（唯一标识）
                    description TEXT DEFAULT '',        -- 描述
                    owner TEXT DEFAULT '',              -- 负责人
                    document_count INTEGER DEFAULT 0,   -- 文档数量
                    chunk_count INTEGER DEFAULT 0,      -- 分块数量
                    created_at TEXT NOT NULL,            -- 创建时间
                    updated_at TEXT NOT NULL             -- 更新时间
                );

                -- 文档表
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,             -- 文档 ID（UUID）
                    kb_name TEXT NOT NULL,                -- 所属知识库
                    file_path TEXT NOT NULL,              -- 文件路径
                    original_name TEXT NOT NULL,          -- 原始文件名
                    file_size INTEGER DEFAULT 0,          -- 文件大小（字节）
                    content_hash TEXT DEFAULT '',         -- 内容哈希（用于去重）
                    chunk_count INTEGER DEFAULT 0,        -- 包含的分块数
                    created_at TEXT NOT NULL,             -- 创建时间
                    FOREIGN KEY (kb_name) REFERENCES knowledge_bases(name) ON DELETE CASCADE
                );

                -- 索引
                CREATE INDEX IF NOT EXISTS idx_documents_kb ON documents(kb_name);
                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);
            """)
        logger.info("SQLiteMetadataStore 已初始化: %s", self._db_path)

    # ── 辅助方法 ──────────────────────────────

    def _row_to_dict(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        """将 sqlite3.Row 转为普通 dict，方便 JSON 序列化"""
        if row is None:
            return None
        return dict(row)

    def _rows_to_list(self, rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
        """将多个 sqlite3.Row 转为 dict 列表"""
        return [dict(r) for r in rows]

    # ── 知识库 CRUD ──────────────────────────

    def create_kb(self, kb_name: str, description: str = "", owner: str = "") -> dict:
        """创建知识库

        Args:
            kb_name: 知识库名称（必须唯一）
            description: 描述
            owner: 负责人

        Returns:
            创建后的知识库信息 dict

        Raises:
            ValueError: 知识库已存在时抛出
        """
        with self._lock, self._get_conn() as conn:
            # 检查是否已存在
            existing = conn.execute(
                "SELECT name FROM knowledge_bases WHERE name = ?", (kb_name,)
            ).fetchone()
            if existing:
                raise ValueError(f"知识库 '{kb_name}' 已存在")

            now = datetime.now().isoformat()
            conn.execute(
                """INSERT INTO knowledge_bases (name, description, owner, document_count, chunk_count, created_at, updated_at)
                   VALUES (?, ?, ?, 0, 0, ?, ?)""",
                (kb_name, description, owner, now, now),
            )
            return {
                "name": kb_name, "description": description, "owner": owner,
                "collection": f"kb_{kb_name}", "document_count": 0, "chunk_count": 0,
                "created_at": now, "updated_at": now,
            }

    def update_kb(self, kb_name: str, **kwargs: Any) -> dict | None:
        """更新知识库属性（目前支持更新 description 和 owner）

        Args:
            kb_name: 知识库名称
            **kwargs: 要更新的字段（仅允许 description, owner）

        Returns:
            更新后的知识库信息，或 None 表示不存在
        """
        allowed = {"description", "owner"}
        updates = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
        if not updates:
            return self.get_kb(kb_name)

        with self._lock, self._get_conn() as conn:
            sets = ", ".join(f"{k} = ?" for k in updates)
            values = list(updates.values()) + [datetime.now().isoformat(), kb_name]
            conn.execute(
                f"UPDATE knowledge_bases SET {sets}, updated_at = ? WHERE name = ?",
                values,
            )
            row = conn.execute(
                "SELECT * FROM knowledge_bases WHERE name = ?", (kb_name,)
            ).fetchone()
            return self._row_to_dict(row)

    def get_kb(self, kb_name: str) -> dict | None:
        """查询单个知识库信息"""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM knowledge_bases WHERE name = ?", (kb_name,)
            ).fetchone()
            return self._row_to_dict(row)

    def list_kbs(self) -> list[dict]:
        """列出所有知识库（按创建时间倒序）"""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_bases ORDER BY created_at DESC"
            ).fetchall()
            return self._rows_to_list(rows)

    def delete_kb(self, kb_name: str) -> None:
        """删除知识库及其下的所有文档（级联删除由外键 ON DELETE CASCADE 保证）"""
        with self._lock, self._get_conn() as conn:
            conn.execute("DELETE FROM documents WHERE kb_name = ?", (kb_name,))
            conn.execute("DELETE FROM knowledge_bases WHERE name = ?", (kb_name,))

    # ── 文档 CRUD ────────────────────────────

    def add_document(
        self, kb_name: str, file_path: str, original_name: str,
        content_hash: str = "",
    ) -> str:
        """添加文档记录

        Args:
            kb_name: 所属知识库
            file_path: 文件在磁盘上的路径
            original_name: 原始上传文件名
            content_hash: 文件内容哈希（用于 MD5 去重）

        Returns:
            新生成的 doc_id (UUID)
        """
        doc_id = str(uuid.uuid4())
        file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0

        with self._lock, self._get_conn() as conn:
            now = datetime.now().isoformat()
            conn.execute(
                """INSERT INTO documents (doc_id, kb_name, file_path, original_name, file_size, content_hash, chunk_count, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, 0, ?)""",
                (doc_id, kb_name, file_path, original_name, file_size, content_hash, now),
            )
            # 同步更新知识库的文档计数
            conn.execute(
                "UPDATE knowledge_bases SET document_count = document_count + 1, updated_at = ? WHERE name = ?",
                (now, kb_name),
            )
        return doc_id

    def update_chunk_count(self, kb_name: str, doc_id: str, count: int) -> None:
        """更新文档的分块数，并同步累加到知识库的总分块数"""
        with self._lock, self._get_conn() as conn:
            now = datetime.now().isoformat()
            conn.execute(
                "UPDATE documents SET chunk_count = ? WHERE doc_id = ?",
                (count, doc_id),
            )
            conn.execute(
                "UPDATE knowledge_bases SET chunk_count = chunk_count + ?, updated_at = ? WHERE name = ?",
                (count, now, kb_name),
            )

    def get_document_by_id(self, doc_id: str) -> dict | None:
        """按文档 ID 查询"""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return self._row_to_dict(row)

    def get_documents(self, kb_name: str) -> list[dict]:
        """查询指定知识库的所有文档（按创建时间倒序）"""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE kb_name = ? ORDER BY created_at DESC",
                (kb_name,),
            ).fetchall()
            return self._rows_to_list(rows)

    def find_document_by_hash(self, kb_name: str, content_hash: str) -> dict | None:
        """按内容哈希查找文档（用于上传去重）"""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE kb_name = ? AND content_hash = ?",
                (kb_name, content_hash),
            ).fetchone()
            return self._row_to_dict(row)

    def delete_document(self, doc_id: str) -> None:
        """删除文档记录，同时减少知识库的文档计数"""
        with self._lock, self._get_conn() as conn:
            row = conn.execute(
                "SELECT kb_name FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if row:
                kb_name = row["kb_name"]
                conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                conn.execute(
                    """UPDATE knowledge_bases
                       SET document_count = MAX(0, document_count - 1), updated_at = ?
                       WHERE name = ?""",
                    (datetime.now().isoformat(), kb_name),
                )

    # ── 其他 ──────────────────────────────────

    def close(self) -> None:
        """显式关闭数据库连接（使用上下文管理器时自动关闭，通常不需要调用）"""
        pass
