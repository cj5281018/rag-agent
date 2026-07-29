"""核心数据模型"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ==================== 块类型 ====================


class BlockType(str, Enum):
    """文档块类型枚举"""
    PARAGRAPH = "PARAGRAPH"    # 段落
    HEADING = "HEADING"        # 标题
    TABLE = "TABLE"            # 表格
    CODE = "CODE"              # 代码
    LIST = "LIST"              # 列表
    IMAGE = "IMAGE"            # 图片
    DOCUMENT = "DOCUMENT"      # 整份文档


class ChunkingMode(str, Enum):
    """分块模式枚举"""
    FIXED_SIZE = "fixed_size"               # 固定大小分块
    STRUCTURE_AWARE = "structure_aware"      # 结构感知分块
    BLOCK_AWARE = "block_aware"             # Block-Aware 智能分块
    SEMANTIC_RECURSIVE = "semantic_recursive"  # 语义递归分块（默认策略）


@dataclass
class Provenance:
    """来源信息，记录文件来源和位置"""
    source: str = ""                                                     # 来源描述
    page: int | None = None                                              # 页码
    bbox: tuple[float, float, float, float] | None = None                # 边界框 (x1, y1, x2, y2)


@dataclass
class AssetRef:
    """外部资源引用，如图片等"""
    asset_id: str = ""                                                   # 资源 ID
    mime_type: str = ""                                                  # MIME 类型
    url: str = ""                                                        # 资源 URL
    description: str = ""                                                # 描述


@dataclass
class Block:
    """基础块"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))           # 唯一 ID
    block_type: BlockType = BlockType.PARAGRAPH                          # 块类型
    provenance: Provenance | None = None                                 # 来源信息
    metadata: dict[str, Any] = field(default_factory=dict)               # 元数据


@dataclass
class ParagraphBlock(Block):
    """段落块"""
    text: str = ""

    def __post_init__(self):
        self.block_type = BlockType.PARAGRAPH


@dataclass
class HeadingBlock(Block):
    """标题块"""
    level: int = 1          # 标题级别 (1-6)
    text: str = ""

    def __post_init__(self):
        self.block_type = BlockType.HEADING


@dataclass
class TableBlock(Block):
    """表格块"""
    headers: list[str] = field(default_factory=list)                     # 表头
    rows: list[list[str]] = field(default_factory=list)                  # 行数据
    caption_text: str | None = None                                      # 表格标题

    def __post_init__(self):
        self.block_type = BlockType.TABLE


@dataclass
class CodeBlock(Block):
    """代码块"""
    language: str = ""       # 编程语言
    code: str = ""           # 代码内容

    def __post_init__(self):
        self.block_type = BlockType.CODE


@dataclass
class ListBlock(Block):
    """列表块"""
    items: list[str] = field(default_factory=list)                      # 列表项
    ordered: bool = False                                                # 是否有序列表

    def __post_init__(self):
        self.block_type = BlockType.LIST


@dataclass
class ImageBlock(Block):
    """图片块"""
    asset_ref: AssetRef | None = None                                    # 图片资源引用
    caption: str = ""                                                    # 图片说明

    def __post_init__(self):
        self.block_type = BlockType.IMAGE


@dataclass
class ParsedDocument:
    """解析后的文档"""
    title: str = ""                                                      # 文档标题
    blocks: list[Block] = field(default_factory=list)                    # 块列表
    metadata: dict[str, Any] = field(default_factory=dict)              # 文档元数据
    fallback_text: str = ""                                              # 块为空时的原始文本


# ==================== 分块类型 ====================


@dataclass
class ChunkingOptions:
    """分块选项"""
    mode: ChunkingMode = ChunkingMode.STRUCTURE_AWARE                     # 分块模式
    chunk_size: int = 512                                                # 块大小（固定模式）
    overlap_size: int = 64                                               # 重叠大小
    target_chars: int = 1400                                             # 目标字符数（结构感知模式）
    min_chars: int = 600                                                 # 最小字符数
    max_chars: int = 1800                                                # 最大字符数

    def to_config_map(self) -> dict[str, int]:
        """转为配置字典"""
        return {
            "chunkSize": self.chunk_size,
            "overlapSize": self.overlap_size,
            "targetChars": self.target_chars,
            "minChars": self.min_chars,
            "maxChars": self.max_chars,
        }


@dataclass
class VectorChunk:
    """向量块，准备嵌入的单个文本块"""
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))      # 块 ID
    index: int = 0                                                        # 块序号
    content: str = ""                                                     # 原始内容
    embedding_text: str | None = None                                     # 用于嵌入的文本（可能经过处理）
    block_type: str = "PARAGRAPH"                                        # 块类型
    source_block_ids: list[str] = field(default_factory=list)             # 来源块 ID 列表
    section_context: str | None = None                                   # 所在章节上下文
    outline_path: list[str] = field(default_factory=list)                 # 文档大纲路径
    embedding: list[float] | None = None                                  # 向量嵌入
    kb_name: str = ""                                                    # 所属知识库名称
    doc_id: str = ""                                                     # 所属文档 ID
    metadata: dict[str, Any] = field(default_factory=dict)               # 元数据
    # ── 句子窗口检索字段 ──
    prev_window: str = ""                                                 # 前 N 句/段文本（检索后用于替换）
    next_window: str = ""                                                 # 后 N 句/段文本（检索后用于替换）
    # ── Section 关联检索字段（语义递归分块用） ──
    section_id: str = ""                                                  # 所属章节名称（如"方法"、"实验"）
    chunk_order: int = 0                                                  # 在章节内部的序号（从 0 开始）
    # ── 文档级元数据字段（结构化过滤用） ──
    doc_title: str = ""                                                   # 文档标题
    doc_authors: str = ""                                                 # 文档作者（逗号分隔）
    doc_year: str = ""                                                    # 文档年份
