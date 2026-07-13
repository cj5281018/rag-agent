"""分块策略的单元测试"""

import pytest

from app.core.chunking.base import ChunkingMode, ChunkingOptions, ChunkingStrategyFactory
from app.core.chunking.fixed_size import FixedSizeTextChunker
from app.core.chunking.structure_aware import StructureAwareTextChunker
from app.models.chunk import (
    BlockType, CodeBlock, HeadingBlock, ListBlock, ParagraphBlock, TableBlock,
)
from app.core.chunking.block_aware import (
    BlockAwareChunkerDispatcher, BlockChunkConfig, ChunkContext, HeadingHandler,
    ParagraphChunker, TableChunker, CodeChunker, ListChunker, ChunkPacker,
)


class TestFixedSizeChunker:
    """固定大小分块器测试"""

    def setup_method(self):
        self.chunker = FixedSizeTextChunker()

    def test_basic_split(self):
        """测试基本分割功能（基于分句边界）"""
        # SentenceSplitter 基于分句边界切分，而非字符级硬切
        text = "This is a sentence. " * 100  # 100 个句子，约 1900 字符
        options = ChunkingOptions(chunk_size=200, overlap_size=20)
        chunks = self.chunker.chunk(text, options)
        assert len(chunks) >= 3  # 应拆分出至少 3 块
        for c in chunks:
            assert len(c.content) > 0

    def test_empty_text(self):
        """测试空文本"""
        assert self.chunker.chunk("", ChunkingOptions()) == []
        assert self.chunker.chunk("   ", ChunkingOptions()) == []

    def test_short_text(self):
        """测试短文本"""
        text = "Hello, world!"
        options = ChunkingOptions(chunk_size=512, overlap_size=64)
        chunks = self.chunker.chunk(text, options)
        assert len(chunks) == 1
        assert chunks[0].content == text

    def test_cjk_boundary(self):
        """测试 CJK 边界处理"""
        text = "你好世界！这是一个测试。" * 50
        options = ChunkingOptions(chunk_size=50, overlap_size=10)
        chunks = self.chunker.chunk(text, options)
        assert len(chunks) > 1
        # 不应在 CJK 字符中间断开
        for c in chunks:
            assert c.content.strip(), "块不应为空"


class TestStructureAwareChunker:
    """结构感知分块器测试"""

    def setup_method(self):
        self.chunker = StructureAwareTextChunker()

    def test_heading_preservation(self):
        """测试标题保留"""
        md = "# 标题\n\n一些内容。\n\n## 子标题\n\n更多内容。"
        options = ChunkingOptions(target_chars=200, min_chars=50, max_chars=500)
        chunks = self.chunker.chunk(md, options)
        assert len(chunks) >= 1
        assert "# 标题" in chunks[0].content or "## 子标题" in chunks[0].content

    def test_code_fence_atomic(self):
        """测试代码围栏的原子性"""
        md = "文本\n\n```python\nprint('hello')\n```\n\n更多文本。"
        options = ChunkingOptions(target_chars=200, min_chars=50, max_chars=500)
        chunks = self.chunker.chunk(md, options)
        code_found = any("```python" in c.content for c in chunks)
        assert code_found, "代码围栏应被完整保留"


class TestBlockAwareChunking:
    """Block-Aware 分块测试"""

    def setup_method(self):
        config = BlockChunkConfig(max_chars=200, overlap_chars=20, rows_per_chunk=5)
        self.dispatcher = BlockAwareChunkerDispatcher(config)

    def test_paragraph_only(self):
        """测试纯段落"""
        blocks = [ParagraphBlock(text="Hello " * 500)]
        chunks = self.dispatcher.dispatch(blocks)
        assert len(chunks) >= 1
        for c in chunks:
            assert len(c.content) > 0

    def test_mixed_blocks(self):
        """测试混合块类型"""
        blocks = [
            HeadingBlock(level=1, text="标题"),
            ParagraphBlock(text="一些段落内容。"),
            CodeBlock(language="python", code="print('hello')"),
            TableBlock(headers=["名称", "年龄"], rows=[["张三", "30"], ["李四", "25"]]),
            ListBlock(items=["项目 1", "项目 2", "项目 3"]),
        ]
        chunks = self.dispatcher.dispatch(blocks)
        assert len(chunks) >= 1

        # 检查所有块类型都有体现
        types_found = {c.block_type for c in chunks}
        assert "CODE" in types_found or "TABLE" in types_found or "LIST" in types_found

    def test_heading_context(self):
        """测试标题上下文传递"""
        blocks = [
            HeadingBlock(level=1, text="第1章"),
            ParagraphBlock(text="关于第1章的一些文本。"),
            HeadingBlock(level=2, text="第1.1节"),
            ParagraphBlock(text="详细内容。"),
        ]
        chunks = self.dispatcher.dispatch(blocks)
        # 后面的块应该有大纲路径上下文
        if len(chunks) > 1:
            assert any(c.outline_path for c in chunks), "应设置大纲路径"


class TestHeadingHandler:
    """标题处理器测试"""

    def test_path_evolution(self):
        """测试大纲路径演化"""
        handler = HeadingHandler()

        handler.update(HeadingBlock(level=1, text="A"))
        assert handler.path == ["A"]

        handler.update(HeadingBlock(level=2, text="B"))
        assert handler.path == ["A", "B"]

        handler.update(HeadingBlock(level=1, text="C"))
        assert handler.path == ["C"], "应截断到级别 1"

    def test_section_context(self):
        """测试章节上下文"""
        handler = HeadingHandler()
        handler.update(HeadingBlock(level=1, text="安装"))
        handler.update(HeadingBlock(level=2, text="快速开始"))
        assert "安装" in handler.section_context()
        assert "快速开始" in handler.section_context()


class TestTableChunker:
    """表格分块器测试"""

    def setup_method(self):
        config = BlockChunkConfig(max_chars=500, rows_per_chunk=3)
        self.chunker = TableChunker(config)

    def test_table_split(self):
        """测试表格拆分"""
        block = TableBlock(
            headers=["名称", "值"],
            rows=[[f"行{i}", str(i)] for i in range(10)],
        )
        ctx = ChunkContext()
        chunks = self.chunker.chunk(block, ctx)
        assert len(chunks) >= 3  # 10行 / 3个每块 = 4块

    def test_embedding_text_format(self):
        """测试嵌入文本格式"""
        block = TableBlock(
            headers=["名称", "年龄"],
            rows=[["张三", "30"]],
        )
        ctx = ChunkContext()
        chunks = self.chunker.chunk(block, ctx)
        assert len(chunks) == 1
        assert "名称" in chunks[0].embedding_text or "年龄" in chunks[0].embedding_text
