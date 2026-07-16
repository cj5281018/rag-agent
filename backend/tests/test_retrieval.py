"""检索引擎组件的单元测试"""

import pytest

from app.core.retrieval.engine import RetrievalEngine
from app.models.schemas import RetrievedChunk


class TestRetrievalEngine:
    """检索引擎后处理测试（RRF融合 + 去重 + 截断）"""

    def setup_method(self):
        # 最小化构造引擎以测试后处理方法（核心依赖都不需要）
        self.engine = RetrievalEngine.__new__(RetrievalEngine)
        self.engine._rrf_k = 60
        self.engine._candidate_limit = 10
        self.engine._top_k = 5

    def test_deduplicate(self):
        """测试去重：同 ID 保留高分"""
        chunks = [
            RetrievedChunk(id="1", text="文档 1", score=0.9),
            RetrievedChunk(id="1", text="文档 1 dup", score=0.7),
            RetrievedChunk(id="2", text="文档 2", score=0.8),
        ]
        result = self.engine._deduplicate(chunks)
        assert len(result) == 2
        ids = {c.id for c in result}
        assert "1" in ids
        assert "2" in ids
        # 高分保留
        chunk1 = [c for c in result if c.id == "1"][0]
        assert chunk1.score == 0.9

    def test_deduplicate_no_id_fallback_to_hash(self):
        """测试去重：无 ID 时用 text hash"""
        chunks = [
            RetrievedChunk(id="", text="文档 A", score=0.9),
            RetrievedChunk(id="", text="文档 A", score=0.7),
        ]
        result = self.engine._deduplicate(chunks)
        assert len(result) == 1

    def test_rrf_fusion_single_channel_pass_through(self):
        """测试单通道 RRF 融合"""
        chunks = [
            RetrievedChunk(id="1", text="文档 1", score=0.9),
            RetrievedChunk(id="2", text="文档 2", score=0.8),
        ]
        fused = self.engine._rrf_fusion(chunks, [chunks])
        assert len(fused) == 2
        # RRF 分数应被替换
        assert fused[0].score != 0.9

    def test_rrf_fusion_multi_channel(self):
        """测试多通道 RRF 融合"""
        chunks_a = [
            RetrievedChunk(id="1", text="文档 A1", score=0.9),
            RetrievedChunk(id="2", text="文档 A2", score=0.8),
        ]
        chunks_b = [
            RetrievedChunk(id="2", text="文档 B2", score=0.7),
            RetrievedChunk(id="3", text="文档 B3", score=0.6),
        ]

        all_chunks = [
            RetrievedChunk(id="1", text="文档 A1", score=0.9),
            RetrievedChunk(id="2", text="文档 A2", score=0.8),
            RetrievedChunk(id="2", text="文档 B2", score=0.7),
            RetrievedChunk(id="3", text="文档 B3", score=0.6),
        ]
        fused = self.engine._rrf_fusion(all_chunks, [chunks_a, chunks_b])

        found = {c.id: c.score for c in fused}
        assert "1" in found
        assert "2" in found, "在两个通道中的块应出现"
        assert "3" in found
        # 块 2 在两个通道中都有排名 → 最高 RRF 分数
        assert found["2"] > found.get("1", 0) or found["2"] > found.get("3", 0)

    def test_format_context(self):
        """测试上下文格式化"""
        chunks = [
            RetrievedChunk(id="1", text="文档 1 内容", score=0.9, kb_name="测试库"),
            RetrievedChunk(id="2", text="文档 2 内容", score=0.8, kb_name="测试库"),
        ]
        ctx = self.engine._format_context(chunks)
        assert "来源 1" in ctx
        assert "知识库: 测试库" in ctx
        assert "文档 1 内容" in ctx
        assert "来源 2" in ctx
