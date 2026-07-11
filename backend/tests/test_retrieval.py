"""检索引擎组件的单元测试"""

import pytest

from app.core.retrieval.fusion import RRFFusion
from app.core.retrieval.channels import SearchChannelResult, SearchChannelType, SearchContext
from app.models.schemas import RetrievedChunk


class TestRRFFusion:
    """RRF 融合器测试"""

    def setup_method(self):
        self.fusion = RRFFusion(rrf_k=60, candidate_limit=10)

    def test_single_channel_pass_through(self):
        """测试单通道透传"""
        chunks = [
            RetrievedChunk(id="1", text="文档 1", score=0.9),
            RetrievedChunk(id="2", text="文档 2", score=0.8),
        ]
        results = [
            SearchChannelResult(
                channel_type=SearchChannelType.VECTOR,
                channel_name="向量",
                chunks=chunks,
            ),
        ]
        fused = self.fusion.fuse(chunks, results)
        assert len(fused) == 2

    def test_multi_channel_rrf(self):
        """测试多通道 RRF 融合"""
        chunks_a = [
            RetrievedChunk(id="1", text="文档 A1", score=0.9),
            RetrievedChunk(id="2", text="文档 A2", score=0.8),
        ]
        chunks_b = [
            RetrievedChunk(id="2", text="文档 B2", score=0.7),
            RetrievedChunk(id="3", text="文档 B3", score=0.6),
        ]

        results = [
            SearchChannelResult(channel_type=SearchChannelType.VECTOR, channel_name="V", chunks=chunks_a),
            SearchChannelResult(channel_type=SearchChannelType.KEYWORD, channel_name="K", chunks=chunks_b),
        ]

        all_chunks = chunks_a + chunks_b
        fused = self.fusion.fuse(all_chunks, results)

        # 块 2 在两个通道中都出现 → 最高 RRF 分数
        found = {c.id: c.score for c in fused}
        assert "2" in found, "在两个通道中的块应出现"
        assert "1" in found
        assert "3" in found

    def test_truncation(self):
        """测试截断功能"""
        chunks = [RetrievedChunk(id=str(i), text=f"文档 {i}", score=0.5) for i in range(20)]
        results = [
            SearchChannelResult(channel_type=SearchChannelType.VECTOR, channel_name="V", chunks=chunks),
        ]
        fused = self.fusion.fuse(chunks, results)
        assert len(fused) <= 10  # candidate_limit
