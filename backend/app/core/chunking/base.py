"""分块策略基类"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.models.chunk import ChunkingMode, ChunkingOptions, VectorChunk


class ChunkingStrategy(ABC):
    """分块策略接口

    每个策略实现 chunk(text, config) → list[VectorChunk]
    """

    @abstractmethod
    def get_mode(self) -> ChunkingMode:
        """返回模式标识"""
        ...

    @abstractmethod
    def chunk(self, text: str, options: ChunkingOptions) -> list[VectorChunk]:
        """将文本分块为 VectorChunk 列表"""
        ...


class ChunkingStrategyFactory:
    """分块策略工厂

    自动注册策略，通过模式映射到具体的策略实例
    """

    def __init__(self):
        self._strategies: dict[str, ChunkingStrategy] = {}

    def register(self, strategy: ChunkingStrategy) -> None:
        """注册分块策略"""
        self._strategies[strategy.get_mode().value] = strategy

    def get(self, mode: ChunkingMode | str) -> ChunkingStrategy | None:
        """获取指定模式的分块策略"""
        key = mode.value if isinstance(mode, ChunkingMode) else mode
        return self._strategies.get(key)

