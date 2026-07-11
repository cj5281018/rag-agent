"""分块策略基类 —— 对应 Java 的 ChunkingStrategy + ChunkingStrategyFactory

Java 来源:
    - core/chunk/ChunkingStrategy.java
    - core/chunk/ChunkingStrategyFactory.java
    - core/chunk/ChunkingMode.java（枚举）
    - core/chunk/ChunkingOptions.java
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.models.chunk import ChunkingMode, ChunkingOptions, VectorChunk


class ChunkingStrategy(ABC):
    """分块策略接口 —— 对应 Java 的 ChunkingStrategy

    每个策略实现 chunk(text, config) → list[VectorChunk]
    """

    @abstractmethod
    def get_mode(self) -> ChunkingMode:
        """返回模式标识（对应 Java 的 getType()）"""
        ...

    @abstractmethod
    def chunk(self, text: str, options: ChunkingOptions) -> list[VectorChunk]:
        """将文本分块为 VectorChunk 列表（对应 Java 的 chunk(text, config)）"""
        ...


class ChunkingStrategyFactory:
    """分块策略工厂 —— 对应 Java 的 ChunkingStrategyFactory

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

    def require(self, mode: ChunkingMode | str) -> ChunkingStrategy:
        """获取指定模式的分块策略，不存在则抛出异常"""
        strategy = self.get(mode)
        if strategy is None:
            raise ValueError(f"未注册分块策略: {mode}")
        return strategy

    def list_modes(self) -> list[str]:
        """列出所有已注册的策略模式"""
        return list(self._strategies.keys())
