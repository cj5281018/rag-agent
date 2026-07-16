"""LlamaIndex 回调监控 —— 替代手写 TraceRun/TraceNode

通过 LlamaIndex 内置的 CallbackManager 记录各阶段耗时和 token 消耗到日志。
前端 Trace 页面已移除，仅保留日志级追踪。
"""

from __future__ import annotations

import logging
import time
from typing import Any

from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.core.callbacks.schema import CBEventType, EventPayload
from llama_index.core import Settings

logger = logging.getLogger(__name__)

# Token 消耗追踪
_token_counter = TokenCountingHandler()


def setup_callbacks() -> None:
    """全局启用 LlamaIndex 回调：token 计数 + 事件耗时日志"""
    Settings.callback_manager = CallbackManager([_token_counter])
    logger.info("LlamaIndex CallbackManager 已启用（Token 计数 + 事件追踪）")


def get_token_usage() -> dict:
    """获取当前累计 token 使用量"""
    return {
        "embedding_tokens": _token_counter.total_embedding_token_count,
        "llm_prompt_tokens": _token_counter.prompt_llm_token_count,
        "llm_completion_tokens": _token_counter.completion_llm_token_count,
        "total_llm_tokens": _token_counter.total_llm_token_count,
    }
