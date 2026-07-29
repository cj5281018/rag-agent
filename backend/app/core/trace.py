"""Trace 数据模型与存储 —— 全链路可观测性

管线每完成一次 RAG 对话，生成一个 TraceRun（含多个 TraceNode），
按日期分目录持久化到 storage/traces/{date}/ 下。

数据模型与旧版 TraceRun/TraceNode JSON 兼容。
"""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── 数据模型 ─────────────────────────────────────────────


@dataclass
class TraceNode:
    """管线中的一个阶段节点"""
    node_id: str
    trace_id: str
    parent_node_id: str = ""
    depth: int = 1
    node_type: str = ""          # memory / rewrite / intent / retrieve / llm / vector / bm25 / dedup / rrf / rerank
    node_name: str = ""          # 中文标签
    status: str = "success"      # "success" / "error"
    error_message: str = ""
    duration_ms: float = 0.0
    start_time: str = ""         # ISO format
    end_time: str = ""
    extra_data: str | None = None  # JSON string with summary

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TraceRun:
    """一次完整 RAG 对话的追踪记录"""
    trace_id: str
    trace_name: str = "rag-stream-chat"
    entry_method: str = "StreamChatPipeline.execute"
    conversation_id: str = ""
    task_id: str = ""
    user_id: str = "default"
    question: str = ""
    kb_names: list[str] = field(default_factory=list)
    status: str = "success"       # "success" / "error"
    error_message: str = ""
    duration_ms: float = 0.0
    start_time: str = ""          # ISO format
    end_time: str = ""
    created_at: str = ""
    node_count: int = 0
    extra_data: str | None = None
    nodes: list[TraceNode] = field(default_factory=list)

    def to_dict(self) -> dict:
        result = asdict(self)
        result["traceId"] = result.pop("trace_id")
        result["traceName"] = result.pop("trace_name")
        result["entryMethod"] = result.pop("entry_method")
        result["conversationId"] = result.pop("conversation_id")
        result["taskId"] = result.pop("task_id")
        result["userId"] = result.pop("user_id")
        result["kbNames"] = result.pop("kb_names")
        result["errorMessage"] = result.pop("error_message")
        result["durationMs"] = result.pop("duration_ms")
        result["startTime"] = result.pop("start_time")
        result["endTime"] = result.pop("end_time")
        result["createdAt"] = result.pop("created_at")
        result["nodeCount"] = result.pop("node_count")
        result["extraData"] = result.pop("extra_data")
        # Rename node fields to camelCase
        result["nodes"] = []
        for node in self.nodes:
            nd = node.to_dict()
            nd["nodeId"] = nd.pop("node_id")
            nd["traceId"] = nd.pop("trace_id")
            nd["parentNodeId"] = nd.pop("parent_node_id")
            nd["nodeType"] = nd.pop("node_type")
            nd["nodeName"] = nd.pop("node_name")
            nd["errorMessage"] = nd.pop("error_message")
            nd["durationMs"] = nd.pop("duration_ms")
            nd["startTime"] = nd.pop("start_time")
            nd["endTime"] = nd.pop("end_time")
            nd["extraData"] = nd.pop("extra_data")
            # Keep className, methodName for compat
            nd["className"] = ""
            nd["methodName"] = ""
            result["nodes"].append(nd)
        return result


# ── 存储层 ───────────────────────────────────────────────


class TraceStore:
    """按日期分目录存储 trace JSON，支持列表查询和自动清理"""

    def __init__(self, persist_dir: str = "./storage/traces", max_days: int = 30):
        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._max_days = max_days
        logger.info("TraceStore: %s (max_days=%d)", self._persist_dir.resolve(), max_days)

    # ── 写入 ────────────────────────────────────

    def save(self, trace: TraceRun) -> str | None:
        """持久化一次 trace，按日期分目录"""
        try:
            now = datetime.now()
            date_dir = self._persist_dir / now.strftime("%Y-%m-%d")
            date_dir.mkdir(parents=True, exist_ok=True)

            file_path = date_dir / f"{trace.trace_id}.json"
            data = trace.to_dict()
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            logger.debug("Trace 已保存: %s", file_path)
            self._cleanup_old()
            return str(file_path)
        except Exception as e:
            logger.warning("Trace 保存失败: %s", e)
            return None

    # ── 读取 ────────────────────────────────────

    def list(
        self, date: str | None = None, limit: int = 50, offset: int = 0,
    ) -> tuple[list[dict], int]:
        """列出 trace 摘要（不含 nodes 详情），按时间倒序"""
        trace_files = self._collect_files(date)
        total = len(trace_files)

        summaries: list[dict] = []
        for fpath in trace_files[offset:offset + limit]:
            try:
                data = json.loads(fpath.read_text(encoding="utf-8"))
                # 不返回完整 nodes 节省带宽
                data.pop("nodes", None)
                summaries.append(data)
            except Exception as e:
                logger.warning("读取 trace 文件失败 %s: %s", fpath.name, e)

        return summaries, total

    def get(self, trace_id: str) -> dict | None:
        """获取单条 trace 完整数据（含 nodes）"""
        for date_dir in sorted(self._persist_dir.iterdir(), reverse=True):
            if not date_dir.is_dir():
                continue
            fpath = date_dir / f"{trace_id}.json"
            if fpath.exists():
                try:
                    return json.loads(fpath.read_text(encoding="utf-8"))
                except Exception as e:
                    logger.warning("读取 trace 文件失败 %s: %s", fpath.name, e)
                    return None
        return None

    # ── 辅助 ────────────────────────────────────

    def _collect_files(self, date: str | None = None) -> list[Path]:
        """收集 trace 文件按时间倒序"""
        files: list[Path] = []
        if date:
            date_dir = self._persist_dir / date
            if date_dir.is_dir():
                files = list(date_dir.glob("*.json"))
        else:
            for date_dir in sorted(self._persist_dir.iterdir(), reverse=True):
                if date_dir.is_dir():
                    files.extend(date_dir.glob("*.json"))
        # 按修改时间倒序
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return files

    def _cleanup_old(self) -> None:
        """清理超过 max_days 的旧 trace"""
        if self._max_days <= 0:
            return
        cutoff = datetime.now() - timedelta(days=self._max_days)
        for date_dir in self._persist_dir.iterdir():
            if not date_dir.is_dir():
                continue
            try:
                dir_date = datetime.strptime(date_dir.name, "%Y-%m-%d")
                if dir_date < cutoff:
                    shutil.rmtree(date_dir)
                    logger.info("已清理过期 trace: %s", date_dir.name)
            except ValueError:
                continue


# ── 工厂函数 ─────────────────────────────────────────────


def build_node(
    node_type: str,
    node_name: str,
    duration_ms: float,
    status: str = "success",
    error_message: str = "",
    extra_data: dict | None = None,
    depth: int = 1,
    parent_node_id: str = "",
) -> TraceNode:
    """快速构建 TraceNode"""
    now = datetime.now().isoformat()
    # 根据 duration 反推 start_time（以当前时间为 end）
    end_time = now
    start_time = (datetime.now() - timedelta(milliseconds=duration_ms)).isoformat() if duration_ms > 0 else now
    return TraceNode(
        node_id=str(uuid.uuid4())[:12],
        trace_id="",  # 由调用方填充
        parent_node_id=parent_node_id,
        depth=depth,
        node_type=node_type,
        node_name=node_name,
        status=status,
        error_message=error_message,
        duration_ms=round(duration_ms, 2),
        start_time=start_time,
        end_time=end_time,
        extra_data=json.dumps(extra_data, ensure_ascii=False) if extra_data else None,
    )
