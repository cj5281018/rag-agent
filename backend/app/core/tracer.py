"""RAG 链路追踪服务 —— 对应 Java 的 RagTraceRecordService + RagTraceQueryService

每次 RAG 对话自动记录: TraceRun（对话级别）→ TraceNode（各阶段耗时/状态）
存储: storage/traces/YYYY-MM-DD/{traceId}.json
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class TraceNode:
    """追踪节点 — 管线的一个阶段（对应 Java 的 RagTraceNodeDO）"""

    node_id: str = ""                    # 节点唯一 ID
    trace_id: str = ""                   # 所属 run 的 traceId
    parent_node_id: str = ""             # 父节点 ID（树形结构）
    depth: int = 0                       # 深度（从 root 开始）
    node_type: str = ""                  # "rewrite" / "retrieve" / "llm" / "intent"
    node_name: str = ""                  # "查询改写" / "向量检索" 等
    class_name: str = ""                 # 调用模块
    method_name: str = ""                # 调用方法
    status: str = "running"              # "running" / "success" / "error"
    error_message: str = ""              # 错误信息
    duration_ms: float = 0               # 耗时（毫秒）
    start_time: float = 0                # 开始时间戳
    end_time: float = 0                  # 结束时间戳
    extra_data: dict | None = None       # 扩展数据（如检索 chunk 数）


@dataclass
class TraceRun:
    """一次对话的完整追踪（对应 Java 的 RagTraceRunDO）"""

    trace_id: str = ""                   # 全局追踪 ID
    trace_name: str = ""                 # 追踪名称（如 "rag-stream-chat"）
    entry_method: str = ""               # 入口方法（如 "StreamChatPipeline.execute"）
    conversation_id: str = ""            # 关联会话 ID
    task_id: str = ""                    # 关联任务 ID
    user_id: str = ""                    # 用户 ID
    question: str = ""                   # 用户问题
    kb_names: list[str] = field(default_factory=list)
    status: str = "running"              # "running" / "success" / "error"
    error_message: str = ""              # 错误信息
    duration_ms: float = 0               # 总耗时（毫秒）
    start_time: float = 0                # 开始时间戳
    end_time: float = 0                  # 结束时间戳
    created_at: str = ""                 # ISO 创建时间
    nodes: list[TraceNode] = field(default_factory=list)
    extra_data: dict | None = None       # 扩展数据


class TraceManager:
    """RAG 链路追踪管理器（对应 Java 的 RagTraceRecordService + RagTraceQueryService）

    使用方式:
        trace_id = tracer.start_run(question="年假几天?", trace_name="rag-chat")
        node_id = tracer.start_node(trace_id, "查询改写", "rewrite", class_name="QueryRewriteService")
        # ... 执行阶段 ...
        tracer.end_node(trace_id, node_id, "success", extra_data={"result": "..."})
        tracer.end_run(trace_id, "success")
    """

    def __init__(self, persist_dir: str = "./storage/traces"):
        self._persist_dir = persist_dir
        self._runs: dict[str, TraceRun] = {}
        self._load()

    # ── Run 级别 API ─────────────────────────────

    def start_run(
        self,
        question: str = "",
        kb_names: list[str] | None = None,
        conversation_id: str = "",
        user_id: str = "default",
        trace_name: str = "rag-stream-chat",
        entry_method: str = "StreamChatPipeline.execute",
    ) -> str:
        """创建一次追踪运行"""
        trace_id = str(uuid.uuid4())
        now = time.time()
        run = TraceRun(
            trace_id=trace_id,
            trace_name=trace_name,
            entry_method=entry_method,
            conversation_id=conversation_id,
            user_id=user_id,
            question=question[:200],
            kb_names=kb_names or [],
            start_time=now,
            created_at=datetime.now().isoformat(),
        )
        self._runs[trace_id] = run
        return trace_id

    def end_run(self, trace_id: str, status: str = "success",
                error_message: str = "", extra_data: dict | None = None) -> None:
        """结束一次追踪运行"""
        run = self._runs.get(trace_id)
        if not run:
            return
        run.status = status
        run.end_time = time.time()
        run.duration_ms = round((run.end_time - run.start_time) * 1000, 2)
        if error_message:
            run.error_message = error_message[:500]
        if extra_data:
            run.extra_data = extra_data
        # 保存到文件
        self._save_run_file(run)

    def error_run(self, trace_id: str, error: str) -> None:
        """记录运行出错（快捷方法）"""
        self.end_run(trace_id, "error", error_message=error)

    # ── Node 级别 API ─────────────────────────────

    def start_node(
        self,
        trace_id: str,
        node_name: str,
        node_type: str,
        parent_node_id: str = "",
        class_name: str = "",
        method_name: str = "",
    ) -> str:
        """记录一个阶段开始"""
        run = self._runs.get(trace_id)
        if not run:
            return ""

        node_id = str(uuid.uuid4())[:12]
        depth = len([n for n in run.nodes if not n.parent_node_id]) + 1 if not parent_node_id else 0
        node = TraceNode(
            node_id=node_id,
            trace_id=trace_id,
            parent_node_id=parent_node_id,
            depth=depth,
            node_type=node_type,
            node_name=node_name,
            class_name=class_name,
            method_name=method_name,
            status="running",
            start_time=time.time(),
        )
        run.nodes.append(node)
        return node_id

    def end_node(
        self,
        trace_id: str,
        node_id: str,
        status: str = "success",
        error_message: str = "",
        extra_data: dict | None = None,
    ) -> None:
        """记录一个阶段结束"""
        run = self._runs.get(trace_id)
        if not run:
            return
        for node in run.nodes:
            if node.node_id == node_id:
                node.status = status
                node.end_time = time.time()
                node.duration_ms = round((node.end_time - node.start_time) * 1000, 2)
                if error_message:
                    node.error_message = error_message[:200]
                if extra_data:
                    node.extra_data = extra_data
                break

    # ── 查询 API ─────────────────────────────────

    def get_run(self, trace_id: str) -> dict | None:
        """获取单次运行的详情（含所有节点）"""
        run = self._runs.get(trace_id)
        if not run:
            return None
        return self._run_to_dict(run, include_nodes=True)

    def get_nodes(self, trace_id: str) -> list[dict]:
        """获取某次运行的所有节点"""
        run = self._runs.get(trace_id)
        if not run:
            return []
        return [self._node_to_dict(n) for n in run.nodes]

    def list_runs(
        self,
        page: int = 1,
        size: int = 10,
        trace_name: str = "",
        conversation_id: str = "",
        status: str = "",
    ) -> dict:
        """分页列出运行记录"""
        all_runs = sorted(
            self._runs.values(),
            key=lambda r: r.start_time or 0,
            reverse=True,
        )

        # 筛选
        if trace_name:
            all_runs = [r for r in all_runs if trace_name in r.trace_name]
        if conversation_id:
            all_runs = [r for r in all_runs if r.conversation_id == conversation_id]
        if status:
            all_runs = [r for r in all_runs if r.status == status]

        total = len(all_runs)
        start = (page - 1) * size
        records = [self._run_to_dict(r) for r in all_runs[start:start + size]]

        return {
            "records": records,
            "total": total,
            "size": size,
            "current": page,
            "pages": max(1, (total + size - 1) // size),
        }

    # ── 序列化 ───────────────────────────────────

    @staticmethod
    def _node_to_dict(node: TraceNode) -> dict:
        return {
            "nodeId": node.node_id,
            "traceId": node.trace_id,
            "parentNodeId": node.parent_node_id,
            "depth": node.depth,
            "nodeType": node.node_type,
            "nodeName": node.node_name,
            "className": node.class_name,
            "methodName": node.method_name,
            "status": node.status,
            "errorMessage": node.error_message,
            "durationMs": node.duration_ms,
            "startTime": datetime.fromtimestamp(node.start_time).isoformat() if node.start_time else None,
            "endTime": datetime.fromtimestamp(node.end_time).isoformat() if node.end_time else None,
            "extraData": json.dumps(node.extra_data, ensure_ascii=False) if node.extra_data else None,
        }

    @staticmethod
    def _run_to_dict(run: TraceRun, include_nodes: bool = False) -> dict:
        """将 TraceRun 序列化为 API 响应格式"""
        result: dict = {
            "traceId": run.trace_id,
            "traceName": run.trace_name,
            "entryMethod": run.entry_method,
            "conversationId": run.conversation_id,
            "taskId": run.task_id,
            "userId": run.user_id,
            "question": run.question,
            "kbNames": run.kb_names,
            "status": run.status,
            "errorMessage": run.error_message,
            "durationMs": run.duration_ms,
            "startTime": datetime.fromtimestamp(run.start_time).isoformat() if run.start_time else None,
            "endTime": datetime.fromtimestamp(run.end_time).isoformat() if run.end_time else None,
            "createdAt": run.created_at,
            "nodeCount": len(run.nodes),
            "extraData": json.dumps(run.extra_data, ensure_ascii=False) if run.extra_data else None,
        }
        if include_nodes:
            result["nodes"] = [TraceManager._node_to_dict(n) for n in run.nodes]
        return result

    # ── 持久化 ───────────────────────────────────
    # 目录: storage/traces/YYYY-MM-DD/{traceId}.json

    def _file_path(self, run: TraceRun) -> str:
        date = (run.created_at or datetime.now().isoformat())[:10]
        dp = os.path.join(self._persist_dir, date)
        os.makedirs(dp, exist_ok=True)
        return os.path.join(dp, f"{run.trace_id}.json")

    def _save_run_file(self, run: TraceRun) -> None:
        """保存单条追踪到独立文件"""
        try:
            data = self._run_to_dict(run, include_nodes=True)
            with open(self._file_path(run), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            # 清理每个日期目录最多 100 条
            date_dir = os.path.dirname(self._file_path(run))
            self._cleanup_dir(date_dir, 100)
        except Exception as e:
            logger.warning("持久化追踪 %s 失败: %s", run.trace_id, e)

    @staticmethod
    def _cleanup_dir(dir_path: str, max_files: int) -> None:
        try:
            files = sorted(
                [f for f in os.listdir(dir_path) if f.endswith(".json")],
                reverse=True,
            )
            for old in files[max_files:]:
                os.remove(os.path.join(dir_path, old))
        except Exception:
            pass

    def _load(self) -> None:
        """加载最近的追踪数据（最多 200 条）"""
        if not os.path.exists(self._persist_dir):
            return
        try:
            all_files = []
            for date_dir in sorted(os.listdir(self._persist_dir), reverse=True):
                dp = os.path.join(self._persist_dir, date_dir)
                if not os.path.isdir(dp):
                    continue
                for fname in sorted(os.listdir(dp), reverse=True):
                    if fname.endswith(".json"):
                        all_files.append(os.path.join(dp, fname))
                        if len(all_files) >= 200:
                            break
                if len(all_files) >= 200:
                    break

            count = 0
            for fpath in all_files[:200]:
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    tid = data.get("traceId", "")
                    if not tid:
                        continue
                    run = TraceRun(
                        trace_id=tid,
                        trace_name=data.get("traceName", ""),
                        entry_method=data.get("entryMethod", ""),
                        conversation_id=data.get("conversationId", ""),
                        task_id=data.get("taskId", ""),
                        user_id=data.get("userId", ""),
                        question=data.get("question", ""),
                        kb_names=data.get("kbNames", []),
                        status=data.get("status", ""),
                        error_message=data.get("errorMessage", ""),
                        duration_ms=data.get("durationMs", 0),
                        start_time=datetime.fromisoformat(data["startTime"]).timestamp() if data.get("startTime") else 0,
                        end_time=datetime.fromisoformat(data["endTime"]).timestamp() if data.get("endTime") else 0,
                        created_at=data.get("createdAt", ""),
                        nodes=[
                            TraceNode(
                                node_id=n.get("nodeId", ""),
                                trace_id=tid,
                                parent_node_id=n.get("parentNodeId", ""),
                                depth=n.get("depth", 0),
                                node_type=n.get("nodeType", ""),
                                node_name=n.get("nodeName", ""),
                                class_name=n.get("className", ""),
                                method_name=n.get("methodName", ""),
                                status=n.get("status", ""),
                                error_message=n.get("errorMessage", ""),
                                duration_ms=n.get("durationMs", 0),
                                start_time=datetime.fromisoformat(n["startTime"]).timestamp() if n.get("startTime") else 0,
                                end_time=datetime.fromisoformat(n["endTime"]).timestamp() if n.get("endTime") else 0,
                                extra_data=json.loads(n["extraData"]) if n.get("extraData") else None,
                            )
                            for n in data.get("nodes", [])
                        ],
                        extra_data=json.loads(data["extraData"]) if data.get("extraData") else None,
                    )
                    self._runs[tid] = run
                    count += 1
                except Exception:
                    pass

            logger.info("已加载 %d 条追踪记录", count)
        except Exception as e:
            logger.warning("加载追踪数据失败: %s", e)
            self._runs = {}
