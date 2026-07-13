import { useEffect, useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { ArrowLeft, CheckCircle, XCircle, Loader2, Clock, Code } from "lucide-react";
import { getTraceDetail, TraceDetail, TraceNode } from "../../api/traces";

const typeColors: Record<string, string> = {
  memory: "bg-purple-500", rewrite: "bg-blue-500", intent: "bg-indigo-500",
  retrieve: "bg-cyan-500", keyword: "bg-teal-500", fusion: "bg-yellow-500",
  rerank: "bg-orange-500", llm: "bg-green-500", error: "bg-red-500",
};

function formatMs(ms?: number) {
  if (!ms && ms !== 0) return "--";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

export default function TraceDetailPage() {
  const { runId } = useParams<{ runId: string }>();
  const navigate = useNavigate();
  const [detail, setDetail] = useState<TraceDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [activeNode, setActiveNode] = useState<TraceNode | null>(null);

  useEffect(() => {
    if (!runId) return;
    setLoading(true);
    getTraceDetail(runId)
      .then(setDetail)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [runId]);

  if (loading) return (
    <div className="flex items-center justify-center h-full">
      <Loader2 size={20} className="animate-spin text-blue-500" />
    </div>
  );

  if (!detail) return (
    <div className="flex flex-col items-center justify-center h-full text-gray-400">
      <p>追踪记录不存在</p>
      <button onClick={() => navigate("/admin/traces")} className="text-blue-500 mt-2 text-sm">返回列表</button>
    </div>
  );

  const nodes = detail.nodes || [];
  const maxDuration = Math.max(...nodes.map((n) => n.durationMs || 0), 1);
  const successCount = nodes.filter((n) => n.status === "success").length;
  const failCount = nodes.filter((n) => n.status === "error").length;

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center gap-4 px-6 py-3 border-b border-gray-200 bg-white">
        <button onClick={() => navigate("/admin/traces")} className="p-1.5 rounded-lg hover:bg-gray-100 text-gray-500">
          <ArrowLeft size={20} />
        </button>
        <div className="flex-1 min-w-0">
          <h2 className="font-semibold text-gray-800 truncate">{detail.question || detail.traceName || "链路详情"}</h2>
          <div className="flex items-center gap-3 text-xs text-gray-500 mt-0.5">
            <Clock size={12} /> {detail.startTime ? new Date(detail.startTime).toLocaleString() : "--"}
            {detail.kbNames?.length ? <span>KB: {detail.kbNames.join(", ")}</span> : null}
          </div>
        </div>
        <div className="text-right flex-shrink-0">
          <div className="text-lg font-bold text-gray-800">{formatMs(detail.durationMs)}</div>
          <div className="text-xs text-gray-500">总耗时</div>
        </div>
      </div>

      {/* Metadata info grid */}
      <div className="grid grid-cols-4 gap-px bg-gray-200 text-xs">
        <div className="bg-gray-50 px-4 py-2">
          <span className="text-gray-400">Trace ID</span>
          <p className="font-mono text-gray-700 mt-0.5 truncate">{detail.traceId}</p>
        </div>
        <div className="bg-gray-50 px-4 py-2">
          <span className="text-gray-400">Trace Name</span>
          <p className="text-gray-700 mt-0.5">{detail.traceName || "--"}</p>
        </div>
        <div className="bg-gray-50 px-4 py-2">
          <span className="text-gray-400">会话ID / TaskID</span>
          <p className="font-mono text-gray-700 mt-0.5 truncate">{detail.conversationId || detail.taskId || "--"}</p>
        </div>
        <div className="bg-gray-50 px-4 py-2">
          <span className="text-gray-400">用户名</span>
          <p className="text-gray-700 mt-0.5">{detail.userId || "default"}</p>
        </div>
      </div>

      {/* Stats bar */}
      <div className="flex items-center gap-6 px-6 py-2 border-b border-gray-100 bg-gray-50 text-xs text-gray-500">
        <span>节点: {nodes.length}</span>
        {successCount > 0 && <span className="text-green-600">{successCount} 成功</span>}
        {failCount > 0 && <span className="text-red-500">{failCount} 失败</span>}
        {detail.status === "error" && detail.errorMessage && (
          <span className="text-red-500 truncate">错误: {detail.errorMessage.slice(0, 60)}</span>
        )}
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-6">
        <div className="max-w-3xl mx-auto space-y-6">
          {/* Waterfall */}
          {nodes.length > 0 && (
            <div className="bg-white border border-gray-200 rounded-lg p-6">
              <h3 className="font-semibold text-gray-800 mb-4">执行时间线</h3>
              <div className="space-y-3">
                {nodes.map((node) => {
                  const width = Math.max(((node.durationMs || 0) / maxDuration) * 100, 2);
                  const isActive = activeNode?.nodeId === node.nodeId;
                  const isError = node.status === "error";
                  return (
                    <div
                      key={node.nodeId}
                      onClick={() => setActiveNode(isActive ? null : node)}
                      className={`flex items-center gap-3 cursor-pointer rounded px-2 py-1 transition-colors ${
                        isActive ? "bg-blue-50 ring-1 ring-blue-200" : "hover:bg-gray-50"
                      }`}
                    >
                      <div className="w-24 text-xs text-gray-700 flex-shrink-0 text-right">{node.nodeName}</div>
                      <div className="flex-shrink-0">
                        {node.status === "success" ? <CheckCircle size={12} className="text-green-500" />
                          : isError ? <XCircle size={12} className="text-red-500" />
                          : <Loader2 size={12} className="animate-spin text-blue-500" />}
                      </div>
                      <div className="flex-1 h-5 bg-gray-100 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full ${typeColors[node.nodeType || ""] || "bg-gray-400"} ${isError ? "!bg-red-500" : ""}`}
                          style={{ width: `${width}%` }}
                        />
                      </div>
                      <div className="w-14 text-xs text-gray-500 text-right flex-shrink-0 font-mono">
                        {formatMs(node.durationMs)}
                      </div>
                    </div>
                  );
                })}
              </div>
              {/* Legend */}
              <div className="flex flex-wrap gap-2 mt-4 pt-3 border-t border-gray-100">
                {Object.entries(typeColors).map(([t, c]) => (
                  <span key={t} className="text-xs text-gray-400 flex items-center gap-1">
                    <span className={`w-2 h-2 rounded-full ${c}`} /> {t}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Node detail card */}
          {activeNode && (
            <div className="bg-white border border-blue-200 rounded-lg p-4">
              <h4 className="font-medium text-gray-800 text-sm mb-2">节点详情</h4>
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div><span className="text-gray-400">名称:</span> {activeNode.nodeName}</div>
                <div><span className="text-gray-400">类型:</span> {activeNode.nodeType}</div>
                <div><span className="text-gray-400">耗时:</span> {formatMs(activeNode.durationMs)}</div>
                <div><span className="text-gray-400">状态:</span> {activeNode.status}</div>
                {activeNode.className && <div className="col-span-2"><span className="text-gray-400">模块:</span> {activeNode.className}.{activeNode.methodName}</div>}
                {activeNode.errorMessage && (
                  <div className="col-span-2 p-2 bg-red-50 rounded text-red-600">{activeNode.errorMessage}</div>
                )}
                {activeNode.extraData && (
                  <div className="col-span-2"><span className="text-gray-400">扩展数据:</span> <code className="text-xs bg-gray-50 p-1 rounded">{activeNode.extraData}</code></div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
