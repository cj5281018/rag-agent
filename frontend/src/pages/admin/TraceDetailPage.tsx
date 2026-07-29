import { useEffect, useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { ArrowLeft, Clock, Layers, AlertCircle } from "lucide-react";
import { fetchTraceDetail, TraceDetail, TraceNode } from "../../api/traces";

function formatTime(iso?: string) {
  if (!iso) return "--";
  const d = new Date(iso);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function formatMs(ms: number): string {
  if (ms < 1) return "<1ms";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(2)}s`;
  return `${(ms / 60000).toFixed(2)}m`;
}

const NODE_COLORS: Record<string, string> = {
  memory: "#10b981",
  rewrite: "#3b82f6",
  intent: "#8b5cf6",
  retrieve: "#f59e0b",
  vector: "#f59e0b",
  bm25: "#f59e0b",
  dedup: "#ec4899",
  rrf: "#ec4899",
  rerank: "#ef4444",
  llm: "#06b6d4",
  error: "#ef4444",
};

function parseExtraData(extraData: string | null): Record<string, any> {
  if (!extraData) return {};
  try {
    return JSON.parse(extraData);
  } catch {
    return {};
  }
}

export default function TraceDetailPage() {
  const { traceId } = useParams<{ traceId: string }>();
  const navigate = useNavigate();
  const [trace, setTrace] = useState<TraceDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!traceId) return;
    setLoading(true);
    fetchTraceDetail(traceId)
      .then(setTrace)
      .catch((e) => setError(e.message || "加载失败"))
      .finally(() => setLoading(false));
  }, [traceId]);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20 text-gray-400">
        <Clock size={20} className="animate-spin mr-2" /> 加载中...
      </div>
    );
  }

  if (error || !trace) {
    return (
      <div className="p-5">
        <div className="p-4 bg-red-50 border border-red-200 text-red-700 rounded-md text-sm">
          {error || "追踪记录不存在"}
        </div>
        <button onClick={() => navigate("/admin/traces")} className="mt-3 text-blue-600 hover:underline text-sm">
          ← 返回列表
        </button>
      </div>
    );
  }

  const maxDuration = Math.max(...trace.nodes.map((n) => n.durationMs), 1);
  const parentNodes = trace.nodes.filter((n) => !n.parentNodeId);
  const childNodes = trace.nodes.filter((n) => n.parentNodeId);

  return (
    <div className="h-full flex flex-col">
      {/* Header */}
      <div className="p-5 border-b border-gray-200">
        <button
          onClick={() => navigate("/admin/traces")}
          className="flex items-center gap-1 text-sm text-gray-500 hover:text-blue-600 mb-3 transition-colors"
        >
          <ArrowLeft size={16} /> 返回列表
        </button>
        <div className="flex items-start justify-between">
          <div className="flex-1 min-w-0">
            <h2 className="text-lg font-bold text-gray-800 truncate">
              {trace.question || "无问题"}
            </h2>
            <div className="flex flex-wrap items-center gap-3 mt-1.5 text-sm text-gray-500">
              <span className="flex items-center gap-1">
                <Clock size={14} /> {formatTime(trace.createdAt)}
              </span>
              <span className="flex items-center gap-1">
                <Layers size={14} /> {trace.nodeCount} 个阶段
              </span>
              {trace.kbNames && trace.kbNames.length > 0 && (
                <span className="flex items-center gap-1">
                  {trace.kbNames.map((kb) => (
                    <span key={kb} className="text-xs bg-blue-50 text-blue-600 px-1.5 py-0.5 rounded">
                      {kb}
                    </span>
                  ))}
                </span>
              )}
            </div>
          </div>
          <div className="text-right ml-4">
            <div className="text-2xl font-bold text-gray-800 font-mono">
              {formatMs(trace.durationMs)}
            </div>
            <div className={`text-xs ${trace.status === "success" ? "text-green-600" : "text-red-600"}`}>
              {trace.status === "success" ? "成功" : "失败"}
            </div>
          </div>
        </div>
        {trace.errorMessage && (
          <div className="mt-2 p-2 bg-red-50 text-red-600 text-sm rounded flex items-start gap-1">
            <AlertCircle size={14} className="mt-0.5 shrink-0" />
            {trace.errorMessage}
          </div>
        )}
      </div>

      {/* Waterfall Timeline */}
      <div className="flex-1 overflow-auto p-5">
        <h3 className="text-sm font-medium text-gray-500 mb-4 uppercase tracking-wide">阶段耗时瀑布图</h3>

        <div className="space-y-2">
          {parentNodes.map((node) => {
            const widthPct = Math.max((node.durationMs / maxDuration) * 100, 2);
            const color = NODE_COLORS[node.nodeType] || "#6b7280";
            const extra = parseExtraData(node.extraData);
            const nodeChildren = childNodes.filter((c) => c.parentNodeId === node.nodeId);

            return (
              <div key={node.nodeId}>
                <div className="flex items-center gap-3 group">
                  <div className="w-24 text-xs font-medium text-gray-600 shrink-0 text-right">
                    {node.nodeName}
                  </div>
                  <div className="flex-1 relative h-7">
                    <div
                      className="absolute inset-y-0 rounded-sm transition-all group-hover:opacity-80 flex items-center px-2"
                      style={{ width: `${widthPct}%`, backgroundColor: color, minWidth: "20px" }}
                    >
                      <span className="text-xs text-white font-mono font-medium truncate">
                        {formatMs(node.durationMs)}
                      </span>
                    </div>
                  </div>
                  <div className="w-32 text-xs text-gray-400 shrink-0">
                    {Object.entries(extra)
                      .filter(([k]) => k !== "error")
                      .map(([k, v]) => (
                        <span key={k} className="mr-1">{k}={typeof v === "string" ? v.slice(0, 30) : v}</span>
                      ))}
                  </div>
                </div>

                {/* Child nodes (retrieval sub-steps) */}
                {nodeChildren.length > 0 && (
                  <div className="ml-24 mt-1 space-y-1 border-l-2 border-gray-100 pl-4">
                    {nodeChildren.map((child) => {
                      const childWidthPct = Math.max((child.durationMs / maxDuration) * 100, 2);
                      const childColor = NODE_COLORS[child.nodeType] || "#9ca3af";
                      const childExtra = parseExtraData(child.extraData);

                      return (
                        <div key={child.nodeId} className="flex items-center gap-3 group">
                          <div className="w-20 text-xs text-gray-500 shrink-0 text-right">
                            {child.nodeName}
                          </div>
                          <div className="flex-1 relative h-5">
                            <div
                              className="absolute inset-y-0 rounded-sm transition-all group-hover:opacity-80 flex items-center px-2"
                              style={{ width: `${childWidthPct}%`, backgroundColor: childColor, minWidth: "16px" }}
                            >
                              <span className="text-[10px] text-white font-mono">
                                {formatMs(child.durationMs)}
                              </span>
                            </div>
                          </div>
                          <div className="w-32 text-[10px] text-gray-400 shrink-0">
                            {Object.entries(childExtra).map(([k, v]) => (
                              <span key={k} className="mr-1">{k}={v}</span>
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Legend */}
        <div className="mt-8 p-3 bg-gray-50 rounded-md">
          <h4 className="text-xs font-medium text-gray-500 mb-2">图例</h4>
          <div className="flex flex-wrap gap-3">
            {Object.entries({
              memory: "加载记忆",
              rewrite: "查询改写",
              intent: "意图路由",
              retrieve: "多通道检索",
              vector: "向量检索",
              bm25: "BM25 检索",
              dedup: "去重",
              rrf: "RRF 融合",
              rerank: "Cross-Encoder 精排",
              llm: "LLM 生成",
            }).map(([type, label]) => (
              <div key={type} className="flex items-center gap-1.5 text-xs text-gray-600">
                <div className="w-3 h-3 rounded-sm" style={{ backgroundColor: NODE_COLORS[type] || "#6b7280" }} />
                {label}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
