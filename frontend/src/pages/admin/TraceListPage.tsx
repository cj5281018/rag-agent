import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { CheckCircle, XCircle, Loader2, RefreshCw, ExternalLink } from "lucide-react";
import { getTraceRuns, TraceRun, TracePageResult } from "../../api/traces";

function formatMs(ms?: number) {
  if (!ms && ms !== 0) return "--";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function formatTime(iso?: string) {
  if (!iso) return "--";
  const d = new Date(iso);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function StatusBadge({ status }: { status?: string }) {
  const s = (status || "").toLowerCase();
  if (s === "success") return <span className="inline-flex items-center gap-1 text-green-600 text-xs font-medium"><CheckCircle size={12} /> 成功</span>;
  if (s === "error" || s === "failed") return <span className="inline-flex items-center gap-1 text-red-500 text-xs font-medium"><XCircle size={12} /> 失败</span>;
  return <span className="inline-flex items-center gap-1 text-blue-500 text-xs font-medium"><Loader2 size={12} className="animate-spin" /> 运行中</span>;
}

export default function TraceListPage() {
  const navigate = useNavigate();
  const [data, setData] = useState<TracePageResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [page, setPage] = useState(1);

  const fetchRuns = async (p: number) => {
    setLoading(true);
    setError("");
    try {
      const result = await getTraceRuns(p, 10);
      setData(result);
    } catch (e: any) {
      setError(e.message || "加载失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { fetchRuns(page); }, [page]);

  const runs = data?.records || [];

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between px-6 py-3 border-b border-gray-200 bg-white">
        <div>
          <h2 className="text-lg font-semibold text-gray-800">链路追踪</h2>
          <p className="text-xs text-gray-500">每次对话的执行耗时和阶段详情</p>
        </div>
        <button
          onClick={() => fetchRuns(page)}
          className="flex items-center gap-1 px-3 py-1.5 text-sm rounded-lg hover:bg-gray-100 text-gray-600"
        >
          <RefreshCw size={14} /> 刷新
        </button>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-6">
        {error && (
          <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-600">
            {error}
            <button onClick={() => fetchRuns(page)} className="ml-2 underline">重试</button>
          </div>
        )}

        {loading ? (
          <div className="flex items-center justify-center h-64">
            <Loader2 size={20} className="animate-spin text-blue-500" />
          </div>
        ) : runs.length === 0 ? (
          <div className="text-center py-16 text-gray-400">
            <p>暂无追踪记录</p>
            <p className="text-xs mt-1">在前台发送消息后自动记录</p>
          </div>
        ) : (
          <div className="bg-white border border-gray-200 rounded-lg overflow-hidden">
            <table className="w-full text-sm">
              <thead className="bg-gray-50 border-b">
                <tr>
                  <th className="text-left px-4 py-3 font-medium text-gray-500">Trace Name</th>
                  <th className="text-left px-4 py-3 font-medium text-gray-500" style={{width: 160}}>Trace Id</th>
                  <th className="text-left px-4 py-3 font-medium text-gray-500" style={{width: 160}}>会话ID / TaskID</th>
                  <th className="text-left px-4 py-3 font-medium text-gray-500" style={{width: 100}}>用户名</th>
                  <th className="text-right px-4 py-3 font-medium text-gray-500" style={{width: 80}}>耗时</th>
                  <th className="text-center px-4 py-3 font-medium text-gray-500" style={{width: 80}}>状态</th>
                  <th className="text-left px-4 py-3 font-medium text-gray-500" style={{width: 170}}>执行时间</th>
                  <th className="text-center px-4 py-3 font-medium text-gray-500" style={{width: 100}}>操作</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r, i) => (
                  <tr key={r.traceId} className={`border-b border-gray-50 hover:bg-gray-50/60 transition-colors ${i === runs.length - 1 ? "border-b-0" : ""}`}>
                    <td className="px-4 py-3 font-medium text-gray-800">
                      {r.traceName || r.traceId?.slice(0, 12)}
                    </td>
                    <td className="px-4 py-3 font-mono text-xs text-gray-500">
                      {r.traceId?.slice(0, 12)}...
                    </td>
                    <td className="px-4 py-3 text-gray-600 text-xs font-mono">
                      {r.conversationId || r.taskId || "--"}
                    </td>
                    <td className="px-4 py-3 text-gray-700">
                      {r.userId || "default"}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs text-gray-600">
                      {formatMs(r.durationMs)}
                    </td>
                    <td className="px-4 py-3 text-center">
                      <StatusBadge status={r.status} />
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500">
                      {formatTime(r.startTime || r.createdAt)}
                    </td>
                    <td className="px-4 py-3 text-center">
                      <button
                        onClick={() => navigate(`/admin/traces/${encodeURIComponent(r.traceId)}`)}
                        className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-blue-600 bg-blue-50 rounded-lg hover:bg-blue-100 transition-colors"
                      >
                        <ExternalLink size={13} />
                        查看链路
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Pagination */}
        {data && data.pages > 1 && (
          <div className="flex items-center justify-between mt-4 text-sm text-gray-500">
            <span>第 {data.current} / {data.pages} 页，共 {data.total} 条</span>
            <div className="flex gap-2">
              <button
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                disabled={page <= 1}
                className="px-3 py-1 border rounded disabled:opacity-30 hover:bg-gray-50"
              >上一页</button>
              <button
                onClick={() => setPage((p) => p + 1)}
                disabled={page >= data.pages}
                className="px-3 py-1 border rounded disabled:opacity-30 hover:bg-gray-50"
              >下一页</button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
