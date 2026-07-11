import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { CheckCircle, XCircle, Loader2, RefreshCw } from "lucide-react";
import { getTraceRuns, TraceRun, TracePageResult } from "../../api/traces";

function formatMs(ms?: number) {
  if (!ms && ms !== 0) return "--";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function formatTime(iso?: string) {
  if (!iso) return "--";
  return new Date(iso).toLocaleString();
}

function StatusBadge({ status }: { status?: string }) {
  const s = (status || "").toLowerCase();
  if (s === "success") return <span className="inline-flex items-center gap-1 text-green-600 text-xs"><CheckCircle size={12} /> 成功</span>;
  if (s === "error" || s === "failed") return <span className="inline-flex items-center gap-1 text-red-500 text-xs"><XCircle size={12} /> 失败</span>;
  return <span className="inline-flex items-center gap-1 text-blue-500 text-xs"><Loader2 size={12} className="animate-spin" /> 运行中</span>;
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
  const successCount = runs.filter((r) => (r.status || "").toLowerCase() === "success").length;
  const failCount = runs.filter((r) => (r.status || "").toLowerCase() === "error").length;
  const runningCount = runs.filter((r) => (r.status || "").toLowerCase() === "running").length;
  const successRate = runs.length ? `${Math.round((successCount / runs.length) * 100)}%` : "--";
  const avgDuration = runs.filter((r) => r.durationMs).reduce((s, r) => s + (r.durationMs || 0), 0) / (runs.length || 1);

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center justify-between px-6 py-3 border-b border-gray-200 bg-white">
        <div>
          <h2 className="text-lg font-semibold text-gray-800">链路追踪</h2>
          <p className="text-xs text-gray-500">每次对话的执行耗时和阶段详情</p>
        </div>
        <button onClick={() => fetchRuns(page)} className="flex items-center gap-1 px-3 py-1.5 text-sm rounded-lg hover:bg-gray-100 text-gray-600">
          <RefreshCw size={14} /> 刷新
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-6">
        {error && (
          <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-600">
            {error}
            <button onClick={() => fetchRuns(page)} className="ml-2 underline">重试</button>
          </div>
        )}

        {/* Stat cards */}
        {runs.length > 0 && (
          <div className="grid grid-cols-4 gap-3 mb-6">
            <div className="bg-white border border-gray-200 rounded-lg p-3 text-center">
              <div className="text-xl font-bold text-gray-800">{successCount} / {failCount} / {runningCount}</div>
              <div className="text-xs text-gray-500 mt-1">成功 / 失败 / 运行中</div>
            </div>
            <div className="bg-white border border-gray-200 rounded-lg p-3 text-center">
              <div className="text-xl font-bold text-cyan-600">{successRate}</div>
              <div className="text-xs text-gray-500 mt-1">成功率</div>
            </div>
            <div className="bg-white border border-gray-200 rounded-lg p-3 text-center">
              <div className="text-xl font-bold text-indigo-600">{formatMs(avgDuration)}</div>
              <div className="text-xs text-gray-500 mt-1">平均耗时</div>
            </div>
            <div className="bg-white border border-gray-200 rounded-lg p-3 text-center">
              <div className="text-xl font-bold text-gray-800">{runs.filter((r) => (r.nodeCount || 0) > 0).length}</div>
              <div className="text-xs text-gray-500 mt-1">已记录节点</div>
            </div>
          </div>
        )}

        {/* Table */}
        {loading ? (
          <div className="flex items-center justify-center h-40">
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
                  <th className="text-left px-4 py-2 font-medium text-gray-500">问题</th>
                  <th className="text-left px-4 py-2 font-medium text-gray-500 w-16">状态</th>
                  <th className="text-right px-4 py-2 font-medium text-gray-500 w-20">耗时</th>
                  <th className="text-right px-4 py-2 font-medium text-gray-500 w-16">节点</th>
                  <th className="text-right px-4 py-2 font-medium text-gray-500 w-40">时间</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr
                    key={r.traceId}
                    onClick={() => navigate(`/admin/traces/${encodeURIComponent(r.traceId)}`)}
                    className="border-b border-gray-50 hover:bg-blue-50 cursor-pointer transition-colors"
                  >
                    <td className="px-4 py-2.5 max-w-xs truncate">{r.question || r.traceName || r.traceId?.slice(0, 12)}</td>
                    <td className="px-4 py-2.5"><StatusBadge status={r.status} /></td>
                    <td className="px-4 py-2.5 text-right font-mono text-xs text-gray-600">{formatMs(r.durationMs)}</td>
                    <td className="px-4 py-2.5 text-right text-xs text-gray-500">{r.nodeCount || 0}</td>
                    <td className="px-4 py-2.5 text-right text-xs text-gray-400">{formatTime(r.startTime)}</td>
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
                className="px-3 py-1 border rounded disabled:opacity-30"
              >上一页</button>
              <button
                onClick={() => setPage((p) => p + 1)}
                disabled={page >= data.pages}
                className="px-3 py-1 border rounded disabled:opacity-30"
              >下一页</button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
