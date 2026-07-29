import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Activity, ChevronRight, CheckCircle2, XCircle } from "lucide-react";
import { fetchTraces, TraceSummary } from "../../api/traces";

function formatTime(iso?: string) {
  if (!iso) return "--";
  const d = new Date(iso);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)}s`;
  return `${(ms / 60000).toFixed(1)}m`;
}

function StageBar({ nodeCount }: { nodeCount: number }) {
  const colors = ["bg-green-400", "bg-blue-400", "bg-purple-400", "bg-amber-400", "bg-rose-400"];
  return (
    <div className="flex gap-0.5 items-center">
      {Array.from({ length: Math.min(nodeCount, 5) }).map((_, i) => (
        <div key={i} className={`w-2.5 h-2.5 rounded-sm ${colors[i % colors.length]}`} />
      ))}
    </div>
  );
}

export default function TracePage() {
  const navigate = useNavigate();
  const [items, setItems] = useState<TraceSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [page, setPage] = useState(0);
  const pageSize = 30;

  const fetchList = async (p = 0) => {
    setLoading(true);
    setError("");
    try {
      const data = await fetchTraces(undefined, pageSize, p * pageSize);
      setItems(data.items || []);
      setTotal(data.total || 0);
    } catch (e: any) {
      setError(e.message || "加载失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchList(page);
  }, [page]);

  return (
    <div className="h-full flex flex-col">
      {/* Header */}
      <div className="p-5 border-b border-gray-200">
        <div className="flex items-center gap-2">
          <Activity size={22} className="text-blue-600" />
          <h2 className="text-lg font-bold text-gray-800">链路追踪</h2>
        </div>
        <p className="text-sm text-gray-500 mt-1">RAG 管线全链路耗时分析</p>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-auto">
        {error && (
          <div className="m-4 p-3 bg-red-50 border border-red-200 text-red-700 rounded-md text-sm">
            {error}
            <button className="ml-2 underline" onClick={() => fetchList(page)}>重试</button>
          </div>
        )}

        {loading ? (
          <div className="flex items-center justify-center py-20 text-gray-400">
            <Activity size={20} className="animate-spin mr-2" /> 加载中...
          </div>
        ) : items.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-20 text-gray-400">
            <Activity size={40} className="mb-3" />
            <p>暂无追踪记录</p>
            <p className="text-sm mt-1">发送一些问题后，这里会显示链路追踪数据</p>
          </div>
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-200 bg-gray-50 text-left text-xs text-gray-500 uppercase">
                <th className="px-4 py-2.5 font-medium">时间</th>
                <th className="px-4 py-2.5 font-medium">问题</th>
                <th className="px-4 py-2.5 font-medium">知识库</th>
                <th className="px-4 py-2.5 font-medium">阶段</th>
                <th className="px-4 py-2.5 font-medium">总耗时</th>
                <th className="px-4 py-2.5 font-medium">状态</th>
                <th className="px-4 py-2.5 font-medium w-10"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100">
              {items.map((t) => (
                <tr
                  key={t.traceId}
                  className="hover:bg-blue-50 cursor-pointer transition-colors"
                  onClick={() => navigate(`/admin/traces/${t.traceId}`)}
                >
                  <td className="px-4 py-3 text-gray-500 whitespace-nowrap font-mono text-xs">
                    {formatTime(t.createdAt)}
                  </td>
                  <td className="px-4 py-3 max-w-xs">
                    <div className="truncate text-gray-800" title={t.question}>
                      {t.question || "--"}
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    {t.kbNames && t.kbNames.length > 0 ? (
                      <div className="flex flex-wrap gap-1">
                        {t.kbNames.map((kb) => (
                          <span key={kb} className="text-xs bg-gray-100 text-gray-600 px-1.5 py-0.5 rounded">
                            {kb}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-gray-400 text-xs">未指定</span>
                    )}
                  </td>
                  <td className="px-4 py-3">
                    <StageBar nodeCount={t.nodeCount} />
                  </td>
                  <td className="px-4 py-3">
                    <span className="font-mono text-xs font-medium text-gray-700">
                      {formatMs(t.durationMs)}
                    </span>
                  </td>
                  <td className="px-4 py-3">
                    {t.status === "success" ? (
                      <CheckCircle2 size={16} className="text-green-500" />
                    ) : (
                      <XCircle size={16} className="text-red-500" />
                    )}
                  </td>
                  <td className="px-4 py-3">
                    <ChevronRight size={16} className="text-gray-300" />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Pagination */}
      {total > pageSize && (
        <div className="p-3 border-t border-gray-200 flex items-center justify-between text-sm text-gray-500">
          <span>共 {total} 条记录</span>
          <div className="flex gap-1">
            <button
              disabled={page === 0}
              onClick={() => setPage(page - 1)}
              className="px-3 py-1 rounded border border-gray-200 disabled:opacity-30 hover:bg-gray-50"
            >
              上一页
            </button>
            <span className="px-3 py-1">
              {page + 1} / {Math.ceil(total / pageSize)}
            </span>
            <button
              disabled={(page + 1) * pageSize >= total}
              onClick={() => setPage(page + 1)}
              className="px-3 py-1 rounded border border-gray-200 disabled:opacity-30 hover:bg-gray-50"
            >
              下一页
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
