import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Plus, Database, Pencil, Trash2 } from "lucide-react";
import { listKnowledgeBases, createKnowledgeBase, deleteKnowledgeBase, updateKnowledgeBase, KnowledgeBase } from "../../api/knowledge";
import CreateKBDialog from "../../components/knowledge/CreateKBDialog";

function formatTime(iso?: string) {
  if (!iso) return "--";
  const d = new Date(iso);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export default function KnowledgePage() {
  const navigate = useNavigate();
  const [kbList, setKbList] = useState<KnowledgeBase[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [showCreate, setShowCreate] = useState(false);
  const [editTarget, setEditTarget] = useState<KnowledgeBase | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);

  const fetchList = async () => {
    setLoading(true);
    setError("");
    try {
      const data = await listKnowledgeBases();
      setKbList(data || []);
    } catch (e: any) {
      setError(e.message || "加载失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchList();
  }, []);

  const handleCreate = async (name: string, description: string) => {
    await createKnowledgeBase(name, description);
    await fetchList();
  };

  const handleDelete = async (name: string) => {
    try {
      await deleteKnowledgeBase(name);
      setDeleteTarget(null);
      await fetchList();
    } catch (e: any) {
      setError(e.message || "删除失败");
    }
  };

  const handleEdit = async (data: { description?: string; owner?: string }) => {
    if (!editTarget) return;
    try {
      await updateKnowledgeBase(editTarget.name, data);
      setEditTarget(null);
      await fetchList();
    } catch (e: any) {
      setError(e.message || "编辑失败");
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between px-6 py-3 border-b border-gray-200 bg-white">
        <h2 className="text-lg font-semibold text-gray-800">知识库管理</h2>
        <button
          onClick={() => setShowCreate(true)}
          className="flex items-center gap-1.5 px-4 py-2 bg-blue-600 text-white rounded-lg text-sm font-medium hover:bg-blue-700 transition-colors"
        >
          <Plus size={16} />
          新建知识库
        </button>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-6">
        {error && (
          <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-600">
            {error}
            <button onClick={fetchList} className="ml-2 underline">重试</button>
          </div>
        )}

        {loading ? (
          <div className="flex items-center justify-center h-64">
            <div className="w-6 h-6 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />
          </div>
        ) : kbList.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-64 text-gray-400">
            <Database size={48} className="mb-3 opacity-50" />
            <p className="text-lg">暂无知识库</p>
            <p className="text-sm mt-1">点击右上角「新建知识库」开始</p>
          </div>
        ) : (
          <div className="bg-white border border-gray-200 rounded-lg overflow-hidden">
            <table className="w-full text-sm">
              <thead className="bg-gray-50 border-b">
                <tr>
                  <th className="text-left px-4 py-3 font-medium text-gray-500">知识库名称</th>
                  <th className="text-left px-4 py-3 font-medium text-gray-500">Collection</th>
                  <th className="text-center px-4 py-3 font-medium text-gray-500" style={{width: 80}}>文档数</th>
                  <th className="text-left px-4 py-3 font-medium text-gray-500" style={{width: 120}}>负责人</th>
                  <th className="text-left px-4 py-3 font-medium text-gray-500" style={{width: 160}}>创建时间</th>
                  <th className="text-left px-4 py-3 font-medium text-gray-500" style={{width: 160}}>修改时间</th>
                  <th className="text-center px-4 py-3 font-medium text-gray-500" style={{width: 140}}>操作</th>
                </tr>
              </thead>
              <tbody>
                {kbList.map((kb, i) => (
                  <tr key={kb.name} className={`border-b border-gray-50 hover:bg-blue-50/40 transition-colors ${i === kbList.length - 1 ? "border-b-0" : ""}`}>
                    <td className="px-4 py-3">
                      <button
                        onClick={() => navigate(`/admin/knowledge/${encodeURIComponent(kb.name)}`)}
                        className="text-blue-600 hover:text-blue-800 font-medium hover:underline text-left"
                      >
                        {kb.name}
                      </button>
                    </td>
                    <td className="px-4 py-3 text-gray-600 font-mono text-xs">{kb.collection || `kb_${kb.name}`}</td>
                    <td className="px-4 py-3 text-center text-gray-700">{kb.document_count ?? 0}</td>
                    <td className="px-4 py-3 text-gray-700">{kb.owner || "--"}</td>
                    <td className="px-4 py-3 text-gray-500 text-xs">{formatTime(kb.created_at)}</td>
                    <td className="px-4 py-3 text-gray-500 text-xs">{formatTime(kb.updated_at)}</td>
                    <td className="px-4 py-3 text-center">
                      <div className="flex items-center justify-center gap-1">
                        <button
                          onClick={() => setEditTarget(kb)}
                          className="p-1.5 rounded-lg hover:bg-blue-50 text-gray-400 hover:text-blue-600 transition-colors"
                          title="编辑"
                        >
                          <Pencil size={15} />
                        </button>
                        <button
                          onClick={() => setDeleteTarget(kb.name)}
                          className="p-1.5 rounded-lg hover:bg-red-50 text-gray-400 hover:text-red-500 transition-colors"
                          title="删除"
                        >
                          <Trash2 size={15} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Create Dialog */}
      <CreateKBDialog
        open={showCreate}
        onClose={() => setShowCreate(false)}
        onSubmit={handleCreate}
      />

      {/* Edit Dialog */}
      <EditKBDialog
        open={!!editTarget}
        kb={editTarget}
        onClose={() => setEditTarget(null)}
        onSubmit={handleEdit}
      />

      {/* Delete Confirm */}
      <DeleteConfirmDialog
        open={!!deleteTarget}
        name={deleteTarget || ""}
        onClose={() => setDeleteTarget(null)}
        onConfirm={() => deleteTarget && handleDelete(deleteTarget)}
      />
    </div>
  );
}

/* ── Edit Dialog ───────────────────────────────────── */

function EditKBDialog({
  open, kb, onClose, onSubmit,
}: {
  open: boolean;
  kb: KnowledgeBase | null;
  onClose: () => void;
  onSubmit: (data: { description?: string; owner?: string }) => Promise<void>;
}) {
  const [description, setDescription] = useState("");
  const [owner, setOwner] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (kb) {
      setDescription(kb.description || "");
      setOwner(kb.owner || "");
    }
  }, [kb]);

  if (!open || !kb) return null;

  const handleSubmit = async () => {
    setSubmitting(true);
    setError("");
    try {
      await onSubmit({
        description: description.trim() || undefined,
        owner: owner.trim() || undefined,
      });
      onClose();
    } catch (e: any) {
      setError(e.message || "编辑失败");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/30" onClick={onClose}>
      <div className="bg-white rounded-xl p-6 w-full max-w-md shadow-xl" onClick={(e) => e.stopPropagation()}>
        <h3 className="text-lg font-semibold text-gray-800 mb-4">编辑知识库</h3>
        <p className="text-sm text-gray-500 mb-4">{kb.name}</p>

        {error && (
          <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-600">
            {error}
          </div>
        )}

        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">负责人</label>
            <input
              value={owner}
              onChange={(e) => setOwner(e.target.value)}
              placeholder="负责人姓名"
              className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-400 focus:border-transparent"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">描述</label>
            <textarea
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="知识库描述"
              rows={3}
              className="w-full border border-gray-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-400 focus:border-transparent resize-none"
            />
          </div>
        </div>

        <div className="flex justify-end gap-3 mt-6">
          <button onClick={onClose} className="px-4 py-2 text-sm text-gray-700 hover:bg-gray-100 rounded-lg transition-colors">
            取消
          </button>
          <button
            onClick={handleSubmit}
            disabled={submitting}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-blue-300 transition-colors"
          >
            {submitting ? "保存中..." : "保存"}
          </button>
        </div>
      </div>
    </div>
  );
}

/* ── Delete Confirm Dialog ─────────────────────────── */

function DeleteConfirmDialog({
  open, name, onClose, onConfirm,
}: {
  open: boolean;
  name: string;
  onClose: () => void;
  onConfirm: () => void;
}) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/30" onClick={onClose}>
      <div className="bg-white rounded-xl p-6 w-full max-w-sm shadow-xl" onClick={(e) => e.stopPropagation()}>
        <h3 className="text-lg font-semibold text-gray-800 mb-2">删除知识库</h3>
        <p className="text-sm text-gray-600 mb-6">
          确定要删除 <span className="font-medium text-gray-800">「{name}」</span> 吗？
          <br />
          此操作将删除所有文档和分块，不可恢复。
        </p>
        <div className="flex justify-end gap-3">
          <button onClick={onClose} className="px-4 py-2 text-sm text-gray-700 hover:bg-gray-100 rounded-lg">
            取消
          </button>
          <button
            onClick={onConfirm}
            className="px-4 py-2 text-sm bg-red-600 text-white rounded-lg hover:bg-red-700"
          >
            确认删除
          </button>
        </div>
      </div>
    </div>
  );
}
