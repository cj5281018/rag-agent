import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Plus, Database } from "lucide-react";
import { listKnowledgeBases, createKnowledgeBase, deleteKnowledgeBase, KnowledgeBase } from "../../api/knowledge";
import KBCard from "../../components/knowledge/KBCard";
import CreateKBDialog from "../../components/knowledge/CreateKBDialog";

export default function KnowledgePage() {
  const navigate = useNavigate();
  const [kbList, setKbList] = useState<KnowledgeBase[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [showCreate, setShowCreate] = useState(false);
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
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {kbList.map((kb) => (
              <KBCard
                key={kb.name}
                kb={kb}
                onDelete={(name) => setDeleteTarget(name)}
                onClick={(name) => navigate(`/admin/knowledge/${encodeURIComponent(name)}`)}
              />
            ))}
          </div>
        )}
      </div>

      {/* Create Dialog */}
      <CreateKBDialog
        open={showCreate}
        onClose={() => setShowCreate(false)}
        onSubmit={handleCreate}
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

function DeleteConfirmDialog({
  open,
  name,
  onClose,
  onConfirm,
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

