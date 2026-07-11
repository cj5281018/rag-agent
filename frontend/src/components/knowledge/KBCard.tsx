import { Database, FileText, Trash2, ChevronRight } from "lucide-react";
import { KnowledgeBase } from "../../api/knowledge";

interface KBCardProps {
  kb: KnowledgeBase;
  onDelete: (name: string) => void;
  onClick: (name: string) => void;
}

export default function KBCard({ kb, onDelete, onClick }: KBCardProps) {
  return (
    <div
      onClick={() => onClick(kb.name)}
      className="group bg-white rounded-xl border border-gray-200 p-5 cursor-pointer hover:border-blue-300 hover:shadow-sm transition-all"
    >
      <div className="flex items-start justify-between">
        <div className="flex items-start gap-3">
          <div className="w-10 h-10 bg-blue-50 rounded-lg flex items-center justify-center flex-shrink-0">
            <Database className="w-5 h-5 text-blue-600" />
          </div>
          <div>
            <h3 className="font-semibold text-gray-800">{kb.name}</h3>
            {kb.description && (
              <p className="text-sm text-gray-500 mt-0.5">{kb.description}</p>
            )}
          </div>
        </div>
        <button
          onClick={(e) => {
            e.stopPropagation();
            onDelete(kb.name);
          }}
          className="opacity-0 group-hover:opacity-100 p-2 rounded-lg hover:bg-red-50 text-gray-400 hover:text-red-500 transition-all"
          title="删除知识库"
        >
          <Trash2 size={16} />
        </button>
      </div>

      <div className="flex items-center gap-4 mt-4 text-sm text-gray-500">
        <div className="flex items-center gap-1">
          <FileText size={14} />
          <span>{kb.document_count ?? 0} 文档</span>
        </div>
        <div className="flex items-center gap-1">
          <span>{(kb as any).chunk_count ?? 0} 分块</span>
        </div>
        {kb.created_at && (
          <div className="text-xs text-gray-400 ml-auto">
            {kb.created_at}
          </div>
        )}
      </div>

      <div className="mt-2 flex justify-end">
        <span className="text-xs text-blue-500 group-hover:text-blue-700 flex items-center gap-0.5">
          查看详情 <ChevronRight size={12} />
        </span>
      </div>
    </div>
  );
}
