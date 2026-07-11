import { Link } from "react-router-dom";
import { MessageSquare, Plus, Shield } from "lucide-react";
import { useChat } from "../../context/chat";
import { useState } from "react";

interface SidebarProps {
  onNewChat: () => void;
}

function formatTime(iso?: string) {
  if (!iso) return "";
  const d = new Date(iso);
  const now = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  if (d.toDateString() === now.toDateString()) return `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  if (d.getFullYear() === now.getFullYear()) return `${d.getMonth() + 1}/${d.getDate()}`;
  return `${d.getFullYear()}/${d.getMonth() + 1}/${d.getDate()}`;
}

export default function Sidebar({ onNewChat }: SidebarProps) {
  const { sessions, currentSessionId, selectSession, deleteSession, renameSession } = useChat();
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState("");

  const handleDoubleClick = (s: { id: string; title: string }) => {
    setEditingId(s.id);
    setEditText(s.title);
  };

  const handleRename = async (id: string) => {
    const trimmed = editText.trim();
    if (trimmed) {
      await renameSession(id, trimmed);
    }
    setEditingId(null);
  };

  return (
    <div className="w-64 bg-gray-50 border-r border-gray-200 flex flex-col h-full">
      {/* Logo */}
      <div className="p-4 border-b border-gray-200">
        <h1 className="text-lg font-bold text-gray-800">RAGent</h1>
        <p className="text-xs text-gray-500">智能问答系统</p>
      </div>

      {/* Sessions */}
      <div className="flex-1 overflow-y-auto p-2">
        <div className="flex items-center justify-between mb-2 px-1">
          <span className="text-xs font-medium text-gray-500 uppercase">会话</span>
          <button
            onClick={onNewChat}
            className="p-1 rounded hover:bg-gray-200 text-gray-500"
            title="新建会话"
          >
            <Plus size={16} />
          </button>
        </div>
        {sessions.length === 0 && (
          <p className="text-xs text-gray-400 text-center py-4">暂无会话</p>
        )}
        {sessions.map((s) => (
          <div
            key={s.id}
            className={`group flex items-center justify-between px-3 py-2 rounded-md cursor-pointer mb-0.5 ${
              s.id === currentSessionId
                ? "bg-blue-50 text-blue-700"
                : "text-gray-700 hover:bg-gray-100"
            }`}
            onClick={() => selectSession(s.id)}
          >
            {editingId === s.id ? (
              <input
                autoFocus
                value={editText}
                onChange={(e) => setEditText(e.target.value)}
                onBlur={() => handleRename(s.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleRename(s.id);
                  if (e.key === "Escape") setEditingId(null);
                }}
                className="flex-1 text-sm px-1 py-0 border border-blue-300 rounded bg-white outline-none"
                onClick={(e) => e.stopPropagation()}
              />
            ) : (
              <div
                className="flex-1 min-w-0"
                onDoubleClick={() => handleDoubleClick(s)}
              >
                <div className="text-sm truncate">{s.title || "新对话"}</div>
                {s.updated_at && (
                  <div className="text-[10px] text-gray-400 mt-0.5">
                    {formatTime(s.updated_at)}
                    {s.message_count !== undefined && ` · ${s.message_count} 条`}
                  </div>
                )}
              </div>
            )}
            {editingId !== s.id && (
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  deleteSession(s.id);
                }}
                className="opacity-0 group-hover:opacity-100 text-gray-400 hover:text-red-500 text-xs ml-1 flex-shrink-0"
              >
                ✕
              </button>
            )}
          </div>
        ))}
      </div>

      {/* Bottom: Admin link */}
      <div className="p-2 border-t border-gray-200">
        <Link
          to="/admin"
          className="flex items-center gap-2 px-3 py-2 rounded-md text-sm text-gray-500 hover:bg-gray-100 transition-colors"
        >
          <Shield size={18} />
          后台管理
        </Link>
      </div>
    </div>
  );
}
