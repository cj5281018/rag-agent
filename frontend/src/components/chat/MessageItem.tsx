import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Source } from "../../context/chat";
import { useState } from "react";

interface MessageItemProps {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  isStreaming?: boolean;
}

export default function MessageItem({ role, content, sources, isStreaming }: MessageItemProps) {
  const [sourcesOpen, setSourcesOpen] = useState(false);

  if (role === "user") {
    return (
      <div className="flex justify-end mb-4">
        <div className="max-w-[75%] bg-blue-600 text-white rounded-2xl rounded-br-md px-4 py-2.5">
          <p className="text-sm whitespace-pre-wrap">{content}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex mb-4">
      <div className="max-w-[85%] min-w-0">
        {content ? (
          <div className="prose prose-sm max-w-none text-gray-800">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown>
          </div>
        ) : isStreaming ? (
          <div className="flex items-center gap-2 text-gray-400">
            <span className="w-2 h-2 bg-blue-500 rounded-full animate-pulse" />
            <span className="w-2 h-2 bg-blue-500 rounded-full animate-pulse" style={{ animationDelay: "0.2s" }} />
            <span className="w-2 h-2 bg-blue-500 rounded-full animate-pulse" style={{ animationDelay: "0.4s" }} />
          </div>
        ) : null}
        {isStreaming && content && <span className="streaming-cursor" />}

        {/* Sources */}
        {sources && sources.length > 0 && (
          <div className="mt-2 border border-gray-200 rounded-lg overflow-hidden">
            <button
              onClick={() => setSourcesOpen(!sourcesOpen)}
              className="flex items-center gap-2 px-3 py-2 w-full text-left text-xs font-medium text-gray-600 hover:bg-gray-50"
            >
              <span>📎 来源 ({sources.length})</span>
              <span className="ml-auto">{sourcesOpen ? "▲" : "▼"}</span>
            </button>
            {sourcesOpen && (
              <div className="px-3 pb-2 space-y-1.5">
                {sources.map((s, i) => (
                  <div key={i} className="p-2 bg-gray-50 rounded text-xs">
                    <div className="font-medium text-gray-700 truncate">
                      {s.doc_name || `来源 ${i + 1}`}
                    </div>
                    <div className="text-gray-400">
                      置信度: {s.score ? Math.min(s.score * 100, 100).toFixed(1) + "%" : "N/A"}
                    </div>
                    {s.content && (
                      <div className="text-gray-500 truncate mt-0.5">{s.content.slice(0, 150)}</div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
