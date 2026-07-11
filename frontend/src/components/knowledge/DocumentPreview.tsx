import { useState, useEffect } from "react";
import { X, FileText, Download, File } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface DocumentPreviewProps {
  open: boolean;
  onClose: () => void;
  docId: string;
  kbName: string;
  fileName: string;
}

type FileCategory = "pdf" | "image" | "markdown" | "text" | "csv" | "code" | "other";

function getFileCategory(name: string): FileCategory {
  const ext = name.split(".").pop()?.toLowerCase() || "";
  if (ext === "pdf") return "pdf";
  if (["png", "jpg", "jpeg", "gif", "svg", "webp"].includes(ext)) return "image";
  if (["md", "markdown"].includes(ext)) return "markdown";
  if (["txt", "text", "log"].includes(ext)) return "text";
  if (ext === "csv") return "csv";
  if (["py", "js", "ts", "java", "go", "rs", "c", "cpp", "h", "hpp", "json", "xml", "yaml", "yml", "toml", "sh", "bash", "sql", "html", "css"].includes(ext)) return "code";
  return "other";
}

export default function DocumentPreview({ open, onClose, docId, kbName, fileName }: DocumentPreviewProps) {
  const [textContent, setTextContent] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const category = getFileCategory(fileName);
  const apiUrl = `/api/ingestion/doc/${encodeURIComponent(docId)}/content`;

  useEffect(() => {
    if (!open) return;
    setLoading(true);
    setError("");
    setTextContent(null);

    // 对于需要文本渲染的类型，获取内容
    if (["markdown", "text", "csv", "code"].includes(category)) {
      fetch(apiUrl)
        .then((res) => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          return res.text();
        })
        .then((text) => {
          setTextContent(text);
          setLoading(false);
        })
        .catch((err) => {
          setError(err.message);
          setLoading(false);
        });
    } else {
      setLoading(false);
    }
  }, [open, docId, category, apiUrl]);

  if (!open) return null;

  const renderContent = () => {
    if (loading) {
      return (
        <div className="flex items-center justify-center h-64">
          <div className="w-6 h-6 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />
        </div>
      );
    }

    if (error) {
      return (
        <div className="p-8 text-center text-red-500">
          <p>加载失败: {error}</p>
        </div>
      );
    }

    switch (category) {
      case "pdf":
        return (
          <iframe
            src={apiUrl}
            className="w-full h-[70vh] border-0 rounded-lg"
            title={fileName}
          />
        );

      case "image":
        return (
          <div className="flex items-center justify-center p-4">
            <img
              src={apiUrl}
              alt={fileName}
              className="max-w-full max-h-[70vh] object-contain rounded-lg"
            />
          </div>
        );

      case "markdown":
        return (
          <div className="p-6 prose prose-sm max-w-none max-h-[70vh] overflow-y-auto">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {textContent || ""}
            </ReactMarkdown>
          </div>
        );

      case "csv":
        return (
          <div className="p-4 max-h-[70vh] overflow-auto">
            <table className="min-w-full border-collapse text-sm">
              {textContent?.split("\n").slice(0, 200).map((row, i) => (
                <tr key={i}>
                  {row.split(",").map((cell, j) => (
                    <td key={j} className="border border-gray-200 px-3 py-1.5 whitespace-nowrap">
                      {cell.trim()}
                    </td>
                  ))}
                </tr>
              ))}
            </table>
            {(textContent?.split("\n").length || 0) > 200 && (
              <p className="text-sm text-gray-400 mt-2 text-center">
                仅显示前 200 行
              </p>
            )}
          </div>
        );

      case "text":
      case "code":
        return (
          <div className="p-4 max-h-[70vh] overflow-auto">
            <pre className="text-sm text-gray-800 whitespace-pre-wrap font-mono bg-gray-50 p-4 rounded-lg">
              {textContent}
            </pre>
          </div>
        );

      default:
        return (
          <div className="p-8 text-center text-gray-500">
            <File size={48} className="mx-auto mb-3 opacity-50" />
            <p>此格式暂不支持在线预览</p>
            <a
              href={apiUrl}
              download={fileName}
              className="inline-flex items-center gap-2 mt-4 px-4 py-2 bg-blue-600 text-white rounded-lg text-sm hover:bg-blue-700"
            >
              <Download size={16} />
              下载文件
            </a>
          </div>
        );
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40" onClick={onClose}>
      <div
        className="bg-white rounded-xl shadow-2xl w-[90vw] max-w-4xl max-h-[85vh] flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-3 border-b border-gray-200 flex-shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <FileText size={18} className="text-gray-500 flex-shrink-0" />
            <h3 className="font-medium text-gray-800 truncate">{fileName}</h3>
            <span className="px-2 py-0.5 bg-gray-100 rounded text-xs text-gray-500 uppercase flex-shrink-0">
              {category}
            </span>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg hover:bg-gray-100 text-gray-400 flex-shrink-0">
            <X size={20} />
          </button>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-hidden">
          {renderContent()}
        </div>
      </div>
    </div>
  );
}
