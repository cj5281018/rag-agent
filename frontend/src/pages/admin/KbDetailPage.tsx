import { useEffect, useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { ArrowLeft, File, Upload, Trash2, Eye, ToggleLeft, ToggleRight } from "lucide-react";
import { getKnowledgeBaseInfo, toggleChunk, KbInfo } from "../../api/knowledge";
import { uploadDocument, deleteDocument } from "../../api/ingestion";
import UploadDialog from "../../components/knowledge/UploadDialog";
import DocumentPreview from "../../components/knowledge/DocumentPreview";

export default function KbDetailPage() {
  const { kbName } = useParams<{ kbName: string }>();
  const navigate = useNavigate();
  const [info, setInfo] = useState<KbInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [showUpload, setShowUpload] = useState(false);
  const [documents, setDocuments] = useState<any[]>([]);
  const [chunks, setChunks] = useState<any[]>([]);
  const [previewDoc, setPreviewDoc] = useState<{ id: string; name: string } | null>(null);

  const decodedName = kbName ? decodeURIComponent(kbName) : "";

  const fetchInfo = async () => {
    if (!decodedName) return;
    setLoading(true);
    setError("");
    try {
      const data = await getKnowledgeBaseInfo(decodedName);
      setInfo(data);
      setDocuments(data.documents || []);
      setChunks(data.chunks || []);
    } catch (e: any) {
      setError(e.message || "加载失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchInfo();
  }, [decodedName]);

  const handleUpload = async (file: File) => {
    await uploadDocument(file, decodedName);
    await fetchInfo();
  };

  const handleToggleChunk = async (chunkId: string, currentEnabled: boolean) => {
    try {
      await toggleChunk(decodedName, chunkId, !currentEnabled);
      setChunks((prev) =>
        prev.map((c) =>
          c.chunk_id === chunkId ? { ...c, enabled: !currentEnabled } : c
        )
      );
    } catch (e: any) {
      alert("操作失败: " + (e.message || "未知错误"));
    }
  };

  const handleDelete = async (docId: string, docName: string) => {
    if (!window.confirm(`确定要删除文档「${docName}」吗？所有分块将被移除。`)) return;
    try {
      await deleteDocument(decodedName, docId);
      await fetchInfo();
    } catch (e: any) {
      alert("删除失败: " + (e.message || "未知错误"));
    }
  };

  const formatSize = (bytes?: number) => {
    if (!bytes) return "";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  };

  const getFileIcon = (name: string) => {
    const ext = name.split(".").pop()?.toLowerCase();
    if (ext === "pdf") return "📕";
    if (["doc", "docx"].includes(ext || "")) return "📘";
    if (["xls", "xlsx", "csv"].includes(ext || "")) return "📊";
    if (["md", "markdown"].includes(ext || "")) return "📝";
    if (["txt", "text"].includes(ext || "")) return "📄";
    if (["html", "htm"].includes(ext || "")) return "🌐";
    return "📄";
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center gap-4 px-6 py-3 border-b border-gray-200 bg-white">
        <button
          onClick={() => navigate("/admin/knowledge")}
          className="p-1.5 rounded-lg hover:bg-gray-100 text-gray-500"
        >
          <ArrowLeft size={20} />
        </button>
        <div className="flex-1">
          <h2 className="text-lg font-semibold text-gray-800">{decodedName}</h2>
          {info?.kb && (
            <p className="text-xs text-gray-500">
              {info.kb.document_count ?? 0} 个文档 · {info.total_chunks ?? 0} 个分块
            </p>
          )}
        </div>
        <button
          onClick={() => setShowUpload(true)}
          className="flex items-center gap-1.5 px-4 py-2 bg-blue-600 text-white rounded-lg text-sm font-medium hover:bg-blue-700 transition-colors"
        >
          <Upload size={16} />
          上传文档
        </button>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-6">
        {error && (
          <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg text-sm text-red-600">
            {error}
            <button onClick={fetchInfo} className="ml-2 underline">重试</button>
          </div>
        )}

        {loading ? (
          <div className="flex items-center justify-center h-64">
            <div className="w-6 h-6 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />
          </div>
        ) : (
          <>
            {/* KB Info Card */}
            {info?.kb?.description && (
              <div className="mb-6 p-4 bg-gray-50 rounded-lg border border-gray-200">
                <p className="text-sm text-gray-600">{info.kb.description}</p>
              </div>
            )}

            {/* Documents List */}
            <h3 className="font-semibold text-gray-800 mb-3">
              文档列表
              {documents.length > 0 && <span className="text-gray-400 font-normal ml-1">({documents.length})</span>}
            </h3>

            {documents.length === 0 ? (
              <div className="text-center py-12 text-gray-400">
                <File size={40} className="mx-auto mb-2 opacity-50" />
                <p>暂无文档</p>
                <p className="text-sm mt-1">点击右上角「上传文档」添加</p>
              </div>
            ) : (
              <div className="space-y-2">
                {documents.map((doc: any, i: number) => (
                  <div key={doc.doc_id || i} className="group p-4 bg-white border border-gray-200 rounded-lg hover:border-blue-200 transition-colors">
                    <div className="flex items-start gap-3">
                      <span className="text-xl">{getFileIcon(doc.original_name || "")}</span>
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="font-medium text-gray-800 truncate">
                            {doc.original_name || doc.file_name || "未知文件"}
                          </span>
                          {doc.chunk_count > 0 && (
                            <span className="px-1.5 py-0.5 bg-green-50 text-green-700 rounded text-xs font-medium flex-shrink-0">
                              {doc.chunk_count} 分块
                            </span>
                          )}
                        </div>
                        <div className="flex items-center gap-3 mt-1 text-xs text-gray-400">
                          {doc.file_size && <span>{formatSize(doc.file_size)}</span>}
                          {doc.created_at && <span>{new Date(doc.created_at).toLocaleString()}</span>}
                          {doc.doc_id && <span className="truncate">ID: {doc.doc_id.slice(0, 8)}...</span>}
                        </div>
                      </div>
                      <button
                        onClick={() => setPreviewDoc({ id: doc.doc_id, name: doc.original_name })}
                        className="opacity-0 group-hover:opacity-100 p-1.5 rounded-lg hover:bg-blue-50 text-gray-400 hover:text-blue-500 transition-all flex-shrink-0"
                        title="预览文档"
                      >
                        <Eye size={16} />
                      </button>
                      <button
                        onClick={() => handleDelete(doc.doc_id, doc.original_name)}
                        className="opacity-0 group-hover:opacity-100 p-1.5 rounded-lg hover:bg-red-50 text-gray-400 hover:text-red-500 transition-all flex-shrink-0"
                        title="删除文档"
                      >
                        <Trash2 size={16} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Chunks Section */}
            {chunks.length > 0 && (
              <>
                <h3 className="font-semibold text-gray-800 mt-6 mb-3">
                  分块列表
                  <span className="text-gray-400 font-normal ml-1">({chunks.length})</span>
                </h3>
                <div className="space-y-1.5">
                  {chunks.map((chunk: any, i: number) => (
                    <div key={chunk.chunk_id || i} className="flex items-start gap-3 p-3 bg-white border border-gray-200 rounded-lg text-sm">
                      <span className="text-xs text-gray-400 font-mono w-8 flex-shrink-0 pt-0.5">#{i + 1}</span>
                      <div className="flex-1 min-w-0">
                        <p className="text-gray-700 line-clamp-2 whitespace-pre-wrap">{chunk.content}</p>
                        <div className="flex items-center gap-2 mt-1">
                          {chunk.block_type && (
                            <span className="px-1.5 py-0.5 bg-gray-100 rounded text-xs text-gray-500">{chunk.block_type}</span>
                          )}
                          {chunk.doc_id && (
                            <span className="text-xs text-gray-400 truncate">doc: {chunk.doc_id.slice(0, 8)}...</span>
                          )}
                        </div>
                      </div>
                      <button
                        onClick={() => handleToggleChunk(chunk.chunk_id, chunk.enabled !== false)}
                        className={`flex items-center gap-1 px-2 py-0.5 rounded text-xs font-medium flex-shrink-0 transition-colors ${
                          chunk.enabled !== false
                            ? "bg-green-50 text-green-700 hover:bg-green-100"
                            : "bg-gray-100 text-gray-400 hover:bg-gray-200"
                        }`}
                        title={chunk.enabled !== false ? "点击禁用" : "点击启用"}
                      >
                        {chunk.enabled !== false ? <ToggleRight size={14} /> : <ToggleLeft size={14} />}
                        {chunk.enabled !== false ? "启用" : "禁用"}
                      </button>
                    </div>
                  ))}
                </div>
              </>
            )}
          </>
        )}
      </div>

      {/* Upload Dialog */}
      <UploadDialog
        open={showUpload}
        onClose={() => setShowUpload(false)}
        onUpload={handleUpload}
      />
      <DocumentPreview
        open={!!previewDoc}
        onClose={() => setPreviewDoc(null)}
        docId={previewDoc?.id || ""}
        kbName={decodedName}
        fileName={previewDoc?.name || ""}
      />
    </div>
  );
}
