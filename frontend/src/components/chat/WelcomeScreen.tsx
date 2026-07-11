import { MessageSquare } from "lucide-react";

interface WelcomeScreenProps {
  onExampleClick?: (text: string) => void;
}

const examples = [
  "上传的文档讲了什么？",
  "总结一下文档的核心内容",
  "文档中有哪些关键数据？",
];

export default function WelcomeScreen({ onExampleClick }: WelcomeScreenProps) {
  return (
    <div className="flex flex-col items-center justify-center h-full text-center px-4">
      <div className="w-16 h-16 bg-blue-100 rounded-2xl flex items-center justify-center mb-6">
        <MessageSquare className="w-8 h-8 text-blue-600" />
      </div>
      <h2 className="text-2xl font-semibold text-gray-800 mb-2">RAGent 智能问答</h2>
      <p className="text-gray-500 mb-8 max-w-md">
        基于 RAG 技术的智能问答系统。上传文档到知识库，即可开始提问。
      </p>
      {onExampleClick && (
        <div className="space-y-2 w-full max-w-md">
          <p className="text-sm text-gray-400 mb-2">试试这些问题：</p>
          {examples.map((ex) => (
            <button
              key={ex}
              onClick={() => onExampleClick(ex)}
              className="w-full text-left p-3 rounded-lg border border-gray-200 hover:border-blue-300 hover:bg-blue-50 text-gray-600 hover:text-blue-700 transition-colors text-sm"
            >
              {ex}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
