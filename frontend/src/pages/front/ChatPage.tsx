import { useEffect, useRef, useState } from "react";
import { useChat } from "../../context/chat";
import WelcomeScreen from "../../components/chat/WelcomeScreen";
import MessageList from "../../components/chat/MessageList";
import ChatInput from "../../components/chat/ChatInput";
import { Database } from "lucide-react";
import { listKnowledgeBases, KnowledgeBase } from "../../api/knowledge";

export default function ChatPage() {
  const {
    messages,
    isStreaming,
    selectedKb,
    sendMessage,
    cancelStream,
    selectKb,
  } = useChat();

  const [kbList, setKbList] = useState<KnowledgeBase[]>([]);
  const [showKbSelector, setShowKbSelector] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Load KB list for selector
  useEffect(() => {
    listKnowledgeBases().then(setKbList).catch(() => {});
  }, []);

  // Auto-scroll
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Streaming message = last assistant message when streaming
  const streamingMessageId = isStreaming
    ? [...messages].reverse().find((m) => m.role === "assistant")?.id
    : null;

  const showWelcome = messages.length === 0;

  return (
    <div className="flex flex-col h-full">
      {/* KB Selector Bar */}
      <div className="flex items-center justify-between px-4 py-2 border-b border-gray-200 bg-gray-50">
        <div className="flex items-center gap-2">
          <Database size={16} className="text-gray-500" />
          <span className="text-sm text-gray-600">知识库：</span>
          <div className="relative">
            <button
              onClick={() => setShowKbSelector(!showKbSelector)}
              className="text-sm px-3 py-1 rounded-md border border-gray-300 bg-white hover:bg-gray-50 flex items-center gap-1"
            >
              {selectedKb || "全部知识库"}
            </button>
            {showKbSelector && (
              <div className="absolute top-full mt-1 left-0 bg-white border border-gray-200 rounded-lg shadow-lg z-10 min-w-[180px]">
                <button
                  onClick={() => { selectKb(null); setShowKbSelector(false); }}
                  className={`w-full text-left px-3 py-2 text-sm hover:bg-gray-50 ${!selectedKb ? "bg-blue-50 text-blue-700" : ""}`}
                >
                  全部知识库
                </button>
                {kbList.map((kb) => (
                  <button
                    key={kb.name}
                    onClick={() => { selectKb(kb.name); setShowKbSelector(false); }}
                    className={`w-full text-left px-3 py-2 text-sm hover:bg-gray-50 ${selectedKb === kb.name ? "bg-blue-50 text-blue-700" : ""}`}
                  >
                    {kb.name}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-4 py-6">
        {showWelcome ? (
          <WelcomeScreen onExampleClick={(text) => sendMessage(text)} />
        ) : (
          <>
            <MessageList messages={messages} streamingMessageId={streamingMessageId} />
            <div ref={messagesEndRef} />
          </>
        )}
      </div>

      {/* Input */}
      <ChatInput
        onSend={sendMessage}
        onCancel={cancelStream}
        isStreaming={isStreaming}
      />
    </div>
  );
}
