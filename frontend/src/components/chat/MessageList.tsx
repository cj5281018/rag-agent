import MessageItem from "./MessageItem";
import { Message } from "../../context/chat";

interface MessageListProps {
  messages: Message[];
  streamingMessageId?: string | null;
}

export default function MessageList({ messages, streamingMessageId }: MessageListProps) {
  return (
    <div className="max-w-3xl mx-auto">
      {messages.map((msg) => (
        <MessageItem
          key={msg.id}
          id={msg.id}
          role={msg.role}
          content={msg.content}
          sources={msg.sources}
          isStreaming={msg.id === streamingMessageId}
        />
      ))}
    </div>
  );
}
