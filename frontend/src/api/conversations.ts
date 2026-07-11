import { apiGet, apiPost, apiPut, apiDelete } from "./client";

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export function listConversations(): Promise<Conversation[]> {
  return apiGet("/api/conversations");
}

export function createConversation(title = ""): Promise<Conversation> {
  return apiPost("/api/conversations", { title });
}

export function getConversation(id: string): Promise<Conversation> {
  return apiGet(`/api/conversations/${encodeURIComponent(id)}`);
}

export function renameConversation(id: string, title: string): Promise<Conversation> {
  return apiPut(`/api/conversations/${encodeURIComponent(id)}`, { title });
}

export function deleteConversation(id: string): Promise<void> {
  return apiDelete(`/api/conversations/${encodeURIComponent(id)}`);
}

export interface ChatMessageDTO {
  role: "user" | "assistant" | "system";
  content: string;
}

export function getConversationMessages(id: string): Promise<ChatMessageDTO[]> {
  return apiGet(`/api/conversations/${encodeURIComponent(id)}/messages`);
}
