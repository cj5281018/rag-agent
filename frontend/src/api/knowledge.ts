import { apiGet, apiPost, apiPut, apiDelete } from "./client";

export interface KnowledgeBase {
  name: string;
  description?: string;
  chunk_count?: number;
  document_count?: number;
  created_at?: string;
}

export interface KbInfo {
  kb: KnowledgeBase;
  documents: any[];
  total_chunks: number;
}

export function listKnowledgeBases(): Promise<KnowledgeBase[]> {
  return apiGet("/api/knowledge-bases");
}

export function createKnowledgeBase(name: string, description = ""): Promise<KnowledgeBase> {
  return apiPost("/api/knowledge-bases", { name, description });
}

export function deleteKnowledgeBase(name: string): Promise<void> {
  return apiDelete(`/api/knowledge-bases/${encodeURIComponent(name)}`);
}

export function getKnowledgeBaseInfo(name: string): Promise<KbInfo> {
  return apiGet(`/api/knowledge-bases/${encodeURIComponent(name)}/chunks?limit=100&offset=0`);
}

export function toggleChunk(kbName: string, chunkId: string, enabled: boolean): Promise<void> {
  return apiPut(
    `/api/knowledge-bases/${encodeURIComponent(kbName)}/chunks/${encodeURIComponent(chunkId)}/toggle?enabled=${enabled}`,
    {},
  );
}
