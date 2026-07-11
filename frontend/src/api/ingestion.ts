import { apiPost, apiDelete } from "./client";

export interface IngestionResult {
  chunk_count: number;
  doc_id: string;
  kb_name: string;
  status: string;
}

export function uploadDocument(
  file: File,
  kbName: string,
  chunkMode = ""
): Promise<IngestionResult> {
  const form = new FormData();
  form.append("file", file);
  form.append("kb_name", kbName);
  if (chunkMode) form.append("chunk_mode", chunkMode);
  return apiPost("/api/ingestion/upload", form);
}

export function deleteDocument(kbName: string, docId: string): Promise<void> {
  return apiDelete(`/api/ingestion/doc?kb_name=${encodeURIComponent(kbName)}&doc_id=${encodeURIComponent(docId)}`);
}
