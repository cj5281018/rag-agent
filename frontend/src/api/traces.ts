import { apiGet } from "./client";

export interface TraceRun {
  traceId: string;
  traceName?: string;
  entryMethod?: string;
  conversationId?: string;
  taskId?: string;
  userId?: string;
  question?: string;
  kbNames?: string[];
  status?: string;
  errorMessage?: string;
  durationMs?: number;
  nodeCount?: number;
  startTime?: string;
  endTime?: string;
  createdAt?: string;
  extraData?: string;
}

export interface TraceNode {
  nodeId: string;
  traceId: string;
  parentNodeId?: string;
  depth?: number;
  nodeType?: string;
  nodeName?: string;
  className?: string;
  methodName?: string;
  status?: string;
  errorMessage?: string;
  durationMs?: number;
  startTime?: string;
  endTime?: string;
  extraData?: string;
}

export interface TraceDetail {
  traceId: string;
  traceName?: string;
  question?: string;
  kbNames?: string[];
  status?: string;
  errorMessage?: string;
  durationMs?: number;
  startTime?: string;
  endTime?: string;
  nodes: TraceNode[];
  // 补充链路元数据
  conversationId?: string;
  taskId?: string;
  userId?: string;
  entryMethod?: string;
  createdAt?: string;
}

export interface TracePageResult {
  records: TraceRun[];
  total: number;
  size: number;
  current: number;
  pages: number;
}

export function getTraceRuns(
  page = 1, size = 10, traceName = "", conversationId = "", status = ""
): Promise<TracePageResult> {
  const params = new URLSearchParams({ page: String(page), size: String(size) });
  if (traceName) params.set("trace_name", traceName);
  if (conversationId) params.set("conversation_id", conversationId);
  if (status) params.set("status", status);
  return apiGet(`/api/traces/runs?${params.toString()}`);
}

export function getTraceDetail(traceId: string): Promise<TraceDetail> {
  return apiGet(`/api/traces/runs/${encodeURIComponent(traceId)}`);
}

export function getTraceNodes(traceId: string): Promise<TraceNode[]> {
  return apiGet(`/api/traces/runs/${encodeURIComponent(traceId)}/nodes`);
}
