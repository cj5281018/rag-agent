import { apiGet } from "./client";

export interface TraceNode {
  nodeId: string;
  traceId: string;
  parentNodeId: string;
  depth: number;
  nodeType: string;
  nodeName: string;
  className: string;
  methodName: string;
  status: string;
  errorMessage: string;
  durationMs: number;
  startTime: string;
  endTime: string;
  extraData: string | null;
}

export interface TraceSummary {
  traceId: string;
  traceName: string;
  entryMethod: string;
  conversationId: string;
  taskId: string;
  userId: string;
  question: string;
  kbNames: string[];
  status: string;
  errorMessage: string;
  durationMs: number;
  startTime: string;
  endTime: string;
  createdAt: string;
  nodeCount: number;
  extraData: string | null;
}

export interface TraceDetail extends TraceSummary {
  nodes: TraceNode[];
}

export interface TraceListData {
  items: TraceSummary[];
  total: number;
  limit: number;
  offset: number;
}

export async function fetchTraces(date?: string, limit = 50, offset = 0): Promise<TraceListData> {
  const params = new URLSearchParams();
  if (date) params.set("date", date);
  params.set("limit", String(limit));
  params.set("offset", String(offset));
  return apiGet<TraceListData>(`/api/traces?${params.toString()}`);
}

export async function fetchTraceDetail(traceId: string): Promise<TraceDetail> {
  return apiGet<TraceDetail>(`/api/traces/${traceId}`);
}
