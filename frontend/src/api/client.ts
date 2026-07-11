const BASE = ""; // Vite proxy handles /api -> localhost:8000

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

export async function apiGet<T = any>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new ApiError(res.status, `GET ${path} failed: ${res.statusText}`);
  const json = await res.json();
  if (!json.success) throw new ApiError(res.status, json.message || "Request failed");
  return json.data as T;
}

export async function apiPost<T = any>(path: string, body?: any): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: body instanceof FormData ? {} : { "Content-Type": "application/json" },
    body: body instanceof FormData ? body : JSON.stringify(body),
  });
  if (!res.ok) throw new ApiError(res.status, `POST ${path} failed: ${res.statusText}`);
  const json = await res.json();
  if (!json.success) throw new ApiError(res.status, json.message || "Request failed");
  return json.data as T;
}

export async function apiPut<T = any>(path: string, body?: any): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new ApiError(res.status, `PUT ${path} failed: ${res.statusText}`);
  const json = await res.json();
  if (!json.success) throw new ApiError(res.status, json.message || "Request failed");
  return json.data as T;
}

export async function apiDelete<T = any>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`, { method: "DELETE" });
  if (!res.ok) throw new ApiError(res.status, `DELETE ${path} failed: ${res.statusText}`);
  const json = await res.json();
  if (!json.success) throw new ApiError(res.status, json.message || "Request failed");
  return json.data as T;
}
