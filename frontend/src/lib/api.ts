/** Browser-side API client. It only ever talks to this app's own /api routes, never to the backend directly. */

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: unknown,
  ) {
    super(describe(detail) ?? `Request failed (${status})`);
    this.name = "ApiError";
  }
}

export function describe(detail: unknown): string | undefined {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((d) => describe(d)).filter(Boolean);
    return parts.length ? parts.join("; ") : undefined;
  }
  if (detail && typeof detail === "object") {
    const d = detail as Record<string, unknown>;
    if (Array.isArray(d.missing)) return `Still needed: ${d.missing.join(", ")}`;
    if (typeof d.msg === "string") return d.msg;
    if ("detail" in d) return describe(d.detail);
  }
  return undefined;
}

async function failure(res: Response): Promise<ApiError> {
  const body: unknown = await res.json().catch(() => null);
  const detail = body && typeof body === "object" && "detail" in body ? (body as { detail: unknown }).detail : body;
  return new ApiError(res.status, detail);
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`/api/v1${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init.headers },
  });
  if (res.status === 401 && typeof window !== "undefined") window.location.assign("/login");
  if (res.status === 204) return undefined as T;
  if (!res.ok) throw await failure(res);
  return (await res.json()) as T;
}

export async function authRequest(action: "login" | "register" | "logout", body?: unknown): Promise<void> {
  const res = await fetch(`/api/auth/${action}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) throw await failure(res);
}
