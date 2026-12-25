import { NextResponse, type NextRequest } from "next/server";
import { BACKEND_URL, SESSION_COOKIE } from "@/lib/config";

/** Authenticated reverse proxy: attaches the bearer token from the HttpOnly cookie and forwards to FastAPI. */
async function forward(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  const token = req.cookies.get(SESSION_COOKIE)?.value;
  if (!token) return NextResponse.json({ detail: "Not authenticated" }, { status: 401 });

  const { path } = await ctx.params;
  const url = `${BACKEND_URL}/api/v1/${path.map(encodeURIComponent).join("/")}${req.nextUrl.search}`;
  const hasBody = !["GET", "HEAD", "DELETE"].includes(req.method);

  const idempotency = req.headers.get("idempotency-key");

  let upstream: Response;
  try {
    upstream = await fetch(url, {
      method: req.method,
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": req.headers.get("content-type") ?? "application/json",
        "X-Request-ID": req.headers.get("x-request-id") ?? crypto.randomUUID(),
        ...(idempotency ? { "Idempotency-Key": idempotency } : {}),
      },
      body: hasBody ? await req.text() : undefined,
      cache: "no-store",
    });
  } catch {
    return NextResponse.json({ detail: "The service is unreachable. Please try again shortly." }, { status: 502 });
  }

  const res = new NextResponse(upstream.status === 204 ? null : upstream.body, { status: upstream.status });
  const type = upstream.headers.get("content-type");
  if (type) res.headers.set("content-type", type);
  if (type?.startsWith("text/event-stream")) {
    res.headers.set("cache-control", "no-cache, no-transform"); // keep chat tokens flowing, never buffered
    res.headers.set("x-accel-buffering", "no");
  }
  const retry = upstream.headers.get("retry-after");
  if (retry) res.headers.set("retry-after", retry);
  if (upstream.status === 401) res.cookies.delete(SESSION_COOKIE); // expired or revoked token
  return res;
}

export { forward as GET, forward as POST, forward as PUT, forward as PATCH, forward as DELETE };
