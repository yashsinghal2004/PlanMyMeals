import { NextResponse, type NextRequest } from "next/server";
import { BACKEND_URL, SESSION_COOKIE, SESSION_MAX_AGE_S } from "@/lib/config";
import { credentialsSchema } from "@/lib/validation";

/**
 * Backend-for-frontend auth: the JWT lives in an HttpOnly cookie, so page scripts (and any XSS) can never read it.
 */
export async function POST(req: NextRequest, ctx: { params: Promise<{ action: string }> }) {
  const { action } = await ctx.params;

  if (action === "logout") {
    const res = NextResponse.json({ ok: true });
    res.cookies.delete(SESSION_COOKIE);
    return res;
  }
  if (action !== "login" && action !== "register") {
    return NextResponse.json({ detail: "Not found" }, { status: 404 });
  }

  const parsed = credentialsSchema.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return NextResponse.json({ detail: parsed.error.issues.map((i) => i.message).join("; ") }, { status: 422 });
  }

  let upstream: Response;
  try {
    upstream = await fetch(`${BACKEND_URL}/api/v1/auth/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(parsed.data),
      cache: "no-store",
    });
  } catch {
    return NextResponse.json({ detail: "The service is unreachable. Please try again shortly." }, { status: 502 });
  }

  const body = (await upstream.json().catch(() => ({}))) as { access_token?: string; detail?: unknown };
  if (!upstream.ok || !body.access_token) {
    return NextResponse.json({ detail: body.detail ?? "Authentication failed" }, { status: upstream.status || 500 });
  }

  const res = NextResponse.json({ ok: true });
  res.cookies.set(SESSION_COOKIE, body.access_token, {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: SESSION_MAX_AGE_S,
  });
  return res;
}
