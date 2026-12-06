import { NextResponse, type NextRequest } from "next/server";
import { SESSION_COOKIE } from "@/lib/config";

const PROTECTED = ["/chat", "/plan", "/dashboard", "/profile", "/privacy"];
const GUEST_ONLY = ["/login", "/register"];

const matches = (path: string, prefixes: string[]) => prefixes.some((p) => path === p || path.startsWith(`${p}/`));

/** Cheap cookie-presence gate. The backend still verifies the token on every API call. */
export function proxy(req: NextRequest) {
  const authed = Boolean(req.cookies.get(SESSION_COOKIE)?.value);
  const { pathname } = req.nextUrl;
  if (!authed && matches(pathname, PROTECTED)) {
    return NextResponse.redirect(new URL("/login", req.url));
  }
  if (authed && matches(pathname, GUEST_ONLY)) {
    return NextResponse.redirect(new URL("/dashboard", req.url));
  }
  return NextResponse.next();
}

export const config = {
  matcher: ["/chat/:path*", "/plan/:path*", "/dashboard/:path*", "/profile/:path*", "/privacy/:path*", "/login", "/register"],
};
