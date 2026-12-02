import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, describe as describeDetail } from "@/lib/api";
import { pct, label } from "@/lib/format";
import { credentialsSchema } from "@/lib/validation";

afterEach(() => vi.restoreAllMocks());

const jsonResponse = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

describe("describeDetail", () => {
  it("handles FastAPI shapes", () => {
    expect(describeDetail("nope")).toBe("nope");
    expect(describeDetail({ missing: ["age", "sex"] })).toBe("Still needed: age, sex");
    expect(describeDetail([{ msg: "bad age" }, { msg: "bad sex" }])).toBe("bad age; bad sex");
    expect(describeDetail(undefined)).toBeUndefined();
  });
});

describe("api", () => {
  it("returns parsed JSON and calls the proxy path", async () => {
    const spy = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ ok: 1 }));
    await expect(api("/memory")).resolves.toEqual({ ok: 1 });
    expect(spy.mock.calls[0]?.[0]).toBe("/api/v1/memory");
  });

  it("throws ApiError with the backend detail", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ detail: { missing: ["age"] } }, 409));
    await expect(api("/profile/targets")).rejects.toMatchObject({ status: 409, message: "Still needed: age" });
  });

  it("resolves undefined on 204", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(null, { status: 204 }));
    await expect(api("/meals/1", { method: "DELETE" })).resolves.toBeUndefined();
  });

  it("is an ApiError instance", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ detail: "boom" }, 500));
    await expect(api("/x")).rejects.toBeInstanceOf(ApiError);
  });
});

describe("format", () => {
  it("clamps percentages", () => {
    expect(pct(50, 100)).toBe(50);
    expect(pct(500, 100)).toBe(100);
    expect(pct(5, 0)).toBe(0);
  });
  it("labels snake case", () => expect(label("very_active")).toBe("Very active"));
});

describe("credentialsSchema", () => {
  it("normalises email and enforces password length", () => {
    expect(credentialsSchema.parse({ email: "  A@B.com ", password: "password1" }).email).toBe("a@b.com");
    expect(credentialsSchema.safeParse({ email: "a@b.com", password: "short" }).success).toBe(false);
    expect(credentialsSchema.safeParse({ email: "nope", password: "password1" }).success).toBe(false);
  });
});
