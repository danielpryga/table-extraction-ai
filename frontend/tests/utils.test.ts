import { describe, expect, it } from "vitest";
import { ApiError, api } from "@/lib/api";
import { bytes, pct, secs, when } from "@/lib/utils";
import { http, HttpResponse } from "msw";
import { server } from "./server";

describe("formatters", () => {
  it("formats percentages, durations and sizes", () => {
    expect(pct(0.9567)).toBe("95.7%");
    expect(pct(null)).toBe("—");
    expect(secs(null)).toBe("—");
    expect(secs(0.5)).toMatch(/ms|s/);
    expect(bytes(512)).toMatch(/512/);
    expect(bytes(5 * 1024 * 1024)).toMatch(/MB/);
    expect(when(null)).toBe("—");
    expect(when("2025-01-01T10:00:00Z")).toMatch(/2025/);
  });
});

describe("api client", () => {
  it("raises ApiError with the server envelope", async () => {
    server.use(
      http.get("/api/v1/documents/x", () =>
        HttpResponse.json(
          { error: { code: "not_found", message: "No such document" } },
          { status: 404 },
        ),
      ),
    );
    await expect(api.document("x")).rejects.toMatchObject({
      status: 404,
      code: "not_found",
      message: "No such document",
    });
    await expect(api.document("x")).rejects.toBeInstanceOf(ApiError);
  });

  it("copes with a non-JSON error body", async () => {
    server.use(http.get("/api/v1/ready", () => new HttpResponse("boom", { status: 502 })));
    await expect(api.ready()).rejects.toMatchObject({ status: 502, code: "http_502" });
  });

  it("parses the export filename and handles 204", async () => {
    server.use(
      http.post(
        "/api/v1/documents/d1/exports",
        () =>
          new HttpResponse("a,b", {
            headers: { "Content-Disposition": "attachment; filename*=UTF-8''t%C3%A1ble.csv" },
          }),
      ),
      http.delete("/api/v1/documents/d1", () => new HttpResponse(null, { status: 204 })),
    );
    const r = await api.exportDocument("d1", "csv", ["t1"]);
    expect(r.filename).toBe("táble.csv");
    await expect(api.deleteDocument("d1")).resolves.toBeUndefined();
  });

  it("builds job query strings without empty params", async () => {
    let url = "";
    server.use(
      http.get("/api/v1/jobs", ({ request }) => {
        url = request.url;
        return HttpResponse.json({ items: [], total: 0 });
      }),
    );
    await api.jobs({ status: "", q: "inv", limit: 10 });
    expect(url).toContain("q=inv");
    expect(url).not.toContain("status=");
  });
});
