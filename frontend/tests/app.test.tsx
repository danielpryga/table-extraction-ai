import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import App from "@/App";
import { server } from "./server";

function app(route: string) {
  server.use(
    http.get("/api/v1/stats/overview", () =>
      HttpResponse.json({
        documents: 0,
        tables: 0,
        jobs_by_status: {},
        success_rate: null,
        avg_processing_s: null,
        avg_ocr_confidence: null,
        tables_needing_review: 0,
        cells_needing_review: 0,
        history: [],
        document_kinds: {},
        model_stats: [],
      }),
    ),
    http.get("/api/v1/jobs", () => HttpResponse.json({ items: [], total: 0 })),
    http.get("/api/v1/models", () => HttpResponse.json([])),
    http.get("/api/v1/benchmarks", () => HttpResponse.json([])),
  );
  return render(
    <QueryClientProvider
      client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}
    >
      <MemoryRouter initialEntries={[route]}>
        <App />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("App shell", () => {
  it("navigates between pages", async () => {
    const user = userEvent.setup();
    app("/");
    expect(
      await screen.findByRole("heading", { name: "Overview" }, { timeout: 15_000 }),
    ).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Primary" });
    await user.click(nav.querySelector('a[href="/upload"]')!);
    expect(
      await screen.findByRole("heading", { name: "Upload documents" }, { timeout: 15_000 }),
    ).toBeInTheDocument();
    await user.click(nav.querySelector('a[href="/lab"]')!);
    expect(
      await screen.findByRole("heading", { name: "Model lab" }, { timeout: 15_000 }),
    ).toBeInTheDocument();
  });

  it("renders a not-found page", async () => {
    app("/nope");
    expect(await screen.findByText("Page not found")).toBeInTheDocument();
  });

  it("toggles and persists the theme", async () => {
    const user = userEvent.setup();
    app("/");
    await user.click((await screen.findAllByRole("button", { name: "Switch to dark theme" }))[0]);
    expect(document.documentElement).toHaveClass("dark");
    expect(localStorage.getItem("tea-theme")).toBe("dark");
    await user.click(screen.getAllByRole("button", { name: "Switch to light theme" })[0]);
    expect(document.documentElement).not.toHaveClass("dark");
  });
});
