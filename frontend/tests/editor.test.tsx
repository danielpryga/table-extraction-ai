import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { TableEditor } from "@/components/TableEditor";
import { table } from "./fixtures";
import { server } from "./server";

function Harness(props: React.ComponentProps<typeof TableEditor>) {
  const [sel, setSel] = useState<string | null>(props.selectedKey);
  return (
    <TableEditor
      {...props}
      selectedKey={sel}
      onSelect={(k) => {
        setSel(k);
        props.onSelect(k);
      }}
    />
  );
}

function setup(props: Partial<React.ComponentProps<typeof TableEditor>> = {}) {
  const onSelect = vi.fn();
  const onCells = vi.fn();
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const t = table();
  render(
    <QueryClientProvider client={client}>
      <Harness table={t} selectedKey={null} onSelect={onSelect} onCells={onCells} {...props} />
    </QueryClientProvider>,
  );
  return { onSelect, onCells, user: userEvent.setup(), t };
}
const cellEl = (text: string) => screen.getByText(text).closest("td,th")!;

describe("TableEditor", () => {
  it("renders cells and flags the uncertain one", () => {
    setup();
    expect(screen.getByText("Bolt")).toBeInTheDocument();
    expect(screen.getByLabelText("Needs review")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Review \(1\)/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Save changes/ })).toBeDisabled();
  });

  it("publishes overlay cells for the viewer", () => {
    const { onCells } = setup();
    expect(onCells).toHaveBeenCalled();
    const cells = onCells.mock.calls.at(-1)![0];
    expect(cells).toHaveLength(6);
  });

  it("reports selection by cell key", async () => {
    const { onSelect, user } = setup();
    await user.click(cellEl("Bolt"));
    expect(onSelect).toHaveBeenCalledWith("c10");
  });

  it("edits a cell, supports undo/redo, and enables save", async () => {
    const { user } = setup();
    await user.dblClick(cellEl("Bolt"));
    const input = screen.getByLabelText("Edit cell row 2 column 1");
    await user.clear(input);
    await user.type(input, "Screw{Enter}");
    expect(screen.getByText("Screw")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Save changes/ })).toBeEnabled();
    await user.click(screen.getByRole("button", { name: "Undo" }));
    expect(screen.getByText("Bolt")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Redo" }));
    expect(screen.getByText("Screw")).toBeInTheDocument();
  });

  it("Escape cancels an edit", async () => {
    const { user } = setup();
    await user.dblClick(cellEl("Nut"));
    await user.type(screen.getByLabelText("Edit cell row 3 column 1"), "xx{Escape}");
    expect(screen.getByText("Nut")).toBeInTheDocument();
  });

  it("shows the original text when comparing", async () => {
    const { user } = setup();
    await user.dblClick(cellEl("Bolt"));
    const input = screen.getByLabelText("Edit cell row 2 column 1");
    await user.clear(input);
    await user.type(input, "Screw{Enter}");
    await user.click(screen.getByLabelText("Compare original"));
    expect(screen.getByTestId("original-text")).toHaveTextContent("Bolt");
  });

  it("inserts and deletes rows", async () => {
    const { user } = setup();
    await user.click(cellEl("Bolt"));
    const rows = () => within(screen.getByTestId("editor-table")).getAllByRole("row").length;
    const before = rows();
    await user.click(screen.getByRole("button", { name: "Insert row below" }));
    expect(rows()).toBe(before + 1);
    await user.click(screen.getByRole("button", { name: "Delete row" }));
    expect(rows()).toBe(before);
  });

  it("merges two selected cells then splits them", async () => {
    const { user } = setup();
    await user.click(cellEl("Bolt"));
    await user.keyboard("{Control>}");
    await user.click(cellEl("0.35").previousElementSibling as HTMLElement);
    await user.keyboard("{/Control}");
    // Bolt and Nut are in one column but different rows: a valid rectangle
    await user.click(screen.getByRole("button", { name: "Merge selected cells" }));
    expect(screen.getByText(/Bolt Nut/)).toBeInTheDocument();
    await user.click(screen.getByText(/Bolt Nut/).closest("td,th")!);
    await user.click(screen.getByRole("button", { name: "Split cell" }));
    expect(screen.getByText(/Bolt Nut/).closest("td")).toHaveProperty("rowSpan", 1);
  });

  it("saves with the expected version and shows confirmation", async () => {
    let sent: { expected_version: number; cells: { text: string }[] } | undefined;
    server.use(
      http.put("/api/v1/tables/t1", async ({ request }) => {
        sent = (await request.json()) as typeof sent;
        return HttpResponse.json({ ...table(), version: 2, corrected: true });
      }),
    );
    const { user } = setup();
    await user.dblClick(cellEl("Bolt"));
    const input = screen.getByLabelText("Edit cell row 2 column 1");
    await user.clear(input);
    await user.type(input, "Screw{Enter}");
    await user.click(screen.getByRole("button", { name: /Save changes/ }));
    await screen.findByText(/Saved/i);
    expect(sent?.expected_version).toBe(1);
    expect(sent?.cells.some((c) => c.text === "Screw")).toBe(true);
  });

  it("surfaces a version conflict", async () => {
    server.use(
      http.put("/api/v1/tables/t1", () =>
        HttpResponse.json(
          { error: { code: "version_conflict", message: "Table was modified elsewhere" } },
          { status: 409 },
        ),
      ),
    );
    const { user } = setup();
    await user.dblClick(cellEl("Nut"));
    const input = screen.getByLabelText("Edit cell row 3 column 1");
    await user.clear(input);
    await user.type(input, "Washer{Enter}");
    await user.click(screen.getByRole("button", { name: /Save changes/ }));
    expect(await screen.findByText(/Someone else changed this table/)).toBeInTheDocument();
  });

  it("marks a flagged cell as reviewed via PATCH", async () => {
    let patched: unknown;
    server.use(
      http.patch("/api/v1/tables/t1/cells/c11", async ({ request }) => {
        patched = await request.json();
        return HttpResponse.json({});
      }),
    );
    const { user } = setup({ selectedKey: "c11" });
    await user.click(screen.getByRole("button", { name: /Mark reviewed/ }));
    await vi.waitFor(() => expect(patched).toEqual({ needs_review: false }));
  });

  it("explains why an invalid merge is refused", async () => {
    const { user } = setup();
    await user.click(cellEl("Item"));
    await user.keyboard("{Control>}");
    await user.click(cellEl("0.35"));
    await user.keyboard("{/Control}");
    await user.click(screen.getByRole("button", { name: "Merge selected cells" }));
    expect(await screen.findByRole("status")).toHaveTextContent(/complete rectangle/i);
  });
});
