import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  type ColumnDef,
  flexRender,
  getCoreRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowDown, ArrowUp, ChevronDown, ChevronRight, RotateCcw } from "lucide-react";
import { Fragment, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  Badge,
  Button,
  EmptyState,
  ErrorState,
  Input,
  Panel,
  Select,
  Skeleton,
} from "@/components/ui/primitives";
import { statusTone } from "@/lib/status";
import { api } from "@/lib/api";
import type { Job } from "@/lib/types";
import { bytes, secs, when } from "@/lib/utils";

const PAGE = 10;
const SORTABLE: Record<string, string> = {
  created_at: "created_at",
  duration_s: "duration_s",
  status: "status",
};

export default function History() {
  const qc = useQueryClient();
  const [q, setQ] = useState("");
  const [status, setStatus] = useState("");
  const [sorting, setSorting] = useState<SortingState>([{ id: "created_at", desc: true }]);
  const [page, setPage] = useState(0);
  const [open, setOpen] = useState<string | null>(null);

  const sort = sorting[0];
  const query = useQuery({
    queryKey: ["jobs", { q, status, sort, page }],
    queryFn: () =>
      api.jobs({
        q,
        status,
        sort: sort?.id,
        desc: sort?.desc ?? true,
        limit: PAGE,
        offset: page * PAGE,
      }),
    placeholderData: keepPreviousData,
    refetchInterval: 5000,
  });
  const exportsQ = useQuery({ queryKey: ["exports"], queryFn: () => api.exports() });
  const reprocess = useMutation({
    mutationFn: (id: string) => api.reprocess(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });

  const columns = useMemo<ColumnDef<Job>[]>(
    () => [
      {
        id: "expand",
        header: "",
        enableSorting: false,
        cell: ({ row }) => (
          <Button
            size="icon"
            variant="ghost"
            aria-label={open === row.original.id ? "Hide details" : "Show details"}
            aria-expanded={open === row.original.id}
            onClick={() => setOpen(open === row.original.id ? null : row.original.id)}
          >
            {open === row.original.id ? <ChevronDown /> : <ChevronRight />}
          </Button>
        ),
      },
      {
        id: "filename",
        header: "Document",
        enableSorting: false,
        cell: ({ row }) => (
          <Link
            className="font-medium hover:text-primary"
            to={`/documents/${row.original.document_id}`}
          >
            {row.original.filename}
          </Link>
        ),
      },
      {
        id: "status",
        header: "Status",
        cell: ({ row }) => (
          <Badge tone={statusTone(row.original.status)}>{row.original.status}</Badge>
        ),
      },
      {
        id: "created_at",
        header: "Started",
        cell: ({ row }) => (
          <span className="text-muted-foreground">{when(row.original.created_at)}</span>
        ),
      },
      {
        id: "duration_s",
        header: "Duration",
        cell: ({ row }) => <span className="num">{secs(row.original.duration_s)}</span>,
      },
      {
        id: "tables",
        header: "Tables",
        enableSorting: false,
        cell: ({ row }) => <span className="num">{row.original.n_tables ?? 0}</span>,
      },
      {
        id: "model",
        header: "Model version",
        enableSorting: false,
        cell: ({ row }) => (
          <span className="text-[12px] break-all text-muted-foreground">
            {row.original.model_version ?? "—"}
          </span>
        ),
      },
      {
        id: "actions",
        header: "",
        enableSorting: false,
        cell: ({ row }) => (
          <Button
            size="sm"
            disabled={reprocess.isPending || ["queued", "running"].includes(row.original.status)}
            onClick={() => reprocess.mutate(row.original.id)}
          >
            <RotateCcw /> Reprocess
          </Button>
        ),
      },
    ],
    [open, reprocess],
  );

  const rows = query.data?.items ?? [];
  // TanStack Table v8 returns unmemoizable functions; the React Compiler skips this component, which is intended.
  // eslint-disable-next-line react-hooks/incompatible-library
  const table = useReactTable({
    data: rows,
    columns,
    state: { sorting },
    onSortingChange: (s) => {
      setSorting(s);
      setPage(0);
    },
    getCoreRowModel: getCoreRowModel(),
    manualSorting: true,
    enableSortingRemoval: false,
  });
  const total = query.data?.total ?? 0;

  return (
    <div className="grid gap-5">
      <header>
        <h1 className="text-[20px] font-semibold">Processing history</h1>
      </header>
      <Panel>
        <div className="flex flex-wrap gap-2 border-b border-border p-3">
          <Input
            aria-label="Search documents"
            className="max-w-xs"
            placeholder="Search by file name"
            value={q}
            onChange={(e) => {
              setQ(e.target.value);
              setPage(0);
            }}
          />
          <Select
            aria-label="Filter by status"
            value={status}
            onChange={(e) => {
              setStatus(e.target.value);
              setPage(0);
            }}
          >
            <option value="">All statuses</option>
            {["queued", "running", "succeeded", "failed", "cancelled"].map((s) => (
              <option key={s}>{s}</option>
            ))}
          </Select>
        </div>
        {query.isError ? (
          <div className="p-4">
            <ErrorState error={query.error} onRetry={() => query.refetch()} />
          </div>
        ) : query.isLoading ? (
          <div className="grid gap-2 p-4">
            <Skeleton className="h-8" />
            <Skeleton className="h-8" />
            <Skeleton className="h-8" />
          </div>
        ) : rows.length === 0 ? (
          <EmptyState
            title={q || status ? "No jobs match these filters" : "No processing history yet"}
          >
            {q || status
              ? "Clear the search or status filter."
              : "Processed documents will be listed here."}
          </EmptyState>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-[13px]">
              <thead>
                {table.getHeaderGroups().map((hg) => (
                  <tr key={hg.id} className="text-left text-[12px] text-muted-foreground">
                    {hg.headers.map((h) => {
                      const sorted = h.column.getIsSorted();
                      return (
                        <th
                          key={h.id}
                          className="px-3 py-2 font-medium"
                          aria-sort={
                            sorted === "asc"
                              ? "ascending"
                              : sorted === "desc"
                                ? "descending"
                                : undefined
                          }
                        >
                          {h.column.getCanSort() && SORTABLE[h.id] ? (
                            <button
                              className="inline-flex items-center gap-1 hover:text-foreground"
                              onClick={h.column.getToggleSortingHandler()}
                            >
                              {flexRender(h.column.columnDef.header, h.getContext())}
                              {sorted === "asc" ? (
                                <ArrowUp className="size-3" />
                              ) : sorted === "desc" ? (
                                <ArrowDown className="size-3" />
                              ) : null}
                            </button>
                          ) : (
                            flexRender(h.column.columnDef.header, h.getContext())
                          )}
                        </th>
                      );
                    })}
                  </tr>
                ))}
              </thead>
              <tbody>
                {table.getRowModel().rows.map((r) => (
                  <Fragment key={r.id}>
                    <tr className="border-t border-border" data-testid="job-row">
                      {r.getVisibleCells().map((c) => (
                        <td key={c.id} className="px-3 py-2">
                          {flexRender(c.column.columnDef.cell, c.getContext())}
                        </td>
                      ))}
                    </tr>
                    {open === r.original.id && (
                      <tr className="bg-surface-2">
                        <td />
                        <td colSpan={7} className="px-3 py-3 text-[12.5px]">
                          <dl className="grid gap-x-6 gap-y-1 sm:grid-cols-[auto_1fr]">
                            <dt className="text-muted-foreground">Job id</dt>
                            <dd className="num break-all">{r.original.id}</dd>
                            <dt className="text-muted-foreground">Attempts</dt>
                            <dd className="num">{r.original.attempts}</dd>
                            {r.original.reprocess_of && (
                              <>
                                <dt className="text-muted-foreground">Reprocess of</dt>
                                <dd className="num break-all">{r.original.reprocess_of}</dd>
                              </>
                            )}
                            <dt className="text-muted-foreground">Options</dt>
                            <dd className="num break-all">{JSON.stringify(r.original.config)}</dd>
                            {r.original.error && (
                              <>
                                <dt className="text-bad">Error</dt>
                                <dd role="alert" className="text-bad">
                                  {r.original.error_code}: {r.original.error}
                                </dd>
                              </>
                            )}
                          </dl>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <footer className="flex items-center justify-between border-t border-border px-3 py-2 text-[12px] text-muted-foreground">
          <span className="num">
            {total
              ? `${page * PAGE + 1}–${Math.min(total, (page + 1) * PAGE)} of ${total}`
              : "0 jobs"}
          </span>
          <div className="flex gap-2">
            <Button size="sm" disabled={page === 0} onClick={() => setPage(page - 1)}>
              Previous
            </Button>
            <Button
              size="sm"
              disabled={(page + 1) * PAGE >= total}
              onClick={() => setPage(page + 1)}
            >
              Next
            </Button>
          </div>
        </footer>
      </Panel>

      <Panel title="Export history">
        {exportsQ.data?.items.length ? (
          <ul className="divide-y divide-border">
            {exportsQ.data.items.map((e) => (
              <li key={e.id} className="flex items-center justify-between px-4 py-2 text-[13px]">
                <span>
                  <Badge>{e.format}</Badge>{" "}
                  <Link className="ml-2 hover:text-primary" to={`/documents/${e.document_id}`}>
                    open document
                  </Link>
                </span>
                <span className="num text-muted-foreground">
                  {bytes(e.size_bytes)} · {when(e.created_at)}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <EmptyState title="No exports yet">
            Exports from the document viewer are recorded here.
          </EmptyState>
        )}
      </Panel>
    </div>
  );
}
