import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Button, EmptyState, ErrorState, Panel, Skeleton } from "@/components/ui/primitives";
import { statusTone } from "@/lib/status";
import { api } from "@/lib/api";
import { pct, secs, when } from "@/lib/utils";

function Metric({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="px-4 py-3" data-testid={`metric-${label.toLowerCase().replace(/\W+/g, "-")}`}>
      <dt className="text-[12px] text-muted-foreground">{label}</dt>
      <dd className="num mt-0.5 text-[22px] font-medium leading-tight">{value}</dd>
      {note && <p className="text-[11.5px] text-muted-foreground">{note}</p>}
    </div>
  );
}

export default function Dashboard() {
  const overview = useQuery({
    queryKey: ["overview"],
    queryFn: api.overview,
    refetchInterval: 10_000,
  });
  const recent = useQuery({
    queryKey: ["jobs", "recent"],
    queryFn: () => api.jobs({ limit: 8 }),
    refetchInterval: 10_000,
  });

  if (overview.isError)
    return <ErrorState error={overview.error} onRetry={() => overview.refetch()} />;
  const o = overview.data;

  return (
    <div className="grid gap-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-[20px] font-semibold">Overview</h1>
          <p className="text-[13px] text-muted-foreground">
            Everything runs locally; no document leaves this machine.
          </p>
        </div>
        <Link to="/upload">
          <Button variant="primary">Process documents</Button>
        </Link>
      </header>

      {!o ? (
        <Skeleton className="h-24" />
      ) : o.documents === 0 ? (
        <Panel>
          <EmptyState
            title="No documents processed yet"
            action={
              <Link to="/upload">
                <Button variant="primary">Upload a document</Button>
              </Link>
            }
          >
            Upload a PDF, PNG, JPEG or TIFF. Detected tables appear here with their confidence and
            review status.
          </EmptyState>
        </Panel>
      ) : (
        <>
          <Panel>
            <dl className="grid grid-cols-2 divide-x divide-y divide-border md:grid-cols-3 md:divide-y-0 xl:grid-cols-6 [&>div]:border-border">
              <Metric label="Documents" value={String(o.documents)} />
              <Metric label="Tables extracted" value={String(o.tables)} />
              <Metric label="Success rate" value={pct(o.success_rate, 0)} note="finished jobs" />
              <Metric
                label="Avg. processing"
                value={secs(o.avg_processing_s)}
                note="per document"
              />
              <Metric
                label="Avg. OCR confidence"
                value={pct(o.avg_ocr_confidence)}
                note="recognised cells"
              />
              <Metric
                label="Need review"
                value={String(o.tables_needing_review)}
                note={`${o.cells_needing_review} cells flagged`}
              />
            </dl>
          </Panel>

          <div className="grid gap-5 lg:grid-cols-[1.6fr_1fr]">
            <Panel title="Processing history">
              <div className="h-60 p-3" role="img" aria-label="Jobs per day, succeeded and failed">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={o.history} margin={{ left: -18, right: 4, top: 6 }}>
                    <CartesianGrid vertical={false} stroke="var(--border)" />
                    <XAxis
                      dataKey="date"
                      tickLine={false}
                      axisLine={false}
                      fontSize={11}
                      stroke="var(--muted-foreground)"
                    />
                    <YAxis
                      allowDecimals={false}
                      tickLine={false}
                      axisLine={false}
                      fontSize={11}
                      stroke="var(--muted-foreground)"
                    />
                    <Tooltip
                      cursor={{ fill: "var(--muted)" }}
                      contentStyle={{
                        background: "var(--surface)",
                        border: "1px solid var(--border)",
                        borderRadius: 6,
                        fontSize: 12,
                      }}
                    />
                    <Bar dataKey="succeeded" stackId="a" fill="var(--ok)" name="Succeeded" />
                    <Bar dataKey="failed" stackId="a" fill="var(--bad)" name="Failed" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
            <Panel title="Document types">
              <ul className="grid gap-2.5 p-4">
                {Object.entries(o.document_kinds).map(([k, n]) => (
                  <li key={k} className="grid gap-1">
                    <div className="flex justify-between text-[13px]">
                      <span>{k.replace(/_/g, " ")}</span>
                      <span className="num">{n}</span>
                    </div>
                    <div className="h-1.5 rounded-full bg-muted">
                      <div
                        className="h-full rounded-full bg-primary"
                        style={{ width: `${(n / o.documents) * 100}%` }}
                      />
                    </div>
                  </li>
                ))}
              </ul>
            </Panel>
          </div>

          <div className="grid gap-5 lg:grid-cols-[1.6fr_1fr]">
            <Panel
              title="Recent jobs"
              action={
                <Link className="text-[12px] text-primary" to="/history">
                  View all
                </Link>
              }
            >
              <ul className="divide-y divide-border">
                {recent.data?.items.map((j) => (
                  <li key={j.id} className="flex items-center justify-between gap-3 px-4 py-2.5">
                    <div className="min-w-0">
                      <Link
                        className="block truncate font-medium hover:text-primary"
                        to={`/documents/${j.document_id}`}
                      >
                        {j.filename}
                      </Link>
                      <p className="text-[12px] text-muted-foreground">{when(j.created_at)}</p>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="num text-[12px] text-muted-foreground">
                        {j.n_tables ?? 0} tables · {secs(j.duration_s)}
                      </span>
                      <Badge tone={statusTone(j.status)}>{j.status}</Badge>
                    </div>
                  </li>
                )) ?? (
                  <li className="p-4">
                    <Skeleton className="h-10" />
                  </li>
                )}
              </ul>
            </Panel>
            <Panel title="Model usage">
              <table className="w-full text-[13px]">
                <thead className="text-left text-[12px] text-muted-foreground">
                  <tr>
                    <th className="px-4 py-2 font-medium">Model</th>
                    <th className="py-2 font-medium">Jobs</th>
                    <th className="px-4 py-2 text-right font-medium">Avg. time</th>
                  </tr>
                </thead>
                <tbody>
                  {o.model_stats.map((m) => (
                    <tr key={m.model} className="border-t border-border">
                      <td className="px-4 py-2 break-all">{m.model}</td>
                      <td className="num">{m.jobs}</td>
                      <td className="num px-4 text-right">{secs(m.avg_duration_s)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="border-t border-border px-4 py-2 text-[12px] text-muted-foreground">
                Measured from your own jobs. Benchmark accuracy is on the{" "}
                <Link className="text-primary" to="/lab">
                  Model lab
                </Link>{" "}
                page.
              </p>
            </Panel>
          </div>
        </>
      )}
    </div>
  );
}
