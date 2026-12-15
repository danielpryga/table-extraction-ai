import { useQuery } from "@tanstack/react-query";
import * as Tabs from "@radix-ui/react-tabs";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge, EmptyState, ErrorState, Panel, Skeleton } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import type { BenchmarkRun } from "@/lib/types";
import { cn, pct, secs } from "@/lib/utils";

/* eslint-disable @typescript-eslint/no-explicit-any */
const TABS = [
  ["models", "Models"],
  ["benchmarks", "Benchmarks"],
  ["ocr", "OCR and preprocessing"],
  ["errors", "Error analysis"],
  ["training", "Training"],
] as const;
const tip = {
  contentStyle: {
    background: "var(--surface)",
    border: "1px solid var(--border)",
    borderRadius: 6,
    fontSize: 12,
  },
  cursor: { fill: "var(--muted)" },
};
const axis = {
  tickLine: false,
  axisLine: false,
  fontSize: 11,
  stroke: "var(--muted-foreground)",
} as const;
const num = (v: number | null | undefined, d = 3) => (v == null ? "—" : v.toFixed(d));

function Chart({
  title,
  label,
  data,
  keys,
  domain = [0, 1],
}: {
  title: string;
  label: string;
  data: any[];
  keys: { k: string; name: string; color: string }[];
  domain?: [number, number];
}) {
  return (
    <Panel title={title}>
      <div className="h-64 p-3" role="img" aria-label={label}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ left: -12, right: 4, top: 6 }}>
            <CartesianGrid vertical={false} stroke="var(--border)" />
            <XAxis dataKey="name" {...axis} />
            <YAxis domain={domain} {...axis} />
            <Tooltip {...tip} formatter={(v: any) => (typeof v === "number" ? v.toFixed(3) : v)} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {keys.map((k) => (
              <Bar key={k.k} dataKey={k.k} name={k.name} fill={k.color} radius={[2, 2, 0, 0]} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
}

function Provenance({ run }: { run: BenchmarkRun }) {
  const e = run.environment;
  return (
    <p
      className="rounded-md border border-border bg-surface-2 px-3 py-2 text-[12px] text-muted-foreground"
      data-testid="provenance"
    >
      Measured {run.created.slice(0, 10)} on <span className="num">{e.cpu_count}</span> logical
      CPUs, {e.ram_gb} GB RAM, device {e.device}, torch <span className="num">{e.torch}</span>.{" "}
      Dataset: <strong>synthetic</strong> test split (document-level, seeds{" "}
      {run.dataset.seed_ranges?.test?.join("–")}).
      {run.quick && (
        <Badge tone="warn" className="ml-2">
          quick run: tiny sample, not representative
        </Badge>
      )}{" "}
      {run.notes}
    </p>
  );
}

function Benchmarks({ run }: { run: BenchmarkRun }) {
  const det = run.experiments.detection,
    st = run.experiments.structure;
  const detRows = det
    ? Object.entries(det.methods).map(([name, m]: [string, any]) => ({
        name: name.replace(/_/g, " "),
        Precision: m.precision,
        Recall: m.recall,
        F1: m.f1,
        "AP@0.5": m.ap50,
        "mAP@.5:.95": m.map_50_95,
      }))
    : [];
  const byStyle = det
    ? ["full", "horizontal", "none"].map((b) => ({
        name: b,
        ...Object.fromEntries(
          Object.entries(det.methods).map(([n, m]: [string, any]) => [
            n,
            m.by_border_style?.[b]?.recall ?? null,
          ]),
        ),
      }))
    : [];
  const stRows = st
    ? ["full", "horizontal", "none"].map((b) => ({
        name: b,
        TEDS: st.by_border_style[b]?.teds,
        "GriTS-Top": st.by_border_style[b]?.grits_top,
        "GriTS-Con": st.by_border_style[b]?.grits_con,
        "Cell acc.": st.by_border_style[b]?.cell_acc,
      }))
    : [];
  const hist = det?.methods.table_transformer?.score_histogram;
  return (
    <div className="grid gap-4">
      <Provenance run={run} />
      {det && (
        <>
          <div className="grid gap-4 xl:grid-cols-2">
            <Chart
              title="Table detection at IoU 0.5"
              label="Precision, recall and F1 per detection method"
              data={detRows}
              keys={[
                { k: "Precision", name: "Precision", color: "var(--chart-1,#2457c5)" },
                { k: "Recall", name: "Recall", color: "var(--ok)" },
                { k: "F1", name: "F1", color: "var(--warn)" },
              ]}
            />
            <Chart
              title="Detection recall by border style"
              label="Recall for each method and border style"
              data={byStyle}
              keys={Object.keys(det.methods).map((n, i) => ({
                k: n,
                name: n.replace(/_/g, " "),
                color: i ? "var(--primary)" : "var(--muted-foreground)",
              }))}
            />
          </div>
          <Panel title="Detection and speed" className="overflow-x-auto">
            <table className="w-full text-[13px]">
              <thead className="text-left text-[12px] text-muted-foreground">
                <tr>
                  {[
                    "Method",
                    "P",
                    "R",
                    "F1",
                    "mean IoU",
                    "AP@0.5",
                    "mAP@.5:.95",
                    "median latency",
                    "p95 latency",
                  ].map((h) => (
                    <th key={h} className="px-3 py-2 font-medium">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(det.methods).map(([n, m]: [string, any]) => (
                  <tr key={n} className="border-t border-border">
                    <td className="px-3 py-2">{n.replace(/_/g, " ")}</td>
                    {[m.precision, m.recall, m.f1, m.mean_iou, m.ap50, m.map_50_95].map(
                      (v: number, i: number) => (
                        <td key={i} className="num px-3">
                          {num(v)}
                        </td>
                      ),
                    )}
                    <td className="num px-3">{secs(m.latency.median_s)}</td>
                    <td className="num px-3">{secs(m.latency.p95_s)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="border-t border-border px-3 py-2 text-[12px] text-muted-foreground">
              {det.n_documents} documents. Latency is per page image on CPU after a warm-up call.
            </p>
          </Panel>
          {hist && (
            <Panel title="Table Transformer detection confidence distribution">
              <div
                className="h-52 p-3"
                role="img"
                aria-label="Histogram of detection confidence scores"
              >
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={hist.counts.map((c: number, i: number) => ({
                      name: hist.edges[i].toFixed(1),
                      count: c,
                    }))}
                    margin={{ left: -18 }}
                  >
                    <CartesianGrid vertical={false} stroke="var(--border)" />
                    <XAxis dataKey="name" {...axis} />
                    <YAxis allowDecimals={false} {...axis} />
                    <Tooltip {...tip} />
                    <Bar
                      dataKey="count"
                      name="Detections"
                      fill="var(--primary)"
                      radius={[2, 2, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          )}
        </>
      )}
      {st && (
        <>
          <Chart
            title="Structure recognition by border style"
            label="TEDS, GriTS and cell accuracy per border style"
            data={stRows}
            keys={[
              { k: "TEDS", name: "TEDS", color: "var(--primary)" },
              { k: "GriTS-Top", name: "GriTS-Top", color: "var(--ok)" },
              { k: "GriTS-Con", name: "GriTS-Con", color: "var(--warn)" },
              { k: "Cell acc.", name: "Cell accuracy", color: "var(--muted-foreground)" },
            ]}
          />
          <Panel title="Structure summary">
            <dl className="grid grid-cols-2 gap-px bg-border md:grid-cols-5">
              {(
                [
                  ["TEDS", st.overall.teds],
                  ["GriTS-Top", st.overall.grits_top],
                  ["GriTS-Con", st.overall.grits_con],
                  ["Exact tables", st.overall.exact],
                  ["Shape correct", st.overall.shape_ok],
                ] as [string, number][]
              ).map(([l, v]) => (
                <div key={l} className="bg-surface px-4 py-3">
                  <dt className="text-[12px] text-muted-foreground">{l}</dt>
                  <dd className="num text-[20px]">{pct(v)}</dd>
                </div>
              ))}
            </dl>
            <p className="border-t border-border px-4 py-2 text-[12px] text-muted-foreground">
              {st.n_documents} documents; oracle detection and native PDF text, so only structure is
              measured. Median latency {secs(st.latency.median_s)} per page.
            </p>
          </Panel>
        </>
      )}
    </div>
  );
}

function OcrPrep({ run }: { run: BenchmarkRun }) {
  const ocr = run.experiments.ocr,
    pre = run.experiments.preprocessing;
  if (!ocr && !pre)
    return (
      <EmptyState title="OCR and preprocessing experiments were not run">
        Run <code>python benchmarks/run_benchmarks.py --experiments ocr preprocessing</code>.
      </EmptyState>
    );
  const engines = ocr ? (Object.entries(ocr.engines) as [string, any][]) : [];
  const variants = pre?.variants ? (Object.entries(pre.variants) as [string, any][]) : [];
  return (
    <div className="grid gap-4">
      <Provenance run={run} />
      {ocr && (
        <Panel title="OCR engines" className="overflow-x-auto">
          <table className="w-full text-[13px]">
            <thead className="text-left text-[12px] text-muted-foreground">
              <tr>
                {[
                  "Engine",
                  "Status",
                  "CER",
                  "WER",
                  "Cell exact match",
                  "Confidence (correct / wrong)",
                  "Median time / doc",
                ].map((h) => (
                  <th key={h} className="px-3 py-2 font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {engines.map(([n, e]) =>
                e.status === "ok" ? (
                  <tr key={n} className="border-t border-border">
                    <td className="px-3 py-2">{n}</td>
                    <td>
                      <Badge tone="ok">measured</Badge>
                    </td>
                    <td className="num px-3">{num(e.cer)}</td>
                    <td className="num px-3">{num(e.wer)}</td>
                    <td className="num px-3">{pct(e.cell_exact_match)}</td>
                    <td className="num px-3">
                      {num(e.mean_confidence_correct, 2)} / {num(e.mean_confidence_incorrect, 2)}
                    </td>
                    <td className="num px-3">{secs(e.latency_per_document.median_s)}</td>
                  </tr>
                ) : (
                  <tr key={n} className="border-t border-border">
                    <td className="px-3 py-2">{n}</td>
                    <td>
                      <Badge tone="warn">unavailable</Badge>
                    </td>
                    <td colSpan={5} className="px-3 text-[12px] text-muted-foreground">
                      {e.reason}
                    </td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
          <p className="border-t border-border px-3 py-2 text-[12px] text-muted-foreground">
            {ocr.n_documents} scanned documents. {ocr.conditions}.
          </p>
        </Panel>
      )}
      {variants.length > 0 && (
        <Chart
          title="Preprocessing configurations"
          label="Cell exact match per preprocessing variant"
          data={variants.map(([n, v]) => ({
            name: n,
            "Cell exact match": v.cell_exact_match,
            "Table shape correct": v.table_shape_correct,
          }))}
          keys={[
            { k: "Cell exact match", name: "Cell exact match", color: "var(--primary)" },
            { k: "Table shape correct", name: "Table shape correct", color: "var(--ok)" },
          ]}
        />
      )}
    </div>
  );
}

function Errors({ run }: { run: BenchmarkRun }) {
  const st = run.experiments.structure;
  if (!st) return <EmptyState title="No structure results to analyse" />;
  const worst = [...st.per_document].sort((a: any, b: any) => a.teds - b.teds).slice(0, 8);
  const ws = st.by_merged_cells;
  return (
    <div className="grid gap-4">
      <Panel title="Merged cells vs. plain tables">
        <dl className="grid gap-px bg-border sm:grid-cols-2">
          {(
            [
              ["With spans", ws.with_spans],
              ["Without spans", ws.without_spans],
            ] as [string, any][]
          ).map(([l, v]) => (
            <div key={l} className="bg-surface px-4 py-3">
              <dt className="text-[12px] text-muted-foreground">
                {l} ({v.n} tables)
              </dt>
              <dd className="num">
                TEDS {v.n ? num(v.teds) : "—"} · exact tables {v.n ? pct(v.exact, 0) : "—"}
              </dd>
            </div>
          ))}
        </dl>
      </Panel>
      <Panel title="Lowest-scoring documents" className="overflow-x-auto">
        <table className="w-full text-[13px]">
          <thead className="text-left text-[12px] text-muted-foreground">
            <tr>
              {[
                "Seed",
                "Borders",
                "Spans",
                "TEDS",
                "GriTS-Top",
                "Cell acc.",
                "Shape",
                "Header rows",
              ].map((h) => (
                <th key={h} className="px-3 py-2 font-medium">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {worst.map((r: any) => (
              <tr key={r.seed} className="border-t border-border">
                <td className="num px-3 py-2">{r.seed}</td>
                <td className="px-3">{r.border}</td>
                <td className="px-3">{r.merged ? "yes" : "no"}</td>
                <td className="num px-3">{num(r.teds)}</td>
                <td className="num px-3">{num(r.grits_top)}</td>
                <td className="num px-3">{num(r.cell_acc)}</td>
                <td className="px-3">{r.shape_ok ? "ok" : <Badge tone="bad">wrong</Badge>}</td>
                <td className="px-3">
                  {r.header_rows_ok ? "ok" : <Badge tone="bad">wrong</Badge>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </div>
  );
}

function Training() {
  const q = useQuery({ queryKey: ["training"], queryFn: api.trainingRuns });
  if (q.isLoading) return <Skeleton className="h-40" />;
  if (!q.data?.length)
    return (
      <EmptyState title="No training runs recorded">
        Loss curves appear here only from real runs logged under <code>runs/*/metrics.jsonl</code>{" "}
        by <code>ml/training/train.py</code>. Nothing is shown until you train.
      </EmptyState>
    );
  return (
    <div className="grid gap-4">
      {q.data.map((r) => (
        <Panel key={r.id} title={`${r.id} (${r.task})`}>
          <div
            className="h-60 p-3"
            role="img"
            aria-label={`Training and validation loss for ${r.id}`}
          >
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={r.metrics} margin={{ left: -12 }}>
                <CartesianGrid vertical={false} stroke="var(--border)" />
                <XAxis dataKey="epoch" {...axis} />
                <YAxis {...axis} />
                <Tooltip {...tip} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line dataKey="train_loss" name="Train loss" stroke="var(--primary)" dot={false} />
                <Line dataKey="val_loss" name="Validation loss" stroke="var(--warn)" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      ))}
    </div>
  );
}

export default function Lab() {
  const models = useQuery({ queryKey: ["models"], queryFn: api.models });
  const bench = useQuery({ queryKey: ["benchmarks"], queryFn: api.benchmarks });
  const runs = bench.data ?? [];
  const run = runs.find((r) => !r.quick) ?? runs[0];

  return (
    <div className="grid gap-4">
      <header>
        <h1 className="text-[20px] font-semibold">Model lab</h1>
        <p className="text-[13px] text-muted-foreground">
          Every figure here is read from a benchmark file produced on this machine. No file, no
          numbers.
        </p>
      </header>
      <Tabs.Root defaultValue="models">
        <Tabs.List
          className="mb-4 flex gap-1 overflow-x-auto border-b border-border"
          aria-label="Model lab sections"
        >
          {TABS.map(([v, l]) => (
            <Tabs.Trigger
              key={v}
              value={v}
              className={cn(
                "border-b-2 border-transparent px-3 py-2 text-[13px] font-medium whitespace-nowrap text-muted-foreground hover:text-foreground data-[state=active]:border-primary data-[state=active]:text-foreground",
              )}
            >
              {l}
            </Tabs.Trigger>
          ))}
        </Tabs.List>
        <Tabs.Content value="models">
          {models.isError ? (
            <ErrorState error={models.error} onRetry={() => models.refetch()} />
          ) : !models.data ? (
            <Skeleton className="h-48" />
          ) : (
            <div className="grid gap-3 lg:grid-cols-2">
              {models.data.map((m) => (
                <Panel
                  key={m.id}
                  title={m.id}
                  action={
                    <div className="flex gap-1.5">
                      <Badge>{m.task}</Badge>
                      <Badge tone="info">{m.license}</Badge>
                      {m.weights_cached === false && (
                        <Badge tone="warn">weights download on first use</Badge>
                      )}
                      {m.available === false && <Badge tone="warn">not installed</Badge>}
                    </div>
                  }
                >
                  <div className="grid gap-1.5 p-4 text-[13px]">
                    <p>{m.description}</p>
                    <p className="text-muted-foreground">
                      {m.family}
                      {m.params_m ? ` · ${m.params_m}M parameters` : ""}
                    </p>
                    {m.config && Object.keys(m.config).length > 0 && (
                      <p className="num text-[12px] text-muted-foreground">
                        {Object.entries(m.config)
                          .map(([k, v]) => `${k}=${String(v)}`)
                          .join("  ")}
                      </p>
                    )}
                  </div>
                </Panel>
              ))}
            </div>
          )}
          {run && (
            <div className="mt-4">
              <Panel title="Dataset">
                <dl className="grid gap-x-6 gap-y-1 p-4 text-[13px] sm:grid-cols-[auto_1fr]">
                  <dt className="text-muted-foreground">Source</dt>
                  <dd>{run.dataset.generator} (synthetic, seeded)</dd>
                  <dt className="text-muted-foreground">Split</dt>
                  <dd>
                    {run.dataset.split_level}-level; train{" "}
                    {run.dataset.seed_ranges.train?.join("–")}, val{" "}
                    {run.dataset.seed_ranges.val?.join("–")}, test{" "}
                    {run.dataset.seed_ranges.test?.join("–")}
                  </dd>
                  <dt className="text-muted-foreground">Real datasets</dt>
                  <dd>
                    PubTables-1M and FinTabNet are supported by{" "}
                    <code>scripts/download_datasets.py</code>; no results on them are reported here.
                  </dd>
                </dl>
              </Panel>
            </div>
          )}
        </Tabs.Content>
        <Tabs.Content value="benchmarks">
          {bench.isError ? (
            <ErrorState error={bench.error} onRetry={() => bench.refetch()} />
          ) : bench.isLoading ? (
            <Skeleton className="h-48" />
          ) : !run ? (
            <NoBench />
          ) : (
            <Benchmarks run={run} />
          )}
        </Tabs.Content>
        <Tabs.Content value="ocr">{!run ? <NoBench /> : <OcrPrep run={run} />}</Tabs.Content>
        <Tabs.Content value="errors">{!run ? <NoBench /> : <Errors run={run} />}</Tabs.Content>
        <Tabs.Content value="training">
          <Training />
        </Tabs.Content>
      </Tabs.Root>
      <p className="text-[12px] text-muted-foreground">
        To inspect predictions visually, open any processed document from{" "}
        <Link className="text-primary" to="/history">
          History
        </Link>
        : detected tables, cell boxes, OCR words and confidence are drawn on the page.
      </p>
    </div>
  );
}

const NoBench = () => (
  <EmptyState title="No benchmark results found">
    Run <code>python benchmarks/run_benchmarks.py</code>; results are written to{" "}
    <code>benchmarks/results/</code> and appear here.
  </EmptyState>
);
