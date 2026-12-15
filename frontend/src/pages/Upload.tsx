import { useMutation, useQueries, useQueryClient } from "@tanstack/react-query";
import { FileUp, X } from "lucide-react";
import { useCallback, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Badge,
  Button,
  EmptyState,
  Field,
  Input,
  Panel,
  Progress,
  Select,
  statusTone,
} from "@/components/ui/primitives";
import { ApiError, api } from "@/lib/api";
import type { Job, ProcessingOptions } from "@/lib/types";
import { bytes } from "@/lib/utils";

export const MAX_MB = 50;
const ACCEPT = ["application/pdf", "image/png", "image/jpeg", "image/tiff"];

export function validateFile(f: File): string | null {
  if (!ACCEPT.includes(f.type) && !/\.(pdf|png|jpe?g|tiff?)$/i.test(f.name))
    return "Unsupported type. Use PDF, PNG, JPEG or TIFF.";
  if (f.size > MAX_MB * 1024 * 1024) return `Larger than ${MAX_MB} MB.`;
  if (f.size === 0) return "File is empty.";
  return null;
}

interface Item {
  file: File;
  error: string | null;
  jobId?: string;
  docId?: string;
  uploadError?: string;
}

export default function UploadPage() {
  const qc = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const [items, setItems] = useState<Item[]>([]);
  const [drag, setDrag] = useState(false);
  const [opts, setOpts] = useState<Partial<ProcessingOptions>>({
    ocr_engine: "auto",
    languages: ["en"],
    detector: "tatr",
    pages: null,
    dpi: 200,
  });

  const add = useCallback((files: FileList | File[]) => {
    setItems((cur) => [
      ...cur,
      ...Array.from(files).map((file) => ({ file, error: validateFile(file) })),
    ]);
  }, []);

  const start = useMutation({
    mutationFn: async () => {
      const next = [...items];
      for (let i = 0; i < next.length; i++) {
        if (next[i].error || next[i].jobId) continue;
        try {
          const r = await api.upload(next[i].file, { ...opts, pages: opts.pages || null });
          next[i] = { ...next[i], jobId: r.job.id, docId: r.document.id };
        } catch (e) {
          next[i] = {
            ...next[i],
            uploadError: e instanceof ApiError ? e.message : "Upload failed",
          };
        }
        setItems([...next]);
      }
      qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });

  const jobs = useQueries({
    queries: items
      .filter((i) => i.jobId)
      .map((i) => ({
        queryKey: ["job", i.jobId],
        queryFn: () => api.job(i.jobId!),
        refetchInterval: (q: { state: { data?: Job } }) =>
          ["succeeded", "failed", "cancelled"].includes(q.state.data?.status ?? "") ? false : 1000,
      })),
  });
  const jobById = Object.fromEntries(jobs.flatMap((q) => (q.data ? [[q.data.id, q.data]] : [])));
  const cancel = useMutation({
    mutationFn: (id: string) => api.cancelJob(id),
    onSuccess: (j) => qc.setQueryData(["job", j.id], j),
  });

  const pending = items.filter((i) => !i.error && !i.jobId).length;
  const toggleLang = (l: "en" | "pl") =>
    setOpts((o) => {
      const cur = o.languages ?? [];
      const next = cur.includes(l) ? cur.filter((x) => x !== l) : [...cur, l];
      return { ...o, languages: next.length ? next : cur };
    });

  return (
    <div className="grid gap-5">
      <header>
        <h1 className="text-[20px] font-semibold">Upload documents</h1>
        <p className="text-[13px] text-muted-foreground">
          PDF, PNG, JPEG or TIFF, up to {MAX_MB} MB each. Files are validated by content, not by
          extension.
        </p>
      </header>

      <div className="grid gap-5 xl:grid-cols-[1.5fr_1fr]">
        <div className="grid content-start gap-5">
          <div
            role="button"
            tabIndex={0}
            aria-label="Drop files here or press Enter to browse"
            onClick={() => input.current?.click()}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              add(e.dataTransfer.files);
            }}
            className={`flex cursor-pointer flex-col items-center gap-2 rounded-lg border-2 border-dashed px-6 py-10 text-center transition-colors ${drag ? "border-primary bg-primary/6" : "border-border bg-surface hover:border-primary/60"}`}
          >
            <FileUp className="size-7 text-muted-foreground" aria-hidden />
            <p className="font-medium">Drop files here, or click to browse</p>
            <p className="text-[12px] text-muted-foreground">
              Multiple files are processed one after another
            </p>
            <input
              ref={input}
              type="file"
              multiple
              hidden
              data-testid="file-input"
              accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,application/pdf,image/*"
              onChange={(e) => {
                if (e.target.files) add(e.target.files);
                e.target.value = "";
              }}
            />
          </div>

          <Panel
            title={`Queue (${items.length})`}
            action={
              <div className="flex gap-2">
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={!items.length}
                  onClick={() => setItems([])}
                >
                  Clear
                </Button>
                <Button
                  size="sm"
                  variant="primary"
                  disabled={!pending || start.isPending}
                  onClick={() => start.mutate()}
                >
                  {start.isPending
                    ? "Uploading…"
                    : `Process ${pending || ""} file${pending === 1 ? "" : "s"}`}
                </Button>
              </div>
            }
          >
            {items.length === 0 ? (
              <EmptyState title="No files selected">
                Add files above, choose options, then start processing.
              </EmptyState>
            ) : (
              <ul className="divide-y divide-border">
                {items.map((it, idx) => {
                  const job = it.jobId ? jobById[it.jobId] : undefined;
                  const active = job && (job.status === "queued" || job.status === "running");
                  return (
                    <li key={idx} className="grid gap-1.5 px-4 py-3" data-testid="queue-item">
                      <div className="flex items-center justify-between gap-3">
                        <div className="min-w-0">
                          <p className="truncate font-medium">{it.file.name}</p>
                          <p className="num text-[12px] text-muted-foreground">
                            {bytes(it.file.size)}
                          </p>
                        </div>
                        <div className="flex items-center gap-2">
                          {it.error && <Badge tone="bad">{it.error}</Badge>}
                          {it.uploadError && <Badge tone="bad">{it.uploadError}</Badge>}
                          {job && <Badge tone={statusTone(job.status)}>{job.status}</Badge>}
                          {active && (
                            <Button
                              size="sm"
                              variant="danger"
                              onClick={() => cancel.mutate(job.id)}
                            >
                              Cancel
                            </Button>
                          )}
                          {job?.status === "succeeded" && (
                            <Link to={`/documents/${it.docId}`}>
                              <Button size="sm">Open</Button>
                            </Link>
                          )}
                          {!it.jobId && (
                            <Button
                              size="icon"
                              variant="ghost"
                              aria-label={`Remove ${it.file.name}`}
                              onClick={() => setItems((c) => c.filter((_, i) => i !== idx))}
                            >
                              <X />
                            </Button>
                          )}
                        </div>
                      </div>
                      {job && (job.status === "running" || job.status === "queued") && (
                        <>
                          <Progress value={job.progress} label={`Progress for ${it.file.name}`} />
                          <p className="text-[12px] text-muted-foreground">{job.message}</p>
                        </>
                      )}
                      {job?.status === "failed" && (
                        <p role="alert" className="text-[12px] text-bad">
                          {job.error}
                        </p>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </Panel>
        </div>

        <Panel title="Processing options">
          <form className="grid gap-3.5 p-4" onSubmit={(e) => e.preventDefault()}>
            <Field label="Table detection model">
              <Select
                value={opts.detector}
                onChange={(e) =>
                  setOpts({ ...opts, detector: e.target.value as ProcessingOptions["detector"] })
                }
              >
                <option value="tatr">Table Transformer (recommended)</option>
                <option value="classical">Classical OpenCV (bordered tables only)</option>
              </Select>
            </Field>
            <Field
              label="OCR engine"
              hint="Native PDF text is always used when a page has a text layer."
            >
              <Select
                value={opts.ocr_engine}
                onChange={(e) =>
                  setOpts({
                    ...opts,
                    ocr_engine: e.target.value as ProcessingOptions["ocr_engine"],
                  })
                }
              >
                <option value="auto">Automatic</option>
                <option value="paddleocr">PaddleOCR</option>
                <option value="tesseract">Tesseract</option>
                <option value="native">Native PDF text only</option>
              </Select>
            </Field>
            <fieldset className="grid gap-1.5">
              <legend className="mb-1 text-[12px] font-medium text-muted-foreground">
                Languages
              </legend>
              {(["en", "pl"] as const).map((l) => (
                <label key={l} className="flex items-center gap-2 text-[13px]">
                  <input
                    type="checkbox"
                    checked={opts.languages?.includes(l)}
                    onChange={() => toggleLang(l)}
                  />
                  {l === "en" ? "English" : "Polish"}
                </label>
              ))}
            </fieldset>
            <Field label="Pages" hint="Optional, e.g. 1-3,5. Empty means all pages.">
              <Input
                value={opts.pages ?? ""}
                placeholder="All pages"
                onChange={(e) => setOpts({ ...opts, pages: e.target.value })}
              />
            </Field>
            <Field label="Render resolution (DPI)">
              <Input
                type="number"
                min={72}
                max={400}
                value={opts.dpi}
                onChange={(e) => setOpts({ ...opts, dpi: Number(e.target.value) })}
              />
            </Field>
          </form>
        </Panel>
      </div>
    </div>
  );
}
