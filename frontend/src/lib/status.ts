// Status and confidence helpers (kept out of component files so Fast Refresh keeps working).

export function statusTone(s: string): "neutral" | "ok" | "warn" | "bad" | "info" {
  return s === "succeeded"
    ? "ok"
    : s === "failed"
      ? "bad"
      : s === "running"
        ? "info"
        : s === "cancelled"
          ? "warn"
          : "neutral";
}

/** Confidence → semantic colour (also used for SVG strokes via CSS variables). */
export function confidenceLevel(c: number): "ok" | "warn" | "bad" {
  return c >= 0.9 ? "ok" : c >= 0.7 ? "warn" : "bad";
}
export const confidenceVar = (c: number) => `var(--${confidenceLevel(c)})`;
