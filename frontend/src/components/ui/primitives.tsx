import { cva, type VariantProps } from "class-variance-authority";
import { AlertTriangle, Inbox } from "lucide-react";
import * as React from "react";
import { cn } from "@/lib/utils";

const button = cva(
  "inline-flex items-center justify-center gap-1.5 rounded-md text-[13px] font-medium whitespace-nowrap transition-colors disabled:pointer-events-none disabled:opacity-45 [&_svg]:size-4 [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        primary: "bg-primary text-primary-foreground hover:opacity-90",
        outline: "border border-border bg-surface hover:bg-muted",
        ghost: "hover:bg-muted",
        danger: "border border-bad/40 text-bad hover:bg-bad/10",
      },
      size: { sm: "h-7 px-2.5", md: "h-8 px-3", icon: "size-8" },
    },
    defaultVariants: { variant: "outline", size: "md" },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof button> {}
export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, type = "button", ...p }, ref) => (
    <button ref={ref} type={type} className={cn(button({ variant, size }), className)} {...p} />
  ),
);
Button.displayName = "Button";

export const Input = React.forwardRef<
  HTMLInputElement,
  React.InputHTMLAttributes<HTMLInputElement>
>(({ className, ...p }, ref) => (
  <input
    ref={ref}
    className={cn(
      "h-8 w-full rounded-md border border-border bg-surface px-2.5 text-[13px] placeholder:text-muted-foreground",
      className,
    )}
    {...p}
  />
));
Input.displayName = "Input";

export const Select = React.forwardRef<
  HTMLSelectElement,
  React.SelectHTMLAttributes<HTMLSelectElement>
>(({ className, ...p }, ref) => (
  <select
    ref={ref}
    className={cn("h-8 rounded-md border border-border bg-surface px-2 text-[13px]", className)}
    {...p}
  />
));
Select.displayName = "Select";

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="grid gap-1 text-[12px] font-medium text-muted-foreground">
      <span>{label}</span>
      {children}
      {hint && <span className="font-normal">{hint}</span>}
    </label>
  );
}

const tone = {
  neutral: "bg-muted text-foreground",
  ok: "bg-ok/12 text-ok",
  warn: "bg-warn/14 text-warn",
  bad: "bg-bad/12 text-bad",
  info: "bg-info/12 text-info",
} as const;
export function Badge({
  tone: t = "neutral",
  className,
  ...p
}: React.HTMLAttributes<HTMLSpanElement> & { tone?: keyof typeof tone }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-sm px-1.5 py-0.5 text-[11.5px] font-medium",
        tone[t],
        className,
      )}
      {...p}
    />
  );
}

export function statusTone(s: string): keyof typeof tone {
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

export function Progress({
  value,
  className,
  label,
}: {
  value: number;
  className?: string;
  label?: string;
}) {
  const v = Math.max(0, Math.min(1, value));
  return (
    <div
      role="progressbar"
      aria-label={label ?? "Progress"}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(v * 100)}
      className={cn("h-1.5 w-full overflow-hidden rounded-full bg-muted", className)}
    >
      <div
        className="h-full bg-primary transition-[width] duration-300"
        style={{ width: `${v * 100}%` }}
      />
    </div>
  );
}

export const Skeleton = ({ className }: { className?: string }) => (
  <div aria-hidden className={cn("animate-pulse rounded-md bg-muted", className)} />
);

export function Panel({
  title,
  action,
  children,
  className,
}: {
  title?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section className={cn("rounded-lg border border-border bg-surface", className)}>
      {(title || action) && (
        <header className="flex items-center justify-between border-b border-border px-4 py-2.5">
          {title && <h2 className="text-[13px] font-semibold">{title}</h2>}
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function EmptyState({
  title,
  children,
  action,
}: {
  title: string;
  children?: React.ReactNode;
  action?: React.ReactNode;
}) {
  return (
    <div
      className="flex flex-col items-center gap-2 px-6 py-12 text-center"
      data-testid="empty-state"
    >
      <Inbox className="size-7 text-muted-foreground" aria-hidden />
      <p className="font-medium">{title}</p>
      {children && <p className="max-w-md text-[13px] text-muted-foreground">{children}</p>}
      {action}
    </div>
  );
}

export function ErrorState({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const msg = error instanceof Error ? error.message : "Something went wrong";
  return (
    <div
      role="alert"
      className="flex items-start gap-3 rounded-lg border border-bad/40 bg-bad/8 p-4"
      data-testid="error-state"
    >
      <AlertTriangle className="mt-0.5 size-4 text-bad" aria-hidden />
      <div className="grid gap-1">
        <p className="font-medium text-bad">Could not load data</p>
        <p className="text-[13px] text-muted-foreground">{msg}</p>
        {onRetry && (
          <Button size="sm" className="mt-1 w-fit" onClick={onRetry}>
            Try again
          </Button>
        )}
      </div>
    </div>
  );
}

/** Confidence → semantic colour (also used for SVG strokes via CSS variables). */
export function confidenceLevel(c: number): "ok" | "warn" | "bad" {
  return c >= 0.9 ? "ok" : c >= 0.7 ? "warn" : "bad";
}
export const confidenceVar = (c: number) => `var(--${confidenceLevel(c)})`;
