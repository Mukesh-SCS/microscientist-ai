import type { ButtonHTMLAttributes, InputHTMLAttributes, PropsWithChildren, ReactNode } from "react";
import { cn } from "../lib/utils";

export function Badge({
  children,
  tone = "default",
}: PropsWithChildren<{ tone?: "default" | "warn" | "ok" | "danger" }>) {
  const tones = {
    default: "bg-panel-2 text-muted border-line",
    warn: "bg-warn/15 text-warn border-warn/40",
    ok: "bg-accent/15 text-accent border-accent/40",
    danger: "bg-danger/15 text-danger border-danger/40",
  };
  return (
    <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${tones[tone]}`}>
      {children}
    </span>
  );
}

export function Button({
  className,
  variant = "default",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "default" | "ghost" | "accent" }) {
  const base = "inline-flex items-center justify-center gap-1.5 rounded-md px-2.5 py-1.5 text-sm font-medium transition disabled:opacity-50";
  const variants = {
    default: "border border-line bg-panel-2 text-ink hover:bg-line/40",
    ghost: "text-muted hover:bg-panel-2 hover:text-ink",
    accent: "bg-accent text-canvas hover:bg-accent/90",
  };
  return <button className={cn(base, variants[variant], className)} {...props} />;
}

export function Input(props: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      {...props}
      className={cn(
        "w-full rounded-md border border-line bg-canvas px-3 py-2 text-sm text-ink placeholder:text-muted outline-none focus:border-accent/60",
        props.className,
      )}
    />
  );
}

export function Card({
  children,
  className,
  title,
  action,
}: PropsWithChildren<{ className?: string; title?: string; action?: ReactNode }>) {
  return (
    <section className={cn("overflow-hidden rounded-lg border border-line bg-panel", className)}>
      {(title || action) && (
        <header className="flex items-center justify-between gap-2 border-b border-line px-3 py-1.5">
          {title ? <h3 className="text-sm font-medium text-ink">{title}</h3> : <span />}
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-lg border border-line bg-panel px-3 py-2">
      <div className="text-[10px] uppercase tracking-wide text-muted">{label}</div>
      <div className="text-xl font-semibold text-ink">{value}</div>
      {hint ? <div className="text-[11px] text-muted">{hint}</div> : null}
    </div>
  );
}

export function ErrorBanner({ message }: { message: string | null }) {
  if (!message) return null;
  return <div className="rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-sm text-danger">{message}</div>;
}
