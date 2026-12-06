import { createContext, useCallback, useContext, useEffect, useId, useState, type ReactNode } from "react";
import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { ApiError, api } from "../api/client";
import type { FsBrowse } from "../api/types";
import { Folder, HardDrive, ArrowUp, X } from "lucide-react";

// ---------- formatting ----------
export const fmtBytes = (n: number | null | undefined) => {
  if (n == null) return "-";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0, v = n;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v >= 100 || i === 0 ? v.toFixed(0) : v.toFixed(1)} ${u[i]}`;
};
export const fmtNum = (n: number | null | undefined) => (n == null ? "-" : n.toLocaleString());
export const fmtDur = (s: number | null | undefined) => {
  if (s == null || !isFinite(s)) return "-";
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${x}s` : `${x}s`;
};
export const fmtDate = (s: string | null | undefined) => (s ? s.replace("T", " ").slice(0, 19) : "-");
export const fmtDims = (w: number | null, h: number | null) => (w && h ? `${w}x${h}` : "-");
export const fmtScore = (v: number | null | undefined, d = 2) => (v == null ? "-" : v.toFixed(d));
export const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));

// ---------- toasts ----------
interface Toast { id: number; kind: "info" | "ok" | "err"; text: string }
const ToastCtx = createContext<(kind: Toast["kind"], text: string) => void>(() => {});
export const useToast = () => useContext(ToastCtx);
export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([]);
  const push = useCallback((kind: Toast["kind"], text: string) => {
    const id = Date.now() + Math.random();
    setItems((s) => [...s.slice(-4), { id, kind, text }]);
    setTimeout(() => setItems((s) => s.filter((t) => t.id !== id)), kind === "err" ? 8000 : 3500);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="toasts">
        {items.map((t) => (<div key={t.id} className={`toast ${t.kind}`}>{t.text}</div>))}
      </div>
    </ToastCtx.Provider>
  );
}

// ---------- theme ----------
export function useTheme() {
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try { return (localStorage.getItem("iv-theme") as "dark" | "light") || "dark"; } catch { return "dark"; }
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("iv-theme", theme); } catch { /* ignore */ }
  }, [theme]);
  return [theme, setTheme] as const;
}

// ---------- query state ----------
export function NotReady({ error }: { error: unknown }) {
  const e = error instanceof ApiError ? error : null;
  if (e?.status === 0) return <div className="notice err">Backend not reachable. Start it on port 8765; this view will refresh automatically.</div>;
  if (e?.missing) return <div className="notice warn">This feature is not available on the backend yet ({e.message}).</div>;
  return <div className="notice err">{errMsg(error)}</div>;
}
/** Renders loading / error / children(data). */
export function Q<T>({ q, children, empty }: { q: UseQueryResult<T>; children: (d: T) => ReactNode; empty?: (d: T) => boolean }) {
  if (q.isLoading) return <div className="empty">Loading...</div>;
  if (q.isError) return <NotReady error={q.error} />;
  if (q.data === undefined) return null;
  if (empty && empty(q.data)) return <div className="empty">Nothing here yet.</div>;
  return <>{children(q.data)}</>;
}

export function PageHead({ title, children }: { title: string; children?: ReactNode }) {
  return (<div className="page-head"><h2>{title}</h2><div className="grow" />{children}</div>);
}

export function Badge({ kind, children, title }: { kind?: "ok" | "warn" | "err" | "info" | "accent"; children: ReactNode; title?: string }) {
  return <span className={`badge ${kind ?? ""}`} title={title}>{children}</span>;
}

export function Bar({ done, total, indet }: { done: number; total?: number | null; indet?: boolean }) {
  const pct = total ? Math.min(100, (done / total) * 100) : 0;
  return (<div className={`bar ${indet || !total ? "indet" : ""}`}><i style={{ width: `${pct}%` }} /></div>);
}

export function Sparkline({ data, max, color = "var(--accent)", w = 120, h = 28 }: { data: number[]; max?: number; color?: string; w?: number; h?: number }) {
  const m = max ?? Math.max(1e-9, ...data);
  const pts = data.map((v, i) => `${(i / Math.max(1, data.length - 1)) * w},${h - 1 - (Math.min(v, m) / m) * (h - 2)}`).join(" ");
  return (
    <svg className="spark" width={w} height={h} viewBox={`0 0 ${w} ${h}`}>
      <polyline points={`0,${h} ${pts} ${w},${h}`} fill={color} opacity=".15" stroke="none" />
      <polyline points={pts} fill="none" stroke={color} strokeWidth="1.3" />
    </svg>
  );
}

export function Dialog({ title, onClose, children, footer, wide }: { title: string; onClose: () => void; children: ReactNode; footer?: ReactNode; wide?: boolean }) {
  const titleId = useId();
  useEffect(() => {
    const h = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } };
    window.addEventListener("keydown", h, true);
    return () => window.removeEventListener("keydown", h, true);
  }, [onClose]);
  return (
    <div className="overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className={`dialog ${wide ? "wide" : ""}`} role="dialog" aria-modal="true" aria-labelledby={titleId}>
        <div className="dh"><span className="grow" id={titleId}>{title}</span><button className="btn ghost sm" onClick={onClose} aria-label="Close"><X size={14} /></button></div>
        <div className="db">{children}</div>
        {footer && <div className="df">{footer}</div>}
      </div>
    </div>
  );
}

/** Folder browser dialog using /fs/browse (drives -> dirs). Falls back to typed path. */
export function FolderPicker({ title = "Choose folder", initial, onPick, onClose }: { title?: string; initial?: string; onPick: (p: string) => void; onClose: () => void }) {
  const [path, setPath] = useState<string | null>(null);
  const [typed, setTyped] = useState(initial ?? "");
  const q = useQuery<FsBrowse, Error>({ queryKey: ["fs", path], queryFn: () => api.browse(path), retry: false });
  useEffect(() => { if (q.data?.path) setTyped(q.data.path); }, [q.data?.path]);
  return (
    <Dialog title={title} onClose={onClose} footer={
      <>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className="btn primary" disabled={!typed.trim()} onClick={() => onPick(typed.trim())}>Select</button>
      </>}>
      <div className="col">
        <div className="row">
          <input className="grow" value={typed} onChange={(e) => setTyped(e.target.value)} placeholder="Type a path, e.g. D:\Photos" />
          <button className="btn" onClick={() => setPath(typed.trim() || null)}>Go</button>
        </div>
        <div className="row">
          <button className="btn sm" disabled={!q.data?.path} onClick={() => setPath(q.data?.parent ?? null)}><ArrowUp size={12} /> Up</button>
          <button className="btn sm" onClick={() => setPath(null)}><HardDrive size={12} /> Drives</button>
          <span className="muted mono">{q.data?.path ?? "(drives)"}</span>
        </div>
        <div className="fsb-list">
          {q.isLoading && <div>Loading...</div>}
          {q.isError && <div className="warn">Folder browsing unavailable: {q.error.message}. You can still type a path above.</div>}
          {q.data?.entries.map((e) => (
            <div key={e.path} onClick={() => setPath(e.path)} onDoubleClick={() => onPick(e.path)}>
              {e.kind === "drive" ? <HardDrive size={13} /> : <Folder size={13} />}
              <span className="grow">{e.name}</span>
              {e.free_bytes != null && <span className="faint">{fmtBytes(e.free_bytes)} free</span>}
            </div>
          ))}
          {q.data && q.data.entries.length === 0 && <div className="faint">No subfolders</div>}
        </div>
        <div className="faint">Click to open a folder, double-click to choose it immediately. Browsing is read-only.</div>
      </div>
    </Dialog>
  );
}

export function ConfirmDialog({ title, children, confirmLabel, danger, onConfirm, onClose }: { title: string; children: ReactNode; confirmLabel: string; danger?: boolean; onConfirm: () => void; onClose: () => void }) {
  return (
    <Dialog title={title} onClose={onClose} footer={
      <>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className={`btn ${danger ? "danger solid" : "primary"}`} onClick={() => { onConfirm(); onClose(); }}>{confirmLabel}</button>
      </>}>
      {children}
    </Dialog>
  );
}

export const isActiveJob = (s: string) => s === "queued" || s === "running" || s === "paused" || s === "cancelling";

export const JOB_STATE_KIND: Record<string, "ok" | "warn" | "err" | "info" | "accent"> = {
  completed: "ok", running: "accent", queued: "info", paused: "warn", cancelling: "warn", cancelled: "warn", failed: "err", interrupted: "err",
};

/** Hard reasons arrive as {rule, detail} objects (older payloads: strings); never render "[object Object]". */
export type HardReason = string | { rule?: string; detail?: string; reason?: string };
export function reasonText(reasons?: HardReason[] | null): string {
  return (reasons ?? []).map((h) => typeof h === "string" ? h
    : `${h.rule ? `${h.rule}: ` : ""}${h.detail ?? h.reason ?? ""}`.trim()).filter(Boolean).join("; ");
}
