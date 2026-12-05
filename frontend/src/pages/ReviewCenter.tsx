import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useInfiniteQuery, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { projectsApi } from "../api/projects";
import { KIND_HELP, REVIEW_KINDS, reviewApi, type ReviewItem, type ReviewSort } from "../api/review";
import { calibrationApi } from "../api/calibration";
import BulkReview from "../components/BulkReview";
import ImageActionsPanel from "../components/review/ImageActionsPanel";
import { Badge, Bar, Dialog, NotReady, PageHead, errMsg, fmtDate, fmtNum, useToast } from "../components/common";

const PAGE = 100;
const ik = (i: ReviewItem) => `${i.kind}:${i.key}`;
const GROUP_KINDS = ["uncertain_duplicates", "bulk_duplicates", "uncertain_origin"];
const CATEGORY_KINDS = ["category_conflicts", "ambiguous_categories", "hard_rejections"];
const HIERARCHY_KINDS = ["hierarchy_ambiguous", "hierarchy_broad"];
const SHORTCUTS: [string, string][] = [
  ["j / Down", "Next item"], ["k / Up", "Previous item"], ["Space", "Select / unselect"], ["Enter", "Open actions panel"],
  ["c", "Confirm (accept / confirm category / retry)"], ["r", "Reject (reject category / exclude)"], ["d", "Dismiss (undo available)"], ["?", "Show this help"],
];

function contentOf(i: ReviewItem | undefined): number | null {
  return i ? (i.content_id ?? i.content_ids?.[0] ?? null) : null;
}

function ShortcutsDialog({ onClose }: { onClose: () => void }) {
  return (
    <Dialog title="Keyboard shortcuts" onClose={onClose}>
      <dl style={{ display: "grid", gridTemplateColumns: "auto 1fr", gap: "4px 12px", margin: 0 }}>
        {SHORTCUTS.map(([k, v]) => (<Fragment key={k}><dt><kbd>{k}</kbd></dt><dd style={{ margin: 0 }}>{v}</dd></Fragment>))}
      </dl>
    </Dialog>
  );
}

export default function ReviewCenter() {
  const toast = useToast();
  const qc = useQueryClient();
  const [sp, setSp] = useSearchParams();
  const kind = sp.get("kind") ?? "";
  const categoryParam = sp.get("category");
  const categoryId = categoryParam ? Number(categoryParam) : null;
  const setCategory = (value: number | null) => {
    const next = new URLSearchParams(sp);
    if (value == null) next.delete("category"); else next.set("category", String(value));
    setSp(next);
  };
  const projectParam = sp.get("project");
  const projectId = Number(projectParam);
  const project = useQuery({ queryKey: ["project", projectId], queryFn: () => projectsApi.get(projectId), enabled: projectParam !== null, retry: false });
  const projectSources = project.data?.state.source_ids;
  const scopeReady = projectParam === null || !!projectSources?.length;
  const setKind = (value: string) => {
    const next = new URLSearchParams(sp);
    next.set("kind", value);
    next.delete("category");
    setSp(next);
  };
  const [sort, setSort] = useState<ReviewSort>("confidence");
  const [sourceId, setSourceId] = useState<number | "">("");
  const [selected, setSelected] = useState<Map<string, ReviewItem>>(new Map());
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [focus, setFocus] = useState(0);
  const [openKey, setOpenKey] = useState<string | null>(null);
  const [resolved, setResolved] = useState(0);
  const [busy, setBusy] = useState(false);
  const [undo, setUndo] = useState<{ kind: string; keys: string[]; text: string } | null>(null);
  const [showHelp, setShowHelp] = useState(false);
  const [showBulk, setShowBulk] = useState(false);
  const undoTimer = useRef<number | undefined>(undefined);
  const listRef = useRef<HTMLDivElement>(null);
  const sourceIds = useMemo(() => {
    if (sourceId !== "" && (!projectSources || projectSources.includes(sourceId))) return [sourceId];
    return projectSources;
  }, [sourceId, projectSources]);

  const sources = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false });
  const summary = useQuery({ queryKey: ["review-center-summary", sourceIds ?? null], queryFn: () => reviewApi.summary(sourceIds), enabled: scopeReady, retry: false });
  const kinds = useMemo(() => {
    const m = new Map((summary.data?.kinds ?? []).map((k) => [k.kind, k]));
    const known = REVIEW_KINDS.map((k) => m.get(k) ?? { kind: k, label: KIND_HELP[k].label, count: 0, link: null });
    const extra = (summary.data?.kinds ?? []).filter((k) => !REVIEW_KINDS.includes(k.kind as never));
    return [...known, ...extra];
  }, [summary.data]);
  const totalLeft = kinds.reduce((a, k) => a + (k.informational ? 0 : k.count), 0);
  const queues = useQuery({ queryKey: ["review-queues", kind], queryFn: () => reviewApi.queues(kind),
    enabled: CATEGORY_KINDS.includes(kind) || HIERARCHY_KINDS.includes(kind), retry: false });

  useEffect(() => {
    if (kind || !summary.data || !kinds.length) return;
    const first = kinds.find((k) => k.count > 0) ?? kinds[0];
    const next = new URLSearchParams(sp);
    next.set("kind", first.kind);
    setSp(next, { replace: true });
  }, [kind, kinds, summary.data, sp, setSp]);
  const cur = kinds.find((k) => k.kind === kind);
  const help = KIND_HELP[kind];

  const items = useInfiniteQuery({
    queryKey: ["review-items", kind, sort, sourceIds ?? null, categoryId],
    queryFn: ({ pageParam }) => reviewApi.items({ kind, sort, source_ids: sourceIds, limit: PAGE, offset: pageParam, category_id: categoryId }),
    initialPageParam: 0,
    getNextPageParam: (last, all) => { const n = all.reduce((a, p) => a + p.items.length, 0); return n < last.total && last.items.length > 0 ? n : undefined; },
    enabled: !!kind && scopeReady,
    retry: false,
  });
  const list = useMemo(() => (items.data?.pages.flatMap((p) => p.items) ?? []).filter((i) => !hidden.has(ik(i))), [items.data, hidden]);
  const total = items.data?.pages[0]?.total ?? 0;
  useEffect(() => { setFocus(0); setOpenKey(null); setSelected(new Map()); }, [kind, sort, sourceIds, categoryId]);
  useEffect(() => () => window.clearTimeout(undoTimer.current), []);
  useEffect(() => { if (focus >= list.length && list.length > 0) setFocus(list.length - 1); }, [list.length, focus]);

  const focused = list[focus];
  const opened = list.find((i) => ik(i) === openKey) ?? null;
  const panelItem = opened ?? null;
  const reviewArchiveId = (panelItem ?? focused)?.archive_id;
  const reviewArchiveLink = reviewArchiveId == null ? "/archives" : `/archives?planFor=${reviewArchiveId}`;
  const groupId = panelItem && contentOf(panelItem) == null ? panelItem.group_id : null;
  const grp = useQuery({ queryKey: ["dupgroup", groupId], queryFn: () => api.dupGroup(groupId!), enabled: groupId != null, retry: false });
  const panelContent = panelItem ? (contentOf(panelItem) ?? grp.data?.recommended_content_id ?? grp.data?.members[0]?.content_id ?? null) : null;

  useEffect(() => {
    listRef.current?.querySelector<HTMLElement>(`[data-idx="${focus}"]`)?.scrollIntoView({ block: "nearest" });
  }, [focus, list.length]);

  const toggle = useCallback((i: ReviewItem) => setSelected((s) => { const n = new Map(s); const k = ik(i); if (n.has(k)) n.delete(k); else n.set(k, i); return n; }), []);
  const selList = useMemo(() => [...selected.values()].filter((i) => i.kind === kind && !hidden.has(ik(i))), [selected, kind, hidden]);
  const targets = useCallback((): ReviewItem[] => (selList.length ? selList : focused ? [focused] : []), [selList, focused]);

  const refresh = useCallback(() => Promise.all(["review-summary", "review-center-summary", "review-items"]
    .map((key) => qc.invalidateQueries({ queryKey: [key] }))), [qc]);

  const markResolved = useCallback((its: ReviewItem[]) => {
    const keys = its.map(ik);
    setHidden((h) => new Set([...h, ...keys]));
    setSelected((s) => { const n = new Map(s); its.forEach((i) => n.delete(ik(i))); return n; });
    setResolved((r) => r + its.length);
    void refresh().then(() => setHidden((h) => new Set([...h].filter((key) => !keys.includes(key)))));
  }, [refresh]);

  const dismiss = useCallback(async (its: ReviewItem[], state: "dismissed" | "snoozed" = "dismissed") => {
    if (!its.length) return;
    setBusy(true);
    const done: ReviewItem[] = [];
    try {
      const until = state === "snoozed" ? new Date(Date.now() + 7 * 86400000).toISOString() : undefined;
      for (const i of its) { await reviewApi.dismiss(i.kind, i.key, state, until); done.push(i); }
    } catch (e) { toast("err", errMsg(e)); }
    setBusy(false);
    if (!done.length) return;
    markResolved(done);
    window.clearTimeout(undoTimer.current);
    setUndo({ kind: done[0].kind, keys: done.map((i) => i.key), text: `${done.length} ${state === "snoozed" ? "snoozed for 7 days" : "dismissed"}` });
    undoTimer.current = window.setTimeout(() => setUndo(null), 10000);
  }, [markResolved, toast]);

  const doUndo = async () => {
    if (!undo) return;
    const u = undo;
    const restored: string[] = [];
    setBusy(true);
    try {
      for (const key of u.keys) {
        await reviewApi.undismiss(u.kind, key);
        restored.push(key);
      }
      setUndo(null);
    } catch (e) {
      toast("err", errMsg(e));
      setUndo({ ...u, keys: u.keys.filter((key) => !restored.includes(key)) });
    } finally {
      setResolved((r) => Math.max(0, r - restored.length));
      await refresh();
      setBusy(false);
    }
  };

  /** verdict: confirm / reject mapped per kind. */
  const act = useCallback(async (verdict: "confirm" | "reject", its: ReviewItem[]) => {
    if (!its.length) return;
    setBusy(true);
    const done: ReviewItem[] = []; let failed = 0; let note = "";
    try {
      if (kind === "failed_files" && verdict === "confirm") {
        const retrySources = [...new Set(its.flatMap((i) => i.source_id == null ? [] : [i.source_id]))];
        if (!retrySources.length) throw new Error("No source is associated with the selected failures.");
        await api.scan({ source_ids: retrySources, mode: "incremental" });
        toast("ok", "Rescan started to retry failed files (see Activity)."); setBusy(false); return;
      }
      for (const i of its) {
        try {
          const cid = contentOf(i);
          if (kind === "category_conflicts" && verdict === "confirm") await reviewApi.dismiss(i.kind, i.key, "dismissed");
          else if (CATEGORY_KINDS.includes(kind) && cid != null && i.category_id != null) await api.categoryFeedback(i.category_id, cid, verdict);
          else if (HIERARCHY_KINDS.includes(kind) && cid != null) { await calibrationApi.bulk({ content_ids: [cid], label: {}, status: "pending" }); note = "added to Calibration"; }
          else if (GROUP_KINDS.includes(kind) && i.group_id != null) {
            await api.dupDecision(i.group_id, { action: verdict === "confirm" ? "accept" : "dismiss" });
          } else if (kind === "failed_files" && i.file_id != null) {
            await api.override({ file_ids: [i.file_id], action: "exclude" });
          } else { note = "Use the item's link to act on this kind."; failed++; continue; }
          done.push(i);
        } catch (e) { failed++; note = errMsg(e); }
      }
    } catch (e) { toast("err", errMsg(e)); }
    setBusy(false);
    if (done.length) { markResolved(done); toast("ok", `${done.length} ${verdict === "confirm" ? "confirmed" : "rejected"}`); }
    if (failed) toast("err", `${failed} not applied${note ? `: ${note}` : ""}`);
  }, [kind, markResolved, toast]);

  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA" || t.closest(".modal,[role=dialog]"))) return;
      if (busy) return;
      const k = e.key;
      if ((k === " " || k === "Enter") && t?.closest("button,a")) return;
      if (k === "j" || k === "ArrowDown") { e.preventDefault(); setFocus((f) => Math.max(0, Math.min(list.length - 1, f + 1))); }
      else if (k === "k" || k === "ArrowUp") { e.preventDefault(); setFocus((f) => Math.max(0, f - 1)); }
      else if (k === " ") { e.preventDefault(); if (focused) toggle(focused); }
      else if (k === "Enter") { if (focused) { e.preventDefault(); setOpenKey(ik(focused)); } }
      else if (k === "c") void act("confirm", targets());
      else if (k === "r") void act("reject", targets());
      else if (k === "d") void dismiss(targets());
      else if (k === "?") setShowHelp(true);
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [list.length, focused, toggle, act, dismiss, targets, busy]);

  if (projectParam !== null && !scopeReady) {
    return <div className="page"><PageHead title="Review center" />{project.isError
      ? <NotReady error={project.error} />
      : <div className="muted">{project.isLoading ? "Loading project..." : "Choose sources in the project to see its review items."}</div>}
      <Link to="/projects">Organization projects</Link></div>;
  }
  const confirmLabel = kind === "failed_files" ? "Retry" : kind === "category_conflicts" ? "Keep assignment"
    : kind === "hard_rejections" ? "Assign anyway" : HIERARCHY_KINDS.includes(kind) ? "Add to calibration" : "Confirm";
  const rejectLabel = kind === "failed_files" ? "Exclude" : kind === "hard_rejections" ? "Agree (reject)" : "Reject";

  return (
    <div className="page" style={{ padding: 0, gap: 0 }}>
      <div style={{ padding: "10px 12px 6px" }}>
        <PageHead title="Review center">
          {project.data && <Link className="btn sm" to={`/projects/${project.data.id}`}>{project.data.name}</Link>}
          <span className="muted">Resolved this session: {resolved}</span>
          <div style={{ width: 120 }}><Bar done={resolved} total={resolved + totalLeft} /></div>
          <button className="btn sm" onClick={() => setShowHelp(true)} title="Keyboard shortcuts">?</button>
        </PageHead>
      </div>
      <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
        <nav aria-label="Review kinds" style={{ width: 230, flexShrink: 0, borderRight: "1px solid var(--line)", overflowY: "auto", padding: 6 }}>
          {summary.isError && <><NotReady error={summary.error} /><button className="btn sm" onClick={() => summary.refetch()}>Retry</button></>}
          {kinds.map((k) => (
            <button key={k.kind} className={`btn ghost${k.kind === kind ? " active" : ""}`} aria-current={k.kind === kind}
              style={{ width: "100%", justifyContent: "space-between", marginBottom: 2 }}
              onClick={() => setKind(k.kind)}>
              <span style={{ textAlign: "left", whiteSpace: "normal" }}>{KIND_HELP[k.kind]?.label ?? k.label}</span>
              <Badge kind={k.informational ? undefined : k.count > 0 ? "warn" : "ok"} title={k.informational ? "Browsable lane, not counted as waiting decisions" : undefined}>{fmtNum(k.count)}</Badge>
            </button>))}
        </nav>
        <main style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column" }}>
          <div className="toolbar" style={{ padding: 6, borderBottom: "1px solid var(--line)" }}>
            <b>{help?.label ?? cur?.label ?? kind}</b>
            <span className="muted">{fmtNum(total)} item{total === 1 ? "" : "s"} | {selList.length} selected</span>
            <span style={{ flex: 1 }} />
            {(queues.data?.queues.length ?? 0) > 0 && (
              <label className="row" style={{ gap: 4 }}>Category
                <select data-testid="review-category" value={categoryId ?? ""} onChange={(e) => setCategory(e.target.value === "" ? null : Number(e.target.value))}>
                  <option value="">All categories</option>
                  {queues.data!.queues.map((q) => <option key={q.category_id} value={q.category_id}>{q.name} ({fmtNum(q.count)})</option>)}
                </select></label>)}
            <label className="row" style={{ gap: 4 }}>Sort
              <select value={sort} onChange={(e) => setSort(e.target.value as ReviewSort)}>
                <option value="confidence">Confidence</option><option value="size">Size</option><option value="date">Date</option><option value="name">Name</option>
              </select></label>
            <label className="row" style={{ gap: 4 }}>Source
              <select value={sourceId} onChange={(e) => setSourceId(e.target.value === "" ? "" : Number(e.target.value))}>
                <option value="">{project.data ? "All project sources" : "All sources"}</option>
                {(sources.data ?? []).filter((s) => !projectSources || projectSources.includes(s.id)).map((s) => <option key={s.id} value={s.id}>{s.label ?? s.path}</option>)}
              </select></label>
          </div>
          <div className="toolbar" style={{ padding: "4px 6px", borderBottom: "1px solid var(--line)" }}>
            {kind === "bulk_duplicates" && !sourceIds && <button className="btn sm primary" onClick={() => setShowBulk(true)}>Approve all eligible...</button>}
            {HIERARCHY_KINDS.includes(kind) && <Link className="btn sm primary" to="/calibration">Open Calibration</Link>}
            {kind === "hard_rejections" && categoryId != null && <Link className="btn sm" to={`/categories?category=${categoryId}&tier=rejected`}>Category rules</Link>}
            {(CATEGORY_KINDS.includes(kind) || GROUP_KINDS.includes(kind) || kind === "failed_files" || HIERARCHY_KINDS.includes(kind)) && (
              <>
                <button className="btn sm" disabled={busy || !targets().length} onClick={() => void act("confirm", targets())}>{confirmLabel} {selList.length ? `selected (${selList.length})` : "focused"} <kbd>c</kbd></button>
                {kind !== "bulk_duplicates" && <button className="btn sm danger" disabled={busy || !targets().length} onClick={() => void act("reject", targets())}>{rejectLabel} <kbd>r</kbd></button>}
              </>)}
            {kind === "archive_changes" && <Link className="btn sm primary" to={reviewArchiveLink}>Open the plan</Link>}
            {kind === "archive_conflicts" && <Link className="btn sm" to={reviewArchiveLink}>Open archives</Link>}
            {kind === "unnamed_people" && <Link className="btn sm primary" to="/people">Name people</Link>}
            {kind === "uncertain_duplicates" && <Link className="btn sm" to="/duplicates">Open Duplicates</Link>}
            {kind === "failed_files" && <Link className="btn sm" to="/exclusions">Exclusions</Link>}
            <button className="btn sm" disabled={busy || !targets().length} onClick={() => void dismiss(targets())}>Dismiss <kbd>d</kbd></button>
            <button className="btn sm" disabled={busy || !targets().length} onClick={() => void dismiss(targets(), "snoozed")}>Snooze 7d</button>
            <button className="btn sm ghost" disabled={!list.length} onClick={() => setSelected((s) => { const n = new Map(s); list.forEach((i) => n.set(ik(i), i)); return n; })}>Select loaded</button>
            <button className="btn sm ghost" disabled={!selList.length} onClick={() => setSelected(new Map())}>Clear</button>
            {help && <span className="faint">{help.help}</span>}
          </div>
          <div ref={listRef} style={{ flex: 1, overflowY: "auto", padding: 6 }} role="listbox" aria-multiselectable="true" aria-label="Review items">
            {items.isError && <div className="col"><NotReady error={items.error} /><div><button className="btn" onClick={() => items.refetch()}>Retry</button></div></div>}
            {items.isLoading && <div className="empty">Loading...</div>}
            {items.isSuccess && list.length === 0 && <div className="empty" data-testid="review-empty">Nothing to review - nice. <div className="faint">{help?.empty}</div></div>}
            {list.map((i, idx) => {
              const sel = selected.has(ik(i)); const isF = idx === focus; const cid = contentOf(i);
              return (
                <div key={ik(i)} data-idx={idx} role="option" aria-selected={sel} tabIndex={isF ? 0 : -1}
                  className="row"
                  onClick={() => { setFocus(idx); setOpenKey(ik(i)); }}
                  style={{ padding: 4, marginBottom: 2, gap: 8, cursor: "pointer", border: "1px solid var(--line)", borderRadius: "var(--radius)",
                    background: sel ? "var(--accent-bg)" : "var(--bg2)", outline: isF ? "2px solid var(--accent)" : "none", outlineOffset: -1 }}>
                  <input type="checkbox" checked={sel} aria-label="Select" tabIndex={-1} onClick={(e) => e.stopPropagation()} onChange={() => toggle(i)} />
                  {cid != null ? <img src={`/api/thumbs/${cid}`} alt="" width={48} height={48} style={{ objectFit: "cover", flexShrink: 0 }} loading="lazy" />
                    : <div style={{ width: 48, height: 48, flexShrink: 0, background: "var(--bg3)" }} />}
                  <div className="col" style={{ gap: 0, flex: 1, minWidth: 0 }}>
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{i.title}</span>
                    {i.detail && <span className="faint" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{i.detail}</span>}
                  </div>
                  {i.score != null && <Badge title="Heuristic score, not a probability">{i.score.toFixed(2)}</Badge>}
                  {i.created_at && <span className="faint">{fmtDate(i.created_at)}</span>}
                </div>);
            })}
            {items.hasNextPage && <div style={{ textAlign: "center", padding: 8 }}><button className="btn" disabled={items.isFetchingNextPage} onClick={() => items.fetchNextPage()}>{items.isFetchingNextPage ? "Loading..." : `Load more (${list.length} of ${total})`}</button></div>}
          </div>
          {undo && (
            <div className="notice" role="status" style={{ margin: 6, display: "flex", alignItems: "center", gap: 10 }}>
              <span>{undo.text}</span><button className="btn sm" disabled={busy} onClick={doUndo}>Undo</button>
            </div>)}
        </main>
        {panelItem ? <ImageActionsPanel contentId={panelContent} /> : <aside className="details" style={{ width: 340, flexShrink: 0 }}><div className="empty">Press Enter or click an item to open its actions here.</div></aside>}
      </div>
      {showHelp && <ShortcutsDialog onClose={() => setShowHelp(false)} />}
      {showBulk && <BulkReview onClose={() => { setShowBulk(false); void refresh(); }} />}
    </div>
  );
}
