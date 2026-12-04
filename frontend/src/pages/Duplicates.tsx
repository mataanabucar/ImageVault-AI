import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { Check, ListChecks, RotateCcw, ThumbsDown, Maximize, ZoomIn, ShieldCheck, Layers } from "lucide-react";
import { api, previewUrl, thumbUrl } from "../api/client";
import type { DupDecision, DupGroup, DupMember } from "../api/types";
import { Badge, NotReady, errMsg, fmtBytes, fmtDate, fmtDims, fmtNum, fmtScore, useToast } from "../components/common";
import BulkReview, { CLASS_KIND, CLASS_LABEL } from "../components/BulkReview";
import { ConfirmDialog } from "../components/common";

interface View { zoom: number; px: number; py: number }

function Pane({ m, idx, view, setView, keep, onToggleKeep }: { m: DupMember; idx: number; view: View; setView: (v: View) => void; keep: boolean; onToggleKeep: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [nat, setNat] = useState<[number, number] | null>(null);
  const [pane, setPane] = useState<[number, number]>([400, 300]);
  const drag = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setPane([el.clientWidth, el.clientHeight]));
    ro.observe(el);
    setPane([el.clientWidth, el.clientHeight]);
    return () => ro.disconnect();
  }, []);
  const base = nat ? Math.min(pane[0] / nat[0], pane[1] / nat[1]) : 1;
  const s = base * view.zoom;
  const left = nat ? (pane[0] - nat[0] * s) / 2 + view.px : 0;
  const top = nat ? (pane[1] - nat[1] * s) / 2 + view.py : 0;

  const onWheel = (e: React.WheelEvent) => {
    const r = box.current!.getBoundingClientRect();
    const mx = e.clientX - r.left - pane[0] / 2, my = e.clientY - r.top - pane[1] / 2;
    const nz = Math.min(32, Math.max(0.2, view.zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
    const k = nz / view.zoom;
    setView({ zoom: nz, px: mx - (mx - view.px) * k, py: my - (my - view.py) * k });
  };
  return (
    <div className={`cmp-pane ${keep ? "keep" : ""} ${m.recommended ? "rec" : ""}`} ref={box}
      onWheel={onWheel}
      onMouseDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, px: view.px, py: view.py }; }}
      onMouseMove={(e) => { if (drag.current && e.buttons) setView({ zoom: view.zoom, px: drag.current.px + e.clientX - drag.current.x, py: drag.current.py + e.clientY - drag.current.y }); }}
      onMouseUp={() => { drag.current = null; }} onMouseLeave={() => { drag.current = null; }}
      onDoubleClick={() => setView({ zoom: 1, px: 0, py: 0 })}>
      <div className="cmp-cap">
        <span className="badge">{idx + 1}</span>
        {keep ? <span className="badge keepb">KEEP</span> : <span className="badge">not kept</span>}
        {m.recommended && <span className="badge">recommended</span>}
        {m.classification && <span className="badge" title={(m.classification_reasons ?? []).join(" | ")}>{CLASS_LABEL[m.classification]}</span>}
        {m.protected && <span className="badge" title={m.protected_reason ?? ""}>protected</span>}
        <button className="btn sm" onMouseDown={(e) => e.stopPropagation()} onClick={onToggleKeep}>{keep ? "Unkeep" : "Keep"}</button>
      </div>
      <img src={previewUrl(m.content_id)} alt="" draggable={false} onLoad={(e) => setNat([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])}
        style={nat ? { width: nat[0], height: nat[1], transform: `translate(${left}px, ${top}px) scale(${s})` } : { opacity: 0 }} />
    </div>
  );
}

const REL_HELP: Record<string, string> = { anchor: "reference member", exact: "byte-identical", visually_identical: "visually identical", recompressed: "recompressed", resized: "resized", format_converted: "format converted", cropped: "cropped", edited: "edited", upscaled: "upscaled", similar: "similar (not identical)" };

export default function Duplicates() {
  const qc = useQueryClient();
  const toast = useToast();
  const [sp, setSp] = useSearchParams();
  const [kind, setKind] = useState("");
  const [bulk, setBulk] = useState(false);
  const rerun = useMutation({
    mutationFn: api.runDedup,
    onSuccess: (j) => { toast("ok", `Duplicate analysis job #${j.id} started; groups refresh when it finishes`); qc.invalidateQueries({ queryKey: ["jobs"] }); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const settings = useQuery({ queryKey: ["settings"], queryFn: api.settings, retry: false });
  const profile = String(((settings.data as { prefs?: Record<string, unknown> } | undefined)?.prefs ?? {}).dedup_profile ?? "balanced");
  const setProfile = useMutation({
    mutationFn: (p: string) => api.putSettings({ prefs: { dedup_profile: p } }),
    onSuccess: (d, p) => { qc.setQueryData(["settings"], d); toast("ok", `Detection profile: ${p}. Re-analyze duplicates to apply it.`); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const [status, setStatus] = useState(() => { const s = sp.get("status"); return s && ["confirmed", "uncertain", "reviewed", "dismissed"].includes(s) ? s : ""; });
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [confirmBulk, setConfirmBulk] = useState<null | "accept" | "dismiss">(null);
  const [bulkBusy, setBulkBusy] = useState<string | null>(null);
  const summary = useQuery({ queryKey: ["dupsummary"], queryFn: api.dupSummary, retry: false, refetchInterval: 10000 });
  const list = useInfiniteQuery({
    queryKey: ["dupgroups", kind, status], retry: false, initialPageParam: 0,
    queryFn: ({ pageParam }) => api.dupGroups({ kind: kind || undefined, status: status || undefined, offset: pageParam, limit: 100 }),
    getNextPageParam: (l) => (l.offset + l.items.length < l.total ? l.offset + l.items.length : undefined),
  });
  const groups = useMemo(() => list.data?.pages.flatMap((p) => p.items) ?? [], [list.data]);
  const gid = sp.get("group") ? Number(sp.get("group")) : groups[0]?.id ?? null;
  const select = useCallback((id: number) => setSp({ group: String(id) }, { replace: true }), [setSp]);
  const detail = useQuery({ queryKey: ["dupgroup", gid], queryFn: () => api.dupGroup(gid!), enabled: gid != null, retry: false });
  const g: DupGroup | undefined = detail.data;
  const members = useMemo(() => (g ? [...g.members].sort((a, b) => Number(b.recommended) - Number(a.recommended)) : []), [g]);

  const [keepers, setKeepers] = useState<Set<number>>(new Set());
  const [cmp, setCmp] = useState<number[]>([]);
  const [view, setView] = useState<View>({ zoom: 1, px: 0, py: 0 });
  useEffect(() => {
    if (!g) return;
    const hasUser = g.members.some((m) => m.user_keep != null);
    setKeepers(new Set(g.members.filter((m) => (hasUser ? m.user_keep : m.recommended || m.content_id === g.recommended_content_id)).map((m) => m.content_id)));
    setCmp([...g.members].sort((a, b) => Number(b.recommended) - Number(a.recommended)).slice(0, 4).map((m) => m.content_id));
    setView({ zoom: 1, px: 0, py: 0 });
  }, [g?.id, g?.status]); // eslint-disable-line react-hooks/exhaustive-deps

  const idx = groups.findIndex((x) => x.id === gid);
  const go = useCallback((d: number) => { const n = groups[idx + d]; if (n) select(n.id); }, [groups, idx, select]);

  const decide = useMutation({
    mutationFn: (b: DupDecision) => api.dupDecision(gid!, b),
    onSuccess: (_r, b) => {
      toast("ok", `Group #${gid}: ${b.action}`);
      qc.invalidateQueries({ queryKey: ["dupsummary"] }); qc.invalidateQueries({ queryKey: ["dupgroup", gid] }); qc.invalidateQueries({ queryKey: ["dupgroups"] }); qc.invalidateQueries({ queryKey: ["stats"] });
      if (b.action !== "reset") go(1);
    },
    onError: (e) => toast("err", errMsg(e)),
  });
  const accept = () => g && decide.mutate({ action: "accept" });
  const override = () => { if (keepers.size === 0) { toast("err", "Pick at least one keeper"); return; } decide.mutate({ action: "override", keep_content_ids: [...keepers] }); };
  const togglePick = (id: number) => setPicked((s0) => { const n = new Set(s0); if (n.has(id)) n.delete(id); else n.add(id); return n; });
  /** Select every group matching the current filter (loads all ids page by page; only ids are kept). */
  const selectAllInFilter = async () => {
    setBulkBusy("Selecting...");
    try {
      const ids = new Set<number>();
      for (let off = 0; ; off += 500) {
        const p = await api.dupGroups({ kind: kind || undefined, status: status || undefined, offset: off, limit: 500 });
        p.items.forEach((x) => ids.add(x.id));
        if (off + p.items.length >= p.total || p.items.length === 0) break;
      }
      setPicked(ids);
    } catch (e) { toast("err", errMsg(e)); } finally { setBulkBusy(null); }
  };
  /** Apply a decision to all picked groups (accept skips uncertain groups: those always need an individual look). */
  const runBulk = async (action: "accept" | "dismiss") => {
    const ids = [...picked];
    let done = 0, skipped = 0, failed = 0;
    for (let i = 0; i < ids.length; i += 6) {
      setBulkBusy((action === "accept" ? "Accepting " : "Dismissing ") + Math.min(i + 6, ids.length) + " / " + ids.length + "...");
      await Promise.all(ids.slice(i, i + 6).map(async (id) => {
        try {
          if (action === "accept") {
            const gr = await api.dupGroup(id);
            if (gr.status === "uncertain") { skipped++; return; }
          }
          await api.dupDecision(id, { action }); done++;
        } catch { failed++; }
      }));
    }
    setBulkBusy(null); setPicked(new Set());
    toast(failed ? "err" : "ok", `${done} groups ${action === "accept" ? "accepted" : "dismissed"}${skipped ? `, ${skipped} uncertain skipped (review individually)` : ""}${failed ? `, ${failed} failed` : ""}`);
    for (const k of ["dupsummary", "dupgroups", "dupgroup", "stats"]) qc.invalidateQueries({ queryKey: [k] });
  };
  const toggleKeep = useCallback((cid: number) => setKeepers((s) => { const n = new Set(s); n.has(cid) ? n.delete(cid) : n.add(cid); return n; }), []);

  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "ArrowRight") { e.preventDefault(); go(1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); go(-1); }
      else if (e.key === "a" || e.key === "A") { e.preventDefault(); accept(); }
      else if (e.key === "Enter") { e.preventDefault(); override(); }
      else if (e.key === "d" || e.key === "D") { e.preventDefault(); if (g) decide.mutate({ action: "dismiss" }); }
      else if (e.key === "r" || e.key === "R") { e.preventDefault(); if (g) decide.mutate({ action: "reset" }); }
      else if (e.key === "x" || e.key === "X") { e.preventDefault(); if (gid != null) togglePick(gid); }
      else if (e.key === "n" || e.key === "N") { e.preventDefault(); const nx = groups.slice(idx + 1).find((x) => x.status === "confirmed" || x.status === "uncertain"); if (nx) select(nx.id); }
      else if (/^[1-9]$/.test(e.key)) { const m = members[Number(e.key) - 1]; if (m) { e.preventDefault(); toggleKeep(m.content_id); } }
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  });

  const s = summary.data;
  const cmpMembers = members.filter((m) => cmp.includes(m.content_id));
  return (
    <div className="dup">
      {bulk && <BulkReview onClose={() => setBulk(false)} />}
      {confirmBulk && (
        <ConfirmDialog title={confirmBulk === "accept" ? "Accept recommendations" : "Mark as not duplicates"} confirmLabel={confirmBulk === "accept" ? `Accept ${fmtNum(picked.size)} groups` : `Dismiss ${fmtNum(picked.size)} groups`}
          onConfirm={() => runBulk(confirmBulk)} onClose={() => setConfirmBulk(null)}>
          {confirmBulk === "accept"
            ? <p>Accept the recommended keeper for <b>{fmtNum(picked.size)}</b> groups. Uncertain groups are skipped and stay in the queue. Redundant copies are only excluded from the archive, never deleted. You can reset any group later.</p>
            : <p>Mark <b>{fmtNum(picked.size)}</b> groups as not duplicates. All their images are kept. You can reset any group later.</p>}
        </ConfirmDialog>)}
      <div className="dup-list">
        <div style={{ padding: 8, borderBottom: "1px solid var(--line)" }} className="col">
          {summary.isError ? <NotReady error={summary.error} /> : s && (
            <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
              <Badge>{fmtNum(s.exact_groups)} exact groups</Badge>
              <Badge kind="ok">{fmtNum(s.visual_confirmed)} confirmed</Badge>
              <Badge kind="warn">{fmtNum(s.visual_uncertain)} uncertain</Badge>
              <Badge kind="info">{fmtNum(s.reviewed)} reviewed</Badge>
              <Badge>{fmtNum(s.dismissed)} dismissed</Badge>
              <span className="muted">{fmtBytes(s.recoverable_bytes_exact + s.recoverable_bytes_visual)} recoverable</span>
            </div>)}
          <div className="row">
            <select value={kind} onChange={(e) => { setKind(e.target.value); setPicked(new Set()); }}><option value="">All kinds</option><option value="exact">Exact</option><option value="visual">Visual</option></select>
            <select value={status} onChange={(e) => { setStatus(e.target.value); setPicked(new Set()); }}>
              <option value="">All status</option><option value="confirmed">Confirmed</option><option value="uncertain">Uncertain</option><option value="reviewed">Reviewed</option><option value="dismissed">Dismissed</option>
            </select>
            <span className="muted">{list.data ? `${fmtNum(list.data.pages[0].total)} groups` : ""}</span>
          </div>
          <div className="row" style={{ gap: 4, flexWrap: "wrap" }} data-testid="dup-bulk">
            <button className="btn sm" disabled={!!bulkBusy || !list.data} onClick={selectAllInFilter} title="Select every group in the current filter"><ListChecks size={11} /> Select all in filter</button>
            {picked.size > 0 && <>
              <span className="muted">{fmtNum(picked.size)} selected</span>
              <button className="btn sm primary" disabled={!!bulkBusy} onClick={() => setConfirmBulk("accept")}>Accept recommendations</button>
              <button className="btn sm" disabled={!!bulkBusy} onClick={() => setConfirmBulk("dismiss")}>Not duplicates</button>
              <button className="btn sm ghost" disabled={!!bulkBusy} onClick={() => setPicked(new Set())}>Clear</button></>}
            {bulkBusy && <span className="muted">{bulkBusy}</span>}
          </div>
          <div className="row" style={{ gap: 4 }}>
            <button className="btn sm" onClick={() => setBulk(true)} title="Preview and confirm exclusion of high-confidence redundant derivatives from the archive"><Layers size={11} /> Bulk review derivatives...</button>
            <button className="btn sm" disabled={rerun.isPending} onClick={() => rerun.mutate()} title="Recompute duplicate groups and recommendations from cached fingerprints and pixel evidence (your reviewed/dismissed decisions are kept; no rescan)"><RotateCcw size={11} /> Re-analyze duplicates</button>
          </div>
          <div className="row" style={{ gap: 4 }}>
            <span className="muted">Detection profile</span>
            <select value={profile} disabled={!settings.data || setProfile.isPending} onChange={(e) => setProfile.mutate(e.target.value)}
              title="Detection profile. Conservative: more groups need review. Balanced: default. Aggressive: accepts stronger compression/resampling differences as duplicates. Every profile still requires full-image verification, and nothing leaves the archive without your review.">
              <option value="conservative">Conservative</option><option value="balanced">Balanced</option><option value="aggressive">Aggressive</option>
            </select>
          </div>
        </div>
        <div className="items">
          {list.isError && <div style={{ padding: 8 }}><NotReady error={list.error} /></div>}
          {list.isLoading && <div className="empty">Loading...</div>}
          {list.isSuccess && groups.length === 0 && <div className="empty">No duplicate groups. Run a scan with dedup first.</div>}
          {groups.map((x) => (
            <div key={x.id} className={`dup-item ${x.id === gid ? "on" : ""}`} onClick={() => select(x.id)}>
              <input type="checkbox" aria-label={`Select group ${x.id}`} checked={picked.has(x.id)} onClick={(e) => e.stopPropagation()} onChange={() => togglePick(x.id)} />
              {x.recommended_content_id != null ? <img src={thumbUrl(x.recommended_content_id)} alt="" loading="lazy" /> : <div style={{ width: 36 }} />}
              <div className="grow">
                <div className="row" style={{ gap: 4 }}>
                  <b>#{x.id}</b><Badge>{x.kind}</Badge>
                  <Badge kind={x.status === "confirmed" ? "ok" : x.status === "uncertain" ? "warn" : x.status === "reviewed" ? "info" : undefined}>{x.status}</Badge>
                </div>
                <div className="muted">{x.member_count} images, {x.file_count} files, {fmtBytes(x.recoverable_bytes)}</div>
              </div>
            </div>))}
          {list.hasNextPage && <div style={{ padding: 8 }}><button className="btn sm" onClick={() => list.fetchNextPage()}>Load more</button></div>}
        </div>
        <div className="faint" style={{ padding: 6, borderTop: "1px solid var(--line)" }}>
          <kbd>Left</kbd>/<kbd>Right</kbd> group, <kbd>N</kbd> next unreviewed, <kbd>1</kbd>-<kbd>9</kbd> toggle keeper, <kbd>A</kbd> accept, <kbd>Enter</kbd> apply keepers, <kbd>D</kbd> not duplicates, <kbd>R</kbd> reset, <kbd>X</kbd> select group
        </div>
      </div>

      <div className="dup-main">
        {gid == null && <div className="empty">Select a group.</div>}
        {detail.isLoading && <div className="empty">Loading group...</div>}
        {detail.isError && <div style={{ padding: 10 }}><NotReady error={detail.error} /></div>}
        {g && (
          <>
            <div className="row" style={{ padding: "6px 8px", flexWrap: "wrap" }}>
              <h2>Group #{g.id}</h2><Badge>{g.kind}</Badge>
              <Badge kind={g.status === "confirmed" ? "ok" : g.status === "uncertain" ? "warn" : "info"}>{g.status}</Badge>
              <span className="muted" title="Heuristic confidence, uncalibrated">confidence {g.confidence.toFixed(2)} (heuristic)</span>
              <span className="grow" />
              <button className="btn primary" disabled={decide.isPending} onClick={accept} title="A"><Check size={12} /> Accept recommendation</button>
              <button className="btn" disabled={decide.isPending} onClick={override} title="Enter">Keep selected ({keepers.size})</button>
              <button className="btn" disabled={decide.isPending} onClick={() => decide.mutate({ action: "dismiss" })}><ThumbsDown size={12} /> Not duplicates</button>
              <button className="btn" disabled={decide.isPending} onClick={() => decide.mutate({ action: "reset" })}><RotateCcw size={12} /> Reset</button>
            </div>
            {g.status === "uncertain" ? (
              <div className="notice warn" style={{ margin: "0 8px" }}><b>{g.recommendation.explanation ?? "Uncertain group."}</b>{" "}
                {g.recommendation.decision === "meaningful_variation" ? "These are different versions of the image (edits, crops or other shots); all are kept." :
                  g.recommendation.decision == null && g.kind === "visual" ? "Decided by an older analysis; Re-analyze duplicates to re-evaluate it with the current logic (cached evidence is reused)." :
                    "Duplicate identity or a possible meaningful change could not be settled automatically."} Nothing is treated as redundant until you review it; by default all members are kept.</div>
            ) : g.status === "confirmed" ? (
              <div className="notice" style={{ margin: "0 8px", borderLeftColor: "var(--ok)" }}><b>{g.recommendation.explanation ?? `Confirmed ${g.kind} duplicates.`}</b> {g.kind === "exact" ? "Byte-identical copies: one preferred copy goes to the archive." : "Unchecked versions are excluded from the consolidated archive only after you Accept / Keep selected."} Excluding from the archive never removes or modifies source files.</div>
            ) : null}
            {g.recommendation.decision_version != null && g.recommendation.identity_confidence != null && (
              <div style={{ margin: "6px 8px 0" }} className="row faint" title="Separate heuristic measures (uncalibrated)">
                <span>Identity {g.recommendation.identity_confidence.toFixed(2)}</span>
                <span>Variation {(g.recommendation.variation_confidence ?? 0).toFixed(2)}</span>
                <span>Quality gap {g.recommendation.quality_gap != null ? g.recommendation.quality_gap.toFixed(1) : "-"}</span>
                <span>Preference {(g.recommendation.preference_confidence ?? 1).toFixed(2)}{g.recommendation.tie_break ? ` (tie-break: ${g.recommendation.tie_break})` : ""}</span>
                {g.recommendation.profile && <span>Profile {g.recommendation.profile}</span>}
              </div>)}
            {g.recommendation.reasons && g.recommendation.reasons.length > 0 && (
              <div style={{ margin: "6px 8px 0" }} className="row">
                <Badge kind="ok">Recommended</Badge>
                <span className="muted">{g.recommendation.reasons.filter((r) => r !== g.recommendation.explanation).join("; ")}</span>
                {g.recommendation.confident === false && g.status !== "uncertain" && <Badge kind="warn" title="Close versions trade off different quality signals">quality trade-off</Badge>}
              </div>)}
            <div className="row" style={{ padding: "4px 8px" }}>
              <span className="muted">Compare:</span>
              {members.map((m, i) => (
                <label key={m.content_id} className="chk"><input type="checkbox" checked={cmp.includes(m.content_id)} onChange={(e) => setCmp(e.target.checked ? [...cmp, m.content_id] : cmp.filter((x) => x !== m.content_id))} />{i + 1}</label>
              ))}
              <span className="grow" />
              <button className="btn sm" onClick={() => setView({ zoom: 1, px: 0, py: 0 })}><Maximize size={11} /> Fit</button>
              <button className="btn sm" onClick={() => setView({ zoom: 2, px: 0, py: 0 })}><ZoomIn size={11} /> 2x</button>
              <span className="faint">wheel zoom, drag pan, double-click reset (synced)</span>
            </div>
            <div className="compare" style={{ gridTemplateColumns: `repeat(${Math.max(1, cmpMembers.length)}, 1fr)` }}>
              {cmpMembers.map((m) => (
                <Pane key={m.content_id} m={m} idx={members.indexOf(m)} view={view} setView={setView} keep={keepers.has(m.content_id)} onToggleKeep={() => toggleKeep(m.content_id)} />
              ))}
            </div>
            <div style={{ padding: "0 8px 12px", overflowX: "auto" }}>
              <table className="t">
                <thead><tr><th>#</th><th>Keep</th><th title="Archival/derivative classification (heuristic)">Class</th><th>Resolution</th><th className="num">Size</th><th>Format</th><th className="num">Quality</th><th className="num">Sharp</th><th className="num">JPEG q</th><th className="num" title="Heuristic">Upscale</th><th className="num" title="Heuristic">Watermark</th><th>Relation</th><th className="num" title="Cosine similarity, not a probability">Similarity</th><th>EXIF</th><th>Captured</th><th>Files</th></tr></thead>
                <tbody>
                  {members.map((m, i) => (
                    <tr key={m.content_id}>
                      <td>{i + 1}</td>
                      <td>
                        <input type="checkbox" checked={keepers.has(m.content_id)} onChange={() => toggleKeep(m.content_id)} />{" "}
                        {m.recommended && <Badge kind="ok">rec</Badge>}{" "}{m.role !== "candidate" && <Badge>{m.role}</Badge>}
                      </td>
                      <td title={(m.classification_reasons ?? []).join(" | ")}>
                        {m.classification ? <Badge kind={CLASS_KIND[m.classification]}>{CLASS_LABEL[m.classification]}</Badge> : "-"}
                        {m.classification_confidence != null && <span className="faint"> {m.classification_confidence.toFixed(2)}</span>}
                        {m.protected && <div><Badge kind="info" title={m.protected_reason ?? ""}><ShieldCheck size={10} /> protected</Badge></div>}
                        {(m.classification_reasons ?? []).length > 0 && <div className="faint" style={{ maxWidth: 260, whiteSpace: "normal" }}>{(m.classification_reasons ?? []).slice(0, 2).join("; ")}</div>}
                      </td>
                      <td>{fmtDims(m.width, m.height)}</td><td className="num">{fmtBytes(m.size)}</td><td>{m.format}</td>
                      <td className="num">{fmtScore(m.quality_score, 1)}</td><td className="num">{fmtScore(m.sharpness, 1)}</td><td className="num">{m.jpeg_quality_est ?? "-"}</td>
                      <td className="num">{fmtScore(m.upscale_score)}</td><td className="num">{fmtScore(m.watermark_score)}</td>
                      <td title={REL_HELP[m.relation] ?? ""}>{m.relation}</td>
                      <td className="num">{m.similarity != null ? m.similarity.toFixed(3) : "-"}</td>
                      <td>{m.has_exif ? <Badge kind="ok">yes</Badge> : <Badge>no</Badge>}{m.camera_model ? ` ${m.camera_model}` : ""}</td>
                      <td>{fmtDate(m.capture_time)}</td>
                      <td>{m.files.map((f) => <div key={f.id} className="pathcell">{f.path}</div>)}</td>
                    </tr>))}
                </tbody>
              </table>
              <div className="faint" style={{ marginTop: 4 }}>Similarity values are raw visual-hash/embedding similarity, not probabilities. Quality, upscale, watermark and classification confidences are heuristics. Protected = inside an active website/project: never planned for removal.</div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
