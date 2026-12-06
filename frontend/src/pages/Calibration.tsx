import { Fragment, useCallback, useEffect, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { api, previewUrl } from "../api/client";
import { calibrationApi, photoAttrApi, type CalibrationItem, type CalibrationLabel, type Metrics, type SampleMetrics, type Taxonomy } from "../api/calibration";
import CalibrationErrors from "../components/CalibrationErrors";
import { Badge, Bar, Dialog, NotReady, PageHead, errMsg, fmtNum, reasonText, useToast } from "../components/common";
import { GARMENT_KEY, GarmentTypePicker, useGarmentTypes } from "../components/GarmentTypes";

type AttrRow = { key: string; label: string; hotkey?: string; hint?: string };
const ATTRS: AttrRow[] = [
  { key: "person_presence", label: "Person presence", hotkey: "p" }, { key: "garment", label: "Garment", hotkey: "g" },
  { key: "garment_type", label: "Garment type", hotkey: "t" }, { key: "dye", label: "Dye / pattern", hotkey: "y" },
  { key: "composition", label: "Composition", hotkey: "m" }, { key: "graphic_type", label: "Graphic type", hotkey: "h" },
];
/** Hotkeys of the built-in photography attributes (optional "photography details" section). */
const DETAIL_KEYS: Record<string, string> = { framing: "f", focus: "o", view_angle: "v", presentation: "r", face: "e" };
const SHORTCUTS: [string, string][] = [
  ["j / Right", "Next image"], ["k / Left", "Previous image"], ["a", "Copy the AI prediction into the label"],
  ["1-9, 0", "Choose the organizational destination (0 = needs review)"], ["p g y m h", "Cycle person presence / garment / dye / composition / graphic"], ["t", "Search or add a garment type"],
  ["d", "Show / hide the optional photography details"], ["f o v r e", "Cycle framing / focus / view angle / presentation / face"],
  ["Enter", "Confirm and next"], ["s", "Skip"], ["x", "Select for bulk"], ["?", "This help"],
];
const pct = (v: number | null | undefined) => (v == null ? "-" : `${(v * 100).toFixed(1)}%`);

function predictedLabel(i: CalibrationItem): CalibrationLabel {
  const out: CalibrationLabel = {};
  for (const [k, v] of Object.entries(i.decided ?? {})) if (v && v !== "uncertain" && k !== "person") out[k] = v;
  const node = i.prediction?.sub ?? i.prediction?.root;
  out.node = node ?? "review";
  return out;
}

function folderFor(tax: Taxonomy | undefined, node: string | undefined, fallback: string): string {
  if (!tax || !node) return "-";
  if (node === "review") return fallback;
  const n = tax.nodes.find((x) => x.key === node);
  if (!n) return "-";
  const root = n.parent ? tax.nodes.find((x) => x.key === n.parent) : n;
  return n.parent ? `${root?.folder}/${n.folder}` : n.folder;
}

function PRTable({ title, s }: { title: string; s?: SampleMetrics }) {
  if (!s) return null;
  return (
    <div className="col" style={{ gap: 4 }}>
      <b>{title}</b>
      <span className="muted">{s.confirmed} confirmed; {s.labelled_nodes} with a destination label; {s.automatic} automatic, {s.abstained} abstained (ambiguous)</span>
      {s.labelled_nodes === 0 ? <span className="faint">No human-confirmed labels yet: precision and recall are not measured.</span> : (
        <table className="tbl"><thead><tr><th>Destination</th><th>Correct</th><th>Predicted</th><th>Actual</th><th>Precision</th><th>Recall</th></tr></thead>
          <tbody>{[...s.root.map((r) => ({ ...r, broad: true })), ...s.node.filter((r) => r.class.includes("/")).map((r) => ({ ...r, broad: false }))].map((r) => (
            <tr key={(r.broad ? "r:" : "n:") + r.class}><td>{r.broad ? <b>{r.name}</b> : <span style={{ paddingLeft: 12 }}>{r.name}</span>}</td>
              <td>{r.correct}</td><td>{r.predicted}</td><td>{r.actual}</td><td>{pct(r.precision)}</td><td>{pct(r.recall)}</td></tr>))}</tbody></table>)}
      {Object.keys(s.attributes).length > 0 && (
        <table className="tbl"><thead><tr><th>Attribute</th><th>Labelled</th><th>Correct</th><th>Uncertain</th><th>Accuracy</th></tr></thead>
          <tbody>{Object.entries(s.attributes).map(([a, v]) => <tr key={a}><td>{a}</td><td>{v.labelled}</td><td>{v.correct}</td><td>{v.uncertain}</td><td>{pct(v.accuracy)}</td></tr>)}</tbody></table>)}
    </div>);
}

function MetricsDialog({ m, onClose }: { m: Metrics; onClose: () => void }) {
  const c = m.coverage;
  return (
    <Dialog title="Measured results" onClose={onClose} wide>
      <div className="col" style={{ gap: 10 }}>
        <div className="notice">{m.note}</div>
        <div><b>Automatic organization coverage</b> (model output, not accuracy): {fmtNum(c.specific + c.broad)} of {fmtNum(c.images)} images ({pct(c.organized_share)})
          organized; {fmtNum(c.specific)} specific ({pct(c.specific_share)}), {fmtNum(c.broad)} broad only, {fmtNum(c.ambiguous)} ambiguous.
          {m.state?.reference_examples != null && <> Reference examples in use: {m.state.reference_examples}.</>}</div>
        <PRTable title="Held-out random sample (population estimate)" s={m.samples.holdout} />
        {!!m.samples.fresh_holdout?.confirmed && <PRTable title="Fresh held-out sample (independent)" s={m.samples.fresh_holdout} />}
        {!!m.samples.targeted?.confirmed && <PRTable title="Targeted learning examples (leave-one-out)" s={m.samples.targeted} />}
        <PRTable title="Challenge set (boundary cases, leave-one-out)" s={m.samples.challenge} />
      </div>
    </Dialog>);
}

export default function Calibration() {
  const toast = useToast();
  const qc = useQueryClient();
  const [sp, setSp] = useSearchParams();
  const [sample, setSample] = useState(sp.get("sample") ?? "");
  const [status, setStatus] = useState(sp.get("status") ?? "");
  const archives = useQuery({ queryKey: ["archives"], queryFn: api.archives, retry: false });
  const organized = (archives.data ?? []).filter((a) => (a.organization as { layout?: string } | null)?.layout === "organized");
  const archiveId = sp.get("archive") ? Number(sp.get("archive")) : (organized.at(-1)?.id ?? null);
  const fallback = ((organized.find((a) => a.id === archiveId)?.organization as { fallback?: string } | null)?.fallback) ?? "Unsorted";
  const tax = useQuery({ queryKey: ["taxonomy"], queryFn: calibrationApi.taxonomy, retry: false });
  const items = useQuery({ queryKey: ["calibration-items", sample, status, archiveId], queryFn: () => calibrationApi.items({ sample, status, archive_id: archiveId }), retry: false });
  const metrics = useQuery({ queryKey: ["calibration-metrics"], queryFn: calibrationApi.metrics, retry: false });
  const list = items.data?.items ?? [];
  const [idx, setIdx] = useState(() => Number(localStorage.getItem("iv.calibration.idx") ?? 0));
  const [draft, setDraft] = useState<CalibrationLabel>({});
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<number | null>(null);
  const [showErrors, setShowErrors] = useState(false);
  const [showHelp, setShowHelp] = useState(false);
  const [showMetrics, setShowMetrics] = useState(false);
  const [showPreview, setShowPreview] = useState(false);
  const [garmentOpen, setGarmentOpen] = useState(0);
  const garments = useGarmentTypes();
  const photo = useQuery({ queryKey: ["photo-attributes"], queryFn: photoAttrApi.list, retry: false, refetchInterval: (q) => (q.state.data?.stale ? 5000 : false) });
  const [showDetails, setShowDetails] = useState(() => localStorage.getItem("iv.calibration.details.v2") !== "0");
  useEffect(() => { localStorage.setItem("iv.calibration.details.v2", showDetails ? "1" : "0"); }, [showDetails]);
  const detailRows: AttrRow[] = useMemo(() => (photo.data?.attributes ?? []).filter((a) => a.enabled && a.optional)
    .map((a) => ({ key: a.key, label: a.name, hotkey: DETAIL_KEYS[a.key], hint: a.description ?? undefined })), [photo.data]);
  const allRows = useMemo(() => [...ATTRS, ...detailRows], [detailRows]);
  const valueName = useCallback((attr: string, v?: string | null) => (v ? tax.data?.labels[attr]?.find((x) => x.value === v)?.label ?? v : "n/a"), [tax.data]);
  const garmentName = (k?: string | null) => (garments.data?.types.find((t) => t.key === k)?.name ?? k ?? "n/a");
  const preview = useQuery({ queryKey: ["hierarchy-preview", archiveId], queryFn: () => calibrationApi.preview(archiveId), enabled: showPreview, retry: false });
  const jobQ = useQuery({ queryKey: ["job", job], queryFn: () => api.job(job!), enabled: job != null, refetchInterval: 1000 });
  const cur = list[Math.min(idx, Math.max(0, list.length - 1))];
  const nodes = tax.data?.nodes ?? [];
  const nodeChoices = useMemo(() => [...nodes.map((n) => n.key), "review"], [nodes]);

  useEffect(() => { localStorage.setItem("iv.calibration.idx", String(idx)); }, [idx]);
  useEffect(() => { setDraft(cur?.label ?? {}); }, [cur?.content_id, cur?.label]);
  useEffect(() => {
    const st = jobQ.data?.state;
    if (st && !["queued", "running", "paused", "cancelling"].includes(st)) {
      setJob(null);
      toast(st === "completed" ? "ok" : "err", `Re-evaluation ${st}`);
      for (const k of ["calibration-items", "calibration-metrics", "calibration-errors", "hierarchy-preview", "review-center-summary", "review-summary"]) void qc.invalidateQueries({ queryKey: [k] });
      void qc.invalidateQueries({ queryKey: GARMENT_KEY });
      void qc.invalidateQueries({ queryKey: ["photo-attributes"] });
    }
  }, [jobQ.data?.state, qc, toast]);

  const refresh = useCallback(() => {
    for (const k of ["calibration-items", "calibration-metrics", "calibration-errors", "hierarchy-preview"]) void qc.invalidateQueries({ queryKey: [k] });
  }, [qc]);
  const go = useCallback((d: number) => setIdx((i) => Math.max(0, Math.min(list.length - 1, i + d))), [list.length]);
  const save = useCallback(async (st: "confirmed" | "skipped") => {
    if (!cur) return;
    setBusy(true);
    try { await calibrationApi.label(cur.content_id, st === "confirmed" ? draft : (cur.label ?? {}), st); refresh(); go(1); }
    catch (e) { toast("err", errMsg(e)); }
    setBusy(false);
  }, [cur, draft, refresh, go, toast]);
  /** Set one attribute; choosing a person presence replaces the legacy whole-person label (the server derives it). */
  const setAttr = useCallback((key: string, v: string | undefined) => setDraft((d) => {
    const n: CalibrationLabel = { ...d, [key]: v };
    if (key === "person_presence") delete n.person;
    return n;
  }), []);
  const cycle = useCallback((key: string) => {
    const values = (tax.data?.labels[key] ?? []).map((v) => v.value);
    setDraft((d) => {
      const i = values.indexOf(d[key] ?? ""); const next = i + 1 >= values.length ? undefined : values[i + 1];
      const n: CalibrationLabel = { ...d, [key]: next };
      if (key === "person_presence") delete n.person;
      return n;
    });
  }, [tax.data]);
  const bulk = async (label: CalibrationLabel, st: "confirmed" | "skipped" = "confirmed", merge = true) => {
    if (!selected.size) return;
    setBusy(true);
    try { const r = await calibrationApi.bulk({ content_ids: [...selected], label, status: st, merge }); toast("ok", `${r.updated} updated`); setSelected(new Set()); refresh(); }
    catch (e) { toast("err", errMsg(e)); }
    setBusy(false);
  };
  const acceptSelected = async () => {
    setBusy(true);
    try {
      for (const it of list.filter((i) => selected.has(i.content_id))) await calibrationApi.label(it.content_id, predictedLabel(it), "confirmed");
      toast("ok", `${selected.size} confirmed as predicted`); setSelected(new Set()); refresh();
    } catch (e) { toast("err", errMsg(e)); }
    setBusy(false);
  };
  const reevaluate = async () => {
    try { const j = await calibrationApi.evaluate(); setJob(j.id); toast("ok", "Re-evaluating from cached evidence (no rescan)"); }
    catch (e) { toast("err", errMsg(e)); }
  };

  useEffect(() => {
    if (showErrors) return;
    const h = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.ctrlKey || e.metaKey || e.altKey || busy) return;
      if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA" || t.closest("[role=dialog]"))) return;
      const k = e.key;
      if (k === "j" || k === "ArrowRight") { e.preventDefault(); go(1); }
      else if (k === "k" || k === "ArrowLeft") { e.preventDefault(); go(-1); }
      else if (k === "Enter") { e.preventDefault(); void save("confirmed"); }
      else if (k === "s") void save("skipped");
      else if (k === "a" && cur) setDraft(predictedLabel(cur));
      else if (k === "x" && cur) setSelected((s) => { const n = new Set(s); if (n.has(cur.content_id)) n.delete(cur.content_id); else n.add(cur.content_id); return n; });
      else if (k === "?") setShowHelp(true);
      else if (k === "t") { e.preventDefault(); setGarmentOpen((n) => n + 1); }
      else if (k === "d") setShowDetails((v) => !v);
      else if (/^[0-9]$/.test(k)) { const n = k === "0" ? "review" : nodeChoices[Number(k) - 1]; if (n) setDraft((d) => ({ ...d, node: n })); }
      else {
        const a = allRows.find((x) => x.hotkey === k);
        if (a) { if (detailRows.includes(a)) setShowDetails(true); cycle(a.key); }
      }
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [go, save, cur, cycle, nodeChoices, busy, allRows, detailRows, showErrors]);

  const progress = items.data?.progress ?? {};
  const totalItems = Object.values(progress).reduce((a, b) => a + b, 0);
  const pred = cur?.prediction;
  const predNode = pred ? (pred.sub ?? pred.root ?? "review") : undefined;
  const nodeName = (k?: string | null) => (k === "review" ? "Needs category review" : nodes.find((n) => n.key === k)?.name ?? k ?? "-");
  const renderAttr = (a: AttrRow) => {
    if (!cur) return null;
    const dist = pred?.attributes[a.key] ?? {};
    const top = Object.entries(dist).sort((x, y) => y[1] - x[1]).slice(0, 2);
    const kb = a.hotkey ? <kbd>{a.hotkey}</kbd> : null;
    if (a.key === "garment_type") {
      const g = pred?.garment_type;
      return (
        <div key={a.key} className="col" style={{ gap: 2, marginBottom: 4 }}>
          <span><b>{a.label}</b> {kb} <span className="faint">AI: {cur.decided?.garment_type ? (cur.decided.garment_type === "uncertain" ? "uncertain" : garmentName(cur.decided.garment_type)) : "n/a"}
            {g?.level === "group" ? " (category level - exact type uncertain)" : ""}{top.length ? ` (${top.map(([k, v]) => `${garmentName(k)} ${v.toFixed(2)}`).join(", ")})` : ""}</span></span>
          <GarmentTypePicker value={draft.garment_type} openSignal={garmentOpen} onChange={(k) => setDraft((d) => ({ ...d, garment_type: k }))} />
        </div>);
    }
    const ai = cur.decided?.[a.key];
    return (
      <div key={a.key} className="col" style={{ gap: 2, marginBottom: 4 }} title={a.hint}>
        <span><b>{a.label}</b> {kb} <span className="faint">AI: {ai == null ? "n/a" : ai === "uncertain" ? "uncertain" : valueName(a.key, ai)}{top.length ? ` (${top.map(([k, v]) => `${valueName(a.key, k)} ${v.toFixed(2)}`).join(", ")})` : ""}</span></span>
        <div className="row" style={{ flexWrap: "wrap", gap: 3 }}>
          {(tax.data?.labels[a.key] ?? []).map((v) => (
            <button key={v.value} className={`btn sm${draft[a.key] === v.value ? " primary" : ""}`} onClick={() => setAttr(a.key, draft[a.key] === v.value ? undefined : v.value)}>{v.label}</button>))}
        </div>
      </div>);
  };

  return (
    <div className="page" style={{ padding: 0, gap: 0 }} data-testid="calibration">
      <div style={{ padding: "10px 12px 6px" }}>
        <PageHead title="Classification calibration">
          <span className="muted">{fmtNum(progress.confirmed ?? 0)} confirmed, {fmtNum(progress.skipped ?? 0)} skipped of {fmtNum(totalItems)}</span>
          <div style={{ width: 140 }}><Bar done={(progress.confirmed ?? 0) + (progress.skipped ?? 0)} total={totalItems} /></div>
          <button className="btn sm" onClick={() => setShowMetrics(true)} disabled={!metrics.data}>Measured results</button>
          <button className={`btn sm${showErrors ? " primary" : ""}`} aria-pressed={showErrors} onClick={() => setShowErrors((v) => !v)}
            onKeyDown={(e) => { if (e.key === "Enter") e.stopPropagation(); }}>Error review</button>
          {!showErrors && <button className="btn sm" onClick={() => setShowPreview((v) => !v)}>Archive impact</button>}
          <button className="btn sm primary" disabled={job != null} onClick={reevaluate} title="Recompute attributes and destinations from cached embeddings, detections and captions">
            {job != null ? `Re-evaluating ${jobQ.data?.progress_done ?? 0}/${jobQ.data?.progress_total ?? "?"}` : "Re-evaluate (cached evidence)"}</button>
          {!showErrors && <button className="btn sm" onClick={() => setShowHelp(true)}>?</button>}
        </PageHead>
        {(garments.data?.stale || photo.data?.stale) && job == null && (
          <div className="notice" style={{ marginBottom: 6 }} data-testid="garment-stale">Garment types, photo attributes or calibration labels changed since the last evaluation.
            {" "}<button className="btn sm" onClick={reevaluate}>Re-evaluate now</button> <span className="faint">(cached evidence, no rescan; new types and values join AI scoring and your confirmed examples become references)</span></div>)}
        {!showErrors && !items.isError && <div className="toolbar">
          <label className="row" style={{ gap: 4 }}>Sample <select value={sample} onChange={(e) => { setSample(e.target.value); setIdx(0); setSp((p) => { p.set("sample", e.target.value); return p; }); }}>
            <option value="">All</option><option value="challenge">Challenge set (28)</option><option value="random">Random sample</option><option value="manual">Added from review</option><option value="targeted">Targeted learning examples</option><option value="fresh">Fresh held-out sample</option></select></label>
          <label className="row" style={{ gap: 4 }}>Status <select value={status} onChange={(e) => { setStatus(e.target.value); setIdx(0); }}>
            <option value="">All</option><option value="pending">Pending</option><option value="confirmed">Confirmed</option><option value="skipped">Skipped</option></select></label>
          <label className="row" style={{ gap: 4 }}>Archive <select value={archiveId ?? ""} onChange={(e) => setSp((p) => { if (e.target.value) p.set("archive", e.target.value); else p.delete("archive"); return p; })}>
            <option value="">Library default</option>{organized.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
          {totalItems === 0 && <button className="btn sm primary" onClick={async () => { const r = await calibrationApi.seed(60); toast("ok", `${r.added} items added`); refresh(); }}>Create calibration set</button>}
          <span style={{ flex: 1 }} />
          {selected.size > 0 && (<>
            <b>{selected.size} selected</b>
            <button className="btn sm" disabled={busy} onClick={acceptSelected}>Confirm as predicted</button>
            <select disabled={busy} value="" onChange={(e) => e.target.value && void bulk({ node: e.target.value })} aria-label="Set destination for selected">
              <option value="">Set destination...</option>{nodeChoices.map((k) => <option key={k} value={k}>{nodeName(k)}</option>)}</select>
            <select disabled={busy} value="" onChange={(e) => { const [a, v] = e.target.value.split("="); if (a) void bulk({ [a]: v } as CalibrationLabel); }} aria-label="Set attribute for selected">
              <option value="">Set attribute...</option>{allRows.map((a) => <optgroup key={a.key} label={a.label}>{(tax.data?.labels[a.key] ?? []).map((v) => <option key={v.value} value={`${a.key}=${v.value}`}>{v.label}</option>)}</optgroup>)}</select>
            <button className="btn sm" disabled={busy} onClick={() => void bulk({}, "skipped")}>Skip selected</button>
            <button className="btn sm ghost" onClick={() => setSelected(new Set())}>Clear</button></>)}
        </div>}
      </div>
      {showErrors ? (
        <CalibrationErrors taxonomy={tax.data} photoAttributes={photo.data?.attributes} holdoutUsed={!!metrics.data?.holdout_used_for_selection} />
      ) : items.isError ? <NotReady error={items.error} /> : <>
      {showPreview && (
        <div className="notice" style={{ margin: "0 12px 6px" }} data-testid="archive-impact">
          {preview.isLoading ? "Computing destination counts..." : preview.data ? (
            <div className="row" style={{ gap: 24, alignItems: "flex-start", flexWrap: "wrap" }}>
              {(["hierarchy", "categories"] as const).map((b) => (
                <div key={b} className="col" style={{ gap: 2 }}>
                  <b>{b === "hierarchy" ? "Hierarchical organization" : "Current category rules"}: {fmtNum(preview.data[b].total - preview.data[b].unsorted)} of {fmtNum(preview.data[b].total)} organized</b>
                  {preview.data[b].destinations.slice(0, 14).map((d) => <span key={d.rel_dir} className="faint">{d.rel_dir}: {fmtNum(d.count)}</span>)}
                </div>))}
              <span className="faint">Preview only. Plan the archive on the Archives page to see the exact copy plan.</span>
            </div>) : preview.isError ? <NotReady error={preview.error} /> : null}
        </div>)}
      <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
        <nav style={{ width: 132, flexShrink: 0, overflowY: "auto", borderRight: "1px solid var(--line)", padding: 4 }} aria-label="Calibration items">
          {list.map((i, n) => (
            <div key={i.content_id} onClick={() => setIdx(n)} style={{ position: "relative", marginBottom: 4, cursor: "pointer", outline: n === idx ? "2px solid var(--accent)" : undefined }}>
              <img src={i.thumb_url} alt="" loading="lazy" style={{ width: "100%", height: 90, objectFit: "cover", opacity: i.status === "pending" ? 1 : 0.55 }} />
              <input type="checkbox" checked={selected.has(i.content_id)} aria-label="Select" onClick={(e) => e.stopPropagation()}
                onChange={() => setSelected((s) => { const x = new Set(s); if (x.has(i.content_id)) x.delete(i.content_id); else x.add(i.content_id); return x; })}
                style={{ position: "absolute", top: 2, left: 2 }} />
              <span style={{ position: "absolute", bottom: 2, left: 2 }}><Badge kind={i.status === "confirmed" ? "ok" : i.status === "skipped" ? undefined : "warn"}>{i.status === "confirmed" ? "✓" : i.status === "skipped" ? "skip" : i.split === "holdout" ? "eval" : "cal"}</Badge></span>
            </div>))}
          {items.isSuccess && !list.length && <div className="empty">No items.</div>}
        </nav>
        <main style={{ flex: 1, minWidth: 0, display: "flex", alignItems: "center", justifyContent: "center", background: "var(--bg3)" }}>
          {cur ? <img key={cur.content_id} src={previewUrl(cur.content_id, 1600)} alt={`Image ${cur.content_id}`} style={{ maxWidth: "100%", maxHeight: "calc(100vh - 170px)", objectFit: "contain" }} />
            : <div className="empty">{items.isLoading ? "Loading..." : "Nothing to calibrate."}</div>}
        </main>
        {cur && (
          <aside className="details" style={{ width: 400, flexShrink: 0, overflowY: "auto", padding: 8 }} data-testid="calibration-panel">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <b>#{cur.content_id}</b>
              <span><Badge>{cur.sample}</Badge> <Badge kind={cur.split === "holdout" ? "info" : undefined}>{cur.split === "holdout" ? "held-out evaluation" : "calibration example"}</Badge></span>
            </div>
            <Link to={`/library?content=${cur.content_id}`} className="faint">Open in library</Link>
            <h4 style={{ margin: "8px 0 2px" }}>AI prediction</h4>
            {pred ? (<>
              <div><Badge kind={pred.status === "specific" ? "ok" : pred.status === "broad" ? "info" : "warn"}>{pred.status}</Badge> {nodeName(predNode)} <span className="faint">({pred.confidence.toFixed(2)} model score)</span></div>
              <div className="faint">{pred.reason}</div>
              <h4 style={{ margin: "8px 0 2px" }}>Detected</h4>
              <div className="faint">Detector: {pred.detected.people_count ?? "not run"} person(s){pred.detected.person_score != null ? ` (best ${pred.detected.person_score})` : ""}; {pred.detected.uncertain_person_boxes} uncertain box(es); {pred.detected.faces} face(s)</div>
              {pred.detected.caption && <div className="faint">Caption: "{pred.detected.caption}"</div>}
            </>) : <div className="faint">Not evaluated yet. Use Re-evaluate.</div>}
            <h4 style={{ margin: "8px 0 2px" }}>Attributes <span className="faint">(AI value · your label)</span></h4>
            {ATTRS.map(renderAttr)}
            {draft.person && !draft.person_presence && (
              <div className="faint" data-testid="legacy-person">Earlier label: <b>{draft.person === "person" ? "Whole person / model" : draft.person === "body_part" ? "Body part only" : "No person"}</b>
                {draft.person === "person" ? " - choose Single or Multiple people above (framing was not recorded)." : ""}</div>)}
            <div className="row" style={{ justifyContent: "space-between", marginTop: 6 }}>
              <button className="btn sm ghost" onClick={() => setShowDetails((v) => !v)} aria-expanded={showDetails} data-testid="details-toggle">
                {showDetails ? "▾" : "▸"} Photography details <span className="faint">(optional{detailRows.some((r) => draft[r.key]) ? `, ${detailRows.filter((r) => draft[r.key]).length} set` : ""})</span> <kbd>d</kbd></button>
            </div>
            {showDetails && (
              <div className="col" style={{ gap: 0, paddingLeft: 6, borderLeft: "2px solid var(--line)" }} data-testid="photo-details">
                <span className="faint" style={{ marginBottom: 4 }}>Fill in only what helps; unselected attributes are simply not labelled.</span>
                {detailRows.map(renderAttr)}
                {!detailRows.length && <span className="faint">No optional attributes are enabled (Settings → Photo attributes).</span>}
              </div>)}
            <h4 style={{ margin: "8px 0 2px" }}>Organizational destination</h4>
            <div className="row" style={{ flexWrap: "wrap", gap: 3 }}>
              {nodeChoices.map((k, n) => (
                <button key={k} className={`btn sm${draft.node === k ? " primary" : ""}`} style={tax.data?.nodes.find((x) => x.key === k)?.parent ? { marginLeft: 10 } : undefined}
                  onClick={() => setDraft((d) => ({ ...d, node: d.node === k ? undefined : k }))}>
                  <kbd>{k === "review" ? 0 : n + 1}</kbd> {nodeName(k)}</button>))}
            </div>
            <div className="faint" style={{ marginTop: 4 }}>Now: <b>{cur.destination.rel_dir ?? "-"}</b>{cur.destination.reason ? ` (${cur.destination.reason})` : ""}</div>
            {draft.node && <div className="faint">With your label: <b>{folderFor(tax.data, draft.node, fallback)}</b></div>}
            {pred && Object.keys(pred.exclusions).length > 0 && (<>
              <h4 style={{ margin: "8px 0 2px" }}>Exclusion reasons</h4>
              {Object.entries(pred.exclusions).map(([k, v]) => <div key={k} className="faint"><b>{nodeName(k)}</b>: {v.join("; ")}</div>)}
            </>)}
            {cur.categories.length > 0 && (<>
              <h4 style={{ margin: "8px 0 2px" }}>Custom category rules (descriptive)</h4>
              {cur.categories.map((c) => <div key={c.category_id} className="faint">{c.name}: <Badge kind={c.decision === "strong" || c.decision === "possible" ? "ok" : c.decision === "review" ? "warn" : undefined}>{c.decision}</Badge>
                {c.hard_reasons.length > 0 && <> {reasonText(c.hard_reasons)}</>}</div>)}
            </>)}
            <label className="col" style={{ gap: 2, marginTop: 6 }}>Note
              <input value={draft.note ?? ""} onChange={(e) => setDraft((d) => ({ ...d, note: e.target.value }))} placeholder="Uncertainty, e.g. brand provenance unknown" /></label>
            <div className="row" style={{ gap: 4, marginTop: 8, flexWrap: "wrap" }}>
              <button className="btn sm" onClick={() => setDraft(predictedLabel(cur))}>Use AI prediction <kbd>a</kbd></button>
              <button className="btn sm primary" disabled={busy} onClick={() => void save("confirmed")}>Confirm and next <kbd>Enter</kbd></button>
              <button className="btn sm" disabled={busy} onClick={() => void save("skipped")}>Skip <kbd>s</kbd></button>
            </div>
            <div className="faint" style={{ marginTop: 6 }}>Leave an attribute unselected when unsure. Labels describe what is visible; they never establish brand ownership.</div>
          </aside>)}
      </div>
      {showHelp && (
        <Dialog title="Keyboard shortcuts" onClose={() => setShowHelp(false)}>
          <dl style={{ display: "grid", gridTemplateColumns: "auto 1fr", gap: "4px 12px", margin: 0 }}>
            {SHORTCUTS.map(([k, v]) => (<Fragment key={k}><dt><kbd>{k}</kbd></dt><dd style={{ margin: 0 }}>{v}</dd></Fragment>))}
          </dl>
        </Dialog>)}
      </>}
      {showMetrics && metrics.data && <MetricsDialog m={metrics.data} onClose={() => setShowMetrics(false)} />}
    </div>
  );
}
