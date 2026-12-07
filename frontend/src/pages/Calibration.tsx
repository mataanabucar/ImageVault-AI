import { Fragment, useCallback, useEffect, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { calibrationApi, photoAttrApi, type CalibrationItem, type CalibrationLabel, type FieldState, type NodeScope, type Metrics, type ProfileSettings, type SampleMetrics, type Taxonomy } from "../api/calibration";
import CalibrationErrors from "../components/CalibrationErrors";
import LearningDiagnostics from "../components/LearningDiagnostics";
import { Badge, Bar, Dialog, NotReady, PageHead, errMsg, fmtNum, reasonText, useToast } from "../components/common";
import { GARMENT_KEY, GarmentTypePicker, useGarmentTypes } from "../components/GarmentTypes";

type AttrRow = { key: string; label: string; hotkey?: string; hint?: string };
const ATTRS: AttrRow[] = [
  { key: "person_presence", label: "Person presence", hotkey: "p" }, { key: "garment", label: "Garment", hotkey: "g" },
  { key: "garment_type", label: "Garment type", hotkey: "t" }, { key: "dye", label: "Dye / pattern", hotkey: "y" },
  { key: "composition", label: "Composition", hotkey: "m" }, { key: "graphic_type", label: "Graphic type", hotkey: "h" },
];
/** Hotkeys of the built-in photography attributes (optional "photography details" section). */
const FIELD_NAMES: Record<string, string> = {
  broad_domain: "Broad content type", image_origin: "Image origin", environment: "Environment",
  human_representation: "Human representation", garment_visibility: "Garment visibility",
  activity: "Activity or event", graphic_subject: "Graphic subject", object_type: "Object type",
  product_presentation: "Product presentation", equipment: "Equipment category", reference_detail: "Detail or reference photography",
  digital_type: "Document or digital type", text_presence: "Text presence",
};
const GROUP_NAMES: Record<string, string> = {
  fashion: "Fashion and apparel", personal: "Personal photography", graphics: "Graphics and design",
  products: "Products and technology", digital: "Documents and digital reference",
};
const RULE_NAMES: Record<string, string> = {
  catalog_context: "Fashion catalog context", digital_context: "OCR and digital context",
  object_context: "Object detection context", reference_learning: "Domain-specific reference learning",
};
const DETAIL_KEYS: Record<string, string> = { framing: "f", focus: "o", view_angle: "v", presentation: "r", face: "e" };
const SHORTCUTS: [string, string][] = [
  ["j / Right", "Next image"], ["k / Left", "Previous image"], ["a", "Copy the AI prediction into the label"],
  ["1-9, 0", "Choose the organizational destination (0 = needs review)"], ["p g y m h", "Cycle person presence / garment / dye / composition / graphic"], ["t", "Search or add a garment type"],
  ["d", "Show / hide the optional photography details"], ["f o v r e", "Cycle framing / focus / view angle / presentation / face"],
  ["Enter", "Confirm and next"], ["s", "Skip"], ["x", "Select for bulk"], ["?", "This help"],
];
const STATE_CHIPS: [FieldState, string][] = [["unknown", "Unknown"], ["not_applicable", "Not applicable"]];
/** The server may echo field_states / node_scope inside the label; they are edited separately. */
const stripMeta = (l: CalibrationLabel | null): CalibrationLabel => {
  const { field_states: _f, node_scope: _n, ...rest } = (l ?? {}) as Record<string, unknown>;
  return rest as CalibrationLabel;
};
const pct = (v: number | null | undefined) => (v == null ? "-" : `${(v * 100).toFixed(1)}%`);

function predictedLabel(i: CalibrationItem, allowed: Set<string>): CalibrationLabel {
  const out: CalibrationLabel = {};
  for (const [k, v] of Object.entries(i.decided ?? {})) if (v && v !== "uncertain" && allowed.has(k)) out[k] = v;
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

function ProfileDialog({ tax, close, saved }: { tax: Taxonomy; close: () => void; saved: () => void }) {
  const [draft, setDraft] = useState<ProfileSettings>(tax.profile);
  const [busy, setBusy] = useState(false);
  const toast = useToast();
  const toggle = (field: "selected" | "priorities" | "groups" | "rules", key: string) =>
    setDraft((value) => ({ ...value, [field]: value[field].includes(key)
      ? value[field].filter((v) => v !== key) : [...value[field], key] }));
  const save = async () => {
    setBusy(true);
    const custom = draft.selected.includes("custom");
    try {
      await calibrationApi.profiles(custom ? draft : { ...draft, priorities: [], groups: [], rules: tax.profile_rules });
      saved();
      close();
    } catch (e) {
      toast("err", errMsg(e));
    } finally {
      setBusy(false);
    }
  };
  return <Dialog title="Classification profiles" onClose={close}>
    <div className="col" style={{ gap: 12 }}>
      <div className="muted">Combine profiles for mixed collections. Profiles prioritize content and configure calibration fields.</div>
      {tax.profile.legacy_fashion && <div className="notice">This library uses its existing fashion routing. Saving profiles enables the universal hierarchy for the next evaluation.</div>}
      {tax.profiles.map((item) => <label key={item.key} className="row">
        <input type="checkbox" checked={draft.selected.includes(item.key)} onChange={() => toggle("selected", item.key)} /> {item.label}
      </label>)}
      {draft.selected.includes("custom") && <>
        <fieldset><legend>Priority domains</legend>{(tax.labels.broad_domain ?? []).filter((item) => item.value !== "review").map((item) =>
          <label key={item.value} className="row"><input type="checkbox" checked={draft.priorities.includes(item.value)}
            onChange={() => toggle("priorities", item.value)} /> {item.label}</label>)}</fieldset>
        <fieldset><legend>Additional attribute groups</legend>{Object.entries(GROUP_NAMES).map(([key, name]) =>
          <label key={key} className="row"><input type="checkbox" checked={draft.groups.includes(key)}
            onChange={() => toggle("groups", key)} /> {name}</label>)}</fieldset>
        <fieldset><legend>Classification rules</legend>{tax.profile_rules.map((key) =>
          <label key={key} className="row"><input type="checkbox" checked={draft.rules.includes(key)}
            onChange={() => toggle("rules", key)} /> {RULE_NAMES[key]}</label>)}</fieldset>
      </>}
      <button className="btn primary" disabled={busy || !draft.selected.length} onClick={() => void save()}>Save profiles</button>
    </div>
  </Dialog>;
}

function PRTable({ title, s }: { title: string; s?: SampleMetrics }) {
  if (!s) return null;
  return (
    <div className="col" style={{ gap: 4 }}>
      <b>{title}</b>
      <span className="muted">{s.confirmed} human-confirmed{Boolean(s.ai_assisted) && ` ? ${s.ai_assisted} AI-assisted`}; {s.labelled_nodes} with a destination label; {s.automatic} automatic, {s.abstained} abstained (ambiguous)</span>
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
  const [split, setSplit] = useState(sp.get("split") ?? "");
  const [status, setStatus] = useState(sp.get("status") ?? "");
  const archives = useQuery({ queryKey: ["archives"], queryFn: api.archives, retry: false });
  const organized = (archives.data ?? []).filter((a) => (a.organization as { layout?: string } | null)?.layout === "organized");
  const archiveId = sp.get("archive") ? Number(sp.get("archive")) : (organized.at(-1)?.id ?? null);
  const fallback = ((organized.find((a) => a.id === archiveId)?.organization as { fallback?: string } | null)?.fallback) ?? "Unsorted";
  const tax = useQuery({ queryKey: ["taxonomy"], queryFn: calibrationApi.taxonomy, retry: false });
  const items = useQuery({ queryKey: ["calibration-items", sample, split, status, archiveId], queryFn: () => calibrationApi.items({ sample, split, status, archive_id: archiveId }), retry: false });
  const metrics = useQuery({ queryKey: ["calibration-metrics"], queryFn: calibrationApi.metrics, retry: false });
  const list = items.data?.items ?? [];
  const [idx, setIdx] = useState(() => sample === "trial" ? 0 : Number(localStorage.getItem("iv.calibration.idx") ?? 0));
  const [draft, setDraft] = useState<CalibrationLabel>({});
  const [assisted, setAssisted] = useState(false);
  const [showProfiles, setShowProfiles] = useState(false);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<number | null>(null);
  const [showErrors, setShowErrors] = useState(false);
  const [showDiag, setShowDiag] = useState(false);
  const [states, setStates] = useState<Record<string, FieldState>>({});
  const [nodeScope, setNodeScope] = useState<NodeScope>("fixed");
  const [showHelp, setShowHelp] = useState(false);
  const [showMetrics, setShowMetrics] = useState(false);
  const [showPreview, setShowPreview] = useState(false);
  const [garmentOpen, setGarmentOpen] = useState(0);
  const garments = useGarmentTypes();
  const photo = useQuery({ queryKey: ["photo-attributes"], queryFn: photoAttrApi.list, retry: false, refetchInterval: (q) => (q.state.data?.stale ? 5000 : false) });
  const [showDetails, setShowDetails] = useState(() => localStorage.getItem("iv.calibration.details.v2") !== "0");
  useEffect(() => { localStorage.setItem("iv.calibration.details.v2", showDetails ? "1" : "0"); }, [showDetails]);
  const detailRows: AttrRow[] = useMemo(() => (photo.data?.attributes ?? []).filter((a) => a.enabled && (a.optional || a.key.startsWith("x_")))
    .map((a) => ({ key: a.key, label: a.name, hotkey: DETAIL_KEYS[a.key], hint: a.description ?? undefined })), [photo.data]);

  const valueName = useCallback((attr: string, v?: string | null) => (v ? tax.data?.labels[attr]?.find((x) => x.value === v)?.label ?? v : "n/a"), [tax.data]);
  const garmentName = (k?: string | null) => (garments.data?.types.find((t) => t.key === k)?.name ?? k ?? "n/a");
  const preview = useQuery({ queryKey: ["hierarchy-preview", archiveId], queryFn: () => calibrationApi.preview(archiveId), enabled: showPreview, retry: false });
  const jobQ = useQuery({ queryKey: ["job", job], queryFn: () => api.job(job!), enabled: job != null, refetchInterval: 1000 });
  const cur = list[Math.min(idx, Math.max(0, list.length - 1))];
  const nodes = tax.data?.nodes ?? [];
  const allNodes = [...nodes.map((n) => n.key), "review"];
  const legacy = Boolean(tax.data?.profile.legacy_fashion);
  const blind = cur?.split === "holdout" && cur.status !== "confirmed";
  const currentPrediction = blind ? null : cur?.prediction;
  const nodeDomain = (key?: string | null) => {
    const node = nodes.find((n) => n.key === key);
    const root = node?.parent ?? node?.key;
    return root === "garment_products" || root === "people_apparel" ? "fashion" : root;
  };
  const domain = draft.broad_domain ?? (draft.node === "review" ? "review" : nodeDomain(draft.node))
    ?? currentPrediction?.broad_domain ?? nodeDomain(currentPrediction?.root);
  const contextGroup = tax.data?.domain_groups[domain ?? ""];
  const universalRows = tax.data?.attribute_groups.universal ?? [];
  const rowFor = (key: string): AttrRow => [...ATTRS, ...detailRows].find((row) => row.key === key)
    ?? { key, label: FIELD_NAMES[key] ?? key };
  const extraGroups = tax.data?.profile_groups ?? [];
  const [showExtraGroups, setShowExtraGroups] = useState(false);
  const relevantKeys = new Set([...universalRows, ...(contextGroup ? tax.data?.attribute_groups[contextGroup] ?? [] : [])]);
  const legacyDetailRows = detailRows.filter((row) => !row.key.startsWith("x_"));
  const additionalKeys = extraGroups.filter((group) => group !== contextGroup)
    .flatMap((group) => tax.data?.attribute_groups[group] ?? []).filter((key) => !relevantKeys.has(key));
  const customRows = detailRows.filter((row) => row.key.startsWith("x_"));
  const rows = legacy ? ATTRS : universalRows.map(rowFor);
  const contextRows = legacy ? legacyDetailRows : [...relevantKeys].filter((key) => !universalRows.includes(key)).map(rowFor);
  const allRows = [...rows, ...contextRows, ...(showExtraGroups ? [...new Set(additionalKeys)].map(rowFor) : []), ...customRows];
  const nodeChoices = legacy ? allNodes : [...nodes.filter((n) => nodeDomain(n.key) === domain).map((n) => n.key), "review"];
  const fromPrediction = useCallback((item: CalibrationItem) => {
    const group = tax.data?.domain_groups[item.prediction?.broad_domain ?? ""];
    const keys = legacy ? [...ATTRS, ...detailRows].map((row) => row.key) : [
      "broad_domain", ...(tax.data?.attribute_groups.universal ?? []),
      ...(group ? tax.data?.attribute_groups[group] ?? [] : []), ...customRows.map((row) => row.key),
    ];
    return predictedLabel(item, new Set(keys));
  }, [tax.data, legacy, detailRows, customRows]);
  const copyPrediction = useCallback((item: CalibrationItem) => {
    if (item.split === "holdout" || !item.prediction) return;
    setAssisted(true);
    setDraft(fromPrediction(item));
  }, [fromPrediction]);

  useEffect(() => { localStorage.setItem("iv.calibration.idx", String(idx)); }, [idx]);
  useEffect(() => {
    setDraft(stripMeta(cur?.label ?? null));
    setStates((cur?.field_states ?? (cur?.label as { field_states?: Record<string, FieldState> } | null)?.field_states ?? {}));
    setNodeScope(cur?.node_scope ?? "fixed");
    setAssisted(cur?.provenance === "ai_assisted");
    setShowExtraGroups(false);
  }, [cur?.content_id, cur?.label, cur?.provenance, cur?.field_states, cur?.node_scope]);
  useEffect(() => { setSelected(new Set()); }, [sample, split, status]);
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
    if (st === "confirmed" && !Object.values(draft).some(Boolean) && !Object.keys(states).length) {
      toast("info", "Choose a content type, attribute, or destination first.");
      return;
    }
    setBusy(true);
    try {
      const body = st === "confirmed" ? { ...draft } : stripMeta(cur.label);
      // A field with a value never carries a state; blank selects stay unset.
      const fs = Object.fromEntries(Object.entries(st === "confirmed" ? states : (cur.field_states ?? {}))
        .filter(([k]) => !(body as Record<string, unknown>)[k]));
      const isRoot = nodes.find((n) => n.key === body.node)?.parent === null;
      const scope = st === "confirmed" ? nodeScope : cur.node_scope;
      await calibrationApi.label(cur.content_id, { ...body, ...(Object.keys(fs).length ? { field_states: fs } : {}),
        ...(isRoot && scope ? { node_scope: scope } : {}) }, st, assisted ? "ai_assisted" : "human");
      refresh();
      if (!status || status === st) go(1);
    } catch (e) {
      toast("err", errMsg(e));
    } finally {
      setBusy(false);
    }
  }, [cur, draft, states, nodeScope, nodes, assisted, status, refresh, go, toast]);
  /** Set one attribute; choosing a person presence replaces the legacy whole-person label (the server derives it). */
  const setAttr = useCallback((key: string, v: string | undefined) => setDraft((d) => {
    const n: CalibrationLabel = { ...d, [key]: v };
    if (v) setStates((s) => { if (!(key in s)) return s; const { [key]: _x, ...rest } = s; return rest; });
    if (key === "person_presence") delete n.person;
    if (key === "broad_domain") {
      delete n.node;
      const keep = new Set([...(tax.data?.attribute_groups.universal ?? []),
        ...(tax.data?.attribute_groups[tax.data?.domain_groups[v ?? ""] ?? ""] ?? [])]);
      for (const group of Object.values(tax.data?.attribute_groups ?? {})) {
        for (const attribute of group) if (!keep.has(attribute)) delete n[attribute];
      }
      if (v === "review") n.node = "review";
    }
    return n;
  }), [tax.data]);
  const cycle = useCallback((key: string) => {
    const values = (tax.data?.labels[key] ?? []).map((v) => v.value);
    setDraft((d) => {
      const i = values.indexOf(d[key] ?? ""); const next = i + 1 >= values.length ? undefined : values[i + 1];
      const n: CalibrationLabel = { ...d, [key]: next };
      if (next) setStates((s) => { if (!(key in s)) return s; const { [key]: _x, ...rest } = s; return rest; });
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
      const eligible = list.filter((i) => selected.has(i.content_id) && i.split === "calibration" && i.prediction);
      for (const it of eligible) await calibrationApi.label(it.content_id, fromPrediction(it), "confirmed", "ai_assisted");
      toast("ok", `${eligible.length} saved as AI-assisted`); setSelected(new Set()); refresh();
    } catch (e) { toast("err", errMsg(e)); }
    setBusy(false);
  };
  const reevaluate = async () => {
    try { const j = await calibrationApi.evaluate(); setJob(j.id); toast("ok", "Re-evaluating from cached evidence (no rescan)"); }
    catch (e) { toast("err", errMsg(e)); }
  };

  useEffect(() => {
    if (showErrors || showDiag) return;
    const h = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.ctrlKey || e.metaKey || e.altKey || busy) return;
      if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA" || t.closest("[role=dialog]"))) return;
      const k = e.key;
      if (k === "Enter" && t?.closest("button, a")) return;
      if (k === "j" || k === "ArrowRight") { e.preventDefault(); go(1); }
      else if (k === "k" || k === "ArrowLeft") { e.preventDefault(); go(-1); }
      else if (k === "Enter") { e.preventDefault(); void save("confirmed"); }
      else if (k === "s") void save("skipped");
      else if (k === "a" && cur) copyPrediction(cur);
      else if (k === "x" && cur && cur.split !== "holdout") setSelected((s) => { const n = new Set(s); if (n.has(cur.content_id)) n.delete(cur.content_id); else n.add(cur.content_id); return n; });
      else if (k === "?") setShowHelp(true);
      else if (k === "t" && allRows.some((row) => row.key === "garment_type")) { e.preventDefault(); setGarmentOpen((n) => n + 1); }
      else if (k === "d") setShowDetails((v) => !v);
      else if (/^[0-9]$/.test(k)) { const n = k === "0" ? "review" : nodeChoices[Number(k) - 1]; if (n) setDraft((d) => ({ ...d, node: n })); }
      else {
        const a = allRows.find((x) => x.hotkey === k);
        if (a) { if (legacy && detailRows.some((row) => row.key === a.key)) setShowDetails(true); cycle(a.key); }
      }
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [go, save, cur, cycle, nodeChoices, busy, allRows, detailRows, showErrors, showDiag, copyPrediction, legacy]);

  const progress = items.data?.progress ?? {};
  const totalItems = Object.values(progress).reduce((a, b) => a + b, 0);
  const pred = currentPrediction;
  const predNode = pred ? (pred.sub ?? pred.root ?? "review") : undefined;
  const nodeName = (k?: string | null) => (k === "review" ? "Needs category review" : nodes.find((n) => n.key === k)?.name ?? k ?? "-");
  const stateChips = (key: string) => (
    <span className="row" style={{ gap: 3 }}>
      {STATE_CHIPS.map(([st, label]) => {
        const on = states[key] === st && !draft[key];
        return <button key={st} type="button" className={`btn sm${on ? " primary" : ""}`} aria-pressed={on} data-testid={`field-state-${key}-${st}`}
          title={st === "unknown" ? "The value cannot be determined from the image" : "This attribute does not apply to this image"}
          style={{ fontSize: 11, padding: "0 6px" }}
          onClick={() => {
            if (on) setStates((s) => { const { [key]: _x, ...rest } = s; return rest; });
            else { setStates((s) => ({ ...s, [key]: st })); setDraft((d) => { const n = { ...d }; delete n[key]; if (key === "person_presence") delete n.person; return n; }); }
          }}>{label}</button>;
      })}
    </span>);
  const renderAttr = (a: AttrRow) => {
    if (!cur) return null;
    const dist = pred?.attributes[a.key] ?? {};
    const top = Object.entries(dist).sort((x, y) => y[1] - x[1]).slice(0, 2);
    const kb = a.hotkey ? <kbd>{a.hotkey}</kbd> : null;
    if (a.key === "garment_type") {
      const g = pred?.garment_type;
      return (
        <div key={a.key} className="col" style={{ gap: 2, marginBottom: 4 }}>
          <span><b>{a.label}</b> {kb} <span className="faint">AI: {!blind && cur.decided?.garment_type ? (cur.decided.garment_type === "uncertain" ? "uncertain" : garmentName(cur.decided.garment_type)) : "n/a"}
            {g?.level === "group" ? " (category level - exact type uncertain)" : ""}{top.length ? ` (${top.map(([k, v]) => `${garmentName(k)} ${v.toFixed(2)}`).join(", ")})` : ""}</span></span>
          <GarmentTypePicker value={draft.garment_type} openSignal={garmentOpen} onChange={(k) => { if (k) setStates((s) => { const { garment_type: _x, ...rest } = s; return rest; }); setDraft((d) => ({ ...d, garment_type: k })); }} />
          {stateChips(a.key)}
        </div>);
    }
    const ai = blind ? null : cur.decided?.[a.key];
    return (
      <div key={a.key} className="col" style={{ gap: 2, marginBottom: 4 }} title={a.hint}>
        <span><b>{a.label}</b> {kb} <span className="faint">AI: {ai == null ? "n/a" : ai === "uncertain" ? "uncertain" : valueName(a.key, ai)}{top.length ? ` (${top.map(([k, v]) => `${valueName(a.key, k)} ${v.toFixed(2)}`).join(", ")})` : ""}</span></span>
        <div className="row" style={{ flexWrap: "wrap", gap: 3 }}>
          {(tax.data?.labels[a.key] ?? []).map((v) => (
            <button key={v.value} className={`btn sm${draft[a.key] === v.value ? " primary" : ""}`} onClick={() => setAttr(a.key, draft[a.key] === v.value ? undefined : v.value)}>{v.label}</button>))}
          {stateChips(a.key)}
        </div>
      </div>);
  };

  return (
    <div className="page" style={{ padding: 0, gap: 0 }} data-testid="calibration">
      <div style={{ padding: "10px 12px 6px" }}>
        <PageHead title="Classification calibration">
          <span className="muted">{fmtNum(progress.confirmed ?? 0)} confirmed, {fmtNum(progress.skipped ?? 0)} skipped of {fmtNum(totalItems)}</span>
          <div style={{ width: 140 }}><Bar done={(progress.confirmed ?? 0) + (progress.skipped ?? 0)} total={totalItems} /></div>
          {tax.data && <button className="btn sm" onClick={() => setShowProfiles(true)}>Classification profiles</button>}
          <button className="btn sm" onClick={() => setShowMetrics(true)} disabled={!metrics.data}>Measured results</button>
          <button className={`btn sm${showErrors ? " primary" : ""}`} aria-pressed={showErrors} onClick={() => { setShowErrors((v) => !v); setShowDiag(false); }}
            onKeyDown={(e) => { if (e.key === "Enter") e.stopPropagation(); }}>Error review</button>
          <button className={`btn sm${showDiag ? " primary" : ""}`} aria-pressed={showDiag} onClick={() => { setShowDiag((v) => !v); setShowErrors(false); }}
            onKeyDown={(e) => { if (e.key === "Enter") e.stopPropagation(); }}>Learning diagnostics</button>
          {!showErrors && !showDiag && <button className="btn sm" onClick={() => setShowPreview((v) => !v)}>Archive impact</button>}
          <button className="btn sm primary" disabled={job != null} onClick={reevaluate} title="Recompute attributes and destinations from cached embeddings, detections and captions">
            {job != null ? `Re-evaluating ${jobQ.data?.progress_done ?? 0}/${jobQ.data?.progress_total ?? "?"}` : "Re-evaluate (cached evidence)"}</button>
          {!showErrors && !showDiag && <button className="btn sm" onClick={() => setShowHelp(true)}>?</button>}
        </PageHead>
        {(garments.data?.stale || photo.data?.stale) && job == null && (
          <div className="notice" style={{ marginBottom: 6 }} data-testid="garment-stale">Garment types, photo attributes or calibration labels changed since the last evaluation.
            {" "}<button className="btn sm" onClick={reevaluate}>Re-evaluate now</button> <span className="faint">(cached evidence, no rescan; new types and values join AI scoring and your confirmed examples become references)</span></div>)}
        {!showErrors && !showDiag && !items.isError && <div className="toolbar">
          <label className="row" style={{ gap: 4 }}>Sample <select value={sample} onChange={(e) => { setSample(e.target.value); setIdx(0); setSp((p) => { p.set("sample", e.target.value); return p; }); }}>
            <option value="">All</option>{Boolean(tax.data?.trial_size) && <option value="trial">Supervised trial ({tax.data?.trial_size})</option>}<option value="challenge">Boundary cases</option><option value="random">Random sample</option><option value="manual">Added from review</option><option value="targeted">Targeted learning examples</option><option value="fresh">Fresh held-out sample</option></select></label>
          {sample === "trial" && <span className="muted">Review the trial before continuing with the other learning images.</span>}
          <label className="row" style={{ gap: 4 }}>Split <select value={split} onChange={(e) => { setSplit(e.target.value); setIdx(0); }}>
            <option value="">All</option><option value="calibration">Learning</option><option value="holdout">Held-out evaluation</option></select></label>
          <label className="row" style={{ gap: 4 }}>Status <select aria-label="Calibration status" value={status} onChange={(e) => { setStatus(e.target.value); setIdx(0); }}>
            <option value="">All</option><option value="pending">Pending</option><option value="confirmed">Confirmed</option><option value="skipped">Skipped</option></select></label>
          <label className="row" style={{ gap: 4 }}>Archive <select value={archiveId ?? ""} onChange={(e) => setSp((p) => { if (e.target.value) p.set("archive", e.target.value); else p.delete("archive"); return p; })}>
            <option value="">Library default</option>{organized.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}</select></label>
          {totalItems === 0 && <button className="btn sm primary" onClick={async () => { const r = await calibrationApi.seed(60); toast("ok", `${r.added} items added`); refresh(); }}>Create calibration set</button>}
          <span style={{ flex: 1 }} />
          {selected.size > 0 && (<>
            <b>{selected.size} selected</b>
            <button className="btn sm" disabled={busy || !list.some((i) => selected.has(i.content_id) && i.split === "calibration" && i.prediction)} onClick={acceptSelected}>Save predictions as AI-assisted</button>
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
      ) : showDiag ? (
        <LearningDiagnostics taxonomy={tax.data} />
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
              <input type="checkbox" checked={selected.has(i.content_id)} aria-label="Select" disabled={i.split === "holdout"} onClick={(e) => e.stopPropagation()}
                onChange={() => setSelected((s) => { const x = new Set(s); if (x.has(i.content_id)) x.delete(i.content_id); else x.add(i.content_id); return x; })}
                style={{ position: "absolute", top: 2, left: 2 }} />
              <span style={{ position: "absolute", bottom: 2, left: 2 }}><Badge kind={i.status === "confirmed" ? "ok" : i.status === "skipped" ? undefined : "warn"}>{i.status === "confirmed" ? "✓" : i.status === "skipped" ? "skip" : i.split === "holdout" ? "eval" : "cal"}</Badge></span>
            </div>))}
          {items.isSuccess && !list.length && <div className="empty">No items.</div>}
        </nav>
        <main style={{ flex: 1, minWidth: 0, display: "flex", alignItems: "center", justifyContent: "center", background: "var(--bg3)" }}>
          {cur ? <img key={cur.content_id} src={cur.thumb_url} alt={`Image ${cur.content_id}`} style={{ maxWidth: "100%", maxHeight: "calc(100vh - 170px)", objectFit: "contain" }} />
            : <div className="empty">{items.isLoading ? "Loading..." : "Nothing to calibrate."}</div>}
        </main>
        {cur && (
          <aside className="details" style={{ width: 400, flexShrink: 0, overflowY: "auto", padding: 8 }} data-testid="calibration-panel">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <b>#{cur.content_id}</b>
              <span><Badge>{cur.sample}</Badge> <Badge kind={cur.split === "holdout" ? "info" : undefined}>{cur.split === "holdout" ? "held-out evaluation" : "calibration example"}</Badge></span>
            </div>
            {cur.provenance && <div className="faint">{cur.provenance === "ai_assisted" ? "AI-assisted label" : "Human-confirmed label"}</div>}
            {!blind && <Link to={`/library?content=${cur.content_id}`} className="faint">Open in library</Link>}
            {blind ? <div className="notice">Predictions are hidden while you label this independent evaluation image.</div> : <>
            <h4 style={{ margin: "8px 0 2px" }}>AI prediction</h4>
            {pred ? (<>
              <div><Badge kind={pred.status === "specific" ? "ok" : pred.status === "broad" ? "info" : "warn"}>{pred.status}</Badge> {nodeName(predNode)} <span className="faint">({pred.confidence.toFixed(2)} model score)</span></div>
              <div className="faint">{pred.reason}</div>
              <h4 style={{ margin: "8px 0 2px" }}>Detected</h4>
              <div className="faint">Detector: {pred.detected.people_count ?? "not run"} person(s){pred.detected.person_score != null ? ` (best ${pred.detected.person_score})` : ""}; {pred.detected.uncertain_person_boxes} uncertain box(es); {pred.detected.faces} face(s)</div>
              {pred.detected.caption && <div className="faint">Caption: "{pred.detected.caption}"</div>}
            </>) : <div className="faint">Use Re-evaluate to generate a prediction.</div>}</>}
            {!legacy && <label className="col" style={{ gap: 3, marginTop: 8 }}>Broad content type
              <select value={draft.broad_domain ?? ""} onChange={(e) => setAttr("broad_domain", e.target.value || undefined)}>
                <option value="">Choose a content type</option>
                {(tax.data?.labels.broad_domain ?? []).map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
              </select>
            </label>}
            <h4 style={{ margin: "8px 0 2px" }}>Attributes <span className="faint">(AI value · your label)</span></h4>
            {rows.map(renderAttr)}
            {draft.person && !draft.person_presence && (
              <div className="faint" data-testid="legacy-person">Earlier label: <b>{draft.person === "person" ? "Whole person / model" : draft.person === "body_part" ? "Body part only" : "No person"}</b>
                {draft.person === "person" ? " - choose Single or Multiple people above (framing was not recorded)." : ""}</div>)}
            {legacy ? <>
              <button className="btn sm ghost" onClick={() => setShowDetails((v) => !v)} aria-expanded={showDetails} data-testid="details-toggle">
                Photography details <span className="faint">(optional)</span> <kbd>d</kbd>
              </button>
              {showDetails && <div className="col" data-testid="photo-details">{contextRows.map(renderAttr)}</div>}
            </> : contextRows.length > 0 && <section aria-label={contextGroup ? GROUP_NAMES[contextGroup] : undefined}>
              <h4 style={{ margin: "8px 0 2px" }}>{contextGroup && GROUP_NAMES[contextGroup]}</h4>
              {contextRows.map(renderAttr)}
              {contextGroup === "digital" && pred?.detected.ocr_excerpt && <details><summary>Cached OCR evidence</summary>
                <div className="faint" style={{ whiteSpace: "pre-wrap" }}>{pred.detected.ocr_excerpt}</div></details>}
            </section>}
            {!legacy && additionalKeys.length > 0 && <>
              <button className="btn sm ghost" onClick={() => setShowExtraGroups((value) => !value)} aria-expanded={showExtraGroups}>
                Additional attributes
              </button>
              {showExtraGroups && [...new Set(additionalKeys)].map((key) => renderAttr(rowFor(key)))}
            </>}
            {customRows.length > 0 && <details><summary>Custom attributes</summary>{customRows.map(renderAttr)}</details>}
            <h4 style={{ margin: "8px 0 2px" }}>Organizational destination</h4>
            <select aria-label="Organizational destination" value={draft.node ?? ""} onChange={(e) => setAttr("node", e.target.value || undefined)}>
              <option value="">Choose a destination</option>
              {nodeChoices.map((k) => <option key={k} value={k}>{nodeName(k)}</option>)}
            </select>
            {nodes.find((n) => n.key === draft.node)?.parent === null && (
              <div className="col" style={{ gap: 2, marginTop: 4 }} role="radiogroup" aria-label="Broad folder scope">
                <label className="row" style={{ gap: 4 }}><input type="radio" name="node-scope" data-testid="node-scope-fixed" checked={nodeScope === "fixed"} onChange={() => setNodeScope("fixed")} />
                  Exactly this broad folder (fixed)</label>
                <label className="row" style={{ gap: 4 }}><input type="radio" name="node-scope" data-testid="node-scope-infer" checked={nodeScope === "infer"} onChange={() => setNodeScope("infer")} />
                  Allow a confident subfolder</label>
              </div>)}
            {!blind && <div className="faint" style={{ marginTop: 4 }}>
              {cur.status === "confirmed" ? "Effective" : "Now"}: <b>{cur.destination.rel_dir ?? "-"}</b>{cur.destination.reason ? ` \u2014 ${cur.destination.reason}` : ""}
              {cur.destination.manual_decision && <> <Badge kind="info">saved manual decision</Badge></>}
              {cur.automatic_destination && cur.automatic_destination.rel_dir !== cur.destination.rel_dir && (
                <div className="muted" data-testid="automatic-destination">Automatic prediction: {cur.automatic_destination.rel_dir ?? "-"}{cur.automatic_destination.reason ? ` \u2014 ${cur.automatic_destination.reason}` : ""}</div>)}
            </div>}
            {draft.node && <div className="faint">With your label: <b>{folderFor(tax.data, draft.node, fallback)}</b></div>}
            {pred && Object.keys(pred.exclusions).length > 0 && (<>
              <h4 style={{ margin: "8px 0 2px" }}>Exclusion reasons</h4>
              {Object.entries(pred.exclusions).map(([k, v]) => <div key={k} className="faint"><b>{nodeName(k)}</b>: {v.join("; ")}</div>)}
            </>)}
            {!blind && cur.categories.length > 0 && (<>
              <h4 style={{ margin: "8px 0 2px" }}>Custom category rules (descriptive)</h4>
              {cur.categories.map((c) => <div key={c.category_id} className="faint">{c.name}: <Badge kind={c.decision === "strong" || c.decision === "possible" ? "ok" : c.decision === "review" ? "warn" : undefined}>{c.decision}</Badge>
                {c.hard_reasons.length > 0 && <> {reasonText(c.hard_reasons)}</>}</div>)}
            </>)}
            <label className="col" style={{ gap: 2, marginTop: 6 }}>Note
              <input value={draft.note ?? ""} onChange={(e) => setDraft((d) => ({ ...d, note: e.target.value }))} placeholder="Uncertainty, e.g. brand provenance unknown" /></label>
            <div className="row" style={{ gap: 4, marginTop: 8, flexWrap: "wrap" }}>
              {cur.split !== "holdout" && pred && <button className="btn sm" onClick={() => copyPrediction(cur)}>Use AI prediction <kbd>a</kbd></button>}
              {assisted && <button className="btn sm" onClick={() => { setAssisted(false); setDraft({}); setStates({}); }}>Start manual label</button>}
              <button className="btn sm primary" disabled={busy} onClick={() => void save("confirmed")}>
                {assisted ? "Save AI-assisted and next" : "Confirm and next"} <kbd>Enter</kbd>
              </button>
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
      {showProfiles && tax.data && <ProfileDialog tax={tax.data} close={() => setShowProfiles(false)} saved={() => {
        void qc.invalidateQueries({ queryKey: ["taxonomy"] });
        toast("ok", "Profiles saved. Re-evaluate to apply them to the library.");
      }} />}
      {showMetrics && metrics.data && <MetricsDialog m={metrics.data} onClose={() => setShowMetrics(false)} />}
    </div>
  );
}
