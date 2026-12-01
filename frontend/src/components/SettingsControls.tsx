import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Workflow, Zap } from "lucide-react";
import { ApiError, api } from "../api/client";
import type { SettingsMap, WorkflowStages } from "../api/types";
import { Badge, Q, errMsg, useToast } from "./common";

type Section = Record<string, unknown>;
type Spec = { label: string; help?: string; options?: [string, string][]; min?: number; max?: number; step?: number };

/** Friendly labels / help for known keys. Anything not listed here (and not hidden) goes under "Advanced". */
const SPEC: Record<string, Spec> = {
  ai_mode: { label: "AI mode", help: "Fast: classifier + detector. Balanced: adds OCR on text-like images and faces if enabled. Advanced: adds caption re-check of ambiguous images.",
    options: [["fast", "Fast"], ["balanced", "Balanced"], ["advanced", "Advanced (most accurate)"]] },
  ocr_enabled: { label: "Read text in images (OCR)", help: "Documents, screenshots and logos become searchable by their text." },
  ocr_all_images: { label: "OCR every image", help: "Slower; only used in Advanced mode." },
  captions_for_search: { label: "Caption images for search", help: "Generates a short description per image so it can be found by words." },
  ambiguity_margin: { label: "Ambiguity margin", help: "Advanced mode re-checks images whose top two category scores are closer than this.", min: 0, max: 0.5, step: 0.01 },
  use_path_context: { label: "Use folder and file names as a weak hint", help: "Folder keywords add a small amount of category evidence." },
  face_multiscale: { label: "Find small faces (second pass)", help: "Extra tiled pass for faces in group photos; slower." },
  face_grouping_enabled: { label: "Detect and group faces", help: "Required for the People page." },
  dedup_profile: { label: "Duplicate detection profile", help: "Conservative: more groups need review. Aggressive: accepts stronger recompression differences.",
    options: [["conservative", "Conservative"], ["balanced", "Balanced"], ["aggressive", "Aggressive"]] },
  dedup_phash_radius: { label: "Visual hash radius (pHash)", help: "Larger finds more candidates; every candidate is still verified." },
  dedup_pdq_radius: { label: "Visual hash radius (PDQ)" },
  thumbnail_size: { label: "Thumbnail size (px)", help: "Longest edge. Changing it applies to newly scanned images." },
  thumbnail_quality: { label: "Thumbnail quality", min: 30, max: 100 },
  min_image_dimension: { label: "Minimum image size (px)", help: "Smaller images are likely icons and are penalised, not dropped." },
  max_decode_pixels: { label: "Largest image to decode (pixels)" },
  bulk_review_min_confidence: { label: "Bulk review: minimum confidence", min: 0, max: 1, step: 0.01 },
  bulk_review_include_protected: { label: "Bulk review: include protected assets" },
  backup_keep: { label: "Automatic backups to keep", help: "Manual backups are never pruned.", min: 1, max: 100 },
  classification_model: { label: "Classifier model", help: "Change in the model manager." },
  caption_model: { label: "Caption model", help: "Change in the model manager." },
  use_exiftool_if_available: { label: "Use ExifTool when installed" },
  read_retry_limit: { label: "Read retries" },
  hash_chunk_bytes: { label: "Hash chunk size (bytes)" },
  scan_cpu_processes: { label: "Analyse images in separate processes" },
};
const GROUPS: { title: string; keys: string[] }[] = [
  { title: "AI behaviour", keys: ["ai_mode", "ocr_enabled", "ocr_all_images", "captions_for_search", "ambiguity_margin", "use_path_context", "face_grouping_enabled", "face_multiscale"] },
  { title: "Duplicates", keys: ["dedup_profile", "dedup_phash_radius", "dedup_pdq_radius", "bulk_review_min_confidence", "bulk_review_include_protected"] },
  { title: "Images and storage", keys: ["thumbnail_size", "thumbnail_quality", "min_image_dimension", "max_decode_pixels", "backup_keep"] },
];
/** Edited by other panels (resource sliders, workflow, performance profile): hidden from the generic form. */
const HIDDEN = new Set([
  "gpu_memory_budget_gb", "ram_budget_gb", "ai_batch_size", "ai_max_batch_size", "use_fp16", "cpu_workers", "hdd_scan_workers", "ssd_scan_workers",
  "allow_gpu", "scan_cpu_slots", "face_detection_max_side", "caption_beams", "inference_runtime", "performance_profile",
  "auto_detect_duplicates", "auto_classify", "workflow_scan", "workflow_dedup", "workflow_classify", "workflow_faces", "workflow_ocr", "workflow_captions", "workflow_index",
  "bulk_review_classes",
]);
const pretty = (k: string) => { const s = k.replace(/_/g, " "); return s[0].toUpperCase() + s.slice(1); };

function Field({ k, v, spec, onChange }: { k: string; v: unknown; spec?: Spec; onChange: (v: unknown) => void }) {
  const label = spec?.label ?? pretty(k);
  const help = spec?.help && <span className="faint" style={{ fontSize: 10 }}>{spec.help}</span>;
  const id = `set-${k}`;
  if (spec?.options) {
    return <label className="field" title={spec.help}>{label}<select id={id} data-key={k} value={String(v)} onChange={(e) => onChange(e.target.value)}>
      {spec.options.map(([val, l]) => <option key={val} value={val}>{l}</option>)}</select>{help}</label>;
  }
  if (typeof v === "boolean") return <label className="chk" title={spec?.help} style={{ alignSelf: "start" }}><input id={id} data-key={k} type="checkbox" checked={v} onChange={(e) => onChange(e.target.checked)} /> <span>{label}{spec?.help && <><br />{help}</>}</span></label>;
  if (typeof v === "number") {
    const step = spec?.step ?? (Number.isInteger(v) ? 1 : "any");
    return <label className="field" title={spec?.help}>{label}<input id={id} data-key={k} type="number" step={step} min={spec?.min} max={spec?.max} value={v}
      onChange={(e) => onChange(e.target.value === "" ? 0 : Number(e.target.value))} />{help}</label>;
  }
  if (typeof v === "string") return <label className="field" title={spec?.help}>{label}<input id={id} data-key={k} value={v} onChange={(e) => onChange(e.target.value)} />{help}</label>;
  return <label className="field">{label} (list/JSON)<input id={id} data-key={k} defaultValue={JSON.stringify(v)} onBlur={(e) => { try { onChange(JSON.parse(e.target.value)); } catch { /* keep old */ } }} /></label>;
}

/** Schema-less but typed settings editor: controls are inferred from the value type; known keys get friendly labels. */
export function SettingsControls() {
  const qc = useQueryClient();
  const toast = useToast();
  const q = useQuery({ queryKey: ["settings"], queryFn: api.settings, retry: false });
  const [draft, setDraft] = useState<{ limits: Section; prefs: Section }>({ limits: {}, prefs: {} });
  useEffect(() => { if (q.data) setDraft({ limits: { ...(q.data.limits as Section) }, prefs: { ...(q.data.prefs as Section) } }); }, [q.data]);
  const orig = q.data as SettingsMap | undefined;
  const diff = (sec: "limits" | "prefs") => {
    const out: Section = {};
    for (const [k, v] of Object.entries(draft[sec])) if (JSON.stringify(v) !== JSON.stringify((orig?.[sec] as Section | undefined)?.[k])) out[k] = v;
    return out;
  };
  const dl = diff("limits"), dp = diff("prefs");
  const dirty = Object.keys(dl).length + Object.keys(dp).length;
  const save = useMutation({
    mutationFn: () => api.putSettings({ limits: dl, prefs: dp }),
    onSuccess: (d) => { qc.setQueryData(["settings"], d); toast("ok", "Settings saved"); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const set = (sec: "limits" | "prefs", k: string, v: unknown) => setDraft((d) => ({ ...d, [sec]: { ...d[sec], [k]: v } }));
  const shown = new Set(GROUPS.flatMap((g) => g.keys));
  const adv: [string, string, unknown][] = [];
  for (const sec of ["prefs", "limits"] as const)
    for (const [k, v] of Object.entries(draft[sec])) if (!shown.has(k) && !HIDDEN.has(k)) adv.push([sec, k, v]);
  const top = Object.entries(orig ?? {}).filter(([k, v]) => k !== "limits" && k !== "prefs" && typeof v !== "object");
  const sectionOf = (k: string): "limits" | "prefs" => (k in draft.prefs ? "prefs" : "limits");
  return (
    <div className="panel" data-testid="settings-controls">
      <div className="ph"><h3>All settings</h3><div className="grow" />
        {dirty > 0 && <Badge kind="warn">{dirty} unsaved</Badge>}
        <button className="btn primary" disabled={save.isPending || !dirty} onClick={() => save.mutate()}>Save</button></div>
      <div className="pb col">
        <Q q={q}>{() => (
          <>
            {GROUPS.map((g) => {
              const keys = g.keys.filter((k) => k in draft.prefs || k in draft.limits);
              if (!keys.length) return null;
              return (
                <div key={g.title} className="col" style={{ gap: 4 }}>
                  <b>{g.title}</b>
                  <div className="form-grid">{keys.map((k) => { const s = sectionOf(k); return <Field key={k} k={k} v={draft[s][k]} spec={SPEC[k]} onChange={(v) => set(s, k, v)} />; })}</div>
                </div>);
            })}
            <details>
              <summary style={{ cursor: "pointer" }}><b>Advanced</b> <span className="faint">other settings, shown by their type</span></summary>
              <div className="form-grid" style={{ marginTop: 6 }}>
                {adv.map(([sec, k, v]) => <Field key={`${sec}.${k}`} k={k} v={v} spec={SPEC[k]} onChange={(nv) => set(sec as "limits" | "prefs", k, nv)} />)}
              </div>
              {top.length > 0 && <table className="t" style={{ marginTop: 6 }}><tbody>{top.map(([k, v]) => <tr key={k}><td>{pretty(k)}</td><td className="mono">{String(v)}</td></tr>)}</tbody></table>}
            </details>
          </>)}
        </Q>
      </div>
    </div>
  );
}

// ---------------- presets ----------------
const PRESETS = [
  { id: "fast", label: "Fast", profile: "low_resource", ai_mode: "fast", text: "Lowest resource use, classifier + detector only. Best for a first pass or a busy PC." },
  { id: "balanced", label: "Balanced", profile: "balanced", ai_mode: "balanced", text: "Default. Good speed and accuracy; OCR on text-like images." },
  { id: "max_performance", label: "Maximum Performance", profile: "max_performance", ai_mode: "fast", text: "Uses all CPU/GPU/RAM headroom for the fastest scan with the fast AI mode." },
  { id: "max_accuracy", label: "Maximum Accuracy", profile: "max_accuracy", ai_mode: "advanced", text: "Larger face resolution, accurate captions and a re-check of ambiguous images. Slowest." },
];

export function PresetsPanel() {
  const qc = useQueryClient();
  const toast = useToast();
  const s = useQuery({ queryKey: ["settings"], queryFn: api.settings, retry: false });
  const prefs = ((s.data as SettingsMap | undefined)?.prefs ?? {}) as Section;
  const apply = useMutation({
    mutationFn: async (p: (typeof PRESETS)[number]) => { await api.applyProfile(p.profile); return api.putSettings({ prefs: { ai_mode: p.ai_mode } }); },
    onSuccess: (d, p) => { qc.setQueryData(["settings"], d); qc.invalidateQueries({ queryKey: ["performance"] }); toast("ok", `Preset applied: ${p.label}`); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const setMode = useMutation({
    mutationFn: (m: string) => api.putSettings({ prefs: { ai_mode: m } }),
    onSuccess: (d) => { qc.setQueryData(["settings"], d); toast("ok", "AI mode saved"); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const activeProfile = String(prefs.performance_profile ?? "");
  const mode = String(prefs.ai_mode ?? "balanced");
  const current = PRESETS.find((p) => p.profile === activeProfile && p.ai_mode === mode);
  return (
    <div className="panel" data-testid="presets">
      <div className="ph"><h3><Zap size={13} /> Presets</h3>{current ? <Badge kind="accent">{current.label}</Badge> : <Badge>custom</Badge>}</div>
      <div className="pb col">
        <div className="tiles">
          {PRESETS.map((p) => (
            <div key={p.id} className="tile" style={current?.id === p.id ? { borderColor: "var(--accent)" } : undefined}>
              <b>{p.label}</b>
              <div className="s" style={{ minHeight: 42 }}>{p.text}</div>
              <button className="btn sm" data-preset={p.id} disabled={apply.isPending || current?.id === p.id} onClick={() => apply.mutate(p)}>{current?.id === p.id ? "Active" : "Apply"}</button>
            </div>))}
        </div>
        <label className="field" style={{ maxWidth: 360 }}>AI mode
          <select data-key="ai_mode-quick" value={mode} disabled={!s.data || setMode.isPending} onChange={(e) => setMode.mutate(e.target.value)}>
            <option value="fast">Fast: classifier + detector</option><option value="balanced">Balanced: + OCR, faces</option><option value="advanced">Advanced: + caption re-check of ambiguous images</option></select></label>
        <span className="faint">A preset sets the performance profile (workers, memory, batch sizes) and the AI mode together. Fine-tune below; manual changes mark the profile custom.</span>
      </div>
    </div>
  );
}

// ---------------- workflow stages ----------------
const STAGES: { key: keyof WorkflowStages; label: string; help: string; pref: string }[] = [
  { key: "scan", label: "Scan sources", help: "Discover and read new files", pref: "workflow_scan" },
  { key: "dedup", label: "Detect duplicates", help: "Verify and prepare the review queue (never auto-approves)", pref: "workflow_dedup" },
  { key: "classify", label: "Classify", help: "Categories with the local AI model", pref: "workflow_classify" },
  { key: "faces", label: "Faces", help: "Detect and group people", pref: "workflow_faces" },
  { key: "ocr", label: "OCR", help: "Read text in documents and screenshots", pref: "workflow_ocr" },
  { key: "captions", label: "Captions", help: "Short descriptions for search", pref: "workflow_captions" },
  { key: "index", label: "Search index", help: "Keep text search up to date", pref: "workflow_index" },
];

export function WorkflowPanel() {
  const qc = useQueryClient();
  const toast = useToast();
  const q = useQuery({ queryKey: ["workflow"], queryFn: api.workflow, retry: false });
  const missing = q.error instanceof ApiError && q.error.missing;
  const [draft, setDraft] = useState<WorkflowStages | null>(null);
  useEffect(() => { if (q.data) setDraft(q.data.stages); }, [q.data]);
  const put = useMutation({
    mutationFn: (st: WorkflowStages) => api.putWorkflow(st),
    onSuccess: (d) => { qc.setQueryData(["workflow"], d); toast("ok", "Workflow saved"); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const run = useMutation({ mutationFn: () => api.runWorkflow(), onSuccess: (j) => { qc.invalidateQueries({ queryKey: ["jobs"] }); toast("ok", `Workflow job #${j.id} started`); }, onError: (e) => toast("err", errMsg(e)) });
  const toggle = (k: keyof WorkflowStages, v: boolean) => { if (!draft) return; const n = { ...draft, [k]: v }; setDraft(n); put.mutate(n); };
  return (
    <div className="panel" data-testid="workflow">
      <div className="ph"><h3><Workflow size={13} /> Automatic workflow</h3><span className="muted">runs after each scan; never approves duplicates or starts a copy</span><div className="grow" />
        <button className="btn sm" disabled={!draft || run.isPending} onClick={() => run.mutate()} title="Run the enabled stages on all sources now">Run workflow now</button></div>
      <div className="pb">
        {missing ? <div className="notice warn">Workflow stage control is not available on this backend yet; the checkboxes in Resources below still work.</div>
          : q.isError ? <div className="notice err">{errMsg(q.error)}</div>
          : !draft ? <div className="muted">Loading...</div> : (
            <div className="form-grid">
              {STAGES.map((s) => (
                <label key={s.key} className="chk" title={s.help} style={{ alignItems: "start" }}>
                  <input type="checkbox" data-stage={s.key} checked={draft[s.key]} disabled={put.isPending} onChange={(e) => toggle(s.key, e.target.checked)} />
                  <span>{s.label}<br /><span className="faint" style={{ fontSize: 10 }}>{s.help}</span></span></label>))}
            </div>)}
      </div>
    </div>
  );
}
