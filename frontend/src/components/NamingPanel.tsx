import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Pencil, RotateCcw, Sparkles, Wand2 } from "lucide-react";
import { api } from "../api/client";
import type { Export, NameSource, NamingItem, NamingOptions, NamingSummary } from "../api/types";
import { Badge, ConfirmDialog, Q, errMsg, fmtNum, isActiveJob, useToast } from "./common";
import { JobProgress } from "./jobs";

export const DEFAULT_NAMING: NamingOptions = {
  enabled: false, mode: "fast", template: "date_description", custom_template: "{date} {category} {description}",
  separator: "-", case: "lower", max_length: 80, max_words: 6, sequence: "collisions", collision_suffix: "number",
  keep_original_name: false,
};

const TEMPLATES: { v: NamingOptions["template"]; label: string; t: string }[] = [
  { v: "original", label: "Original filename", t: "{original_name}" },
  { v: "description", label: "AI description", t: "{description}" },
  { v: "date_description", label: "Capture date + description", t: "{date} {description}" },
  { v: "category_description", label: "Category + description", t: "{category} {description}" },
  { v: "date_category_description", label: "Date + category + description", t: "{date} {category} {description}" },
  { v: "person_description", label: "Person + description (named people only)", t: "{person} {description}" },
  { v: "custom", label: "Custom template", t: "" },
];
const FIELDS = "{date} {year} {month} {category} {description} {person} {original_name} {sequence} {short_hash} {text} {garment_type}";
const SAMPLE: Record<string, string> = {
  date: "2023-07-14", year: "2023", month: "07", category: "Travel", description: "dog playing on beach",
  person: "Alex", original_name: "IMG_0042", sequence: "001", short_hash: "1a2b3c4d", text: "",
};
const SOURCE_KIND: Record<NameSource, "ok" | "warn" | "info" | "accent" | undefined> = {
  generated: "ok", manual: "accent", fallback: "warn", pending: "info", original: undefined,
};
const SOURCE_LABEL: Record<NameSource, string> = {
  generated: "AI", manual: "manual", fallback: "fallback", pending: "not generated", original: "original",
};

/** Client-side example with sample values (the server renders the real names). */
function example(o: NamingOptions): string {
  let t = o.template === "custom" ? (o.custom_template ?? "") : TEMPLATES.find((x) => x.v === o.template)!.t;
  if (o.keep_original_name && !t.includes("{original_name}")) t += " {original_name}";
  if (o.sequence === "always" && !t.includes("{sequence}")) t += " {sequence}";
  const cased = (s: string) => {
    const w = s.split(/\s+/).filter(Boolean);
    if (o.case === "lower") return w.map((x) => x.toLowerCase());
    if (o.case === "title") return w.map((x) => x[0].toUpperCase() + x.slice(1).toLowerCase());
    if (o.case === "sentence") return w.map((x, i) => (i ? x.toLowerCase() : x[0].toUpperCase() + x.slice(1).toLowerCase()));
    return w;
  };
  // Same rule as the server: separator runs in the template become the separator; empty fields collapse.
  const pieces: (string | null)[] = [];
  const literal = (text: string) => text.split(/[\s_-]+/).forEach((chunk, i) => { if (i) pieces.push(null); if (chunk) pieces.push(chunk); });
  let pos = 0;
  for (const m of t.matchAll(/\{(\w+)\}/g)) {
    literal(t.slice(pos, m.index));
    const f = m[1], v = SAMPLE[f] ?? "";
    const val = ["category", "description", "person", "text"].includes(f) ? cased(v).join(o.separator) : v;
    if (val) pieces.push(val);
    pos = (m.index ?? 0) + m[0].length;
  }
  literal(t.slice(pos));
  let out = "", pending = false;
  for (const p of pieces) {
    if (p === null) { pending = out.length > 0; continue; }
    if (pending) { out += o.separator; pending = false; }
    out += p;
  }
  return (out || "IMG_0042").slice(0, o.max_length) + ".jpg";
}

export function NamingOptionsForm({ value, onChange, disabled }: { value: NamingOptions; onChange: (o: NamingOptions) => void; disabled?: boolean }) {
  const set = <K extends keyof NamingOptions>(k: K, v: NamingOptions[K]) => onChange({ ...value, [k]: v });
  return (
    <div className="col" style={{ gap: 8 }}>
      <label className="chk"><input type="checkbox" disabled={disabled} checked={value.enabled} onChange={(e) => set("enabled", e.target.checked)} />
        <b>Enable AI filename generation</b> <span className="faint">(destination copies only; originals are never renamed)</span></label>
      {value.enabled && (
        <>
          <div className="form-grid">
            <label className="field">Naming mode
              <select disabled={disabled} value={value.mode} onChange={(e) => set("mode", e.target.value as NamingOptions["mode"])}>
                <option value="fast">Fast: categories, metadata and detected concepts</option>
                <option value="detailed">Detailed: local Florence-2 captions (+ text in documents)</option>
              </select></label>
            <label className="field">Filename template
              <select disabled={disabled} value={value.template} onChange={(e) => set("template", e.target.value as NamingOptions["template"])}>
                {TEMPLATES.map((t) => <option key={t.v} value={t.v}>{t.label}</option>)}
              </select></label>
            {value.template === "custom" && (
              <label className="field">Custom template
                <input disabled={disabled} value={value.custom_template ?? ""} maxLength={200} onChange={(e) => set("custom_template", e.target.value)} /></label>)}
            <label className="field">Separator
              <select disabled={disabled} value={value.separator} onChange={(e) => set("separator", e.target.value as NamingOptions["separator"])}>
                <option value="-">Hyphen (a-b)</option><option value="_">Underscore (a_b)</option><option value=" ">Space (a b)</option>
              </select></label>
            <label className="field">Capitalization
              <select disabled={disabled} value={value.case} onChange={(e) => set("case", e.target.value as NamingOptions["case"])}>
                <option value="lower">lowercase</option><option value="title">Title Case</option><option value="sentence">Sentence case</option><option value="keep">As generated</option>
              </select></label>
            <label className="field">Max filename length: {value.max_length}
              <input type="range" disabled={disabled} min={16} max={200} step={1} value={value.max_length} onChange={(e) => set("max_length", Number(e.target.value))} /></label>
            <label className="field">Description words: {value.max_words}
              <input type="range" disabled={disabled} min={1} max={16} step={1} value={value.max_words} onChange={(e) => set("max_words", Number(e.target.value))} /></label>
            <label className="field">Sequence numbers
              <select disabled={disabled} value={value.sequence} onChange={(e) => set("sequence", e.target.value as NamingOptions["sequence"])}>
                <option value="collisions">Only when names collide</option><option value="always">Always append a sequence number</option>
              </select></label>
            <label className="field">Collision suffix
              <select disabled={disabled} value={value.collision_suffix} onChange={(e) => set("collision_suffix", e.target.value as NamingOptions["collision_suffix"])}>
                <option value="number">Number (-1, -2)</option><option value="hash">Short content hash</option>
              </select></label>
          </div>
          <label className="chk"><input type="checkbox" disabled={disabled} checked={value.keep_original_name} onChange={(e) => set("keep_original_name", e.target.checked)} /> Preserve the original filename in the new name</label>
          {value.template === "custom" && <div className="faint">Fields: {FIELDS}. Separators between fields become the chosen separator; empty fields are dropped. Folders come from the layout.</div>}
          <div className="muted">Example: <span className="mono">{example(value)}</span> <span className="faint">(the original extension is always kept)</span></div>
        </>)}
    </div>
  );
}

function ItemRow({ it, exportId, editable, selected, onSelect }: { it: NamingItem; exportId: number; editable: boolean; selected: boolean; onSelect: (v: boolean) => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const ext = it.original_name.includes(".") ? it.original_name.slice(it.original_name.lastIndexOf(".")) : "";
  const stemOf = (n: string) => (ext && n.toLowerCase().endsWith(ext.toLowerCase()) ? n.slice(0, -ext.length) : n);
  const [edit, setEdit] = useState<string | null>(null);
  const m = useMutation({
    mutationFn: (b: { mode: "auto" | "manual" | "original"; name?: string | null }) => api.patchNamingItem(exportId, it.id, b),
    onSuccess: () => { setEdit(null); for (const k of ["namingitems", "naming", "export"]) qc.invalidateQueries({ queryKey: [k] }); },
    onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <tr>
      <td><input type="checkbox" checked={selected} disabled={!editable} onChange={(e) => onSelect(e.target.checked)} /></td>
      <td className="pathcell" title={it.src_path}>{it.original_name}</td>
      <td>
        {edit === null ? (
          <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
            <span className="pathcell" style={{ fontWeight: 600 }}>{it.dest_name}</span>
            {it.collision && <Badge kind="warn" title={`Wanted ${it.desired_name}; another planned copy or an existing file already uses that name, so a suffix was added. Nothing is overwritten.`}><AlertTriangle size={10} /> collision</Badge>}
          </div>
        ) : (
          <div className="row" style={{ gap: 4 }}>
            <input className="grow" autoFocus value={edit} onChange={(e) => setEdit(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") m.mutate({ mode: "manual", name: edit }); if (e.key === "Escape") setEdit(null); }} />
            <span className="mono faint">{ext}</span>
            <button className="btn sm" disabled={m.isPending || !edit.trim()} onClick={() => m.mutate({ mode: "manual", name: edit })}>Save</button>
            <button className="btn sm" onClick={() => setEdit(null)}>Cancel</button>
          </div>)}
      </td>
      <td className="pathcell faint">{it.dest_folder}</td>
      <td><Badge kind={SOURCE_KIND[it.name_source]}>{SOURCE_LABEL[it.name_source]}</Badge></td>
      <td className="muted" title={it.ocr_text ? `Recognised text: ${it.ocr_text}` : undefined}>{it.description ?? ""}</td>
      <td style={{ whiteSpace: "nowrap" }}>
        {editable && edit === null && <>
          <button className="btn sm" title="Edit this filename" onClick={() => setEdit(stemOf(it.dest_name))}><Pencil size={10} /></button>
          {it.name_mode !== "original" && <button className="btn sm" title="Use the original filename for this copy" disabled={m.isPending} onClick={() => m.mutate({ mode: "original" })}>Original</button>}
          {it.name_mode !== "auto" && <button className="btn sm" title="Back to the generated name" disabled={m.isPending} onClick={() => m.mutate({ mode: "auto" })}>Auto</button>}
        </>}
      </td>
    </tr>
  );
}

const FILTERS = ["all", "collisions", "generated", "manual", "fallback", "pending", "original"];

/** Intelligent file naming for one plan: options, generation job, side-by-side preview and edits. */
export default function NamingPanel({ ex }: { ex: Export }) {
  const qc = useQueryClient();
  const toast = useToast();
  const summary = useQuery({
    queryKey: ["naming", ex.id], queryFn: () => api.naming(ex.id), retry: false,
    refetchInterval: (q) => (q.state.data?.job_id ? 1000 : false),
  });
  const s: NamingSummary | undefined = summary.data;
  const [opts, setOpts] = useState<NamingOptions | null>(null);
  useEffect(() => { if (s && opts === null) setOpts({ ...DEFAULT_NAMING, ...s.naming }); }, [s, opts]);
  const [filter, setFilter] = useState("all");
  const [off, setOff] = useState(0);
  const [sel, setSel] = useState<Set<number>>(new Set());
  const [restore, setRestore] = useState(false);
  const running = !!s?.job_id;
  const items = useQuery({
    queryKey: ["namingitems", ex.id, filter, off], queryFn: () => api.namingItems(ex.id, filter, off, 100), retry: false,
    refetchInterval: running ? 2000 : false,
  });
  const jobId = s?.job_id ?? s?.stats?.job_id ?? null;
  const job = useQuery({ queryKey: ["job", jobId], queryFn: () => api.job(jobId!), enabled: jobId != null, retry: false,
    refetchInterval: (q) => (q.state.data && !isActiveJob(q.state.data.state) ? false : 1000) });
  const refresh = () => { for (const k of ["naming", "namingitems", "export"]) qc.invalidateQueries({ queryKey: [k] }); };
  useEffect(() => { if (job.data && !isActiveJob(job.data.state)) refresh(); }, [job.data?.state]); // eslint-disable-line react-hooks/exhaustive-deps

  const apply = useMutation({ mutationFn: (o: NamingOptions) => api.putNaming(ex.id, o),
    onSuccess: (r) => { setOpts({ ...DEFAULT_NAMING, ...r.naming }); refresh(); toast("ok", "Filename options applied"); }, onError: (e) => toast("err", errMsg(e)) });
  const gen = useMutation({
    mutationFn: async (b: { force?: boolean; item_ids?: number[] | null }) => {
      if (opts && JSON.stringify(opts) !== JSON.stringify({ ...DEFAULT_NAMING, ...s?.naming })) await api.putNaming(ex.id, opts);
      return api.generateNames(ex.id, b);
    },
    onSuccess: (j) => { toast("ok", `Filename generation job #${j.id} started`); setSel(new Set()); refresh(); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const rest = useMutation({ mutationFn: () => api.restoreNames(ex.id),
    onSuccess: (r) => { setOpts({ ...DEFAULT_NAMING, ...r.naming }); setRestore(false); refresh(); toast("ok", "Original filenames restored"); },
    onError: (e) => toast("err", errMsg(e)) });

  if (!s || !opts) return <div className="panel"><div className="ph"><h3>Intelligent file naming</h3></div><div className="pb"><Q q={summary}>{() => null}</Q></div></div>;
  const editable = s.editable && !running;
  const dirty = JSON.stringify(opts) !== JSON.stringify({ ...DEFAULT_NAMING, ...s.naming });
  const st = s.stats;
  return (
    <div className="panel">
      <div className="ph"><h3><Sparkles size={13} /> Intelligent file naming</h3>
        {s.naming.enabled ? <Badge kind="accent">{s.naming.mode}</Badge> : <Badge>off: original filenames</Badge>}
        {!s.editable && <Badge kind="info">locked: copy started</Badge>}
        <div className="grow" />
      </div>
      <div className="pb col">
        <NamingOptionsForm value={opts} onChange={setOpts} disabled={!editable} />
        <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
          <button className="btn" disabled={!editable || !dirty || apply.isPending} onClick={() => apply.mutate(opts)}>Apply options</button>
          <button className="btn primary" disabled={!editable || !opts.enabled || gen.isPending} onClick={() => gen.mutate({})}><Wand2 size={12} /> Generate filename previews</button>
          <button className="btn" disabled={!editable || !opts.enabled || gen.isPending} title="Ignore cached captions and describe every image again (manual names are kept)" onClick={() => gen.mutate({ force: true })}>Regenerate all</button>
          <button className="btn" disabled={!editable || !opts.enabled || sel.size === 0 || gen.isPending} onClick={() => gen.mutate({ force: true, item_ids: [...sel] })}>Regenerate selected ({sel.size})</button>
          <button className="btn" disabled={!editable || rest.isPending} onClick={() => setRestore(true)}><RotateCcw size={12} /> Restore original filenames</button>
        </div>
        <div className="faint">Only the unique images this plan will copy are described (omitted duplicate copies are skipped). Descriptions are cached per image and reused. Dates come only from capture metadata, and person names only from people you named. Names, brands, places and numbers the image text does not show are removed from captions.</div>

        {job.data && isActiveJob(job.data.state) && <JobProgress job={job.data} />}
        {st && st.state && (
          <div className="tiles">
            <div className="tile"><div className="l">Images described</div><div className="v">{fmtNum(st.images)}</div><div className="s">{st.state}{st.seconds != null ? ` in ${st.seconds}s` : ""}</div></div>
            <div className="tile"><div className="l">Generated / cached</div><div className="v">{fmtNum(st.generated ?? 0)} / {fmtNum(st.cached ?? 0)}</div><div className="s">{st.images_per_second ? `${st.images_per_second} images/s` : st.mode === "fast" ? "no image model needed" : ""}</div></div>
            <div className="tile"><div className="l">AI failures</div><div className={`v ${st.failed ? "warn" : ""}`}>{fmtNum(st.failed ?? 0)}</div><div className="s">fallback names used</div></div>
            <div className="tile"><div className="l">Model</div><div className="v" style={{ fontSize: 12 }}>{st.mode === "detailed" ? "Florence-2 base" : st.concepts ? "SigLIP 2 concepts" : "categories only"}</div><div className="s">{st.device ? `${st.device}${st.fp16 ? " fp16" : ""}${st.batch_size ? `, batch ${st.batch_size}` : ""}` : ""}{st.ocr ? `, OCR on ${st.ocr}` : ""}</div></div>
          </div>)}
        {st?.model_error && <div className="notice warn">{st.model_error}</div>}

        <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
          <Badge kind="ok">{fmtNum(s.generated)} AI-named</Badge>
          {s.manual > 0 && <Badge kind="accent">{fmtNum(s.manual)} manual</Badge>}
          {s.fallback > 0 && <Badge kind="warn" title="Generation failed or found nothing supported to say; the original name (or the fast description) is used">{fmtNum(s.fallback)} fallback</Badge>}
          {s.pending > 0 && <Badge kind="info">{fmtNum(s.pending)} not generated yet</Badge>}
          <Badge>{fmtNum(s.original)} original names</Badge>
          {s.collisions > 0 && <Badge kind="warn"><AlertTriangle size={10} /> {fmtNum(s.collisions)} name collisions resolved with suffixes</Badge>}
        </div>

        <div className="row" style={{ gap: 6 }}>
          <select value={filter} onChange={(e) => { setFilter(e.target.value); setOff(0); }}>{FILTERS.map((f) => <option key={f} value={f}>{f}</option>)}</select>
          {items.data && <span className="muted">{fmtNum(items.data.total)} files</span>}
          <div className="grow" />
          <button className="btn sm" disabled={off === 0} onClick={() => setOff(Math.max(0, off - 100))}>Prev</button>
          <button className="btn sm" disabled={!items.data || off + 100 >= items.data.total} onClick={() => setOff(off + 100)}>Next</button>
        </div>
        <Q q={items} empty={(d) => d.items.length === 0}>{(d) => (
          <div style={{ maxHeight: 420, overflow: "auto", border: "1px solid var(--line)" }}>
            <table className="t">
              <thead><tr>
                <th><input type="checkbox" disabled={!editable} checked={d.items.length > 0 && d.items.every((i) => sel.has(i.id))} onChange={(e) => { const n = new Set(sel); d.items.forEach((i) => (e.target.checked ? n.add(i.id) : n.delete(i.id))); setSel(n); }} /></th>
                <th>Original filename</th><th>Proposed filename</th><th>Destination folder</th><th>Source</th><th>Description</th><th />
              </tr></thead>
              <tbody>{d.items.map((it) => <ItemRow key={it.id} it={it} exportId={ex.id} editable={editable} selected={sel.has(it.id)} onSelect={(v) => { const n = new Set(sel); v ? n.add(it.id) : n.delete(it.id); setSel(n); }} />)}</tbody>
            </table>
          </div>)}
        </Q>
      </div>
      {restore && (
        <ConfirmDialog title="Restore original filenames?" confirmLabel="Restore originals" onConfirm={() => rest.mutate()} onClose={() => setRestore(false)}>
          AI naming is turned off for this plan and manual filename edits are discarded. Every copy keeps its original filename. Cached descriptions are kept for later.
        </ConfirmDialog>)}
    </div>
  );
}

/** Complete destination paths for the confirmation dialog. */
export function DestinationSample({ exportId }: { exportId: number }) {
  const q = useQuery({ queryKey: ["namingitems", exportId, "all", 0, "sample"], queryFn: () => api.namingItems(exportId, "all", 0, 8), retry: false });
  const s = useQuery({ queryKey: ["naming", exportId], queryFn: () => api.naming(exportId), retry: false });
  if (!q.data) return null;
  return (
    <div className="col" style={{ gap: 4 }}>
      {s.data && s.data.naming.enabled && <div className="muted">Filenames: {fmtNum(s.data.generated)} AI-named, {fmtNum(s.data.manual)} manual, {fmtNum(s.data.fallback + s.data.original + s.data.pending)} original or fallback{s.data.collisions ? `, ${fmtNum(s.data.collisions)} collisions suffixed` : ""}.</div>}
      <div className="muted">First {fmtNum(q.data.items.length)} of {fmtNum(q.data.total)} destination files:</div>
      <div style={{ maxHeight: 180, overflow: "auto", border: "1px solid var(--line)", padding: 4 }}>
        {q.data.items.map((i) => <div key={i.id} className="pathcell" title={`from ${i.src_path}`}>{i.dest_path}</div>)}
      </div>
    </div>
  );
}
