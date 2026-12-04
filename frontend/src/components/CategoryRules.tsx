import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { thumbUrl, api } from "../api/client";
import type { Category, CategoryRules, EvidenceTier, PreviewSample } from "../api/types";
import { Badge, errMsg, fmtNum, useToast } from "./common";

const lines = (t: string) => t.split("\n").map((x) => x.trim()).filter(Boolean);
const csv = (t: string) => t.split(",").map((x) => x.trim()).filter(Boolean);
type PeopleMode = "any" | "none" | "atleast" | "atmost" | "between";

interface Form {
  description: string; threshold: number; prompts: string; negs: string;
  require: string; prefer: string; exclude: string; avoid: string;
  peopleMode: PeopleMode; pMin: number; pMax: number;
  objRequire: string; objExclude: string;
  ctxMode: "off" | "boost" | "require"; ctxInclude: string; ctxExclude: string;
  sensitivity: "strict" | "balanced" | "loose"; verification: "fast" | "balanced" | "advanced";
}

function fromCategory(c: Category): Form {
  const r = c.rules ?? {};
  const min = r.people?.min ?? null, max = r.people?.max ?? null;
  const peopleMode: PeopleMode = min != null && max != null ? (min === 0 && max === 0 ? "none" : "between") : max === 0 ? "none" : min != null ? "atleast" : max != null ? "atmost" : "any";
  return {
    description: c.description ?? "", threshold: c.threshold, prompts: c.prompts.join("\n"), negs: (c.negative_prompts ?? []).join("\n"),
    require: (r.require ?? []).map((g) => g.join(" | ")).join("\n"), prefer: (r.prefer ?? []).join("\n"), exclude: (r.exclude ?? []).join("\n"), avoid: (r.avoid ?? []).join("\n"),
    peopleMode, pMin: min ?? 1, pMax: max ?? 1,
    objRequire: (r.objects?.require ?? []).join(", "), objExclude: (r.objects?.exclude ?? []).join(", "),
    ctxMode: r.context?.mode ?? "off", ctxInclude: (r.context?.include ?? []).join(", "), ctxExclude: (r.context?.exclude ?? []).join(", "),
    sensitivity: r.sensitivity ?? "balanced", verification: r.verification ?? "balanced",
  };
}

function toRules(f: Form): CategoryRules {
  const people = f.peopleMode === "none" ? { min: null, max: 0 } : f.peopleMode === "atleast" ? { min: f.pMin, max: null }
    : f.peopleMode === "atmost" ? { min: null, max: f.pMax } : f.peopleMode === "between" ? { min: f.pMin, max: f.pMax } : { min: null, max: null };
  return {
    require: lines(f.require).map((l) => l.split("|").map((x) => x.trim()).filter(Boolean)).filter((g) => g.length),
    prefer: lines(f.prefer), exclude: lines(f.exclude), avoid: lines(f.avoid), people,
    objects: { require: csv(f.objRequire), exclude: csv(f.objExclude) },
    context: { mode: f.ctxMode, include: csv(f.ctxInclude), exclude: csv(f.ctxExclude) },
    sensitivity: f.sensitivity, verification: f.verification,
  };
}

const TIERS: { id: EvidenceTier; label: string; kind: "ok" | "info" | "warn" | "err" }[] = [
  { id: "strong", label: "Strong match", kind: "ok" }, { id: "possible", label: "Possible match", kind: "info" },
  { id: "review", label: "Needs review", kind: "warn" }, { id: "rejected", label: "Rejected", kind: "err" },
];
const sigText = (s: NonNullable<PreviewSample["signals"]>[number]) => (typeof s === "string" ? s : `${s.label ?? s.kind ?? "signal"}${s.delta != null ? ` ${s.delta > 0 ? "+" : ""}${s.delta.toFixed(2)}` : ""}`);

function Preview({ c, form, focusTier }: { c: Category; form: Form; focusTier?: EvidenceTier | null }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [shown, setShown] = useState<{ tier: EvidenceTier; s: PreviewSample } | null>(null);
  const pv = useMutation({
    mutationFn: () => api.previewCategory({ category_id: c.id, sample_per_tier: 24, draft: { prompts: lines(form.prompts), negative_prompts: lines(form.negs), rules: toRules(form), threshold: form.threshold } }),
    onError: (e) => toast("err", errMsg(e)),
  });
  const fb = useMutation({
    mutationFn: (a: { id: number; v: "confirm" | "reject" }) => api.categoryFeedback(c.id, a.id, a.v),
    onSuccess: (_, a) => { toast("ok", a.v === "confirm" ? "Marked as a good example. Preview again to see the effect." : "Marked as a bad example. Preview again to see the effect."); qc.invalidateQueries({ queryKey: ["categories"] }); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const d = pv.data;
  const autoRan = useRef(false);
  useEffect(() => {
    // Deep link from the review queue: show the review-tier samples straight away.
    if (focusTier && !autoRan.current) { autoRan.current = true; pv.mutate(); }
  }, [focusTier]); // eslint-disable-line react-hooks/exhaustive-deps
  const tiers = focusTier ? [...TIERS.filter((t) => t.id === focusTier), ...TIERS.filter((t) => t.id !== focusTier)] : TIERS;
  return (
    <div className="col" style={{ gap: 8 }}>
      <div className="row"><button className="btn" disabled={pv.isPending} onClick={() => pv.mutate()}>{pv.isPending ? "Previewing..." : "Preview"}</button>
        <span className="faint">Uses stored analysis only. Nothing is changed until you save and apply.</span></div>
      {d && (
        <div className="col" style={{ gap: 8 }} data-testid="category-preview">
          <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
            {TIERS.map((t) => <span key={t.id}><Badge kind={t.kind}>{t.label}</Badge> <b>{fmtNum(d.counts?.[t.id] ?? 0)}</b></span>)}
            <span className="muted">Assigned images: {fmtNum(d.before?.assigned)} now, {fmtNum(d.after?.assigned)} after applying</span>
          </div>
          {tiers.map((t) => {
            const list = d.samples?.[t.id] ?? [];
            if (!list.length) return null;
            return (
              <div key={t.id} data-tier={t.id} style={focusTier === t.id ? { outline: "1px solid var(--warn)", padding: 4 } : undefined}>
                <div className="muted">{t.label} (sample)</div>
                <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
                  {list.map((s) => (
                    <img key={s.content_id} src={thumbUrl(s.content_id)} alt="" loading="lazy" title={`Score ${s.score.toFixed(2)}`}
                      style={{ width: 64, height: 64, objectFit: "cover", cursor: "pointer", outline: shown?.s.content_id === s.content_id ? "2px solid var(--accent)" : undefined }}
                      onClick={() => setShown({ tier: t.id, s })} />))}
                </div>
              </div>);
          })}
          {shown && (
            <div className="notice col" style={{ gap: 4 }}>
              <div className="row" style={{ gap: 8 }}>
                <img src={thumbUrl(shown.s.content_id)} alt="" style={{ width: 96, height: 96, objectFit: "cover" }} />
                <div className="col" style={{ gap: 2 }}>
                  <div><b>#{shown.s.content_id}</b> <Badge kind={TIERS.find((t) => t.id === shown.tier)?.kind}>{shown.tier}</Badge> score {shown.s.score.toFixed(2)}</div>
                  {(shown.s.hard_reasons ?? []).length > 0 && <div className="err">Hard reasons: {(shown.s.hard_reasons ?? []).join("; ")}</div>}
                  {(shown.s.signals ?? []).length > 0 && <div className="faint">Signals: {(shown.s.signals ?? []).map(sigText).join("; ")}</div>}
                  <div className="row">
                    <button className="btn sm" disabled={fb.isPending} onClick={() => fb.mutate({ id: shown.s.content_id, v: "confirm" })}>Yes, this belongs</button>
                    <button className="btn sm" disabled={fb.isPending} onClick={() => fb.mutate({ id: shown.s.content_id, v: "reject" })}>No, this does not belong</button>
                    <Link className="btn sm" to={`/library?content=${shown.s.content_id}`}>Open image</Link>
                  </div>
                </div>
              </div>
            </div>)}
        </div>)}
    </div>
  );
}

function Conflicts({ c, focus }: { c: Category; focus?: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const q = useQuery({ queryKey: ["category-conflicts", c.id], queryFn: () => api.categoryConflicts(c.id), retry: false });
  useEffect(() => { if (focus && q.data?.length) ref.current?.scrollIntoView({ block: "center" }); }, [focus, q.data]);
  if (q.isError || !q.data) return null;
  if (q.data.length === 0) return focus ? <div className="notice">No manual choices currently break this category's rules.</div> : null;
  return (
    <div ref={ref} className="notice warn col" style={{ gap: 4 }} data-testid="category-conflicts">
      <b>{fmtNum(q.data.length)} images you assigned by hand break this category's rules</b>
      <div className="faint">They stay assigned (manual decisions are never changed). Open an image to review it.</div>
      <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
        {q.data.slice(0, 60).map((x) => (
          <Link key={x.content_id} to={`/library?content=${x.content_id}`} title={(x.hard_reasons ?? []).join("; ")}>
            <img src={thumbUrl(x.content_id)} alt="" loading="lazy" style={{ width: 64, height: 64, objectFit: "cover" }} />
          </Link>))}
      </div>
    </div>
  );
}

const Area = ({ label, v, set, rows = 2, ph }: { label: string; v: string; set: (s: string) => void; rows?: number; ph?: string }) => (
  <label className="field">{label}<textarea rows={rows} value={v} placeholder={ph} onChange={(e) => set(e.target.value)} /></label>
);

/** Rules editor + preview + save-and-apply for one category. */
export default function CategoryRulesEditor({ c, onClose, view }: { c: Category; onClose: () => void; view?: "review" | "conflicts" | null }) {
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => { if (view) root.current?.scrollIntoView({ block: "start" }); }, [view]);
  const qc = useQueryClient();
  const toast = useToast();
  const [f, setF] = useState<Form>(() => fromCategory(c));
  const up = <K extends keyof Form>(k: K) => (v: Form[K]) => setF((x) => ({ ...x, [k]: v }));
  const custom = c.kind === "custom";
  const body = useMemo(() => ({ prompts: lines(f.prompts), negative_prompts: lines(f.negs), threshold: f.threshold, description: f.description, rules: toRules(f) }), [f]);
  const saveApply = useMutation({
    mutationFn: async () => { await api.patchCategory(c.id, body); return api.applyCategory(c.id); },
    onSuccess: (j) => { toast("ok", `Saved. Applying "${c.name}" (job #${j.id})`); qc.invalidateQueries({ queryKey: ["categories"] }); qc.invalidateQueries({ queryKey: ["jobs"] }); onClose(); },
    onError: (e) => { toast("err", errMsg(e)); qc.invalidateQueries({ queryKey: ["categories"] }); },
  });
  const clear = useMutation({
    mutationFn: async () => { await api.patchCategory(c.id, { clear_rules: true }); return api.applyCategory(c.id); },
    onSuccess: (j) => { toast("ok", `Rules removed. Applying "${c.name}" with prompts only (job #${j.id})`); qc.invalidateQueries({ queryKey: ["categories"] }); qc.invalidateQueries({ queryKey: ["jobs"] }); onClose(); },
    onError: (e) => { toast("err", errMsg(e)); qc.invalidateQueries({ queryKey: ["categories"] }); },
  });
  const num = (v: number, set: (n: number) => void) => <input type="number" min={0} max={20} style={{ width: 60 }} value={v} onChange={(e) => set(Math.max(0, Number(e.target.value)))} />;
  return (
    <div ref={root} className="col" style={{ gap: 10 }} data-testid="rules-editor">
      {(c.counts?.stale ?? 0) > 0 && <div className="notice warn">{fmtNum(c.counts?.stale)} images have out-of-date results for this category. Save &amp; apply to refresh them.</div>}
      {!custom && <div className="notice">Built-in categories keep their tuned scoring; you can still add rules on top, but results are best checked with Preview.</div>}
      <label className="field">Description<input value={f.description} onChange={(e) => up("description")(e.target.value)} placeholder="What belongs in this category, in plain words" /></label>
      <div className="grid2">
        <Area label="Must show (all groups needed; separate alternatives with |)" v={f.require} set={up("require")} rows={3} ph={"one group per line, e.g.\nan ice dyed shirt | an ice dyed garment\nclothing laid flat or on a hanger"} />
        <Area label="Nice to have (raises the score)" v={f.prefer} set={up("prefer")} rows={3} ph="one per line" />
        <Area label="Never show (rejects the image)" v={f.exclude} set={up("exclude")} rows={3} ph="e.g. a person wearing clothes" />
        <Area label="Prefer to avoid (lowers the score)" v={f.avoid} set={up("avoid")} rows={3} ph="e.g. a plain solid color shirt" />
        <Area label="Extra descriptions (matching prompts)" v={f.prompts} set={up("prompts")} rows={2} />
        <Area label="Extra negative prompts" v={f.negs} set={up("negs")} rows={2} />
      </div>
      <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
        <label className="field">People in image
          <span className="row">
            <select value={f.peopleMode} onChange={(e) => up("peopleMode")(e.target.value as PeopleMode)}>
              <option value="any">any number</option><option value="none">none</option><option value="atleast">at least</option><option value="atmost">at most</option><option value="between">between</option></select>
            {(f.peopleMode === "atleast" || f.peopleMode === "between") && num(f.pMin, up("pMin"))}
            {f.peopleMode === "between" && <span className="muted">and</span>}
            {(f.peopleMode === "atmost" || f.peopleMode === "between") && num(f.pMax, up("pMax"))}
          </span></label>
        <label className="field">Objects that must be present (comma separated)<input value={f.objRequire} onChange={(e) => up("objRequire")(e.target.value)} placeholder="e.g. dog, car" /></label>
        <label className="field">Objects that must not be present<input value={f.objExclude} onChange={(e) => up("objExclude")(e.target.value)} placeholder="e.g. person, dog" /></label>
      </div>
      <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
        <label className="field">Folder / file name hints
          <select value={f.ctxMode} onChange={(e) => up("ctxMode")(e.target.value as Form["ctxMode"])}>
            <option value="off">ignore</option><option value="boost">boost when matched</option><option value="require">require a match</option></select></label>
        {f.ctxMode !== "off" && <>
          <label className="field">Include keywords<input value={f.ctxInclude} onChange={(e) => up("ctxInclude")(e.target.value)} placeholder="comma separated" /></label>
          <label className="field">Exclude keywords<input value={f.ctxExclude} onChange={(e) => up("ctxExclude")(e.target.value)} placeholder="comma separated" /></label></>}
        <label className="field">Sensitivity
          <select value={f.sensitivity} onChange={(e) => up("sensitivity")(e.target.value as Form["sensitivity"])}><option value="strict">strict</option><option value="balanced">balanced</option><option value="loose">loose</option></select></label>
        <label className="field">Double-check unsure images
          <select value={f.verification} onChange={(e) => up("verification")(e.target.value as Form["verification"])}><option value="fast">fast (no re-check)</option><option value="balanced">balanced</option><option value="advanced">advanced (detailed model)</option></select></label>
        <label className="field">Similarity threshold
          <span className="row"><input type="range" min={0} max={1} step={0.01} value={f.threshold} onChange={(e) => up("threshold")(Number(e.target.value))} /><span className="mono">{f.threshold.toFixed(2)}</span></span></label>
      </div>
      <Preview c={c} form={f} focusTier={view === "review" ? "review" : null} />
      <Conflicts c={c} focus={view === "conflicts"} />
      <div className="row">
        <button className="btn primary" disabled={saveApply.isPending} onClick={() => saveApply.mutate()}>Save &amp; apply this category</button>
        {c.rules && <button className="btn" disabled={clear.isPending} onClick={() => confirm(`Remove all rules from "${c.name}" and score it from prompts only?`) && clear.mutate()}>Remove rules (prompts only)</button>}
        <button className="btn" onClick={onClose}>Close</button>
        <span className="faint">Applying only touches this category and uses stored analysis.</span>
      </div>
    </div>
  );
}
