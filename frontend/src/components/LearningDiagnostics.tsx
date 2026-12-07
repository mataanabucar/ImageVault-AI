import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { ApiError } from "../api/client";
import { diagnosticsApi, type CorrectionSuggestion, type LearningDiagnostics as Diag, type Taxonomy } from "../api/calibration";
import { Badge, NotReady, errMsg, fmtNum, useToast } from "./common";

const DIAG_KEY = ["learning-diagnostics"];
const SUGG_KEY = ["correction-suggestions"];
const thumb = (id: number) => `/api/thumbs/${id}`;
const humanise = (key: string) => key.replace(/[_-]+/g, " ").replace(/^./, (s) => s.toUpperCase());
const KIND_TEXT: Record<string, string> = {
  person_mask: "Possible mask vs person conflict", review: "Possible needs-review mismatch", different_destination: "Different destination",
};

function Thumb({ id, size = 56 }: { id: number; size?: number }) {
  return <img src={thumb(id)} alt={`Image ${id}`} loading="lazy" style={{ width: size, height: size, objectFit: "cover", display: "block", flexShrink: 0 }} />;
}

function Tile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="panel" style={{ padding: "6px 12px", minWidth: 130 }} title={hint}>
      <div className="muted">{label}</div>
      <b style={{ fontSize: 20 }}>{value}</b>
    </div>
  );
}

function Suggestions({ names }: { names: (k: string | null | undefined) => string }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [minSim, setMinSim] = useState(0.9);
  const [gone, setGone] = useState<Set<number>>(new Set());
  const q = useQuery({ queryKey: [...SUGG_KEY, minSim], queryFn: () => diagnosticsApi.suggestions(minSim, 100), retry: false });
  const act = useMutation({
    mutationFn: ({ s, approve }: { s: CorrectionSuggestion; approve: boolean }) =>
      diagnosticsApi.act(s.content_id, approve ? { action: "approve", node: s.suggested } : { action: "dismiss" }),
    onSuccess: (_, { s, approve }) => {
      setGone((prev) => new Set([...prev, s.content_id]));
      toast("ok", approve ? "Correction approved and saved as a manual decision" : "Suggestion dismissed");
      if (approve) for (const k of [["calibration-items"], DIAG_KEY]) void qc.invalidateQueries({ queryKey: k });
    },
    onError: (e) => toast("err", errMsg(e)),
  });
  const rows = (q.data?.items ?? []).filter((s) => !gone.has(s.content_id));
  return (
    <section className="panel" data-testid="ld-suggestions">
      <div className="ph">
        <b>Suggested corrections (experimental, need approval)</b>
        <span style={{ flex: 1 }} />
        <label className="row" style={{ gap: 4 }}>Minimum similarity
          <select value={minSim} onChange={(e) => { setMinSim(Number(e.target.value)); setGone(new Set()); }}>
            <option value={0.85}>0.85</option><option value={0.9}>0.90</option><option value={0.95}>0.95</option>
          </select></label>
      </div>
      <div className="pb col">
        {q.isLoading && <span className="muted">Loading...</span>}
        {q.isError && (q.error instanceof ApiError && q.error.status === 409
          ? <div className="notice">Evaluate first: run Re-evaluate before suggestions can be computed.</div> : <NotReady error={q.error} />)}
        {q.data && <div className="notice">{q.data.note}</div>}
        {q.data && <span className="muted">{fmtNum(rows.length)} shown of {fmtNum(q.data.total)}</span>}
        {q.data && !rows.length && <span className="muted">No suggestions at this similarity.</span>}
        {rows.map((s) => (
          <div key={s.content_id} className="row" style={{ alignItems: "flex-start", flexWrap: "wrap", borderTop: "1px solid var(--line)", paddingTop: 6 }}>
            <div className="col" style={{ alignItems: "center" }}>
              <img src={s.thumb_url} alt={`Image ${s.content_id}`} loading="lazy" style={{ width: 96, height: 96, objectFit: "cover" }} />
              <span className="muted">#{s.content_id}</span>
            </div>
            <div className="col" style={{ alignItems: "center" }}>
              <img src={s.reference_thumb_url} alt={`Reference ${s.reference}`} loading="lazy" style={{ width: 96, height: 96, objectFit: "cover" }} />
              <span className="muted">Reference #{s.reference}</span>
            </div>
            <div className="col grow" style={{ minWidth: 220, overflowWrap: "anywhere" }}>
              <div><Badge kind={s.kind === "person_mask" ? "warn" : "info"}>{KIND_TEXT[s.kind] ?? humanise(s.kind)}</Badge>{" "}
                <span className="muted">{(100 * s.similarity).toFixed(1)}% similar to the reference</span></div>
              <div><span className="muted">Current:</span> {s.current ?? "-"}{s.current_reason ? <span className="muted"> ({s.current_reason})</span> : null}</div>
              <div><span className="muted">Suggested:</span> <b>{names(s.suggested)}</b>{s.suggested_broad ? <span className="muted"> (broad: {names(s.suggested_broad)})</span> : null}</div>
              {s.reference_note && <div className="muted">Reference note: {s.reference_note}</div>}
              <div className="row" style={{ gap: 4 }}>
                <button className="btn sm primary" disabled={act.isPending} onClick={() => act.mutate({ s, approve: true })}>Approve</button>
                <button className="btn sm" disabled={act.isPending} onClick={() => act.mutate({ s, approve: false })}>Dismiss</button>
              </div>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export default function LearningDiagnostics({ taxonomy }: { taxonomy?: Taxonomy }) {
  const toast = useToast();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: DIAG_KEY, queryFn: diagnosticsApi.get, retry: false });
  const freeze = useMutation({
    mutationFn: diagnosticsApi.freeze,
    onSuccess: () => { toast("ok", "Configuration frozen"); void qc.invalidateQueries({ queryKey: DIAG_KEY }); },
    onError: (e) => toast("err", e instanceof ApiError && e.status === 409 ? "Re-evaluate first" : errMsg(e)),
  });
  const names = (k: string | null | undefined) => (k ? taxonomy?.nodes.find((n) => n.key === k)?.name ?? (k === "review" ? "Needs category review" : k) : "-");
  if (q.isLoading) return <div className="empty" data-testid="learning-diagnostics">Loading...</div>;
  if (q.isError || !q.data) return <div style={{ padding: 12 }} data-testid="learning-diagnostics"><NotReady error={q.error} /></div>;
  const d: Diag = q.data;
  const r = d.references;
  const ls = d.learning_set;
  const ind = d.independent_evaluation;
  return (
    <div className="col" style={{ padding: 12, overflowY: "auto", gap: 12 }} data-testid="learning-diagnostics">
      {d.evaluation?.stale && <div className="notice" data-testid="ld-stale">The evaluation is stale: labels or configuration changed since it was computed. Re-evaluate to refresh these figures.</div>}
      {!d.evaluation && <div className="notice">No evaluation yet. Use Re-evaluate to compute one.</div>}
      <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
        <Tile label="Verified references" value={fmtNum(r.human_verified)} hint="Human-confirmed labels" />
        <Tile label="Eligible" value={fmtNum(r.eligible)} />
        <Tile label="Contributing" value={fmtNum(r.contributing)} />
        <Tile label="Excluded" value={fmtNum(r.excluded.length)} />
        <Tile label="Broad stage adjusted" value={fmtNum(d.broad_stage.adjusted)} hint={d.broad_stage.enabled ? "Broad stage enabled" : "Broad stage disabled"} />
        <Tile label="Learning-set agreement" value={`broad ${ls.broad}/${ls.items}, exact ${ls.exact}/${ls.items}`} />
      </div>
      <div className="notice">{d.note}</div>

      <section className="panel" data-testid="ld-references">
        <div className="ph"><b>Reference examples</b></div>
        <div className="pb col">
          <span className="muted">{fmtNum(r.ai_assisted)} AI-assisted (never used as verified references); held-out: {fmtNum(r.holdout_confirmed)} confirmed, {fmtNum(r.holdout_pending)} pending;
            learning: {fmtNum(r.learning_pending)} pending, {fmtNum(r.learning_skipped)} skipped.</span>
          {Object.keys(d.field_states).length > 0 && <div>
            <b>Explicit field states</b>
            {Object.entries(d.field_states).map(([f, st]) => (
              <div key={f}><span className="muted">{humanise(f)}:</span> {Object.entries(st).map(([k, n]) => `${humanise(k)} ${n}`).join(", ")}</div>))}
          </div>}
          <b>Excluded references</b>
          {r.excluded.length ? <table className="tbl"><thead><tr><th>Image</th><th>Reason</th></tr></thead>
            <tbody>{r.excluded.map((e, i) => <tr key={i}><td>{e.content_id != null ? <Thumb id={e.content_id} size={40} /> : "-"}</td><td>{e.reason}</td></tr>)}</tbody></table>
            : <span className="muted">No references were excluded.</span>}
        </div>
      </section>

      <section className="panel" data-testid="ld-overrides">
        <div className="ph"><b>Manual destination overrides (saved decisions — not automatic improvements)</b></div>
        <div className="pb">
          {d.manual_overrides.length ? <table className="tbl"><thead><tr><th>Image</th><th>Automatic folder</th><th>Effective folder</th><th>Decision</th><th>Provenance</th></tr></thead>
            <tbody>{d.manual_overrides.map((o) => (
              <tr key={o.content_id}><td><Thumb id={o.content_id} /></td><td>{o.automatic ?? "-"}</td>
                <td>{o.effective ?? "-"}{o.reason ? <div className="muted">{o.reason}</div> : null}</td>
                <td>{names(o.decision.node)} <span className="muted">({o.decision.scope})</span></td>
                <td><Badge kind={o.provenance === "ai_assisted" ? "warn" : "ok"}>{o.provenance === "ai_assisted" ? "AI-assisted" : o.provenance === "human" ? "Human" : o.provenance ?? "-"}</Badge></td></tr>))}</tbody></table>
            : <span className="muted">No manual destination overrides.</span>}
        </div>
      </section>

      <section className="panel" data-testid="ld-broad">
        <div className="ph"><b>Learned broad classifications</b>
          {Object.entries(d.broad_stage.by_domain).map(([k, n]) => <Badge key={k}>{humanise(k)} {n}</Badge>)}</div>
        <div className="pb">
          {d.broad_stage.items.length ? <table className="tbl"><thead><tr><th>Image</th><th>Domain</th><th>Similarity</th><th>Margin</th><th>Supporting examples</th><th>Destination</th></tr></thead>
            <tbody>{d.broad_stage.items.map((it) => (
              <tr key={it.content_id}><td><Thumb id={it.content_id} /></td><td>{humanise(it.domain)}</td><td>{it.similarity.toFixed(3)}</td><td>{it.margin.toFixed(3)}</td>
                <td><div className="row" style={{ gap: 3 }}>{it.examples.map((e) => <Thumb key={e} id={e} size={40} />)}</div></td><td>{it.destination ?? "-"}</td></tr>))}</tbody></table>
            : <span className="muted">The broad stage has not adjusted any images.</span>}
        </div>
      </section>

      <section className="panel" data-testid="ld-history">
        <div className="ph"><b>Evaluation history</b></div>
        <div className="pb">
          {d.history.length ? <table className="tbl"><thead><tr><th>Evaluated</th><th>Images</th><th>Specific / broad / ambiguous</th><th>References</th><th>Broad adjusted</th><th>Learning set</th></tr></thead>
            <tbody>{d.history.map((h, i) => (
              <tr key={i}><td>{h.evaluated_at}</td><td>{fmtNum(h.images)}</td>
                <td>{fmtNum(h.counts.specific ?? 0)} / {fmtNum(h.counts.broad ?? 0)} / {fmtNum(h.counts.ambiguous ?? 0)}</td>
                <td>{h.reference_contributing}/{h.reference_examples}</td><td>{h.broad_adjusted}</td>
                <td>{h.learning_set ? `broad ${h.learning_set.broad}/${h.learning_set.items}, exact ${h.learning_set.exact}/${h.learning_set.items}` : "-"}</td></tr>))}</tbody></table>
            : <span className="muted">No evaluations recorded yet.</span>}
        </div>
      </section>

      <section className="panel" data-testid="ld-freeze">
        <div className="ph"><b>Independent evaluation</b></div>
        <div className="pb col">
          {d.frozen ? <div>
            <Badge kind={d.frozen_matches ? "ok" : "warn"}>{d.frozen_matches ? "Frozen configuration matches current" : "Current configuration differs from the frozen one"}</Badge>{" "}
            <span className="muted">Frozen {d.frozen.frozen_at}</span>
          </div> : <span className="muted">No configuration is frozen yet.</span>}
          <div className="row" style={{ flexWrap: "wrap" }}>
            <button className="btn sm primary" disabled={freeze.isPending} onClick={() => freeze.mutate()}>Freeze configuration for independent evaluation</button>
            {ind.url.startsWith("/") ? <Link className="btn sm" to={ind.url}>Open held-out evaluation</Link> : <a className="btn sm" href={ind.url}>Open held-out evaluation</a>}
            <span className="muted">{ind.labelled} of {ind.holdout} labelled</span>
          </div>
          <span className="faint">Freeze after re-evaluating, then label the held-out images without further tuning for an unbiased measurement.</span>
        </div>
      </section>

      <Suggestions names={names} />
    </div>
  );
}
