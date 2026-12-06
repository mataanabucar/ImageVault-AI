import { useState } from "react";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { previewUrl } from "../api/client";
import { errorsApi, type CalibrationErrorItem, type CalibrationSplit, type PhotoAttribute, type Taxonomy } from "../api/calibration";
import { Badge, Dialog, NotReady, fmtNum } from "./common";

const CAUSE_NAMES: Record<string, string> = {
  insufficient_references: "Too few references",
  reference_conflict: "Conflicting references",
  semantic_scoring: "Semantic scoring",
  ambiguous_definition: "Ambiguous definition",
  model_limitation: "Model limitation",
  detector_evidence: "Detector evidence",
  attribute_propagation: "Attribute propagation",
  hierarchical_routing: "Destination routing",
  classification_precedence: "Classification priority",
  below_threshold: "Below threshold",
  label_granularity: "Label specificity",
};
const FRESH_SIZE = 30;
const REVIEW_KEY = ["calibration-errors"];
const METRICS_KEY = ["calibration-metrics"];
const humanise = (key: string) => key.replace(/[_-]+/g, " ").replace(/^./, (s) => s.toUpperCase());
const causeName = (key: string) => CAUSE_NAMES[key] ?? humanise(key);
const similarityText = (v: number) => `${(100 * v).toFixed(1)}% similarity`;

type Preview = { id: number; url: string };
type OpenPreview = (preview: Preview) => void;
type Names = {
  attribute: (key: string) => string;
  node: (key: string) => string;
  value: (key: string, value: string | null | undefined) => string;
};

function Thumbnail({ id, src, size, onOpen }: { id: number; src: string; size: number; onOpen: () => void }) {
  return (
    <button type="button" className="btn sm" aria-label={`Preview image ${id}`} onClick={onOpen} style={{ padding: 0, flexShrink: 0, overflow: "hidden" }}>
      <img src={src} alt="" loading="lazy" style={{ display: "block", width: size, height: size, objectFit: "cover" }} />
    </button>
  );
}

function Fields({ title, values }: { title: string; values: [string, string][] }) {
  return (
    <div>
      <b>{title}</b>
      {values.length ? values.map(([key, value], index) => (
        <div key={index}><span className="muted">{key}:</span> {value}</div>
      )) : <div className="muted">None recorded</div>}
    </div>
  );
}

function ErrorCard({ item, names, open }: { item: CalibrationErrorItem; names: Names; open: OpenPreview }) {
  const { prediction: pred, detected: det } = item;
  const [expanded, setExpanded] = useState(false);
  const scores = (values: Record<string, number>): [string, string][] => Object.entries(values)
    .sort((a, b) => b[1] - a[1]).map(([key, score]) => [names.node(key), score.toFixed(3)]);
  const detected: [string, string][] = [
    ["People", String(det.people_count ?? "Not measured")],
    ["Person score", det.person_score?.toFixed(3) ?? "Not measured"],
    ["Uncertain person boxes", String(det.uncertain_person_boxes)],
    ["Faces", String(det.faces)],
    ["Panel seam score", det.panel_seam?.toFixed(3) ?? "Not measured"],
  ];
  if (det.caption) detected.push(["Caption", det.caption]);

  return (
    <article className="panel">
      <div className="ph">
        <b>#{item.content_id}</b>
        <Badge kind={item.split === "holdout" ? "info" : undefined} title={item.split === "holdout" ? "Held-out evaluation" : "Learning example"}>
          {item.split === "holdout" ? "eval" : "learning"}
        </Badge>
        <Badge>{humanise(item.sample)}</Badge>
        {item.stale && <Badge kind="warn">Evaluation stale</Badge>}
      </div>
      <div className="pb col">
        <div className="row" style={{ alignItems: "flex-start", flexWrap: "wrap" }}>
          <Thumbnail id={item.content_id} src={item.thumb_url} size={104} onOpen={() => open({ id: item.content_id, url: item.preview_url })} />
          <div className="col grow" style={{ minWidth: "min(240px, 100%)", overflowWrap: "anywhere" }}>
            {item.errors.map((error) => (
              <div key={error.key}>
                <div><b>{names.attribute(error.key)}</b>: label {names.value(error.key, error.truth)} &rarr; predicted {names.value(error.key, error.predicted)}
                  {" "}(prompts alone: {names.value(error.key, error.zero_shot)})</div>
                <div><Badge kind="warn">{causeName(error.cause)}</Badge> <span className="muted">{error.explanation}</span></div>
              </div>
            ))}
          </div>
        </div>
        <details onToggle={(e) => setExpanded(e.currentTarget.open)}>
          <summary style={{ cursor: "pointer" }}>Prediction details and neighbours</summary>
          {expanded && <div className="col" style={{ marginTop: 6, overflowWrap: "anywhere" }}>
            <div className="muted">{pred.reason}</div>
            <div className="form-grid">
              <Fields title="Decided attributes" values={Object.entries(pred.decided).map(([key, value]) => [names.attribute(key), names.value(key, value)])} />
              <Fields title="Root scores" values={scores(pred.root_scores)} />
              <Fields title="Child scores" values={scores(pred.child_scores)} />
              <Fields title="Exclusions" values={Object.entries(pred.exclusions).map(([key, reasons]) => [names.node(key), reasons.join(", ")])} />
              <Fields title="Detected" values={detected} />
            </div>
            <b>Nearest learning examples</b>
            {item.neighbours.length ? (
              <div className="row" style={{ flexWrap: "wrap", alignItems: "flex-start" }}>
                {item.neighbours.map((n) => (
                  <div key={n.content_id} className="col" style={{ width: 140, alignItems: "flex-start" }}>
                    <Thumbnail id={n.content_id} src={n.thumb_url} size={64} onOpen={() => open({ id: n.content_id, url: previewUrl(n.content_id) })} />
                    <span className="muted">{similarityText(n.similarity)}</span>
                    {item.errors.map(({ key }) => (
                      <span key={key}>{names.attribute(key)}: {n.labels[key] ? names.value(key, n.labels[key]) : "Unlabelled"}</span>
                    ))}
                  </div>
                ))}
              </div>
            ) : <span className="muted">No neighbouring learning examples.</span>}
          </div>}
        </details>
      </div>
    </article>
  );
}

function useRefreshCalibration() {
  const qc = useQueryClient();
  return () => {
    for (const queryKey of [["calibration-items"], METRICS_KEY, REVIEW_KEY]) void qc.invalidateQueries({ queryKey });
  };
}

function Suggestions({ attribute, node, names, open }: { attribute: string; node: string; names: Names; open: OpenPreview }) {
  const qc = useQueryClient();
  const refresh = useRefreshCalibration();
  const [includeHoldout, setIncludeHoldout] = useState(false);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [submitted, setSubmitted] = useState<Set<number>>(new Set());
  // Searching with held-out seeds can mark the evaluation sample as used for selection.
  const search = useMutation({
    mutationFn: () => errorsApi.suggestions({ attribute, node, include_holdout: includeHoldout, limit: 40 }),
    onSuccess: () => {
      if (includeHoldout) {
        void qc.invalidateQueries({ queryKey: REVIEW_KEY });
        void qc.invalidateQueries({ queryKey: METRICS_KEY });
      }
    },
  });
  const add = useMutation({
    mutationFn: errorsApi.addLearning,
    onSuccess: (_, ids) => {
      setSubmitted((prev) => new Set([...prev, ...ids]));
      setSelected(new Set());
      refresh();
    },
  });
  const items = search.data?.items.filter((item) => !submitted.has(item.content_id)) ?? [];
  const busy = search.isPending || add.isPending;

  return (
    <section className="panel">
      <div className="ph"><b>Find similar unlabelled images</b></div>
      <div className="pb col">
        <div className="toolbar">
          <label className="row">
            <input type="checkbox" checked={includeHoldout} disabled={busy} onChange={(e) => {
              setIncludeHoldout(e.target.checked);
              setSelected(new Set());
              search.reset();
              add.reset();
            }} />
            Include held-out errors as seeds (requires a fresh held-out sample afterwards)
          </label>
          <button className="btn sm" disabled={busy} onClick={() => {
            setSelected(new Set());
            setSubmitted(new Set());
            add.reset();
            search.mutate();
          }}>{search.isPending ? "Searching..." : "Find similar images"}</button>
        </div>
        {includeHoldout && <div className="notice warn">Using held-out errors to choose learning examples compromises the sample's independence. Create a fresh held-out sample afterwards.</div>}
        <span className="muted">Held-out images are never used as learning examples.</span>
        {search.isError && <NotReady error={search.error} />}
        {search.data && items.length === 0 && <div className="muted">
          {search.data.seeds === 0 ? "No errors match the selected seed filters." : "No unlabelled suggestions to show."}
        </div>}
        {items.length > 0 && (
          <>
            <div className="tiles">
              {items.map((item) => (
                <div className="tile col" key={item.content_id} style={{ alignItems: "flex-start" }}>
                  <Thumbnail id={item.content_id} src={item.thumb_url} size={88} onOpen={() => open({ id: item.content_id, url: item.preview_url })} />
                  <label className="row">
                    <input type="checkbox" checked={selected.has(item.content_id)} disabled={busy} onChange={(e) => {
                      const checked = e.target.checked;
                      setSelected((prev) => {
                        const next = new Set(prev);
                        if (checked) next.add(item.content_id);
                        else next.delete(item.content_id);
                        return next;
                      });
                    }} />
                    Select #{item.content_id}
                  </label>
                  <span className="muted">{similarityText(item.similarity)}</span>
                  <span>Current {names.attribute(item.key).toLowerCase()}: {names.value(item.key, item.current)}</span>
                  {item.shares_error && <Badge kind="warn">Shares error</Badge>}
                </div>
              ))}
            </div>
            <div className="toolbar">
              <button className="btn sm primary" disabled={busy || !selected.size} onClick={() => add.mutate([...selected])}>
                {add.isPending ? "Adding..." : `Add ${selected.size} as learning examples`}
              </button>
            </div>
          </>
        )}
        {add.isError && <NotReady error={add.error} />}
        {add.data && <div role="status" className="notice">Added {fmtNum(add.data.added)} pending learning examples. {fmtNum(add.data.skipped)} skipped.</div>}
      </div>
    </section>
  );
}

type CountOption = { key: string; name: string; count: number };
const countOptions = (counts: Record<string, number> | undefined, name: (key: string) => string): CountOption[] =>
  Object.entries(counts ?? {}).map(([key, count]) => ({ key, name: name(key), count })).sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
const optionLabel = (o: CountOption) => `${o.name} (${fmtNum(o.count)})`;

function ErrorFilter({ label, options, value, onChange }: {
  label: string; options: CountOption[]; value: string; onChange: (value: string) => void;
}) {
  return (
    <label className="row" style={{ gap: 4 }}>
      {label}
      <select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">All</option>
        {value && !options.some((o) => o.key === value) && <option value={value}>{humanise(value.split("/").at(-1) ?? value)} (0)</option>}
        {options.map((o) => <option key={o.key} value={o.key}>{optionLabel(o)}</option>)}
      </select>
    </label>
  );
}

function SummaryChips({ label, options, value, onChange }: {
  label: string; options: CountOption[]; value: string; onChange: (value: string) => void;
}) {
  if (!options.length) return null;
  return (
    <div className="toolbar" role="group" aria-label={label}>
      <span className="muted">{label}</span>
      {options.map((o) => (
        <button key={o.key} className={`btn sm${value === o.key ? " primary" : ""}`} aria-pressed={value === o.key}
          onClick={() => onChange(value === o.key ? "" : o.key)}>{optionLabel(o)}</button>
      ))}
    </div>
  );
}

export default function CalibrationErrors({ taxonomy, photoAttributes, holdoutUsed }: {
  taxonomy?: Taxonomy; photoAttributes?: PhotoAttribute[]; holdoutUsed: boolean;
}) {
  const [split, setSplit] = useState<CalibrationSplit | "">("");
  const [attribute, setAttribute] = useState("");
  const [node, setNode] = useState("");
  const [cause, setCause] = useState("");
  const [preview, setPreview] = useState<Preview | null>(null);
  const [confirmFresh, setConfirmFresh] = useState(false);
  const refresh = useRefreshCalibration();
  const filters = { split: split || undefined, attribute, node, cause };
  const review = useQuery({
    queryKey: [...REVIEW_KEY, filters], queryFn: () => errorsApi.list(filters), retry: false, placeholderData: keepPreviousData,
  });
  const fresh = useMutation({
    mutationFn: () => errorsApi.freshHoldout(FRESH_SIZE),
    onSuccess: () => {
      setConfirmFresh(false);
      refresh();
    },
  });

  const nodeName = (key: string) => taxonomy?.nodes.find((n) => n.key === key)?.name ?? humanise(key.split("/").at(-1) ?? key);
  const names: Names = {
    attribute: (key) => key === "node" ? "Destination" : photoAttributes?.find((a) => a.key === key)?.name ?? humanise(key),
    node: nodeName,
    value: (key, value) => {
      if (value == null) return "No prediction";
      if (key === "node") return nodeName(value);
      return photoAttributes?.find((a) => a.key === key)?.values.find((v) => v.key === value)?.name
        ?? taxonomy?.labels[key]?.find((v) => v.value === value)?.label ?? humanise(value);
    },
  };
  const summary = review.data?.summary;
  const nodes = countOptions(summary?.by_node, names.node);
  const destination = { key: "node", name: "Destination", count: nodes.reduce((sum, o) => sum + o.count, 0) };
  const attributes = countOptions(summary?.by_attribute, names.attribute).filter((o) => o.key !== "node");
  const causes = countOptions(summary?.by_cause, causeName);
  const changeAttribute = (key: string) => {
    setAttribute(key);
    if (key && key !== "node") setNode("");
  };
  const changeNode = (key: string) => {
    setNode(key);
    if (key && attribute !== "node") setAttribute("");
  };
  const items = review.data?.items ?? [];

  return (
    <section className="col" style={{ padding: "6px 12px 12px", gap: 10 }}>
      <div className="toolbar">
        <h3 className="grow" style={{ margin: 0 }}>Calibration error review</h3>
        <button className="btn sm" onClick={() => { fresh.reset(); setConfirmFresh(true); }}>Create fresh held-out sample ({FRESH_SIZE})</button>
      </div>
      {(holdoutUsed || review.data?.holdout_used_for_selection) && (
        <div className="notice warn">Held-out errors have been used to select learning examples. Use a fresh held-out sample for an independent evaluation.</div>
      )}
      {fresh.data && <div role="status" className="notice">Added {fmtNum(fresh.data.added)} images. Fresh held-out sample total: {fmtNum(fresh.data.fresh_total)}.</div>}
      <div className="toolbar">
        <label className="row" style={{ gap: 4 }}>
          Split
          <select aria-label="Split" value={split} onChange={(e) => setSplit(e.target.value as CalibrationSplit | "")}>
            <option value="">All</option><option value="calibration">Learning examples</option><option value="holdout">Held-out</option>
          </select>
        </label>
        <ErrorFilter label="Attribute" options={[...attributes, destination]} value={attribute} onChange={changeAttribute} />
        <ErrorFilter label="Destination node" options={nodes} value={node} onChange={changeNode} />
        <ErrorFilter label="Cause" options={causes} value={cause} onChange={setCause} />
      </div>
      {summary && (
        <div className="col">
          <span className="muted">{fmtNum(summary.with_errors ?? 0)} of {fmtNum(summary.items ?? 0)} evaluated images with errors in this split.</span>
          <SummaryChips label="Attributes" options={destination.count ? [...attributes, destination] : attributes} value={attribute} onChange={changeAttribute} />
          <SummaryChips label="Destinations" options={nodes} value={node} onChange={changeNode} />
          <SummaryChips label="Causes" options={causes} value={cause} onChange={setCause} />
        </div>
      )}
      <Suggestions key={JSON.stringify([attribute, node])} attribute={attribute} node={node} names={names} open={setPreview} />
      {review.isError ? <NotReady error={review.error} /> : review.isLoading || review.isPlaceholderData ? (
        <div className="empty">Loading calibration errors...</div>
      ) : items.length ? (
        <>
          <span className="muted">Showing {fmtNum(items.length)} affected images</span>
          {items.map((item) => <ErrorCard key={item.content_id} item={item} names={names} open={setPreview} />)}
        </>
      ) : <div className="empty">No calibration errors match these filters.</div>}
      {preview && (
        <Dialog title={`Image ${preview.id}`} onClose={() => setPreview(null)} wide>
          <img src={preview.url} alt={`Image ${preview.id}`} style={{ display: "block", width: "100%", maxHeight: "70vh", objectFit: "contain" }} />
        </Dialog>
      )}
      {confirmFresh && (
        <Dialog title="Create fresh held-out sample" onClose={() => { if (!fresh.isPending) setConfirmFresh(false); }} footer={
          <>
            <button className="btn" disabled={fresh.isPending} onClick={() => setConfirmFresh(false)}>Cancel</button>
            <button className="btn primary" disabled={fresh.isPending} onClick={() => fresh.mutate()}>
              {fresh.isPending ? "Creating..." : "Create sample"}
            </button>
          </>
        }>
          <p>Fill the fresh held-out sample with up to {FRESH_SIZE} randomly selected images for independent evaluation. The new images will be pending until you label them.</p>
          {fresh.isError && <NotReady error={fresh.error} />}
        </Dialog>
      )}
    </section>
  );
}
