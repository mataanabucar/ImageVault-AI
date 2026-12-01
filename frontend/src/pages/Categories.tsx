import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Trash2, Cpu } from "lucide-react";
import { api } from "../api/client";
import type { Category } from "../api/types";
import { Badge, NotReady, PageHead, Q, errMsg, fmtNum, useToast } from "../components/common";

const lines = (t: string) => t.split("\n").map((x) => x.trim()).filter(Boolean);

function Row({ c }: { c: Category }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [th, setTh] = useState(c.threshold);
  const [prompts, setPrompts] = useState(c.prompts.join("\n"));
  const [neg, setNeg] = useState((c.negative_prompts ?? []).join("\n"));
  const [edit, setEdit] = useState(false);
  const inv = () => qc.invalidateQueries({ queryKey: ["categories"] });
  const patch = useMutation({ mutationFn: (b: Parameters<typeof api.patchCategory>[1]) => api.patchCategory(c.id, b), onSuccess: inv, onError: (e) => toast("err", errMsg(e)) });
  const del = useMutation({ mutationFn: () => api.deleteCategory(c.id), onSuccess: inv, onError: (e) => toast("err", errMsg(e)) });
  return (
    <>
      <tr>
        <td><b>{c.name}</b> <Badge>{c.kind}</Badge></td>
        <td className="num"><Link to={`/library?category=${c.id}`}>{fmtNum(c.image_count)}</Link></td>
        <td style={{ minWidth: 220 }}>
          <div className="row">
            <input type="range" min={0} max={1} step={0.01} value={th} onChange={(e) => setTh(Number(e.target.value))} onMouseUp={() => th !== c.threshold && patch.mutate({ threshold: th })} onKeyUp={() => th !== c.threshold && patch.mutate({ threshold: th })} />
            <span className="mono">{th.toFixed(2)}</span>
          </div>
        </td>
        <td><input type="checkbox" checked={c.enabled} onChange={(e) => patch.mutate({ enabled: e.target.checked })} /></td>
        <td className="muted">{c.prompts.slice(0, 2).join(" | ")}{c.prompts.length > 2 ? " ..." : ""}{(c.negative_prompts ?? []).length > 0 && <div className="faint" title={(c.negative_prompts ?? []).join(" | ")}>not: {(c.negative_prompts ?? []).slice(0, 2).join(" | ")}{(c.negative_prompts ?? []).length > 2 ? " ..." : ""}</div>}</td>
        <td><div className="row">
          <Link className="btn sm" to={`/library?category=${c.id}`}>Open</Link>
          <button className="btn sm" onClick={() => setEdit(!edit)}>Prompts</button>
          {c.kind === "custom" && <button className="btn sm danger" onClick={() => confirm(`Delete category "${c.name}"? Images are not affected.`) && del.mutate()}><Trash2 size={11} /></button>}
        </div></td>
      </tr>
      {edit && (
        <tr><td colSpan={6}>
          <div className="grid2">
            <label className="field">Positive prompts (what the category looks like)
              <textarea rows={3} value={prompts} onChange={(e) => setPrompts(e.target.value)} placeholder="One text prompt per line" /></label>
            <label className="field">Negative prompts (what it is NOT; lowers the score when matched)
              <textarea rows={3} data-field="negative" value={neg} onChange={(e) => setNeg(e.target.value)} placeholder="One per line, e.g. a screenshot of a website" /></label>
          </div>
          <button className="btn sm primary" onClick={() => { patch.mutate({ prompts: lines(prompts), negative_prompts: lines(neg) }); setEdit(false); }}>Save prompts</button>
          <span className="faint"> Use Re-apply categories afterwards.</span>
        </td></tr>)}
    </>
  );
}

export default function Categories() {
  const qc = useQueryClient();
  const toast = useToast();
  const cats = useQuery({ queryKey: ["categories"], queryFn: api.categories, retry: false });
  const ai = useQuery({ queryKey: ["aistatus"], queryFn: api.aiStatus, retry: false, refetchInterval: 8000 });
  const [name, setName] = useState("");
  const [prompts, setPrompts] = useState("");
  const [negs, setNegs] = useState("");
  const [th, setTh] = useState(0.25);
  const add = useMutation({
    mutationFn: () => api.addCategory({ name: name.trim(), prompts: lines(prompts), negative_prompts: lines(negs), threshold: th }),
    onSuccess: () => { setName(""); setPrompts(""); setNegs(""); qc.invalidateQueries({ queryKey: ["categories"] }); toast("ok", "Category created"); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const run = useMutation({ mutationFn: api.aiRun, onSuccess: (j) => { toast("ok", `AI job #${j.id} started`); qc.invalidateQueries({ queryKey: ["jobs"] }); }, onError: (e) => toast("err", errMsg(e)) });
  const rescore = useMutation({ mutationFn: api.aiRescore, onSuccess: (j) => { toast("ok", `Re-applying categories (job #${j.id})`); qc.invalidateQueries({ queryKey: ["jobs"] }); }, onError: (e) => toast("err", errMsg(e)) });
  return (
    <div className="page">
      <PageHead title="Categories">
        <button className="btn" title="Apply the current thresholds, people rules and your confirmed/rejected examples to all analysed images, from stored embeddings (fast; no image re-analysis). Your manual decisions are kept." onClick={() => rescore.mutate()}>Re-apply categories</button>
        <button className="btn" onClick={() => run.mutate()}><Cpu size={12} /> Run AI analysis</button>
      </PageHead>
      <div className="notice">Category matching uses SigLIP <b>similarity shares</b> between the image and your text prompts (not probabilities), combined with the person detector for People, Individual portraits and Group photographs. Categories with at least 3 images you confirmed also learn from your confirmed and rejected examples. Use <b>Re-apply categories</b> after changing thresholds or prompts.</div>
      {ai.isError ? <NotReady error={ai.error} /> : ai.data && (
        <div className="row muted" style={{ gap: 14, flexWrap: "wrap" }}>
          <span>Device: {ai.data.device}{ai.data.fp16 ? " (fp16)" : ""}</span><span>Model: {ai.data.model} {ai.data.model_loaded ? "(loaded)" : "(not loaded)"}</span>
          <span>Embedded: {fmtNum(ai.data.embedded)}</span><span>Pending: {fmtNum(ai.data.pending)}</span><span>Batch: {ai.data.batch_size}</span>
        </div>)}
      <div className="panel">
        <Q q={cats} empty={(d) => d.length === 0}>{(list) => (
          <table className="t">
            <thead><tr><th>Name</th><th className="num">Images</th><th>Similarity threshold (not probability)</th><th>On</th><th>Prompts</th><th /></tr></thead>
            <tbody>{list.map((c) => <Row key={c.id} c={c} />)}</tbody>
          </table>)}
        </Q>
      </div>
      <div className="panel">
        <div className="ph"><h3>Create custom category</h3></div>
        <div className="pb col">
          <div className="row"><input style={{ width: 240 }} placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} />
            <label className="row muted">Threshold <input type="range" min={0} max={1} step={0.01} value={th} onChange={(e) => setTh(Number(e.target.value))} /> <span className="mono">{th.toFixed(2)}</span></label></div>
          <textarea rows={3} placeholder={"Text prompts, one per line, e.g.\na photo of a mountain landscape\nsnow-capped peaks"} value={prompts} onChange={(e) => setPrompts(e.target.value)} />
          <textarea rows={2} placeholder="Negative prompts (optional), one per line: things this category must not be" value={negs} onChange={(e) => setNegs(e.target.value)} />
          <div><button className="btn primary" disabled={!name.trim() || add.isPending} onClick={() => add.mutate()}>Create</button></div>
        </div>
      </div>
    </div>
  );
}
