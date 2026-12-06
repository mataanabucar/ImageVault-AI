import { useId, useState, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { calibrationApi, photoAttrApi, type PhotoAttribute, type PhotoValue } from "../api/calibration";
import { Badge, Dialog, errMsg, fmtNum, isActiveJob, useToast } from "./common";

export const PHOTO_ATTR_KEY = ["photo-attributes"];

export function usePhotoAttributes() {
  return useQuery({
    queryKey: PHOTO_ATTR_KEY,
    queryFn: photoAttrApi.list,
    retry: false,
    refetchInterval: (q) => (q.state.data?.stale ? 5000 : false),
  });
}

type Editor =
  | { kind: "attribute"; attribute?: PhotoAttribute }
  | { kind: "value"; attribute: PhotoAttribute; value?: PhotoValue }
  | { kind: "merge" | "delete"; attribute: PhotoAttribute; value: PhotoValue };

export function PhotoAttributesPanel() {
  const toast = useToast();
  const qc = useQueryClient();
  const attributes = usePhotoAttributes();
  const [editor, setEditor] = useState<Editor | null>(null);
  const change = useMutation({
    mutationFn: (action: () => Promise<unknown>) => action(),
    onSettled: () => Promise.all([
      qc.invalidateQueries({ queryKey: PHOTO_ATTR_KEY }),
      qc.invalidateQueries({ queryKey: ["taxonomy"] }),
    ]),
  });

  const evaluation = useMutation({
    mutationFn: calibrationApi.evaluate,
    onSuccess: () => toast("ok", "Re-evaluation queued"),
    onError: (e) => toast("err", errMsg(e)),
  });
  const jobId = evaluation.data?.id;
  const job = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => api.job(jobId!),
    enabled: jobId != null && !!attributes.data?.stale,
    retry: false,
    refetchInterval: ({ state }) => state.data && !isActiveJob(state.data.state) ? false : 2000,
  });
  const evaluating = evaluation.isPending ||
    (jobId != null && !job.isError && (!job.data || isActiveJob(job.data.state)));

  const open = (next: Editor) => {
    change.reset();
    setEditor(next);
  };
  const run = (action: () => Promise<unknown>, message: string, close = false) => {
    change.mutate(action, {
      onSuccess: () => {
        if (close) setEditor(null);
        toast("ok", message);
      },
      onError: (e) => { if (!close) toast("err", errMsg(e)); },
    });
  };
  const form: EditorProps = {
    busy: change.isPending,
    error: change.error,
    onClose: () => setEditor(null),
    save: (action, message) => run(action, message, true),
  };

  const migration = attributes.data?.migration;
  return (
    <div className="panel" data-testid="photo-attributes-panel">
      <div className="ph">
        <h3 className="grow">Photo attributes</h3>
        <button className="btn sm primary" disabled={change.isPending} onClick={() => open({ kind: "attribute" })}>
          + Add attribute
        </button>
      </div>
      <div className="pb col">
        {attributes.isPending && <div className="faint">Loading photo attributes…</div>}
        {attributes.isError && <div className="notice err" role="alert">{errMsg(attributes.error)}</div>}
        {attributes.data?.stale && (
          <div className="notice row" style={{ flexWrap: "wrap" }}>
            <span>Photo attributes changed since the last evaluation. Re-evaluation uses cached evidence and requires no rescan.</span>
            <button className="btn sm" disabled={evaluating} onClick={() => evaluation.mutate()}>
              {evaluating ? "Re-evaluation in progress…" : "Re-evaluate"}
            </button>
            {job.data && !isActiveJob(job.data.state) && job.data.state !== "completed" &&
              <span role="status">Re-evaluation {job.data.state}.</span>}
          </div>
        )}
        {migration && <div className="faint">
          {fmtNum(migration.labels)} legacy person labels: {fmtNum(migration.migrated)} migrated, {fmtNum(migration.kept_legacy_only)} kept as whole person only
        </div>}

        {attributes.data?.attributes.map((attribute) => {
          const values = attribute.values.filter((value) => !value.merged_into);
          return (
            <div className="col" key={attribute.key} style={{ borderTop: "1px solid var(--line)", paddingTop: 6 }}>
              <div className="row" style={{ flexWrap: "wrap" }}>
                <strong>{attribute.name}</strong>
                {attribute.builtin && <Badge>built-in</Badge>}
                <Badge>{attribute.optional ? "optional details" : "main"}</Badge>
                <span className="grow" />
                <label className="chk">
                  <input type="checkbox" checked={attribute.enabled} disabled={change.isPending}
                    onChange={(e) => {
                      const enabled = e.target.checked;
                      run(() => photoAttrApi.patchAttribute(attribute.key, { enabled }), enabled ? "Attribute enabled" : "Attribute disabled");
                    }} />
                  Enabled
                </label>
                <label className="chk">
                  <input type="checkbox" checked={attribute.shared} disabled={change.isPending}
                    onChange={(e) => {
                      const shared = e.target.checked;
                      run(() => photoAttrApi.patchAttribute(attribute.key, { shared }), "Sharing updated");
                    }} />
                  Share with all libraries
                </label>
                <button className="btn sm" disabled={change.isPending} onClick={() => open({ kind: "attribute", attribute })}>Rename</button>
                <button className="btn sm" disabled={change.isPending} onClick={() => open({ kind: "value", attribute })}>+ Add value</button>
              </div>
              {attribute.description && <div className="faint">{attribute.description}</div>}
              <details>
                <summary className="faint">{fmtNum(values.length)} {values.length === 1 ? "value" : "values"}</summary>
                {values.length === 0 ? <div className="faint">No values yet.</div> : (
                  <table className="tbl">
                    <thead><tr><th>Value</th><th>Images (auto / user)</th><th>Actions</th></tr></thead>
                    <tbody>
                      {values.map((value) => (
                        <tr key={value.key}>
                          <td>
                            {value.name}{" "}
                            {value.label_only && <Badge title="Reviewers can choose this value. The AI never predicts it.">label only</Badge>}{" "}
                            {!value.enabled && <Badge kind="warn">disabled</Badge>}
                          </td>
                          <td>{fmtNum(value.images?.auto ?? 0)} / {fmtNum(value.images?.user ?? 0)}</td>
                          <td>
                            <div className="row" style={{ gap: 3 }}>
                              <button className="btn sm" disabled={change.isPending} onClick={() => open({ kind: "value", attribute, value })}>Edit</button>
                              <button className="btn sm" disabled={change.isPending || values.length < 2}
                                onClick={() => open({ kind: "merge", attribute, value })}>Merge…</button>
                              {!value.builtin && <button className="btn sm danger" disabled={change.isPending}
                                onClick={() => open({ kind: "delete", attribute, value })}>Delete</button>}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </details>
            </div>
          );
        })}
      </div>

      {editor?.kind === "attribute" && <AttributeEditor attribute={editor.attribute} {...form} />}
      {editor?.kind === "value" && <ValueEditor attribute={editor.attribute} value={editor.value} {...form} />}
      {editor?.kind === "merge" && <MergeEditor attribute={editor.attribute} value={editor.value} {...form} />}
      {editor?.kind === "delete" && (
        <EditorDialog title={'Delete "' + editor.value.name + '"?'} action="Delete" danger {...form}
          onSave={() => form.save(() => photoAttrApi.removeValue(editor.attribute.key, editor.value.key), "Value deleted")}>
          <div>Deleting this value removes its image assignments.</div>
        </EditorDialog>
      )}
    </div>
  );
}

type EditorProps = {
  busy: boolean;
  error: Error | null;
  onClose: () => void;
  save: (action: () => Promise<unknown>, message: string) => void;
};

const splitList = (text: string, separator: string) => text.split(separator).map((part) => part.trim()).filter(Boolean);

function AttributeEditor({ attribute, save, ...dialog }: EditorProps & { attribute?: PhotoAttribute }) {
  const [name, setName] = useState(attribute?.name ?? "");
  const [description, setDescription] = useState("");
  const [optional, setOptional] = useState(true);
  const [values, setValues] = useState("");
  return (
    <EditorDialog {...dialog} title={attribute ? 'Rename "' + attribute.name + '"' : "Add photo attribute"}
      action={attribute ? "Save" : "Add attribute"} valid={!!name.trim()}
      onSave={() => attribute
        ? save(() => photoAttrApi.patchAttribute(attribute.key, { name: name.trim() }), "Attribute renamed")
        : save(() => photoAttrApi.createAttribute({
            name: name.trim(), description: description.trim() || undefined, optional, values: splitList(values, ","),
          }), "Attribute added")}>
      <label className="field">Name<input value={name} onChange={(e) => setName(e.target.value)} autoFocus /></label>
      {!attribute && <>
        <label className="field">Description<input value={description} onChange={(e) => setDescription(e.target.value)} /></label>
        <label className="chk"><input type="checkbox" checked={optional} onChange={(e) => setOptional(e.target.checked)} /> Optional details</label>
        <label className="field">Initial values (comma-separated)<input value={values} onChange={(e) => setValues(e.target.value)} /></label>
      </>}
    </EditorDialog>
  );
}

function ValueEditor({ attribute, value, save, ...dialog }: EditorProps & { attribute: PhotoAttribute; value?: PhotoValue }) {
  const [name, setName] = useState(value?.name ?? "");
  const [synonyms, setSynonyms] = useState(value?.synonyms.join(", ") ?? "");
  const [prompts, setPrompts] = useState(value?.prompts.join("\n") ?? "");
  const [enabled, setEnabled] = useState(value?.enabled ?? true);
  const [labelOnly, setLabelOnly] = useState(value?.label_only ?? false);

  const onSave = () => {
    const input = { name: name.trim(), synonyms: splitList(synonyms, ","), prompts: splitList(prompts, "\n"), label_only: labelOnly };
    if (value) save(() => photoAttrApi.patchValue(attribute.key, value.key, { ...input, enabled }), "Value saved");
    else save(() => photoAttrApi.createValue(attribute.key, input), "Value added");
  };
  return (
    <EditorDialog {...dialog} title={value ? 'Edit "' + value.name + '"' : "Add value for " + attribute.name}
      action={value ? "Save" : "Add value"} valid={!!name.trim()} onSave={onSave}>
      <label className="field">Name<input value={name} onChange={(e) => setName(e.target.value)} autoFocus /></label>
      <label className="field">Synonyms (comma-separated)<input value={synonyms} onChange={(e) => setSynonyms(e.target.value)} /></label>
      <label className="field">AI prompts (one per line)
        <textarea rows={3} value={prompts} onChange={(e) => setPrompts(e.target.value)}
          placeholder={value?.effective_prompts.join("\n") || "Leave blank to use the name and synonyms"} />
      </label>
      {value && <label className="chk"><input type="checkbox" checked={enabled} onChange={(e) => setEnabled(e.target.checked)} /> Enabled</label>}
      <label className="chk">
        <input type="checkbox" checked={labelOnly} onChange={(e) => setLabelOnly(e.target.checked)} />
        Label only (reviewers can choose it, AI never predicts it)
      </label>
    </EditorDialog>
  );
}

function MergeEditor({ attribute, value, save, ...dialog }: EditorProps & { attribute: PhotoAttribute; value: PhotoValue }) {
  const [into, setInto] = useState("");
  const targets = attribute.values.filter((target) => target.key !== value.key && !target.merged_into);
  return (
    <EditorDialog {...dialog} title={'Merge "' + value.name + '"'} action="Merge" valid={!!into}
      onSave={() => save(() => photoAttrApi.mergeValue(attribute.key, value.key, into), "Value merged")}>
      <label className="field">Value to keep
        <select value={into} onChange={(e) => setInto(e.target.value)} autoFocus>
          <option value="">Choose a value…</option>
          {targets.map((target) => <option key={target.key} value={target.key}>{target.name}</option>)}
        </select>
      </label>
      <div className="faint">Image assignments and calibration labels move to the chosen value.</div>
    </EditorDialog>
  );
}

function EditorDialog({ title, action, children, busy, error, onClose, onSave, valid = true, danger }: {
  title: string; action: string; children: ReactNode; busy: boolean; error: Error | null;
  onClose: () => void; onSave: () => void; valid?: boolean; danger?: boolean;
}) {
  const id = useId();
  return (
    <Dialog title={title} onClose={() => { if (!busy) onClose(); }} footer={<>
      <button className="btn" disabled={busy} onClick={onClose}>Cancel</button>
      <button className={danger ? "btn danger solid" : "btn primary"} type="submit" form={id} disabled={busy || !valid}>{action}</button>
    </>}>
      <form id={id} className="col" onSubmit={(e) => { e.preventDefault(); if (!busy && valid) onSave(); }}>
        {children}
        {error && <div className="notice err" role="alert">{errMsg(error)}</div>}
      </form>
    </Dialog>
  );
}
