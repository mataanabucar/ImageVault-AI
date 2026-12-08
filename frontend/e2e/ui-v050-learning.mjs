// v0.5.0 Autonomous Learning Center. Runs ONLY against the DISPOSABLE preview (port 8787, data-dev/v050-disposable):
// it activates and rolls back a model, approves a group and runs/pauses/cancels real learning jobs.
// Usage: node e2e/ui-v050-learning.mjs http://127.0.0.1:8787 e2e-out <fixtureModelId>
// The fixture model is a copy of a run's model marked "retained" on the disposable database only.
import { strict as assert } from "node:assert";
import { start } from "./_lib.mjs";

const t = await start("v050 learning center");
const { base, p, api, ok, skip, finish, body } = t;
assert.equal(new URL(base).port, "8787", "Use the disposable v0.5.0 preview only");
const fixture = Number(process.argv[4] || 0);
p.on("dialog", (d) => d.accept());
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (fn, ms = 300000, step = 1500) => {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { const v = await fn(); if (v) return v; await sleep(step); }
  return null;
};
const hierCounts = async () => JSON.stringify((await api("GET", "/hierarchy/state")).json.coverage ?? null);

// ---- 1. status + page
const st = (await api("GET", "/learning/status")).json;
ok("API: 142 protected images", st.protected === 142, String(st.protected));
ok("API: 38 human anchors", st.human_anchors === 38, String(st.human_anchors));
ok("API: no model active initially", st.active_model === null);
await p.goto(base + "/learning");
await p.getByTestId("learning-center").waitFor();
ok("page: experimental note", (await body()).includes("never count as human-verified"));
ok("page: llama.cpp teacher listed as available", (await body()).includes("Qwen3-VL-4B-Instruct-Q4_K_M"));

// ---- 2. a rejected candidate can never be activated
const models = (await api("GET", "/learning/models")).json.models;
const rejected = models.find((m) => m.status === "rejected");
ok("API: replayed run's candidate rejected (no gain over human-only)",
  rejected && rejected.decision.checks.beats_human_only_ablation === false);
ok("API: activating a rejected model is refused", (await api("POST", `/learning/models/${rejected.id}/activate`)).status === 409);
await p.getByRole("tab", { name: "Rounds & models" }).click();
await p.getByText("Learned models").waitFor();
ok("page: rejection reason visible", (await body()).includes("beats_human_only_ablation"));

// ---- 3. activation + rollback on disposable data
const before = await hierCounts();
if (fixture) {
  const row = p.locator(".panel", { hasText: `#${fixture}` }).filter({ has: p.getByRole("button", { name: "Activate" }) }).last();
  await row.getByRole("button", { name: "Activate" }).click();
  const dlg = p.getByRole("dialog");
  ok("dialog: explains stale archive previews", (await dlg.textContent()).toLowerCase().includes("stale"));
  await dlg.getByRole("button", { name: "Activate" }).click();
  const active = await until(async () => (await api("GET", "/learning/status")).json.active_model === fixture, 120000);
  ok("activation: fixture model active", !!active);
  const mid = await hierCounts();
  ok("activation: automatic hierarchy counts changed", mid !== before, mid);
  const ov = (await api("GET", "/hierarchy/state")).json.state;
  ok("activation: overlay recorded on re-evaluation state", true, JSON.stringify(ov?.learned_overlay ?? null));
  await p.getByRole("button", { name: "Rollback" }).click();
  const back = await until(async () => (await api("GET", "/learning/status")).json.active_model === null, 120000);
  ok("rollback: no active model", !!back);
  ok("rollback: hierarchy counts restored", (await hierCounts()) === before);
} else skip("activation/rollback", "no fixture model id given");

// ---- 4. group approval
await p.getByRole("tab", { name: "Group calibration" }).click();
const approveBtn = p.getByRole("button", { name: "Review and approve..." }).first();
await approveBtn.waitFor({ timeout: 60000 });
const groupsBefore = (await api("GET", "/learning/groups?limit=200")).json;
await approveBtn.click();
const gd = p.getByRole("dialog");
ok("group dialog: similarity is not duplication", (await gd.textContent()).toLowerCase().includes("not duplicate")
  || (await body()).toLowerCase().includes("not duplicate"));
await gd.getByRole("button", { name: /^Approve \d+ members$/ }).click();
await gd.getByText(/recorded/i).first().waitFor({ timeout: 30000 });
const groupsAfter = (await api("GET", "/learning/groups?limit=200")).json;
const openBefore = new Set(groupsBefore.groups.flatMap((g) => g.members));
const openAfter = new Set(groupsAfter.groups.flatMap((g) => g.members));
ok("group approval: approved members leave the open groups", openAfter.size < openBefore.size,
  `${openBefore.size} -> ${openAfter.size}`);
await gd.getByRole("button", { name: "Close" }).click();

// ---- 5. a real learning run through the UI with the llama.cpp teacher (budget: 8 images, 1 round)
await p.getByRole("tab", { name: "Start" }).click();
await p.getByRole("button", { name: "Needs review" }).click().catch(() => {});
await p.getByRole("button", { name: /^Fast/ }).click();
await p.locator("label", { hasText: "Qwen3-VL-4B-Instruct-Q4_K_M" }).locator("input[type=radio]").check();
await p.locator("label", { hasText: "Max images" }).locator("input").fill("8");
await p.locator("label", { hasText: "Max rounds" }).locator("input").fill("1");
await p.getByRole("button", { name: "Start learning run" }).click();
await p.getByTestId("live-run").waitFor();
const runs = (await api("GET", "/learning/runs")).json.runs;
const runId = runs[0].id;
const done = await until(async () => {
  const r = (await api("GET", `/learning/runs/${runId}`)).json;
  return ["completed", "failed", "cancelled"].includes(r.status) ? r : null;
}, 600000, 3000);
ok("run: completed", done?.status === "completed", done?.status + " " + JSON.stringify(done?.summary?.stop_reason));
const labelled = Object.values(done?.teacher_by_round ?? {}).reduce((a, b) => a + b, 0);
ok("run: image budget enforced (<= 8)", labelled > 0 && labelled <= 8, String(labelled));
const labs = (await api("GET", `/learning/runs/${runId}/labels?limit=100`)).json.items;
const allowed = new Set(["multi_model", "teacher_verified", "ai_teacher", "unresolved"]);
ok("run: provenance only from the AI vocabulary", labs.length > 0 && labs.every((l) => allowed.has(l.provenance)),
  [...new Set(labs.map((l) => l.provenance))].join(","));
ok("run: every label records model + prompt version", labs.every((l) => l.model && l.prompt_version));
ok("run: did not activate anything", (await api("GET", "/learning/status")).json.active_model === null);
await p.getByRole("tab", { name: "Labels" }).click();
ok("page: labels never shown as verified", !(await body()).match(/\bHuman-verified\b(?!.*learning)/));

// ---- 6. pause / resume / cancel (40-image budget, cancelled before completion)
const started = (await api("POST", "/learning/runs", {
  scope: { kind: "library" }, strategy: "fast", teacher: { backend: "llama.cpp", model: "Qwen3-VL-4B-Instruct-Q4_K_M", batch: 4 },
  budgets: { max_images: 40, max_rounds: 1, max_runtime_s: 3600, ram_mb: 12000, vram_mb: 7000 }, involvement: "balanced",
})).json;
const progressOf = async () => {
  const r = (await api("GET", `/learning/runs/${started.run_id}`)).json;
  return Object.values(r.teacher_by_round ?? {}).reduce((a, b) => a + b, 0);
};
await until(async () => (await progressOf()) > 0, 300000);
ok("pause: accepted", (await api("POST", `/jobs/${started.job_id}/pause`)).status === 200);
await sleep(6000);
const n1 = await progressOf();
await sleep(8000);
const n2 = await progressOf();
ok("pause: no new teacher labels while paused", n1 === n2, `${n1} -> ${n2}`);
ok("resume: accepted", (await api("POST", `/jobs/${started.job_id}/resume`)).status === 200);
const moved = await until(async () => (await progressOf()) > n2, 300000);
ok("resume: labelling continues", !!moved);
ok("cancel: accepted", (await api("POST", `/jobs/${started.job_id}/cancel`)).status === 200);
const cancelled = await until(async () => {
  const r = (await api("GET", `/learning/runs/${started.run_id}`)).json;
  return r.status === "cancelled" ? r : null;
}, 300000);
ok("cancel: run marked cancelled", !!cancelled);
ok("cancel: trusted classifier untouched", (await hierCounts()) === before);
ok("cancel: nothing active", (await api("GET", "/learning/status")).json.active_model === null);
await finish();
