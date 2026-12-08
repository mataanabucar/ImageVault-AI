// v0.5.0 hybrid vision intelligence: "Analyze & Improve" tab of the Learning Center.
// Runs ONLY against the DISPOSABLE preview (port 8787, data-dev/v050-disposable): it starts real local-vision runs,
// reviews a group, activates and rolls back. Needs the local vision server (tools/start_teacher_server.ps1).
// Usage: node e2e/ui-v050-hybrid.mjs http://127.0.0.1:8787 <outdir>
import { strict as assert } from "node:assert";
import { start } from "./_lib.mjs";

const t = await start("v050 hybrid");
const { base, out, p, api, ok, finish, body } = t;
assert.equal(new URL(base).port, "8787", "Use the disposable v0.5.0 preview only");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (fn, ms = 600000, step = 2000) => {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { const v = await fn(); if (v) return v; await sleep(step); }
  return null;
};
const coverage = async () => JSON.stringify((await api("GET", "/hierarchy/state")).json.coverage ?? null);
const calib = async () => JSON.stringify((await api("GET", "/learning/status")).json.human_anchors);

// baseline: a clean re-evaluation from cached evidence
const ev = (await api("POST", "/hierarchy/evaluate")).json;
await until(async () => ["completed", "failed"].includes((await api("GET", `/jobs/${ev.id}`)).json.state), 300000);
const before = await coverage();
const anchors = await calib();
const st = (await api("GET", "/hybrid/status")).json;
ok("API: vision server available, loopback, authenticated", st.teacher.available && st.teacher.authenticated
  && st.teacher.url.startsWith("http://127.0.0.1"), `${st.teacher.slots} slots ${st.teacher.runtime}`);
ok("API: nothing active", st.active_run === null);

await p.goto(base + "/learning");
await p.getByTestId("hybrid-tab").waitFor();
await p.getByTestId("hybrid-status").getByText(/available/i).first().waitFor({ timeout: 30000 });
ok("page: Analyze & Improve is the first tab", (await p.getByRole("tab").first().textContent()).includes("Analyze"));
ok("page: experimental note, nothing changes until activation", (await body()).includes("Nothing is moved"));
await p.screenshot({ path: `${out}/hybrid-start.png`, fullPage: true });

// ---- 1. unattended balanced run started from the UI (6 images, needs-review scope)
await p.getByRole("button", { name: /^Balanced/ }).click();
await p.getByRole("button", { name: "Needs review", exact: true }).click();
await p.getByRole("spinbutton", { name: "Max images" }).fill("6");
await p.getByRole("spinbutton", { name: "Hi-res passes" }).fill("2");
const prevMax = Math.max(0, ...(await api("GET", "/hybrid/runs")).json.runs.map((r) => r.id));
await p.getByTestId("hybrid-start").click();
const runs0 = await until(async () => {
  const rs = (await api("GET", "/hybrid/runs")).json.runs;
  return rs.length && rs[0].id > prevMax ? rs : null;
}, 30000, 500);
await p.getByTestId("hybrid-progress").waitFor({ timeout: 30000 });
const rid = runs0[0].id;
ok("run: created from the UI as balanced / needs_review", runs0[0].mode === "balanced"
  && runs0[0].config.scope.kind === "needs_review" && runs0[0].config.budgets.max_images === 6);
const done = await until(async () => {
  const r = (await api("GET", `/hybrid/runs/${rid}`)).json;
  return ["completed", "failed", "stopped", "cancelled"].includes(r.status) ? r : null;
});
ok("run: completed unattended", done?.status === "completed", `${done?.status} ${done?.summary?.stop_reason}`);
ok("run: image budget respected", done.progress.selected <= 6 && done.progress.selected > 0, String(done.progress.selected));
ok("run: never activated automatically", (await api("GET", "/hybrid/status")).json.active_run === null);
ok("run: trusted classifier unchanged", (await coverage()) === before);
ok("run: human decisions unchanged", (await calib()) === anchors);
const props = (await api("GET", `/hybrid/runs/${rid}/proposals?limit=200`)).json.items;
ok("run: every analysed image has a structured observation", props.filter((x) => x.passes > 0)
  .every((x) => x.observations["staged@th"] && x.observations["staged@th"].method === "staged"));
ok("run: proposals use only the hybrid decision vocabulary", props.every((x) =>
  ["keep", "confirm", "refine", "fill", "correct", "unresolved", "blocked"].includes(x.decision)));
await p.getByTestId("hybrid-proposals").waitFor({ timeout: 30000 });
await p.getByTestId("hybrid-preview").waitFor({ timeout: 30000 });
ok("page: proposals and before/after preview shown", true);
{ const t = await p.getByTestId("hybrid-proposals").textContent();
  ok("page: AI proposals never labelled verified (only the 'not verified' disclaimer)",
    !/verified/i.test(t.replace(/not verified/gi, "")) && /not verified/i.test(t)); }
await p.screenshot({ path: `${out}/hybrid-results.png`, fullPage: true });

// ---- 2. a second run reuses cached observations
const r2 = (await api("POST", "/hybrid/runs", { mode: "balanced", scope: { kind: "needs_review" }, budgets: { max_images: 6 } })).json;
const d2 = await until(async () => {
  const r = (await api("GET", `/hybrid/runs/${r2.run_id}`)).json;
  return ["completed", "failed", "stopped", "cancelled"].includes(r.status) ? r : null;
});
ok("cache: identical second run reuses observations", d2.progress.cached >= d2.progress.selected - 1,
  `cached ${d2.progress.cached} of ${d2.progress.selected}`);

// ---- 3. group review in the UI
const groups = (await api("GET", `/hybrid/runs/${r2.run_id}/groups`)).json;
if (groups.groups.length) {
  await p.reload();
  await p.getByTestId("hybrid-tab").waitFor();
  const g = groups.groups[0];
  const card = p.getByTestId(`group-${g.id}`);
  await card.waitFor({ timeout: 30000 });
  await card.getByRole("button").first().click();
  const dlg = p.getByRole("dialog");
  ok("group dialog: similarity is not duplication; members not individually verified",
    /not duplicat/i.test(await dlg.textContent()) && /not individually/i.test(await dlg.textContent()));
  await dlg.getByRole("button", { name: "Approve proposed classification" }).click();
  const reviewed = await until(async () => {
    const items = (await api("GET", `/hybrid/runs/${r2.run_id}/proposals?limit=200`)).json.items;
    return items.some((x) => g.members.includes(x.content_id) && ["approved", "excluded"].includes(x.review_state));
  }, 30000, 1000);
  ok("group review: decision recorded as a group decision", !!reviewed);
} else ok("group review: no open groups in this small run (nothing to review)", true);

// ---- 4. pause / resume / cancel; a cancelled run can never be activated
// large enough that the cancel lands mid-run (uncached images on this disposable copy)
const r3 = (await api("POST", "/hybrid/runs", { mode: "deep", scope: { kind: "library" }, chunk: 2, hires: false,
  budgets: { max_images: 400 } })).json;
const prog = async () => (await api("GET", `/hybrid/runs/${r3.run_id}`)).json.progress?.done ?? 0;
await until(async () => (await prog()) > 0, 300000, 1000);
ok("pause: accepted", (await api("POST", `/jobs/${r3.job_id}/pause`)).status === 200);
let n1 = await prog();
for (let prev = -1; n1 !== prev; ) { prev = n1; await sleep(30000); n1 = await prog(); }
await sleep(15000);
ok("pause: no progress while paused", (await prog()) === n1, `${n1}`);
ok("resume: accepted", (await api("POST", `/jobs/${r3.job_id}/resume`)).status === 200);
ok("resume: processing continues", !!(await until(async () => (await prog()) > n1, 300000, 1000)));
ok("cancel: accepted", (await api("POST", `/jobs/${r3.job_id}/cancel`)).status === 200);
const c3 = await until(async () => (await api("GET", `/hybrid/runs/${r3.run_id}`)).json.status === "cancelled", 300000);
ok("cancel: run marked cancelled", !!c3);
ok("cancel: activation refused (409)", (await api("POST", `/hybrid/runs/${r3.run_id}/activate`)).status === 409);
ok("cancel: run reported as not activatable", (await api("GET", `/hybrid/runs/${r3.run_id}`)).json.activatable === false);
ok("cancel: nothing active", (await api("GET", "/hybrid/status")).json.active_run === null);

// ---- 5. explicit activation and rollback through the UI (disposable data)
await p.reload();
await p.getByTestId("hybrid-tab").waitFor();
const sel = p.getByTestId("hybrid-run-select");
await sel.locator("tbody tr").filter({ has: p.locator("td", { hasText: new RegExp(`^#${rid}$`) }) })
  .getByRole("button", { name: "Open" }).click();
await p.getByTestId("hybrid-activate").click();
const adlg = p.getByRole("dialog");
ok("activation dialog: human decisions win, archive previews go stale", /human/i.test(await adlg.textContent())
  && /stale/i.test(await adlg.textContent()));
const act = p.waitForResponse((r) => r.url().includes(`/api/hybrid/runs/`) && r.url().endsWith("/activate"), { timeout: 300000 });
await adlg.getByRole("button", { name: /^Activate/ }).click();
const actRes = await act;
const activatedId = Number(actRes.url().split("/runs/")[1].split("/")[0]);
ok("activation: explicit, run active", actRes.status() === 200 && (await api("GET", "/hybrid/status")).json.active_run === activatedId,
  `run ${activatedId}`);
ok("activation: human decisions unchanged", (await calib()) === anchors);
await p.reload();
await p.getByTestId("hybrid-rollback").click();
const rb = p.waitForResponse((r) => r.url().includes("/api/hybrid/rollback"), { timeout: 300000 });
await p.getByRole("dialog").getByRole("button", { name: "Roll back" }).click();
ok("rollback: request succeeded", (await rb).status() === 200);
ok("rollback: nothing active", (await api("GET", "/hybrid/status")).json.active_run === null);
ok("rollback: automatic classification restored", (await coverage()) === before);
await p.screenshot({ path: `${out}/hybrid-after-rollback.png`, fullPage: true });
await finish();
