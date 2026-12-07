// v0.4.0 reference learning: manual precedence display, explicit unknown states, learning diagnostics.
// Runs against the isolated preview (8784). Label writes and suggestion decisions are intercepted (nothing saved);
// the only write is the documented "freeze configuration" setting.
import { strict as assert } from "node:assert";
import { start } from "./_lib.mjs";

const t = await start("reference learning");
const { base, p, api, ok, finish } = t;
assert.equal(new URL(base).port, "8784", "Use the isolated v0.4.0 development preview");
assert.equal((await api("GET", "/libraries")).json.active, "403b4210c98946e0ac17f0e867dc6bcc");

const items = (await api("GET", "/calibration/items?sample=targeted&limit=200")).json.items;
const random = (await api("GET", "/calibration/items?sample=random&limit=200")).json.items;
const i64 = items.findIndex((i) => i.content_id === 64), i629 = random.findIndex((i) => i.content_id === 629);
ok("API: #64 effective Unsorted, automatic Hand-Dyed", items[i64].destination.rel_dir === "Unsorted"
  && items[i64].automatic_destination.rel_dir.endsWith("Hand-Dyed Garments"));
ok("API: #629 fixed broad destination", random[i629].destination.rel_dir === "01 Garment Product Photography"
  && random[i629].destination.manual_decision?.scope === "fixed");

const puts = [];
await p.route("**/api/calibration/items/*", async (route) => {
  if (route.request().method() !== "PUT") return route.continue();
  puts.push(route.request().postDataJSON());
  await route.fulfill({ json: { content_id: 0, status: "confirmed" } });
});
await p.goto(base + "/calibration?sample=targeted");
const panel = p.getByTestId("calibration-panel");
const nav = p.getByRole("navigation", { name: "Calibration items" });
await nav.locator("img").first().waitFor();
await nav.locator(":scope > div").nth(i64).click();
await panel.getByText("#64", { exact: true }).waitFor();
const auto = panel.getByTestId("automatic-destination");
ok("#64 shows the automatic prediction apart from the saved decision",
  (await auto.textContent()).includes("Hand-Dyed") && (await panel.textContent()).includes("Unsorted"));

await p.goto(base + "/calibration?sample=random");
await nav.locator("img").first().waitFor();
await nav.locator(":scope > div").nth(i629).click();
await panel.getByText("#629", { exact: true }).waitFor();
ok("broad node offers fixed vs inferred scope", await panel.getByTestId("node-scope-fixed").isChecked()
  && await panel.getByTestId("node-scope-infer").isVisible());
const chip = panel.getByTestId("field-state-dye-unknown");
if (await chip.count()) {
  await chip.click();
  ok("unknown chip toggles on", (await chip.getAttribute("aria-pressed")) === "true");
} else ok("dye unknown chip present for a garment item", false);
await panel.getByTestId("node-scope-infer").check();
await panel.getByRole("button", { name: /Confirm and next|Save/ }).first().click();
await p.waitForTimeout(500);
const sent = puts.at(-1)?.label ?? {};
ok("save sends field_states and node_scope (intercepted)", sent.field_states?.dye === "unknown" && !("dye" in sent)
  && sent.node_scope === "infer", JSON.stringify(sent).slice(0, 200));

const decisions = [];
await p.route("**/api/calibration/correction-suggestions/*", async (route) => {
  decisions.push(route.request().postDataJSON());
  await route.fulfill({ json: { dismissed: 1 } });
});
await p.goto(base + "/calibration?sample=targeted");
await p.getByRole("button", { name: "Learning diagnostics" }).click();
const ld = p.getByTestId("learning-diagnostics");
await ld.waitFor();
await ld.getByTestId("ld-references").waitFor();
const text = await ld.textContent();
ok("diagnostics show 38 verified references and exclusion reasons", /38/.test(text) && (await ld.getByTestId("ld-references").textContent()).includes("Excluded references"));
ok("manual overrides are listed separately", (await ld.getByTestId("ld-overrides").textContent()).includes("Unsorted"));
ok("learned broad classifications listed", (await ld.getByTestId("ld-broad").locator("img").count()) > 0);
ok("history and caveat shown", await ld.getByTestId("ld-history").isVisible() && /not library accuracy/i.test(text));
const sug = ld.getByTestId("ld-suggestions");
await sug.getByRole("button", { name: "Dismiss" }).first().waitFor({ timeout: 15000 });
ok("suggested corrections need approval", (await sug.textContent()).toLowerCase().includes("approv"));
await sug.getByRole("button", { name: "Dismiss" }).first().click();
await p.waitForTimeout(300);
ok("dismiss posts a decision (intercepted)", decisions.at(-1)?.action === "dismiss");
await ld.getByTestId("ld-freeze").getByRole("button", { name: /Freeze/ }).click();
await p.waitForTimeout(800);
const frozen = (await api("GET", "/calibration/learning-diagnostics")).json;
ok("configuration frozen for independent evaluation", frozen.frozen && frozen.frozen_matches === true);
await p.screenshot({ path: t.out + "/v040-learning-diagnostics.png", fullPage: true });
await finish();
