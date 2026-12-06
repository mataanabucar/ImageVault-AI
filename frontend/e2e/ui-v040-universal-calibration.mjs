// Read-only checks against the isolated v0.4.0 acceptance preview.
import { strict as assert } from "node:assert";
import { start } from "./_lib.mjs";

const t = await start("universal classification");
const { base, p, api, ok } = t;
assert.equal(new URL(base).port, "8784", "Use the isolated v0.4.0 development preview");

const library = await api("GET", "/libraries");
assert.equal(library.json.active, "403b4210c98946e0ac17f0e867dc6bcc", "Open the General acceptance library");
const preview = await api("GET", "/hierarchy/preview");
ok("dry-run organization covers the indexed library", preview.json?.hierarchy.total === 2256
  && preview.json?.hierarchy.conflicts === 0);

const sourcePreviews = [];
p.on("request", (req) => {
  if (/\/api\/contents\/\d+\/preview/.test(new URL(req.url()).pathname)) sourcePreviews.push(req.url());
});

await p.goto(base + "/calibration?sample=trial");
const panel = p.getByTestId("calibration-panel");
const contentType = panel.getByLabel("Broad content type");
await contentType.waitFor();
ok("trial contains 18 learning images", await p.getByRole("navigation", { name: "Calibration items" }).locator("img").count() === 18);
ok("personal fields shown for the starting image", await panel.getByRole("region", { name: "Personal photography" }).isVisible());
ok("garment type starts hidden for personal images", (await panel.getByText("Garment type", { exact: true }).count()) === 0);
await contentType.selectOption("fashion");
ok("broad correction switches to fashion fields", await panel.getByText("Garment type", { exact: true }).isVisible());
await contentType.selectOption("technology");
ok("switching to technology shows equipment and hides garment fields",
  await panel.getByText("Equipment category", { exact: true }).isVisible()
  && await panel.getByText("Garment type", { exact: true }).count() === 0);
await contentType.selectOption("documents");
ok("document context shows optional text fields", await panel.getByText("Text presence", { exact: true }).isVisible());
await panel.getByRole("button", { name: "Use AI prediction" }).press("Enter");
ok("prefill preserves AI-assisted provenance in the form", await panel.getByRole("button", { name: "Save AI-assisted and next" }).isVisible());

await p.getByRole("button", { name: "Classification profiles" }).click();
const profiles = p.getByRole("dialog", { name: "Classification profiles" });
await profiles.getByRole("checkbox", { name: "Personal Photography" }).check();
await profiles.getByRole("checkbox", { name: "Custom", exact: true }).check();
ok("mixed profiles expose custom rules", await profiles.getByRole("checkbox", { name: "OCR and digital context" }).isVisible()
  && await profiles.getByRole("checkbox", { name: "General Purpose" }).isChecked());
await p.keyboard.press("Escape");
await p.getByRole("button", { name: "Archive impact" }).click();
await p.getByTestId("archive-impact").getByText("Hierarchical organization", { exact: false }).waitFor();
ok("the browser shows the dry-run preview", (await p.getByTestId("archive-impact").textContent()).includes("Unsorted"));

const trial = (await api("GET", "/calibration/items?sample=trial")).json.items;
let dismissed = null;
await p.route("**/api/calibration/items/*", async (route) => {
  assert.equal(route.request().method(), "PUT");
  assert.equal(route.request().postDataJSON().provenance, "human");
  dismissed = trial[0].content_id;
  await route.fulfill({ json: { content_id: dismissed, status: "confirmed" } });
});
await p.route("**/api/calibration/items?*", async (route) => {
  const response = await route.fetch();
  const body = await response.json();
  if (new URL(route.request().url()).searchParams.get("sample") === "trial" && dismissed !== null) {
    body.items = body.items.filter((item) => item.content_id !== dismissed);
  }
  await route.fulfill({ response, json: body });
});
await panel.getByRole("button", { name: "Start manual label" }).click();
await p.getByRole("combobox", { name: "Calibration status" }).selectOption("pending");
await panel.getByText("#" + trial[0].content_id, { exact: true }).waitFor();
await contentType.selectOption("personal");
await panel.getByRole("button", { name: "Confirm and next" }).click();
await panel.getByText("#" + trial[1].content_id, { exact: true }).waitFor();
ok("confirming with the Pending filter advances to the immediately next image", dismissed === trial[0].content_id);

await p.goto(base + "/calibration?sample=random&split=holdout");
await panel.getByText("Predictions are hidden", { exact: false }).waitFor();
ok("held-out workflow hides predictions and prohibits AI prefill",
  await panel.getByRole("button", { name: "Use AI prediction" }).count() === 0
  && (await p.getByRole("navigation", { name: "Calibration items" }).locator("img").count()) === 30);

const optIns = [];
await p.route("**/api/scan", async (route) => {
  optIns.push(route.request().postDataJSON().allow_cloud_downloads);
  await route.fulfill({ status: 409, contentType: "application/json", body: JSON.stringify({ detail: "Read-only browser test" }) });
});
await p.goto(base + "/sources");
const cloud = p.getByRole("checkbox", { name: "Allow downloads of cloud-only files on the next scan" });
await cloud.waitFor();
ok("cloud downloads start off", !(await cloud.isChecked()));
const scan = p.getByRole("button", { name: "Rescan all (incremental)" });
await Promise.all([p.waitForResponse((r) => r.url() === base + "/api/scan"), scan.click()]);
await cloud.check();
await Promise.all([p.waitForResponse((r) => r.url() === base + "/api/scan"), scan.click()]);
ok("scan requests require the explicit cloud opt-in", JSON.stringify(optIns) === "[false,true]");
ok("calibration used app thumbnails only", sourcePreviews.length === 0);
await t.finish();
