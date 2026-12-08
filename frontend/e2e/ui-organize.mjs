// AI Organization page: browse, view, search, rename folders, move (single + group), edit names, regenerate.
// Usage: node e2e/ui-organize.mjs http://127.0.0.1:<port>   (run ONLY against a disposable library copy: it edits)
import { start } from './_lib.mjs';

const { base, p, ok, api, finish, body } = await start('ui-organize');
const resp = (part) => p.waitForResponse((r) => r.url().includes(part) && r.request().method() === 'POST');

await p.goto(base + '/organize');
await p.waitForSelector('text=Proposed folders');
ok('page renders with proposal banner', (await body()).includes('Proposal only'));

// browse: open a top-level folder
await p.locator('span[title="Maker Projects"]').first().click();
await p.waitForSelector('text=/Maker Projects — [1-9][0-9]* images/');
ok('browse folder', (await p.locator('input[type=checkbox]').count()) > 0,
   (await p.locator('text=/Maker Projects — [1-9][0-9]* images/').first().textContent()) || '');

// search descriptions/tags
await p.fill('input[placeholder="Search description, tags, names"]', 'derailleur');
await p.waitForTimeout(800);
const tiles = await p.locator('input[type=checkbox]').count();
ok('search finds derailleur images', tiles > 0, `${tiles} tiles`);

// view + edit one image: larger preview, filename, single move
await p.locator('input[type=checkbox]').first().locator('xpath=..').click();
await p.waitForSelector('text=Filename (without extension)');
const preview = await p.locator('img[src*="/preview?max=1600"]').count();
ok('details panel shows larger preview', preview === 1);
const nameInput = p.locator('text=Filename (without extension)').locator('xpath=following::input[1]');
await nameInput.fill('e2e-renamed-file');
let r = resp('/api/external/name');
await p.locator('button', { hasText: /^Save$/ }).last().click();
ok('edit filename', (await r).ok());
await p.fill('input[placeholder="e.g. Maker Projects/LED Lighting"]', 'E2E Test/Single');
r = resp('/api/external/destination');
await p.locator('button', { hasText: /^Move$/ }).click();
ok('move single image', (await r).ok());
await p.waitForSelector('span[title="E2E Test/Single"]');

// rename the new folder inline
await p.locator('span[title="E2E Test"]').locator('xpath=..').locator('button', { hasText: 'Rename' }).click();
const ren = p.locator('input:focus');
await ren.fill('E2E Renamed');
r = resp('/api/external/rename-folder');
await ren.press('Enter');
ok('rename folder', (await r).ok());
await p.waitForSelector('span[title="E2E Renamed/Single"]');

// group move from an exception group
await p.fill('input[placeholder="Search description, tags, names"]', '');
await p.locator('text=/^Uncertain: /').first().click();
await p.waitForTimeout(800);
await p.locator('button', { hasText: 'Select all on page' }).click();
await p.fill('input[placeholder="Move to…"]', 'E2E Renamed/Group');
r = resp('/api/external/destination');
await p.locator('button', { hasText: /^Move to…$/ }).click();
ok('group move', (await r).ok());

// regenerate the dry-run plan
r = resp('/api/external/regenerate');
await p.locator('button', { hasText: 'Regenerate preview & copy plan' }).click();
const regen = await (await r).json();
await p.waitForSelector('text=New plan id');
ok('regenerate dry-run plan', regen.plan && regen.plan.dry_run === 1 && regen.plan.files_planned === 485,
   `plan ${regen.plan && regen.plan.id}`);
const s = (await api('GET', '/external/summary')).json;
ok('edits recorded', s.owner_edits.moved >= 2 && s.owner_edits.renamed_files >= 1 && s.owner_edits.folder_renames.length >= 1);
await finish();
