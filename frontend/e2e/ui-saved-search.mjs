// Saved searches/filters usable from Library and Search; unified search chips. Dev backend only.
import { start } from './_lib.mjs';
const t = await start('saved-search');
const { p, base, ok, skip, api } = t;
const probe = await api('GET', '/saved-searches');
if (probe.status !== 200) { skip('saved searches', 'HTTP ' + probe.status); await t.finish(); }
const name = 'e2e-filter-' + Date.now() % 100000, sname = 'e2e-search-' + Date.now() % 100000;

// Library: save the current filter
await p.goto(base + '/library'); await p.waitForTimeout(1500);
await p.getByRole('button', { name: /Save current/ }).click();
await p.getByPlaceholder('Name').fill(name);
await p.getByRole('button', { name: 'Save', exact: true }).click(); await p.waitForTimeout(1200);
ok('saved filter chip appears in Library', (await p.locator(`[data-saved="${name}"]`).count()) === 1);
let list = (await api('GET', '/saved-searches')).json;
ok('stored via API with kind=gallery', list.some((s) => s.name === name && s.kind === "gallery"));

// Search: chips, save a search, reload, reapply
await p.goto(base + '/search'); await p.waitForTimeout(1500);
const chips = p.getByTestId('mode-chips');
ok('four mode chips', (await chips.locator('.chip').count()) === 4);
await chips.locator('[data-mode=visual]').click();
ok('chip toggles off', !(await chips.locator('[data-mode=visual]').getAttribute('class')).includes('on'));
await chips.locator('[data-mode=visual]').click();
await p.getByPlaceholder(/Describe what you are looking for/).fill('beach sunset');
await p.getByRole('button', { name: /Save current/ }).click();
await p.getByPlaceholder('Name').fill(sname);
await p.getByRole('button', { name: 'Save', exact: true }).click(); await p.waitForTimeout(1200);
list = (await api('GET', '/saved-searches')).json;
const saved = list.find((s) => s.name === sname);
ok('search saved with query + modes', saved && saved.kind === 'search' && saved.query.q === 'beach sunset' && saved.query.modes.length === 4);
ok('Library filter chip visible on Search page', (await p.locator(`[data-saved="${name}"]`).count()) === 1);
await p.reload(); await p.waitForTimeout(1500);
await p.getByPlaceholder(/Describe what you are looking for/).fill('');
await p.locator(`[data-saved="${sname}"] span`).first().click(); await p.waitForTimeout(2500);
ok('applying a saved search restores the text', (await p.getByPlaceholder(/Describe what you are looking for/).inputValue()) === 'beach sunset');
const r = await api('POST', '/search', { q: 'beach', limit: 5 });
r.status === 200 ? ok('unified /search responds', Array.isArray(r.json.items)) : skip('unified search results', 'HTTP ' + r.status + ' (UI falls back to visual search)');
await p.screenshot({ path: t.out + '/search.png' });

// cleanup
for (const s of list.filter((s) => s.name === name || s.name === sname)) await api('DELETE', '/saved-searches/' + s.id);
ok('cleanup removed saved searches', !(await api('GET', '/saved-searches')).json.some((s) => s.name === name || s.name === sname));
await t.finish();
