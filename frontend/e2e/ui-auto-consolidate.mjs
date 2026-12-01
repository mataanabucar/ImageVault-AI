// One-click consolidation: AI best version per group -> plan -> copy. node e2e/ui-auto-consolidate.mjs BASE SHOTDIR DEST
import { chromium } from 'playwright';
const [base, out, dest] = process.argv.slice(2);
const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1500, height: 1100 } });
const errs = []; p.on('pageerror', e => errs.push(e.message)); p.on('response', r => { if (r.url().includes('/api/') && r.status() >= 400) errs.push(r.status() + ' ' + r.url()); });
const ok = (n, c, d = '') => console.log((c ? 'PASS ' : 'FAIL ') + n + (d ? ' — ' + d : ''));
await p.goto(base + '/consolidation'); await p.waitForTimeout(2000);
const panel = p.getByTestId('auto-consolidate');
ok('one-click panel shown', await panel.isVisible());
const replace = panel.getByText(/Let the AI re-decide/);
ok('offers to re-decide earlier decisions', await replace.isVisible());
await replace.click(); await p.waitForTimeout(1200);
const summary = await panel.textContent();
const m = summary.match(/(\d+) duplicate groups get their best version chosen automatically; (\d+) extra copies/);
ok('preview summary', m && Number(m[1]) > 0 && Number(m[2]) > 0, m ? m[0] : summary.slice(0, 200));
await panel.getByPlaceholder(/destination folder/).fill(dest);
await p.screenshot({ path: out + '/auto-panel.png' });
await panel.getByRole('button', { name: /Consolidate now/ }).click(); await p.waitForTimeout(500);
const go = p.getByRole('button', { name: /^Consolidate$/ });
ok('copy gated by confirmation', await go.isDisabled());
await p.getByLabel(/My original files stay exactly where they are/).check();
await go.click();
let ex = null;
for (let i = 0; i < 90; i++) {
  await p.waitForTimeout(1000);
  const list = await (await p.request.get(base + '/api/exports')).json();
  ex = list.sort((a, c) => c.id - a.id)[0];
  if (ex && ex.state === 'completed') break;
}
ok('export completed', ex && ex.state === 'completed', ex ? `${ex.state}, ${ex.files_verified} verified` : 'none');
const s = await (await p.request.get(base + '/api/duplicates/summary')).json();
ok('groups decided by AI', s.dismissed === 0 && s.reviewed > 0, JSON.stringify(s));
const st = await (await p.request.get(base + "/api/stats")).json();
const skipped = st.unique_contents - ex.files_verified;
ok('duplicate copies left out of archive', skipped >= Number(m[2]), `${skipped} skipped`);
await p.screenshot({ path: out + '/auto-done.png' });
ok('no page errors / HTTP errors', errs.length === 0, errs.join(' | '));
await b.close();
