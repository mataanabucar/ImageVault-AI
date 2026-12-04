// Bulk review UI flow: badges -> preview -> explicit confirmation -> apply -> verify. node e2e/ui-bulk.mjs BASE SHOTDIR
import { chromium } from 'playwright';
const [base, out] = process.argv.slice(2);
const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1700, height: 1000 } });
const errs = []; p.on('pageerror', e => errs.push(e.message)); p.on('response', r => { if (r.url().includes('/api/') && r.status() >= 400) errs.push(r.status() + ' ' + r.url()); });
const ok = (n, c, d = '') => console.log((c ? 'PASS ' : 'FAIL ') + n + (d ? ' — ' + d : ''));
await p.goto(base + '/duplicates?group=1'); await p.waitForTimeout(2500);
let t = await p.textContent('body');
ok('class badges shown', /Archival master/.test(t) && /Web-optimized derivative/.test(t) && /Compressed derivative/.test(t));
ok('protected badge shown', /protected/.test(t));
ok('archive vs source wording', /never removes or modifies source files/.test(t));
await p.screenshot({ path: out + '/dup-classes.png' });
await p.getByRole('button', { name: /Bulk review derivatives/ }).click(); await p.waitForTimeout(800);
const previewResp = p.waitForResponse(r => r.url().includes('/api/duplicates/bulk-review/preview') && r.ok());
await p.getByRole('button', { name: /^Preview$/ }).click(); await p.waitForTimeout(1500);
const preview = await (await previewResp).json();
const g1 = preview.groups.find(x => x.group_id === 1);
const apply = p.getByRole('button', { name: /Exclude \d+ from archive/ });
const name = await apply.textContent(); const n = Number(name.match(/\d+/)[0]);
ok('preview lists derivatives', n === 4, name);
ok('apply gated before confirmation', await apply.isDisabled());
await p.screenshot({ path: out + '/bulk-preview.png' });
await p.getByLabel(/I reviewed this preview/).check(); await p.getByLabel(/Type \d+ to confirm/).fill(String(n));
ok('apply enabled after confirmation', !(await apply.isDisabled()));
await apply.click(); await p.waitForTimeout(1500);
const g = await (await p.request.get(base + '/api/duplicates/groups/1')).json();
// D-17 / v0.3.1: bulk review excludes only redundant derivatives at or above min_confidence; keep-role
// trade-offs and lower-confidence derivatives (e.g. a half-size web copy, confidence ~0.70 < 0.90) stay in
// the kept set. The applied keep set must equal exactly the preview's keep set for this group.
const keptIds = g.members.filter(m => m.user_keep).map(m => m.content_id).sort((a, b) => a - b);
const wantIds = (g1 ? g1.keep_content_ids : []).slice().sort((a, b) => a - b);
const excludedIds = new Set((g1 ? g1.exclude : []).map(e => e.content_id));
ok('group reviewed: kept set == preview keep set', g.status === 'reviewed' && g1 && JSON.stringify(keptIds) === JSON.stringify(wantIds)
   && keptIds.every(id => !excludedIds.has(id)) && g.members.filter(m => m.user_keep).some(m => m.classification === 'archival_master'),
   g.members.filter(m => m.user_keep).map(m => m.classification).join(','));
await p.screenshot({ path: out + '/bulk-applied.png' });
ok('no page errors / HTTP errors', errs.length === 0, errs.join(' | '));
await b.close();
