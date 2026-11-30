// Drive the real Consolidation UI: dry-run plan -> execute with confirmation -> verify via API.
// node e2e/ui-export.mjs BASE DEST_DIR SHOT
import { chromium } from 'playwright';
const [base, dest, shot] = process.argv.slice(2);
const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1600, height: 950 } });
const fails = []; p.on('response', r => { if (r.url().includes('/api/') && r.status() >= 400) fails.push(r.status() + ' ' + r.url()); });
await p.goto(base + '/consolidation'); await p.waitForTimeout(1200);
await p.getByPlaceholder(/Destination folder/).fill(dest);
await p.getByRole('button', { name: 'Create plan' }).click(); await p.waitForTimeout(2500);
await p.getByRole('button', { name: /Execute copy/ }).click(); await p.waitForTimeout(500);
const copyBtn = p.getByRole('button', { name: /^Copy \d+ files$/ });
const disabledBefore = await copyBtn.isDisabled();
await p.getByLabel(/I reviewed the plan/).check(); await p.getByLabel(/Type COPY to confirm/).fill('COPY');
await copyBtn.click(); await p.waitForTimeout(6000);
await p.screenshot({ path: shot });
const exps = await (await p.request.get(base + '/api/exports')).json();
const e = exps.sort((a, b) => b.id - a.id)[0];
console.log(`confirm-gated=${disabledBefore} export#${e.id} state=${e.state} planned=${e.files_planned} copied=${e.files_copied} verified=${e.files_verified} errors=${e.errors}`);
console.log(fails.length ? 'HTTP errors: ' + fails.join(' | ') : 'no HTTP errors');
const ok = disabledBefore && e.state === 'completed' && e.files_verified === e.files_planned && e.errors === 0 && !fails.length;
console.log(ok ? 'PASS UI consolidation flow' : 'FAIL UI consolidation flow'); await b.close(); process.exit(ok ? 0 : 1);
