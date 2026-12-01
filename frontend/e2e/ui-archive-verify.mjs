// Archive verification panel on Consolidation, Storage page, review queue. Read-only against the dev backend.
import { start } from './_lib.mjs';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
const t = await start('archive-verify');
const { p, base, ok, skip, api } = t;

const v = await api('GET', '/archive/verifications');
await p.goto(base + '/consolidation'); await p.waitForTimeout(1500);
if (v.status !== 200) {
  ok('graceful note when archive verify is missing', /not available on this backend/.test(await t.body()), 'HTTP ' + v.status);
} else {
  const panel = p.getByTestId('verify-archive');
  ok('Verify archive panel visible', await panel.isVisible());
  const go = panel.getByRole('button', { name: 'Verify archive', exact: true });
  ok('verify disabled without a folder', await go.isDisabled());
  // small scratch folder with one file: verification only reads it
  const dir = mkdtempSync(join(tmpdir(), 'iv-verify-'));
  writeFileSync(join(dir, 'a.txt'), 'x');
  await panel.getByPlaceholder(/Archive folder/).fill(dir);
  ok('verify enabled with a folder', !(await go.isDisabled()));
  await go.click(); await p.waitForTimeout(4000);
  const after = (await api('GET', '/archive/verifications')).json;
  ok('verification recorded', after.length > v.json.length, `${after.length} total`);
  if (after.length) {
    await p.reload(); await p.waitForTimeout(2000);
    const res = p.getByTestId('verify-results');
    ok('results shown with totals and status filter', (await res.count()) > 0 && (await res.getByLabel('Status filter').count()) > 0);
    const csv = await p.request.get(base + `/api/archive/verifications/${after[0].id}/report.csv`);
    ok('CSV report downloadable', csv.status() === 200, 'HTTP ' + csv.status());
    ok('CSV link in the UI', (await res.locator('a[href$="report.csv"]').count()) === 1);
  }
  await p.screenshot({ path: t.out + '/verify.png', fullPage: true });
}

// Storage page + review queue
const s = await api('GET', '/storage/summary');
await p.goto(base + '/storage'); await p.waitForTimeout(1500);
if (s.status === 200) {
  ok('storage summary rendered', /Where the space goes/.test(await t.body()) && /Database/.test(await t.body()));
  await p.locator('button[data-clear=thumbs]').click(); await p.waitForTimeout(300);
  ok('cache clear needs confirmation', /Clear <b>|Clear thumbnails/i.test(await t.body()) || /of the active library/.test(await t.body()));
  await p.keyboard.press('Escape');
  ok('recommendations marked report-only', /report only/i.test(await t.body()));
} else skip('storage page', 'HTTP ' + s.status);
await p.goto(base + '/dashboard'); await p.waitForTimeout(1500);
(await api('GET', '/workflow/review-queue')).status === 200
  ? ok('review queue panel on dashboard', await p.getByTestId('review-queue').isVisible())
  : skip('review queue', 'endpoint missing');
await t.finish();
