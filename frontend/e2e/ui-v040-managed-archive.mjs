import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect } from '@playwright/test';
import { start } from './_lib.mjs';

const root = process.env.IMAGEVAULT_BROWSER_FIXTURE;
assert.ok(root, 'Set IMAGEVAULT_BROWSER_FIXTURE to a dedicated fixture directory.');
const t = await start('Managed archive browser validation');
const { p, base, api, ok } = t;
const archiveRoot = join(root, 'archive');
const fixtures = join(root, 'fixtures');
const button = (name) => p.getByRole('button', { name, exact: true });

const call = async (method, route, body, status = 200) => {
  const result = await api(method, route, body);
  assert.equal(result.status, status, method + ' ' + route + ': ' + JSON.stringify(result.json));
  return result.json;
};
const waitJob = async (job) => expect.poll(async () => (await call('GET', '/jobs/' + job.id)).state,
  { timeout: 60000 }).toBe('completed');
const snapshot = (folder) => Object.fromEntries(readdirSync(folder, { recursive: true, withFileTypes: true })
  .filter((entry) => entry.isFile()).map((entry) => {
    const path = join(entry.parentPath, entry.name);
    return [path, [createHash('sha256').update(readFileSync(path)).digest('hex'), statSync(path).mtimeMs]];
  }));

try {
  const health = await call('GET', '/health');
  assert.equal(realpathSync(health.data_dir), realpathSync(join(root, 'app')));
  assert.deepEqual(await call('GET', '/archives'), []);
  assert.deepEqual(await call('GET', '/sources'), []);
  const original = snapshot(fixtures);
  const source = await call('POST', '/sources', { path: join(fixtures, 'Downloads'), label: 'Synthetic source' });
  await waitJob(await call('POST', '/scan', { source_ids: [source.id], run_ai: false, run_dedup: false }));
  const exported = await call('POST', '/exports/plan', { dest_root: archiveRoot, layout: 'organized' });
  await waitJob(await call('POST', '/exports/' + exported.id + '/execute?confirm=true'));
  const items = (await call('GET', '/exports/' + exported.id + '/items?status=verified')).items;
  assert.ok(items.length >= 2);
  const originalArchive = snapshot(archiveRoot);

  await p.goto(base + '/archives');
  await button('Adopt existing archive...').click();
  await p.getByPlaceholder(/Existing archive folder/).fill(archiveRoot);
  await p.getByLabel('Created by export (optional)').selectOption(String(exported.id));
  await p.getByLabel('Archive name').fill('Adopted fixture archive');
  await button('Scan folder (read-only)').click();
  await p.getByLabel(/Claim all verified files/).check({ timeout: 60000 });
  await button('Adopt selected files (no files will be changed)').click();
  await expect(p.getByTestId('archive-card')).toBeVisible();
  const [archive] = await call('GET', '/archives');
  assert.deepEqual(snapshot(archiveRoot), originalArchive);
  const archivePath = '/archives/' + archive.id;

  const preview = async () => {
    await button('Check for changes').click();
    await expect(p.getByTestId('sync-preview')).toBeVisible({ timeout: 60000 });
    const fresh = await call('GET', archivePath);
    return call('GET', archivePath + '/plans/' + fresh.latest_plan_id);
  };
  const back = () => button('Back to archives').click();
  const apply = async (n) => {
    await button('Apply ' + n + ' selected changes...').click();
    await p.getByRole('dialog').getByRole('button', { name: 'Apply ' + n + ' changes', exact: true }).click();
    await expect(p.getByText('Sync finished.', { exact: true })).toBeVisible({ timeout: 60000 });
    await back();
  };
  const unchanged = await preview();
  assert.equal(unchanged.summary.copy, 0);
  assert.equal(unchanged.summary.unchanged, items.length);
  ok('adoption and the first sync preview keep all unchanged copies', true);
  await back();

  const category = await call('POST', '/categories', { name: 'Corrected category', organizational: true });
  await call('PUT', '/organization/' + items[0].content_id, { primary_category_id: category.id });
  const relocation = await preview();
  assert.equal(relocation.summary.move, 1);
  assert.equal(relocation.summary.copy, 0);
  const move = relocation.ops.find((op) => op.op === 'move');
  assert.ok(move.to_rel.startsWith('Corrected category'));
  await apply(1);
  assert.ok(!existsSync(join(archiveRoot, move.from_rel)));
  assert.ok(existsSync(join(archiveRoot, move.to_rel)));
  ok('corrected category proposes and applies one managed-copy relocation', true);

  const untracked = join(archiveRoot, 'keep.txt');
  writeFileSync(untracked, 'untracked archive file');
  writeFileSync(items[1].dest_path, 'externally modified archive copy');
  await p.goto(base + '/library?content=' + items[0].content_id);
  const filename = p.getByLabel('Archive filename (without extension)');
  await filename.fill('Renamed managed copy');
  await button('Save filename').click();
  await expect(p.getByText('Filename saved for the next sync preview.')).toBeVisible();
  await p.reload();
  await expect(filename).toHaveValue('Renamed managed copy');
  await p.goto(base + '/archives');
  const rename = await preview();
  assert.equal(rename.summary.rename, 1);
  assert.ok(rename.summary.conflict >= 1);
  assert.equal(rename.summary.copy, 0);
  const renamed = rename.ops.find((op) => op.op === 'rename' && op.from_rel === move.to_rel);
  assert.ok(renamed);
  await apply(rename.summary.rename);
  assert.ok(!existsSync(join(archiveRoot, renamed.from_rel)));
  assert.ok(existsSync(join(archiveRoot, renamed.to_rel)));
  assert.equal(readFileSync(untracked, 'utf8'), 'untracked archive file');
  assert.equal(readFileSync(items[1].dest_path, 'utf8'), 'externally modified archive copy');

  const filenamePath = archivePath + '/filenames/' + items[0].content_id;
  await call('PUT', filenamePath, { name: null });
  const stale = await preview();
  await call('PUT', filenamePath, { name: 'Renamed managed copy' });
  await call('POST', archivePath + '/plans/' + stale.id + '/execute', { token: stale.token, confirm: true }, 409);
  assert.deepEqual(snapshot(fixtures), original);
  ok('managed rename, conflicts, stale approval and source preservation', true);
} catch (error) {
  await p.screenshot({ path: join(t.out, 'managed-archive-failure.png'), fullPage: true });
  ok('managed archive browser workflow', false, String(error));
}
await t.finish();
