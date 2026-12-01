// Library switcher + Libraries page: create, switch from the header, backups, unregister. Dev backend only.
import { start } from './_lib.mjs';
const t = await start('library-switch');
const { p, base, ok, skip, api } = t;
const name = 'e2e-lib-' + Date.now() % 100000;

const list = await api('GET', '/libraries');
if (list.status !== 200) { skip('libraries endpoint', 'HTTP ' + list.status); await t.finish(); }
const startActive = list.json.active;

await p.goto(base + '/libraries'); await p.waitForTimeout(1200);
await p.getByPlaceholder('New library name').fill(name);
await p.getByRole('button', { name: /Create library/ }).click(); await p.waitForTimeout(1500);
ok('new library listed on Libraries page', (await t.body()).includes(name));

const sw = p.getByLabel('Active library');
ok('header switcher shows the new library', (await sw.locator('option').allTextContents()).some((x) => x.includes(name)));
const created = (await api('GET', '/libraries')).json.libraries.find((l) => l.name === name);
await sw.selectOption(created.id); await p.waitForTimeout(1800);
ok('switching activates it', (await api('GET', '/libraries')).json.active === created.id);
await p.screenshot({ path: t.out + '/library-switched.png' });

await p.goto(base + '/libraries'); await p.waitForTimeout(1200);
ok('active badge shown', /active/.test(await t.body()));
// backups: create + typed restore confirmation gate
await p.getByRole('button', { name: /Create backup now/ }).click(); await p.waitForTimeout(1500);
const bk = (await api('GET', '/backups')).json;
ok('backup created and listed', Array.isArray(bk) && bk.length >= 1 && (await t.body()).includes(bk[0].name), bk[0]?.name);
if (bk.length) {
  await p.getByRole('button', { name: /Restore\.\.\./ }).first().click(); await p.waitForTimeout(400);
  const restore = p.getByRole('button', { name: /^Restore$/ });
  ok('restore disabled until the name is typed', await restore.isDisabled());
  await p.getByPlaceholder(bk[0].name).fill('wrong');
  ok('restore still disabled for a wrong name', await restore.isDisabled());
  await p.getByPlaceholder(bk[0].name).fill(bk[0].name);
  ok('restore enabled after typing the exact name', !(await restore.isDisabled()));
  await p.keyboard.press('Escape');   // do not actually restore
}
// switch back and unregister the temp library (folder is kept by the backend)
await p.getByLabel('Active library').selectOption(startActive); await p.waitForTimeout(1500);
ok('switched back', (await api('GET', '/libraries')).json.active === startActive);
await p.goto(base + '/libraries'); await p.waitForTimeout(1000);
await p.locator('tr', { hasText: name }).getByTitle(/Unregister/).click(); await p.waitForTimeout(300);
await p.getByRole('button', { name: /^Unregister$/ }).click(); await p.waitForTimeout(1200);
ok('library unregistered', !(await api('GET', '/libraries')).json.libraries.some((l) => l.name === name));
await t.finish();
