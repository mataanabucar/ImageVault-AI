// Model manager: lists models with size/VRAM, install/select/remove gating. Never installs or removes anything. Dev backend only.
import { start } from './_lib.mjs';
const t = await start('models');
const { p, base, ok, skip, api } = t;
const r = await api('GET', '/ai/models');
await p.goto(base + '/settings'); await p.waitForTimeout(2000);
if (r.status !== 200) {
  ok('graceful note when /ai/models is missing', /not available on this backend yet/.test(await t.body()), 'HTTP ' + r.status);
  skip('model listing', 'endpoint not available');
  await t.finish();
}
const root = p.getByTestId('model-manager');
ok('model manager visible', await root.isVisible());
const rows = await root.locator('tr[data-model]').count();
ok('every model from the API is listed', rows === r.json.length && rows > 0, `${rows} rows`);
const txt = await root.innerText();
ok('shows installed / in use badges', /installed/.test(txt) && (/in use/.test(txt) || r.json.every((m) => !m.active)));
ok('shows size and VRAM columns', /Size/.test(txt) && /VRAM/.test(txt));
const act = r.json.find((m) => m.active);
if (act) {
  const btn = root.locator(`tr[data-model="${act.id}"] button.danger`);
  ok('remove disabled for the model in use', await btn.isDisabled());
}
const rem = r.json.find((m) => m.installed && m.removable && !m.active);
if (rem) {
  await root.locator(`tr[data-model="${rem.id}"] button.danger`).click(); await p.waitForTimeout(300);
  ok('removal asks for confirmation', /Remove model/.test(await t.body()));
  await p.keyboard.press('Escape');   // cancel: nothing is removed
  ok('model still installed after cancel', (await api('GET', '/ai/models')).json.find((m) => m.id === rem.id)?.installed === true);
} else skip('removal confirmation', 'no removable model (shared-readonly models dir)');
await p.screenshot({ path: t.out + '/models.png' });
await t.finish();
