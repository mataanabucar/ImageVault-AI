// Settings: typed controls (no raw JSON), friendly labels, presets, AI mode, workflow toggles. Dev backend only.
import { start } from './_lib.mjs';
const t = await start('settings');
const { p, base, ok, skip, api } = t;
const before = (await api('GET', '/settings')).json;
const prefs0 = before.prefs;

await p.goto(base + '/settings'); await p.waitForTimeout(2000);
const root = p.getByTestId('settings-controls');
ok('settings controls panel present', await root.isVisible());
ok('boolean settings are checkboxes', (await root.locator('input[type=checkbox][data-key]').count()) >= 3);
ok('numeric settings are number inputs', (await root.locator('input[type=number][data-key]').count()) >= 3);
ok('AI mode is a select with friendly options', (await root.locator('select[data-key=ai_mode] option').allTextContents()).some((x) => /Balanced/.test(x)));
ok('no raw JSON editor for known keys', !/\{"/.test(await root.innerText()));
ok('friendly label shown', /Read text in images \(OCR\)/.test(await root.innerText()));

// edit one number + save
const ambig = root.locator('input[data-key=ambiguity_margin]');
if (await ambig.count()) {
  await ambig.fill('0.07');
  await p.getByRole('button', { name: 'Save', exact: true }).last().click(); await p.waitForTimeout(1200);
  const now = (await api('GET', '/settings')).json.prefs;
  ok('edited number saved', Math.abs(now.ambiguity_margin - 0.07) < 1e-9, String(now.ambiguity_margin));
  await api('PUT', '/settings', { prefs: { ambiguity_margin: prefs0.ambiguity_margin } });
} else skip('number edit', 'ambiguity_margin not in settings yet');

// presets
const presets = p.getByTestId('presets');
ok('four presets shown', (await presets.locator('button[data-preset]').count()) === 4);
await presets.locator('button[data-preset=max_accuracy]').click(); await p.waitForTimeout(2000);
let s = (await api('GET', '/settings')).json.prefs;
ok('Maximum Accuracy sets profile + advanced AI mode', s.performance_profile === 'max_accuracy' && s.ai_mode === 'advanced', `${s.performance_profile}/${s.ai_mode}`);
await presets.locator('button[data-preset=balanced]').click(); await p.waitForTimeout(2000);
s = (await api('GET', '/settings')).json.prefs;
ok('Balanced preset applies', s.performance_profile === 'balanced' && s.ai_mode === 'balanced', `${s.performance_profile}/${s.ai_mode}`);
await p.screenshot({ path: t.out + '/settings.png', fullPage: true });

// workflow toggles
const wf = await api('GET', '/workflow');
if (wf.status !== 200) skip('workflow toggles', 'HTTP ' + wf.status);
else {
  const box = p.getByTestId('workflow').locator('input[data-stage=captions]');
  const was = wf.json.stages.captions;
  await box.click(); await p.waitForTimeout(1200);
  ok('workflow toggle persisted', (await api('GET', '/workflow')).json.stages.captions === !was);
  await box.click(); await p.waitForTimeout(1000);
  ok('workflow toggle restored', (await api('GET', '/workflow')).json.stages.captions === was);
}
await api('PUT', '/settings', { prefs: { performance_profile: prefs0.performance_profile, ai_mode: prefs0.ai_mode } });
await t.finish();
