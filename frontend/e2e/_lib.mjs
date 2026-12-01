// Shared helpers for the v0.3.0 UI scripts. Usage: node e2e/ui-<name>.mjs [BASE=http://127.0.0.1:8775] [OUTDIR]
// Runs ONLY against the dev backend (data-dev, port 8775). Refuses the live port 8765.
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';

export async function start(name) {
  const base = process.argv[2] || 'http://127.0.0.1:8775';
  const out = process.argv[3] || 'e2e-out';
  if (/:8765\b/.test(base)) { console.error('Refusing to run against the live app (8765).'); process.exit(2); }
  mkdirSync(out, { recursive: true });
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1500, height: 950 } });
  const errs = [], results = [];
  p.on('pageerror', (e) => errs.push('pageerror: ' + e.message));
  p.on('response', (r) => { if (r.url().includes('/api/') && r.status() >= 500) errs.push(r.status() + ' ' + r.url()); });
  const ok = (n, c, d = '') => { results.push(c ? 'PASS' : 'FAIL'); console.log((c ? 'PASS ' : 'FAIL ') + n + (d ? ' - ' + d : '')); };
  const skip = (n, why) => { results.push('SKIP'); console.log('SKIP ' + n + ' - ' + why); };
  const api = async (method, path, body) => {
    const r = await p.request.fetch(base + '/api' + path, { method, data: body, headers: body ? { 'Content-Type': 'application/json' } : undefined });
    let j = null; try { j = await r.json(); } catch { /* none */ }
    return { status: r.status(), json: j };
  };
  const finish = async () => {
    ok('no page errors or 5xx', errs.length === 0, errs.slice(0, 5).join(' | '));
    const f = results.filter((r) => r === 'FAIL').length;
    console.log(`${name}: ${results.filter((r) => r === 'PASS').length} passed, ${f} failed, ${results.filter((r) => r === 'SKIP').length} skipped`);
    await b.close();
    process.exit(f ? 1 : 0);
  };
  return { base, out, p, ok, skip, api, finish, body: async () => (await p.textContent('body')) || '' };
}
