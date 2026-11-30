// Playwright UI validation against a running, populated backend: node e2e/ui-smoke.mjs BASE OUTDIR
import { chromium } from 'playwright';
const [base, out] = [process.argv[2], process.argv[3]];
const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1600, height: 950 } });
const errs = [], res = [];
p.on('pageerror', e => errs.push('pageerror: ' + e.message));
p.on('console', m => { if (m.type() === 'error' && !m.text().includes('404')) errs.push('console: ' + m.text()); });
p.on('response', r => { if (r.url().includes('/api/') && r.status() >= 500) errs.push(r.status() + ' ' + r.url()); });
const ok = (n, c, d = '') => { res.push([n, !!c]); console.log((c ? 'PASS ' : 'FAIL ') + n + (d ? ' — ' + d : '')); };
const body = async () => (await p.textContent('body')) || '';

await p.goto(base + '/'); await p.waitForTimeout(2500);
let t = await body(); ok('dashboard shows stats + GPU', /RTX 4060 Ti|4060/.test(t) && /unique/i.test(t), '');
await p.screenshot({ path: out + '/dashboard.png' });

await p.goto(base + '/sources'); await p.waitForTimeout(1500); t = await body();
ok('sources lists folder source + add folders', /Add folders/i.test(t) && /lib/.test(t));
await p.screenshot({ path: out + '/sources.png' });

await p.goto(base + '/library'); await p.waitForTimeout(2000);
const tiles = await p.locator('img[alt]').count(); ok('library renders thumbnails', tiles >= 10, tiles + ' imgs');
await p.locator('img[alt]').first().click(); await p.keyboard.press('ArrowRight'); await p.keyboard.press('Enter'); await p.waitForTimeout(1200);
t = await body(); ok('keyboard nav opens details panel', /BLAKE3|blake3|Quality|EXIF/i.test(t));
await p.screenshot({ path: out + '/library.png' });

await p.goto(base + '/duplicates'); await p.waitForTimeout(2000); t = await body();
ok('duplicates shows confirmed groups', /confirmed/i.test(t));
const groupItems = p.locator('text=/visual/').first(); await groupItems.click(); await p.waitForTimeout(1500); t = await body();
ok('visual group detail: recommendation + metrics', /recommended/i.test(t) && /JPEG q|Resolution/i.test(t));
await p.screenshot({ path: out + '/duplicates.png' });

for (const r of ['categories', 'people', 'search', 'exclusions', 'consolidation', 'settings']) {
  await p.goto(base + '/' + r); await p.waitForTimeout(1200); await p.screenshot({ path: `${out}/${r}.png` });
}
await p.goto(base + '/categories'); await p.waitForTimeout(1500); t = await body(); ok('categories show AI counts', /Nature|Illustrations/.test(t));
await p.goto(base + '/exclusions'); await p.waitForTimeout(1000); await p.getByText('Excluded folders').click(); await p.waitForTimeout(1200); t = await body(); ok('exclusions show pruned dirs', /node_modules|Windows|steamapps/i.test(t));
await p.goto(base + '/search'); await p.waitForTimeout(800);
const box = p.getByPlaceholder(/Describe what you are looking for/);
await box.fill('a forest landscape'); await box.press('Enter'); await p.waitForTimeout(6000); t = await body();
ok('semantic search renders scored results', /similarity/i.test(t) && (await p.locator('img').count()) > 3);
await p.screenshot({ path: out + '/search-results.png' });
const before = await p.evaluate(() => getComputedStyle(document.body).backgroundColor);
await p.locator('button[title*="heme"], button[aria-label*="heme"]').first().click().catch(() => {}); await p.waitForTimeout(400);
const after = await p.evaluate(() => getComputedStyle(document.body).backgroundColor);
ok('theme toggle switches light/dark', before !== after, `${before} -> ${after}`);
await p.screenshot({ path: out + '/search-light.png' });
ok('no page/console errors or 5xx', errs.length === 0, errs.slice(0, 5).join(' | '));
console.log(`${res.filter(r => r[1]).length}/${res.length} UI checks passed`); await b.close();
