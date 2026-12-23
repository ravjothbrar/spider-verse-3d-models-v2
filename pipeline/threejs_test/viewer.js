#!/usr/bin/env node
// Drives viewer/index.html in headless Chromium: every character, view and control, on desktop and mobile. Network is cut off.
// Usage: node viewer.js [--desktop | --mobile] [--shots dir]      exit code 1 on any failure
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');
const URL = 'file://' + path.resolve(__dirname, '../../viewer/index.html');
const si = process.argv.indexOf('--shots'), shots = si > 0 ? process.argv[si + 1] : null;
let failed = 0;
const ok = (c, what) => { if (!c) { failed++; console.log('  FAIL ' + what); } };

async function run(browser, tag, opts) {
  const ctx = await browser.newContext({ offline: true, ...opts }), page = await ctx.newPage(), log = [], requests = [];
  page.on('console', m => { if (!/GPU stall/.test(m.text())) log.push(m.text()); });
  page.on('pageerror', e => log.push(String(e)));
  page.on('request', q => { if (!/^(file|data):/.test(q.url())) requests.push(q.url()); });
  const state = () => page.evaluate(() => window.__viewer);
  const idle = async () => { await page.waitForFunction(() => window.__viewer && window.__viewer.loaded && !window.__viewer.moving, null, { timeout: 90000 }); await page.waitForTimeout(150); };
  const shot = n => shots ? page.screenshot({ path: path.join(shots, `${tag}_${n}.png`) }) : null;
  const click = s => page.click(s, { timeout: 60000 });
  const mobile = opts.viewport.width < 700, more = async open => { if (mobile && (await page.getAttribute('#btn-more', 'aria-expanded') === 'true') !== open) await click('#btn-more'); };
  await page.goto(URL); await idle();

  const ids = await page.evaluate(() => CHARACTERS.map(c => c.id));
  ok(ids.length === 9, 'nine characters');
  await page.evaluate(() => { if (window.__viewer.spin) document.getElementById('btn-spin').click(); });
  for (const id of ids) {
    await click(`${mobile ? '#strip' : '#list'} [data-char="${id}"]`);
    await page.waitForFunction(i => window.__viewer.id === i && document.title && !document.querySelector('#loading.on'), id); await page.waitForTimeout(100); await idle();
    for (const v of mobile ? ['front', 'face'] : ['front', 'threeQuarter', 'back', 'face', 'detail']) {
      await click(`[data-cam=${v}]`); await page.waitForTimeout(60); await idle();
      ok((await state()).view === v, `${id} ${v}`);
      const lit = await page.evaluate(() => { dirty = true; render(performance.now()); const g = gl, W = canvas.width, H = canvas.height, n = 200, p = new Uint8Array(n * n * 4); g.readPixels((W - n) / 2, (H - n) / 2, n, n, g.RGBA, g.UNSIGNED_BYTE, p); let lo = 255, hi = 0; for (let i = 0; i < p.length; i += 4) { const l = p[i] + p[i + 1] + p[i + 2]; lo = Math.min(lo, l / 3); hi = Math.max(hi, l / 3); } return hi - lo; });
      ok(lit > 12, `${id} ${v} looks blank (${lit})`);
      await shot(`${id}_${v}`);
    }
  }

  const active = s => page.waitForFunction(s => { const e = document.querySelector(s), c = getComputedStyle(e); return e.classList.contains('is-active') && c.backgroundColor === getComputedStyle(document.querySelector('.is-active[data-char]')).getPropertyValue('--primary').trim().replace(/^#(..)(..)(..)$/, (_, r, g, b) => `rgb(${[r, g, b].map(x => parseInt(x, 16)).join(', ')})`); }, s, { timeout: 20000 }).then(() => true, () => false);
  await click('[data-cam=front]'); await idle(); await more(true);
  for (const s of ['clay', 'normals', 'wire', 'pbr']) { await click(`[data-shade=${s}]`); await page.mouse.move(5, 5); await page.waitForTimeout(250); ok((await state()).shade === s && await active(`[data-shade=${s}]`), 'shade ' + s); await shot('shade_' + s); }
  for (const s of ['dramatic', 'bright', 'studio']) { await click(`[data-light=${s}]`); await page.mouse.move(5, 5); await page.waitForTimeout(250); ok((await state()).light === s && await active(`[data-light=${s}]`), 'light ' + s); await shot('light_' + s); }
  await page.fill('#exposure', '1.6'); ok((await state()).exposure === 1.6 && await page.textContent('#exposure-val') === '1.60', 'exposure');
  await click('[data-light=studio]');
  const spin = () => page.evaluate(() => document.getElementById('btn-spin').click());   // software GL is too busy while spinning for a hit-tested click
  await spin(); const y0 = await page.evaluate(() => cam.yaw); await page.waitForTimeout(600); ok(await page.evaluate(() => cam.yaw) > y0, 'spin turns the model'); await spin();
  const hidden = () => page.evaluate(() => document.body.classList.contains('no-ref')), h0 = await hidden();
  await click('#btn-ref'); ok(await hidden() !== h0, 'art toggle'); if (await hidden()) await click('#btn-ref');
  await more(false); await page.waitForTimeout(300);
  await shot('ref'); await click('#ref-zoom'); await page.waitForTimeout(300); ok(await page.evaluate(() => document.getElementById('ref').offsetWidth) > 200, 'art enlarges'); await shot('ref_large'); await click('#ref-zoom');
  await click('#btn-ref-close'); ok(await hidden(), 'art close');

  const box = { x: opts.viewport.width / 2 + (mobile ? 0 : 100), y: opts.viewport.height / 2 }, c0 = await page.evaluate(() => ({ yaw: cam.yaw, dist: cam.dist, y: cam.target[1] }));
  await page.mouse.move(box.x, box.y); await page.mouse.down(); await page.mouse.move(box.x + 80, box.y + 20, { steps: 4 }); await page.mouse.up();
  ok(await page.evaluate(() => cam.yaw) < c0.yaw, 'drag orbits');
  await page.mouse.down({ button: 'right' }); await page.mouse.move(box.x + 80, box.y + 90, { steps: 4 }); await page.mouse.up({ button: 'right' });
  ok(await page.evaluate(() => cam.target[1]) > c0.y, 'right-drag pans');
  await page.mouse.wheel(0, -300); await page.waitForTimeout(400); ok(await page.evaluate(() => cam.dist) < c0.dist, 'wheel zooms');
  await page.mouse.dblclick(box.x, box.y); await page.waitForTimeout(80); await idle(); ok((await state()).view === 'front', 'double-click resets');
  if (mobile) {
    const cdp = await ctx.newCDPSession(page), t = (type, d) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: d ? [{ x: box.x - d, y: box.y, id: 1 }, { x: box.x + d, y: box.y, id: 2 }] : [] }), d0 = await page.evaluate(() => cam.dist);
    await t('touchStart', 40); for (const d of [55, 70, 90]) await t('touchMove', d); await t('touchEnd'); await page.waitForTimeout(150);
    ok(await page.evaluate(() => cam.dist) < d0 * .8, 'pinch zooms');
  } else {
    await page.keyboard.press('1'); await page.waitForFunction(() => window.__viewer.id === CHARACTERS[0].id); await idle();
    await page.keyboard.press('ArrowRight'); await page.waitForFunction(() => window.__viewer.id === CHARACTERS[1].id); await idle();
    await page.keyboard.press('ArrowLeft'); await page.waitForFunction(() => window.__viewer.id === CHARACTERS[0].id); await idle();
    await page.keyboard.press('Space'); ok((await state()).spin, 'space spins'); await page.keyboard.press('Space');
    await page.keyboard.press('r'); ok(!await hidden(), 'R shows art');
    await click('#btn-collapse'); await page.waitForTimeout(400); await shot('collapsed'); ok(await page.isVisible('#reopen'), 'list collapses'); await click('#reopen'); await page.waitForTimeout(400); ok(!await page.isVisible('#reopen'), 'list reopens');
    await page.evaluate(() => { for (const c of CHARACTERS) select(c.id); }); await page.waitForTimeout(1500); await idle(); ok((await state()).id === 'the_spot' && (await page.textContent('#title')) === 'The Spot', 'rapid switching ends on the last pick');
  }
  const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth); ok(over <= 0, 'no horizontal overflow');
  ok(!log.length, 'console: ' + log.join(' | ')); ok(!requests.length, 'network: ' + requests.join(' '));
  console.log(`${tag}: done`);
  await ctx.close();
}

(async () => {
  if (shots) fs.mkdirSync(shots, { recursive: true });
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const only = process.argv.includes('--mobile') ? 'mobile' : process.argv.includes('--desktop') ? 'desktop' : null;
  if (only !== 'mobile') await run(browser, 'desktop', { viewport: { width: 1440, height: 900 } });
  if (only !== 'desktop') await run(browser, 'mobile', { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
  await browser.close();
  console.log(failed ? `${failed} checks FAILED` : 'all checks passed');
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error(e); process.exit(1); });
