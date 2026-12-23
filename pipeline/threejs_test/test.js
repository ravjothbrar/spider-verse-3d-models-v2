#!/usr/bin/env node
// Loads every GLB in models/ with three.js GLTFLoader in headless Chromium and checks it.
// Usage: npm install && node test.js [--shots dir] [name ...]      exit code 1 on any failure
const http = require('http'), fs = require('fs'), path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '../..');
const args = process.argv.slice(2), si = args.indexOf('--shots');
const shots = si >= 0 ? args.splice(si, 2)[1] : null;
const names = args.length ? args : fs.readdirSync(path.join(ROOT, 'models')).filter(f => f.endsWith('.glb')).map(f => f.slice(0, -4)).sort();
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.glb': 'model/gltf-binary', '.json': 'application/json' };

const server = http.createServer((req, res) => {
  const f = path.join(ROOT, path.normalize(decodeURIComponent(req.url.split('?')[0])));
  if (!f.startsWith(ROOT + path.sep) || !fs.existsSync(f) || !fs.statSync(f).isFile()) return res.writeHead(404).end();
  res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' });
  fs.createReadStream(f).pipe(res);
});

function check(r, log) {
  const bad = [];
  if (log.length) bad.push('console: ' + log.join(' | '));
  if (r.tris < 80000 || r.tris > 90000) bad.push('tris');
  if (!r.meshes || r.attributes.some(a => ['position', 'normal', 'uv', 'tangent'].some(k => !a.includes(k)))) bad.push('attributes');
  for (const [k, v] of Object.entries(r.textures)) if (!v || !v[0] || !v[1]) bad.push('texture:' + k);
  if (Math.abs(r.minY) > 0.002) bad.push('minY');
  if (r.coverage < 0.05 || r.contrast < 5) bad.push('blank frame');
  if (r.glError) bad.push('glError ' + r.glError);
  return bad;
}

(async () => {
  await new Promise(ok => server.listen(0, '127.0.0.1', ok));
  const base = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  if (shots) fs.mkdirSync(shots, { recursive: true });
  const row = c => console.log([16, 7, 9, 7, 11, 9, 9, 6].map((w, i) => String(c[i]).padEnd(w)).join(' ') + ' ' + c.slice(8).join(' '));
  row(['model', 'tris', 'min y', 'height', 'textures', 'tangents', 'coverage', 'result', '']);
  let failed = 0;
  for (const n of names) {
    const page = await browser.newPage({ viewport: { width: 480, height: 640 } }), log = [];
    page.on('console', m => { if (m.type() === 'error' || (m.type() === 'warning' && /THREE/.test(m.text()))) log.push(m.text()); });
    page.on('pageerror', e => log.push(String(e)));
    page.on('requestfailed', q => log.push('request failed ' + q.url()));
    try {
      await page.goto(base + '/pipeline/threejs_test/page.html');
      await page.waitForFunction('window.ready', null, { timeout: 30000 });
      const r = await page.evaluate(u => window.testModel(u), `/models/${encodeURIComponent(n)}.glb`);
      const bad = check(r, log), t = Object.values(r.textures);
      failed += bad.length > 0;
      row([n, r.tris, r.minY.toFixed(5), r.size[1].toFixed(3), `${t.filter(Boolean).length}/${t.length} ${(t[0] || ['-'])[0]}px`,
        r.attributes.every(a => a.includes('tangent')) ? 'yes' : 'NO', (100 * r.coverage).toFixed(1) + '%', bad.length ? 'FAIL' : 'pass', bad.join('; ')]);
      if (shots) await page.screenshot({ path: path.join(shots, n + '.png') });
    } catch (e) {
      failed++;
      row([n, '-', '-', '-', '-', '-', '-', 'FAIL', String(e).split('\n')[0], log.join(' | ')]);
    }
    await page.close();
  }
  await browser.close();
  server.close();
  console.log(failed ? `${failed} of ${names.length} FAILED` : `all ${names.length} passed`);
  process.exit(failed ? 1 : 0);
})();
