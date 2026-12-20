const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const NM = process.env.NODE_MODULES, MODEL_DIR = process.env.MODEL_DIR;
const exp = JSON.parse(fs.readFileSync(process.env.EXPECTED, 'utf-8'));
(async () => {
  const b = await chromium.launch(); const ctx = await b.newContext();
  await ctx.route('https://cdn.jsdelivr.net/**', (r) => {
    const u = new URL(r.request().url()); const pkg = u.pathname.includes('onnxruntime-web') ? 'onnxruntime-web' : '@huggingface/transformers';
    return r.fulfill({ path: `${NM}/${pkg}/dist/${path.basename(u.pathname)}`, headers: { 'access-control-allow-origin': '*' } });
  });
  if (!process.env.MODEL_HOST) await ctx.route('https://huggingface.co/**', (r) => {
    const m = new URL(r.request().url()).pathname.match(/resolve\/main\/(.+)$/); const f = m && path.join(MODEL_DIR, m[1]);
    return f && fs.existsSync(f) ? r.fulfill({ path: f, headers: { 'access-control-allow-origin': '*' } }) : r.fulfill({ status: 404, body: '' });
  });
  const p = await ctx.newPage();
  await p.goto('http://127.0.0.1:8765/?debug' + (process.env.MODEL_HOST ? '&host=' + process.env.MODEL_HOST : ''), { waitUntil: 'load' });
  await p.waitForFunction(() => window.__debug, null, { timeout: 120000 });
  const got = await p.evaluate(async (t) => await window.__debug.model.predictProba(t), exp.texts);
  let maxDiff = 0, agree = 0;
  got.forEach((row, i) => { row.forEach((v, j) => { maxDiff = Math.max(maxDiff, Math.abs(v - exp.probs[i][j])); });
    agree += row.indexOf(Math.max(...row)) === exp.probs[i].indexOf(Math.max(...exp.probs[i])); });
  console.log('browser probs:', got.map((r) => r.map((v) => v.toFixed(3)).join('/')).join('  '));
  console.log(`max |browser - python| = ${maxDiff.toExponential(2)}, same label ${agree}/${got.length}`);
  await b.close(); process.exit(maxDiff < 1e-3 && agree === got.length ? 0 : 1);
})();
