// End-to-end checks of the web features ported from the Mac app (colour LUT, horizon lock v2, batch queue, gyro
// health), in the REAL app: headless Chrome drives the page (vite dev server on 127.0.0.1, or --prod for the built
// app), opens clips through the file inputs, exports through the UI (OPFS sink -> download) and checks the MP4s with
// ffprobe / ffmpeg.
//
//   node test/features.e2e.mjs [--only lut,horizon,batch,health] [--clip PATH] [--clip2 PATH] [--range 0:89]
//                              [--o4 PATH] [--out DIR] [--keep] [--prod]
//
// Never opens a visible window (--headless=new). Outputs go to ~/Library/Application Support/Stillpoint/scratch/webfeat
// and are deleted at the end unless --keep.
import { createServer, build as viteBuild, preview } from 'vite';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { mkdirSync, existsSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { launch } from './chrome.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? (args[i + 1] && !args[i + 1].startsWith('--') ? args[i + 1] : true) : d; };
const O3 = process.env.STILLPOINT_O3_DIR ?? join(homedir(), 'Desktop/untitled folder 4');
const CLIP = opt('clip', join(O3, 'DJI_0026.MP4'));
const CLIP2 = opt('clip2', join(O3, 'DJI_0026.MP4'));
const O4 = opt('o4', '');
const RANGE = String(opt('range', '0:89')).split(':').map(Number);
const ONLY = String(opt('only', 'lut,horizon,batch,health')).split(',');
const OUT = opt('out', join(homedir(), 'Library/Application Support/Stillpoint/scratch/webfeat'));
const KEEP = !!opt('keep', false);
const PROD = !!opt('prod', false);
mkdirSync(OUT, { recursive: true });
const dlDir = join(OUT, 'downloads');
rmSync(dlDir, { recursive: true, force: true });
mkdirSync(dlDir, { recursive: true });
const log = (...a) => console.log(`[feat ${(performance.now() / 1000).toFixed(1)}s]`, ...a);

const root = fileURLToPath(new URL('..', import.meta.url));
let server, base;
if (PROD) {
  const outDir = join(OUT, 'build/stillpoint/app');
  await viteBuild({ root, configFile: join(root, 'vite.config.ts'), base: '/stillpoint/app/', logLevel: 'error', build: { outDir, emptyOutDir: true } });
  server = await preview({ root, configFile: join(root, 'vite.config.ts'), base: '/stillpoint/app/', build: { outDir }, preview: { port: 0, host: '127.0.0.1' }, logLevel: 'error' });
  base = server.resolvedUrls.local[0];
  if (!base.endsWith('/stillpoint/app/')) base = base.replace(/\/?$/, '/') + 'stillpoint/app/';
} else {
  server = await createServer({ configFile: join(root, 'vite.config.ts'), root, server: { port: 0, host: '127.0.0.1', hmr: false, watch: { ignored: ['**/*'] } }, logLevel: 'error' });
  await server.listen();
  base = server.resolvedUrls.local[0];
}
log('serving', base);

const results = {};
const failures = [];
const check = (name, ok, detail) => { results[name] = { ok: !!ok, detail }; log(ok ? 'PASS' : 'FAIL', name, detail ?? ''); if (!ok) failures.push(name); };

const browser = await launch();
let page, cdp, evShown = 0;
const downloads = new Map();

async function freshPage(query = {}) {
  if (page) await page.close();
  page = await browser.newPage();
  evShown = 0;
  page.on('console', m => { const t = m.text(); if (m.type() === 'error') console.log('[page]', m.type(), t.slice(0, 300)); });
  page.on('pageerror', e => console.log('[pageerror]', e.message));
  cdp = await browser.target().createCDPSession();
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: dlDir, eventsEnabled: true });
  cdp.on('Browser.downloadWillBegin', e => downloads.set(e.guid, { name: e.suggestedFilename, state: 'started' }));
  cdp.on('Browser.downloadProgress', e => { const d = downloads.get(e.guid); if (d) d.state = e.state; });
  const qs = new URLSearchParams({ sink: 'opfs', sp_vision: 'off', ...query });
  await page.goto(`${base}?${qs}`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__stillpoint?.view === 'landing' && window.__stillpoint?.gpu, { timeout: 60000 });
}

async function waitFor(label, fnSrc, timeout = 600000) {
  const t0 = performance.now();
  let lastPrint = 0;
  for (;;) {
    const s = await page.evaluate(`(() => { const d = window.__stillpoint; return { ok: !!(${fnSrc}), err: d.error, ev: d.events.slice() }; })()`);
    for (const e of s.ev.slice(evShown)) if (!/^\S+ (frame|encoder)/.test(e)) log('[app]', e);
    evShown = s.ev.length;
    if (s.ok) return;
    if (s.err) throw new Error(`${label}: page error: ${s.err}`);
    if (performance.now() - t0 > timeout) throw new Error(`${label}: timeout`);
    if (performance.now() - lastPrint > 15000) { lastPrint = performance.now(); log(`waiting for ${label}…`); }
    await new Promise(r => setTimeout(r, 400));
  }
}

async function openClip(path) {
  const input = await page.$('#file-input');
  await input.uploadFile(path);
  await waitFor('opened', 'd.clip?.frames > 0', 120000);
  await waitFor('telemetry', 'd.clip?.telemetry');
  await waitFor('plan', 'd.planReady');
  await waitFor('encoder', 'd.clip?.encoder?.codec', 60000);
}

async function waitExport() {
  await page.waitForFunction(() => !document.getElementById('btn-export').disabled && window.__stillpoint.planReady, { timeout: 600000 });
}

/** Export the current range through the UI; returns the downloaded file's path. */
async function exportNow(tag) {
  await waitExport();
  for (const d of downloads.values()) d.seen = true;
  const before = new Set(readdirSync(dlDir));
  await page.click('#btn-export');
  await waitFor(`export ${tag}`, "d.exportState === 'done' || d.exportState === 'error'", 900000);
  const st = await page.evaluate(() => ({ s: window.__stillpoint.exportState, e: window.__stillpoint.error, r: window.__stillpoint.result }));
  if (st.s !== 'done') throw new Error(`export ${tag} failed: ${st.e}`);
  const t1 = performance.now();
  while (performance.now() - t1 < 120000) {
    const d = [...downloads.values()].find(x => !x.seen && x.state === 'completed');
    // Chrome de-duplicates the name on disk ("x (1).mp4"): take the new file, and give it the tag's name
    const got = d && readdirSync(dlDir).find(n => !before.has(n) && !n.endsWith('.crdownload'));
    if (got) {
      d.seen = true;
      const dst = join(dlDir, `${tag.replace(/[^a-z0-9]+/gi, '_')}.mp4`);
      execFileSync('mv', [join(dlDir, got), dst]);
      return dst;
    }
    await new Promise(r => setTimeout(r, 250));
  }
  throw new Error(`export ${tag}: download did not complete`);
}

const probe = f => JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-count_frames', '-show_entries',
  'stream=codec_type,width,height,nb_read_frames,color_primaries,color_transfer,color_space', '-of', 'json', f]).toString());
const psnr = (a, b, pre = '') => {
  const out = execFileSync('sh', ['-c', `ffmpeg -hide_banner -nostats -i "${a}" -i "${b}" -lavfi "[0:v]${pre}format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]psnr" -f null - 2>&1 | grep -o 'average:[^ ]*' | tail -1`]).toString();
  const v = out.split(':')[1]?.trim() ?? '';
  return v === 'inf' ? Infinity : parseFloat(v);
};

try {
  // ───────────── colour LUT ─────────────
  if (ONLY.includes('lut')) {
    await freshPage();
    await openClip(CLIP);
    await page.evaluate((a, b) => window.__sp_range(a, b), RANGE[0], RANGE[1]);
    const plain = await exportNow('no LUT');
    await page.click('#btn-again');
    // an RGB negative: every channel 1 - x (a very visible, exactly predictable grade)
    const n = 17, rows = [];
    for (let b = 0; b < n; b++) for (let g = 0; g < n; g++) for (let r = 0; r < n; r++) rows.push(`${(1 - r / (n - 1)).toFixed(6)} ${(1 - g / (n - 1)).toFixed(6)} ${(1 - b / (n - 1)).toFixed(6)}`);
    const negPath = join(OUT, 'negative.cube');
    writeFileSync(negPath, `TITLE "Negative"\nLUT_3D_SIZE ${n}\n${rows.join('\n')}\n`);
    const idRows = [];
    for (let b = 0; b < n; b++) for (let g = 0; g < n; g++) for (let r = 0; r < n; r++) idRows.push(`${(r / (n - 1)).toFixed(6)} ${(g / (n - 1)).toFixed(6)} ${(b / (n - 1)).toFixed(6)}`);
    const idPath = join(OUT, 'identity.cube');
    writeFileSync(idPath, `TITLE "Identity"\nLUT_3D_SIZE ${n}\n${idRows.join('\n')}\n`);
    // a bad file shows an error in the panel and changes nothing
    const badPath = join(OUT, 'curve.cube');
    writeFileSync(badPath, 'LUT_1D_SIZE 2\n0 0 0\n1 1 1\n');
    await (await page.$('#in-lut')).uploadFile(badPath);
    await page.waitForFunction(() => !document.getElementById('lut-error').hidden, { timeout: 10000 });
    const badText = await page.evaluate(() => document.getElementById('lut-error').textContent);
    check('lut: 1D LUT refused with a message', /1D LUT/.test(badText) && !(await page.evaluate(() => window.__stillpoint.lut)), badText);

    await (await page.$('#in-lut')).uploadFile(negPath);
    await page.waitForFunction(() => window.__stillpoint.lut?.on, { timeout: 10000 });
    const ui = await page.evaluate(() => ({ name: document.getElementById('lut-name').textContent, err: document.getElementById('lut-error').hidden,
      facts: document.getElementById('export-facts').textContent, pv: !document.getElementById('row-lut-preview').hidden }));
    check('lut: panel shows the LUT and the export facts name it', /Negative/.test(ui.name) && ui.err && /Negative/.test(ui.facts) && ui.pv, JSON.stringify(ui));
    const neg = await exportNow('negative LUT');
    await page.click('#btn-again');
    await (await page.$('#in-lut')).uploadFile(idPath);
    await page.waitForFunction(() => window.__stillpoint.lut?.title === 'Identity', { timeout: 10000 });
    const ident = await exportNow('identity LUT');
    await page.click('#btn-again');
    // switched off: the same as no LUT
    await page.click('#in-lut-on');
    await page.waitForFunction(() => window.__stillpoint.lut?.on === false, { timeout: 10000 });
    const off = await exportNow('LUT off');
    const pa = probe(plain), pn = probe(neg);
    const va = pa.streams.find(s => s.codec_type === 'video'), vn = pn.streams.find(s => s.codec_type === 'video');
    check('lut: same frame count and size with a LUT', va.nb_read_frames === vn.nb_read_frames && va.width === vn.width, `${va.nb_read_frames}/${vn.nb_read_frames} ${va.width}x${va.height}`);
    check('lut: graded export is tagged Rec.709', vn.color_primaries === 'bt709' && vn.color_transfer === 'bt709' && vn.color_space === 'bt709', `${vn.color_primaries}/${vn.color_transfer}/${vn.color_space}`);
    const pId = psnr(plain, ident), pOff = psnr(plain, off);
    check('lut: identity LUT keeps the picture (PSNR vs no LUT > 40 dB)', pId > 40, `${pId.toFixed(2)} dB`);
    check('lut: switched off = no LUT (PSNR > 60 dB)', pOff > 60 || !Number.isFinite(pOff), `${pOff} dB`);
    // the negative export against the plain export negated in RGB by ffmpeg
    const pNeg = psnr(plain, neg, 'format=gbrp,lutrgb=r=negval:g=negval:b=negval,');
    const pNegRaw = psnr(plain, neg);
    check('lut: negative LUT = the plain export negated in RGB (PSNR > 30 dB, and far from the plain one)', pNeg > 30 && pNegRaw < 15, `${pNeg.toFixed(2)} dB vs negated, ${pNegRaw.toFixed(2)} dB vs plain`);
    await page.click('#btn-again');
    await page.click('#btn-lut-clear');
    await page.waitForFunction(() => window.__stillpoint.lut === null, { timeout: 10000 });
  }
} catch (e) {
  console.error(e);
  failures.push('exception: ' + (e?.message ?? e));
} finally {
  await browser.close().catch(() => {});
  await server.close();
  if (!KEEP) rmSync(dlDir, { recursive: true, force: true });
  for (const f of ['negative.cube', 'identity.cube', 'curve.cube']) rmSync(join(OUT, f), { force: true });
  console.log(JSON.stringify({ results, failures }, null, 1));
  process.exit(failures.length ? 1 : 0);
}
