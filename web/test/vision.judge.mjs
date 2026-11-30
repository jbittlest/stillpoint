// Vision second pass, judged: headless Chrome (never a visible window) drives the real app on one clip window and
// exports it twice at the same crop — "Max smoothness" ON (the vision pass over the window +- margin) and OFF (gyro
// only) — at source size / rate, Max quality, HEVC. The exports land in --out; score them with the repo judge:
//   PYTHONPATH=engine .venv/bin/python -m eval.gate window --clip DJI_0034 --start 1 --dur 14 \
//       --sp webgyro=<out>/DJI_0034_1-15_gyro.mp4@0 --sp webvision=<out>/DJI_0034_1-15_vision.mp4@0
//
//   node test/vision.judge.mjs --clip PATH --window START:DUR [--outfx PX] [--margin S] [--target dev|build|docs]
//                              [--out DIR] [--only vision|gyro] [--full]   (--full: the pass over the whole clip)
//                              [--build-dir DIR]   (--target build: build once into DIR, later runs reuse that snapshot)
import { existsSync, mkdirSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { homedir } from 'node:os';
import { launch } from './chrome.mjs';
import { serve } from './robustness/server.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? (args[i + 1] && !args[i + 1].startsWith('--') ? args[i + 1] : true) : d; };
const CLIP = opt('clip', '');
const WINDOW = String(opt('window', '1:14'));
const OUTFX = +opt('outfx', 0);
const MARGIN = +opt('margin', 3);
const TARGET = opt('target', 'dev');
const OUT = opt('out', join(homedir(), 'Library/Application Support/Stillpoint/scratch/webvision/exports'));
const ONLY = opt('only', '');
const FULL = !!opt('full', false);
const QUERY = opt('query', '');   // extra page query, e.g. sp_vision_fold={"bandStrength":0.5}
const LABEL = opt('label', 'vision');
const BUILD_DIR = opt('build-dir', '');   // --target build: build once into this dir and reuse it (a sweep snapshot)
if (!CLIP || !existsSync(CLIP)) { console.error('--clip PATH (a fully local file) required'); process.exit(2); }

const dlDir = join(OUT, 'downloads');
for (const d of [OUT, dlDir]) mkdirSync(d, { recursive: true });
const log = (...a) => console.log(`[judge ${(performance.now() / 1000).toFixed(1)}s]`, ...a);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const [s0, dur] = WINDOW.split(':').map(Number);
const tag = `${basename(CLIP).replace(/\.\w+$/, '')}_${s0}-${s0 + dur}`;

const srv = await serve(TARGET, { buildDir: BUILD_DIR || join(OUT, 'build'), reuseBuild: !!BUILD_DIR });
log('serving', srv.base);
const browser = await launch();
const result = { clip: CLIP, window: WINDOW, outFx: OUTFX, runs: {} };
let code = 0;
try {
  const page = await browser.newPage();
  page.on('console', m => { if (m.type() === 'error') console.log('[page error]', m.text().slice(0, 300)); });
  page.on('pageerror', e => console.log('[pageerror]', e.message));
  const cdp = await browser.target().createCDPSession();
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: dlDir, eventsEnabled: true });
  const downloads = new Map();
  cdp.on('Browser.downloadWillBegin', e => downloads.set(e.guid, { name: e.suggestedFilename, state: 'started' }));
  cdp.on('Browser.downloadProgress', e => { const d = downloads.get(e.guid); if (d) d.state = e.state; });
  // the clip's frame rate is known only after opening: open once to read it, then reload with the pass range
  let evShown = 0;
  const waitFor = async (label, src, timeout) => {
    const t0 = performance.now();
    for (;;) {
      const s = await page.evaluate(`(() => { const d = window.__stillpoint; return { ok: !!(${src}), err: d.error, ev: d.events.slice(), v: d.vision }; })()`);
      for (const e of s.ev.slice(evShown)) log('[app]', e);
      evShown = s.ev.length;
      if (s.ok) return s;
      if (s.err) throw new Error(`${label}: page error: ${s.err}`);
      if (performance.now() - t0 > timeout) throw new Error(`${label}: timeout`);
      await sleep(400);
    }
  };
  const open = async (query) => {
    evShown = 0;
    await page.goto(`${srv.base}?sink=opfs${query}`, { waitUntil: 'load' });
    await page.waitForFunction(() => window.__stillpoint?.view === 'landing' && window.__stillpoint?.gpu, { timeout: 60000 });
    await (await page.$('#file-input')).uploadFile(CLIP);
    await waitFor('opened', 'd.clip?.frames > 0', 120000);
    await waitFor('plan', 'd.planReady', 900000);
    return page.evaluate(() => ({ frames: window.__stillpoint.clip.frames, fps: window.__stillpoint.clip.fps }));
  };
  let clip = await open('&sp_vision=off');
  const a = Math.round(s0 * clip.fps), b = Math.min(clip.frames - 1, a + Math.round(dur * clip.fps) - 1);
  const m = Math.round(MARGIN * clip.fps);
  const va = Math.max(0, a - m), vb = Math.min(clip.frames - 1, b + m);
  result.range = [a, b]; result.visionRange = FULL ? [0, clip.frames - 1] : [va, vb];
  log('clip', JSON.stringify({ ...clip, range: result.range, vision: result.visionRange }));
  clip = await open((FULL ? '' : `&sp_vision_range=${va}:${vb}`) + (QUERY ? '&' + QUERY : ''));

  const tap = async sel => {
    await page.$eval(sel, el => el.scrollIntoView({ block: 'center', inline: 'nearest' }));
    await sleep(60);
    await page.click(sel);
  };
  const setup = async () => {
    await tap('#seg-size button[data-size="source"]');
    await tap('#seg-aspect button[data-aspect="source"]');
    await page.select('#sel-fps', 'source');
    await tap('#seg-quality button[data-q="max"]');
    await tap('#seg-codec button[data-c="hevc"]');
    if (OUTFX > 0) await page.evaluate(fx => window.__sp_params({ outFx: fx }), OUTFX);
    await page.evaluate((a, b) => window.__sp_range(a, b), a, b);
  };
  const exportAs = async (label) => {
    // back from the "done" card of a previous export
    if (await page.$eval('#btn-again', el => !!el.offsetParent).catch(() => false)) await tap('#btn-again');
    await waitFor('ready', `d.planReady && d.exportPlan && d.clip?.encoder && !document.getElementById('btn-export').disabled`, 900000);
    await sleep(500);
    for (const f of readdirSync(dlDir)) rmSync(join(dlDir, f), { force: true });
    downloads.clear();
    await page.evaluate(() => { const d = window.__stillpoint; d.exportState = 'idle'; d.result = undefined; d.error = undefined; d.progress = undefined; });
    const t0 = performance.now();
    await tap('#btn-export');
    for (;;) {
      const s = await page.evaluate(() => ({ st: window.__stillpoint.exportState, r: window.__stillpoint.result, e: window.__stillpoint.error }));
      if (s.st === 'done') { result.runs[label] = { export: { frames: s.r.frames, codec: s.r.codec, bytes: s.r.bytes, fps: s.r.fps, width: s.r.width, height: s.r.height } }; break; }
      if (s.st === 'error') throw new Error('export failed: ' + s.e);
      if (performance.now() - t0 > 30 * 60 * 1000) throw new Error('export timeout');
      await sleep(500);
    }
    let file = null;
    const t1 = performance.now();
    while (performance.now() - t1 < 120000) {
      const done = [...downloads.values()].find(d => d.state === 'completed');
      if (done && existsSync(join(dlDir, done.name))) { file = join(dlDir, done.name); break; }
      await sleep(250);
    }
    if (!file) throw new Error('download did not complete');
    const dst = join(OUT, `${tag}_${label}.mp4`);
    renameSync(file, dst);
    result.runs[label].file = dst;
    result.runs[label].bytes = statSync(dst).size;
    result.runs[label].wallS = (performance.now() - t0) / 1000;
    result.runs[label].plan = await page.evaluate(() => window.__stillpoint.clip.plan);
    log(label, JSON.stringify(result.runs[label]));
  };
  await setup();
  const vis = await page.$eval('#in-vision', el => el.checked);
  if (ONLY !== 'gyro') {
    if (!vis) { await tap('#in-vision'); if (OUTFX > 0) await page.evaluate(fx => window.__sp_params({ outFx: fx }), OUTFX); }
    const s = await waitFor('vision', `d.vision && (d.vision.state === 'done' || d.vision.state === 'failed')`, 60 * 60 * 1000);
    result.vision = s.v;
    log('vision', JSON.stringify(s.v));
    if (s.v.state !== 'done') throw new Error('vision pass failed: ' + s.v.message);
    await waitFor('replanned', `d.planReady`, 900000);
    await exportAs(LABEL);
  }
  if (ONLY !== 'vision') {
    if (await page.$eval('#in-vision', el => el.checked)) await tap('#in-vision');
    await sleep(300);
    // the switch re-reads the sliders: put the matched focal back
    if (OUTFX > 0) await page.evaluate(fx => window.__sp_params({ outFx: fx }), OUTFX);
    await sleep(300);
    await waitFor('replanned', `d.planReady`, 900000);
    await exportAs('gyro');
  }
} catch (e) {
  console.error(e);
  result.error = String(e);
  code = 1;
} finally {
  writeFileSync(join(OUT, `${tag}_judge_run.json`), JSON.stringify(result, null, 1));
  await browser.close();
  await srv.close();
}
process.exit(code);
