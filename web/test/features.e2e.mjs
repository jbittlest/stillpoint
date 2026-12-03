// End-to-end checks of the web features ported from the Mac app (colour LUT, horizon lock v2, batch queue, gyro
// health), in the REAL app: headless Chrome drives the page (vite dev server on 127.0.0.1, or --prod for the built
// app), opens clips through the file inputs, exports through the UI (OPFS sink -> download) and checks the MP4s with
// ffprobe / ffmpeg.
//
//   node test/features.e2e.mjs [--only lut,horizon,batch,health] [--clip PATH] [--clip2 PATH] [--range 0:89]
//                              [--o4 PATH] [--out DIR] [--keep] [--prod] [--url URL]
//                              [--batch-clips A,B,C] [--batch-bench] [--batch-vision on|off] [--batch-mode seq|ahead]
//
// Never opens a visible window (--headless=new). Outputs go to ~/Library/Application Support/Stillpoint/scratch/webfeat
// and are deleted at the end unless --keep.
import { createServer, build as viteBuild, preview } from 'vite';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { mkdirSync, existsSync, readdirSync, rmSync, statSync, writeFileSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { launch } from './chrome.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? (args[i + 1] && !args[i + 1].startsWith('--') ? args[i + 1] : true) : d; };
const O3 = process.env.STILLPOINT_O3_DIR ?? join(homedir(), 'Desktop/untitled folder 4');
const CLIP = opt('clip', join(O3, 'DJI_0026.MP4'));
const CLIP2 = opt('clip2', join(O3, 'DJI_0026.MP4'));
// the batch section: three whole local O3 clips (4K60 H.264, ~50-64 s each)
const BATCH_CLIPS = String(opt('batch-clips', ['DJI_0025.MP4', 'DJI_0028.MP4', 'DJI_0034.MP4'].map(n => join(O3, n)).join(','))).split(',');
const BENCH = !!opt('batch-bench', false);
const VISION = String(opt('batch-vision', 'on')) !== 'off';
// ?sp_batch=seq|ahead: force the batch's concurrency policy (default: the app picks)
const BATCH_MODE = opt('batch-mode', '');
const O4 = opt('o4', '');
const RANGE = String(opt('range', '0:89')).split(':').map(Number);
const ONLY = String(opt('only', 'lut,horizon,batch,health')).split(',');
const OUT = opt('out', join(homedir(), 'Library/Application Support/Stillpoint/scratch/webfeat'));
const KEEP = !!opt('keep', false);
const PROD = !!opt('prod', false);
mkdirSync(OUT, { recursive: true });
const dlRoot = join(OUT, 'downloads');
rmSync(dlRoot, { recursive: true, force: true });
mkdirSync(dlRoot, { recursive: true });
/** each section downloads into its own folder (same-named exports of different sections never collide) */
let dlDir = dlRoot;
/** never read a file that is only in iCloud (reading it would download it) */
function assertLocal(p) {
  const l = execFileSync('ls', ['-lO', p]).toString();
  if (/dataless/.test(l)) throw new Error(`${p} is in iCloud only (dataless) — not reading it`);
}
const log = (...a) => console.log(`[feat ${(performance.now() / 1000).toFixed(1)}s]`, ...a);

const root = fileURLToPath(new URL('..', import.meta.url));
let server, base;
const URL_ = opt('url', '');
if (URL_) {
  // an app served elsewhere (e.g. an older build, for before / after timings)
  base = URL_;
  server = { close: async () => {} };
} else if (PROD) {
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

async function freshPage(query = {}, section = 'main') {
  if (page) await page.close();
  dlDir = join(dlRoot, section);
  mkdirSync(dlDir, { recursive: true });
  downloads.clear();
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
  throw new Error(`export ${tag}: download did not complete ${JSON.stringify([...downloads.values()])} ${JSON.stringify(readdirSync(dlDir))}`);
}

const probe = f => JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-count_frames', '-show_entries',
  'stream=codec_type,width,height,nb_read_frames,color_primaries,color_transfer,color_space', '-of', 'json', f]).toString());
const psnr = (a, b, pre = '') => {
  const out = execFileSync('sh', ['-c', `ffmpeg -hide_banner -nostats -i "${a}" -i "${b}" -lavfi "[0:v]${pre}format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]psnr" -f null - 2>&1 | grep -o 'average:[^ ]*' | tail -1`]).toString();
  const v = out.split(':')[1]?.trim() ?? '';
  return v === 'inf' ? Infinity : parseFloat(v);
};

try {
  if (ONLY.some(s => s !== 'batch')) assertLocal(CLIP);
  // ───────────── colour LUT ─────────────
  if (ONLY.includes('lut')) {
    await freshPage({}, 'lut');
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
    // drag & drop: a .cube dropped on the Colour row loads it (remove first, then drop the same LUT back)
    await page.click('#btn-lut-clear');
    await page.waitForFunction(() => !window.__stillpoint.lut, { timeout: 5000 });
    const negText = readFileSync(negPath, 'utf8');
    const dropped = await page.evaluate(async (text) => {
      const field = document.getElementById('field-lut');
      const dt = new DataTransfer(); dt.items.add(new File([text], 'negative.cube'));
      const ev = (type) => new DragEvent(type, { dataTransfer: dt, bubbles: true, cancelable: true });
      window.dispatchEvent(ev('dragenter')); field.dispatchEvent(ev('dragover'));
      const lit = field.classList.contains('is-over'), veil = document.getElementById('drag-veil').hidden;
      field.dispatchEvent(ev('drop'));
      return { lit, veil, lit2: field.classList.contains('is-over') };
    }, negText);
    await page.waitForFunction(() => window.__stillpoint.lut?.on, { timeout: 10000 });
    const nm = await page.evaluate(() => document.getElementById('lut-name').textContent);
    check('lut: a .cube dropped on Colour loads it (row lights up, veil out of the way)', dropped.lit && dropped.veil && !dropped.lit2 && /Negative/.test(nm), JSON.stringify({ ...dropped, nm }));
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

  // ───────────── batch queue ─────────────
  // Three real O3 clips (whole, 1080p, Max smoothness on) + a gyro-less file + a broken (truncated) file, one extra clip
  // removed from the list before the start. Checks: per-clip states / reasons, the pipeline overlap (clip 2's analysis
  // starts before clip 1's export ends), names, frame counts of every output. --batch-bench: only the three clips,
  // nothing else checked but the total time (for before / after comparisons).
  if (ONLY.includes('batch')) {
    await freshPage({ sp_vision: VISION ? 'on' : 'off', ...(BATCH_MODE ? { sp_batch: BATCH_MODE } : {}) }, 'batch');
    const clips = BATCH_CLIPS;
    for (const c of clips) assertLocal(c);
    const names = clips.map(c => c.split('/').pop());
    const srcFrames = Object.fromEntries(clips.map(c => [c.split('/').pop(), +JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0',
      '-show_entries', 'stream=nb_frames', '-of', 'json', c]).toString()).streams[0].nb_frames]));
    const extra = [];
    let nog, broken, spare;
    if (!BENCH) {
      nog = join(OUT, 'nogyro.mp4');
      execFileSync('ffmpeg', ['-v', 'error', '-y', '-t', '1', '-i', clips[0], '-map', '0:v:0', '-map_metadata', '-1', '-c:v', 'libx264', '-preset', 'ultrafast', '-vf', 'scale=640:-2', nog]);
      // a copy that stopped early: no index (moov) -> can't be read
      broken = join(OUT, 'zz_broken.mp4');
      writeFileSync(broken, execFileSync('head', ['-c', '3000000', clips[0]], { maxBuffer: 1 << 26 }));
      // removed from the list before the start (a hard link: no extra disk)
      spare = join(OUT, 'DJI_spare.MP4');
      rmSync(spare, { force: true });
      execFileSync('ln', [clips[0], spare]);
      extra.push(nog, broken, spare);
    }
    const input = await page.$('#file-input');
    const hint = await page.evaluate(() => document.querySelector('.drop-title')?.textContent + ' | ' + document.querySelector('.drop-sub')?.textContent);
    if (!BENCH) check('batch: the drop zone says several clips can be picked', /clips/i.test(hint), hint);
    await input.uploadFile(...clips, ...extra);
    const nAll = clips.length + extra.length;
    await waitFor('batch listed', `d.batch?.items?.length === ${nAll}`, 30000);
    const sorted = [...names, ...extra.map(e => e.split('/').pop())].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    const listed = await page.evaluate(() => window.__stillpoint.batch.items.map(i => i.name));
    check('batch: the files make a sorted batch list', JSON.stringify(listed) === JSON.stringify(sorted), JSON.stringify(listed));
    if (!BENCH) {
      // remove one clip before the start (its × button)
      const i = listed.indexOf('DJI_spare.MP4');
      await page.click(`#batch-list li[data-i="${i}"] .batch-remove`);
      await waitFor('removed', `d.batch?.items?.length === ${nAll - 1}`, 10000);
      const after = await page.evaluate(() => window.__stillpoint.batch.items.map(i => i.name));
      check('batch: a clip can be removed before the start', !after.includes('DJI_spare.MP4') && after.length === nAll - 1, JSON.stringify(after));
    }
    await waitFor('first clip planned', `d.planReady && d.clip?.name === ${JSON.stringify(names[0])}`);
    // settings made on the first clip apply to all: 1080p output
    await page.click('#seg-size button[data-size="1080p"]');
    await page.waitForFunction(() => !document.getElementById('btn-batch-run').disabled, { timeout: 120000 });
    const t0 = performance.now();
    await page.click('#btn-batch-run');
    await waitFor('batch running', 'd.batch?.running', 30000);
    let lastP = 0;
    for (;;) {
      const s = await page.evaluate(() => ({ b: window.__stillpoint.batch, ev: window.__stillpoint.events.slice() }));
      for (const e of s.ev.slice(evShown)) if (!/^\S+ (frame|encoder)/.test(e)) log('[app]', e);
      evShown = s.ev.length;
      if (!s.b?.running) break;
      if (performance.now() - lastP > 10000) {
        lastP = performance.now();
        log('progress', s.b.progress ? `${Math.round(s.b.progress.f * 100)}% eta ${Math.round(s.b.progress.etaS ?? -1)} s` : '-', s.b.items.map(i => `${i.name}:${i.state}${i.f !== undefined ? ' ' + Math.round(i.f * 100) + '%' : ''}`).join(' '));
      }
      if (performance.now() - t0 > 3600e3) throw new Error('batch timeout');
      await new Promise(r => setTimeout(r, 500));
    }
    const wall = (performance.now() - t0) / 1000;
    const b = await page.evaluate(() => window.__stillpoint.batch);
    const items = b.items;
    log('batch', JSON.stringify(items), `${wall.toFixed(1)} s`, JSON.stringify(b.policy ?? null));
    results['batch: total time (s)'] = { ok: true, detail: `${wall.toFixed(1)} s for ${clips.length} clips${b.policy ? ' ' + JSON.stringify(b.policy) : ''}` };
    const byName = Object.fromEntries(items.map(i => [i.name, i]));
    check('batch: every real clip exported', names.every(n => byName[n]?.state === 'done'), JSON.stringify(items.map(i => [i.name, i.state, i.note])));
    if (!BENCH) {
      const ng = byName['nogyro.mp4'], br = byName['zz_broken.mp4'];
      check('batch: the gyro-less file is skipped with a reason', ng?.state === 'skipped' && /gyro/i.test(ng.note ?? ''), JSON.stringify(ng));
      check('batch: the broken file fails with a reason, the rest carry on', br?.state === 'failed' && !!br.note && names.every(n => byName[n]?.state === 'done'), JSON.stringify(br));
      check('batch: output names (Mac-app naming)', names.every(n => byName[n]?.out === n.replace(/\.[^.]+$/, '') + '_stillpoint_1920x1080.mp4'), names.map(n => byName[n]?.out).join(', '));
      // pipelining: the next clip's analysis starts before the previous clip's export ends
      const tA = byName[names[1]]?.t, tE = byName[names[0]]?.t;
      check('batch: clip 2 is analysed while clip 1 exports', !!tA && !!tE && tA.a0 < tE.e1 && tE.e0 < tE.e1,
        tA && tE ? `clip2 analysis ${tA.a0?.toFixed(1)}–${tA.a1?.toFixed(1)} s, clip1 export ${tE.e0?.toFixed(1)}–${tE.e1?.toFixed(1)} s` : JSON.stringify(items));
      const prog = b.progress;
      check('batch: overall progress reaches 100%', prog && prog.f >= 0.999, JSON.stringify(prog));
    }
    // the downloads: complete 1080p files with every frame
    const t1 = performance.now();
    let files = [];
    const want = names.map(n => n.replace(/\.[^.]+$/, '') + '_stillpoint_1920x1080.mp4');
    while (performance.now() - t1 < 120000) {
      files = readdirSync(dlDir).filter(n => want.includes(n));
      if (files.length >= want.length && !readdirSync(dlDir).some(n => n.endsWith('.crdownload'))) break;
      await new Promise(r => setTimeout(r, 300));
    }
    const probes = want.map(f => files.includes(f) ? probe(join(dlDir, f)).streams.find(x => x.codec_type === 'video') : null);
    check('batch: one download per clip, 1920x1080, every frame', probes.every((v, i) => v && v.width === 1920 && v.height === 1080 && +v.nb_read_frames === srcFrames[names[i]]),
      JSON.stringify(probes.map((v, i) => [want[i], v?.width, v?.height, v?.nb_read_frames, srcFrames[names[i]]])));
    if (!BENCH) {
      const btn = await page.evaluate(() => ({ text: document.getElementById('btn-batch-run').textContent, dis: document.getElementById('btn-batch-run').disabled }));
      // done and skipped clips are finished; the failed one is offered again
      check('batch: afterwards only the failed clip is left to try again', !btn.dis && /the other 1\b/.test(btn.text), JSON.stringify(btn));
    }
    for (const f of readdirSync(dlDir)) rmSync(join(dlDir, f), { force: true });
    for (const f of extra) rmSync(f, { force: true });
  }

  // ───────────── horizon lock UI ─────────────
  if (ONLY.includes('horizon')) {
    await freshPage({}, 'horizon');
    await openClip(CLIP);
    const hidden0 = await page.$eval('#horizon-controls', el => el.hidden);
    await page.click('#in-horizon');
    await page.waitForFunction(() => !document.getElementById('horizon-controls').hidden, { timeout: 5000 });
    await waitFor('replanned with the lock', 'd.planReady && d.clip?.plan?.horizon');
    const h1 = await page.evaluate(() => ({ h: window.__stillpoint.clip.plan.horizon, sub: document.getElementById('horizon-sub').textContent }));
    check('horizon: switch shows Strength + Bank limit, the plan reports the lock', hidden0 && h1.h.fracAvailable > 0.5 && /level on/i.test(h1.sub), JSON.stringify(h1));
    await page.$eval('#in-hlimit', el => { el.value = '15'; el.dispatchEvent(new Event('input')); });
    await page.waitForFunction(() => document.getElementById('out-hlimit').textContent.includes('15'), { timeout: 5000 });
    await new Promise(r => setTimeout(r, 800));     // the slider's re-plan is debounced
    await waitFor('replanned with a bank limit', 'd.planReady');
    const h2 = await page.evaluate(() => window.__stillpoint.clip.plan.horizon);
    // (DJI_0026 banks less than 15°: the limit leaves the stage-1 roll alone -> nothing to level)
    check('horizon: a 15° bank limit keeps more roll than fully level', (h2.finalAbsRollP50 ?? 0) > (h1.h.finalAbsRollP50 ?? 0) || h2.fracFullLevel === null, JSON.stringify([h1.h, h2]));
    // export a short range with the lock on: a valid file
    await page.evaluate((a, b) => window.__sp_range(a, b), RANGE[0], RANGE[1]);
    const f = await exportNow('horizon');
    const v = probe(f).streams.find(x => x.codec_type === 'video');
    check('horizon: export with the lock on', +v.nb_read_frames === RANGE[1] - RANGE[0] + 1, `${v.nb_read_frames} frames`);
  }

  // ───────────── gyro health (O4 Pro) ─────────────
  if (ONLY.includes('health') && O4) {
    await freshPage({}, 'health');
    await openClip(O4);
    const st = await page.evaluate(() => ({ gh: window.__stillpoint.gyroHealth, tel: window.__stillpoint.clip.telemetry.gyroHealth,
      row: !document.getElementById('row-repair').hidden, facts: document.getElementById('facts').textContent,
      note: document.getElementById('horizon-note').textContent }));
    log('gyro health', JSON.stringify({ ...st, tel: { ...st.tel, worst: st.tel?.worst?.slice(0, 2) } }));
    check('health: O4 Pro clip is checked and reported in the clip facts', st.tel?.checked && /Gyro health/.test(st.facts), st.tel?.status);
    check('health: the repair switch shows only when bursts were found', st.row === !!st.tel?.nBursts, `${st.tel?.nBursts} bursts, row ${st.row}`);
    if (st.tel?.nBursts) {
      await waitFor('repair on by default', 'd.planReady && d.gyroHealth?.repair');
      await page.click('#in-repair');
      await waitFor('replanned without the repair', 'd.planReady && d.gyroHealth && !d.gyroHealth.repair');
      check('health: repair is on by default and can be turned off', true);
      await page.click('#in-repair');
    }
    // horizon lock on the O4 Pro warns that its gravity is off in turns
    await page.click('#in-horizon');
    await page.waitForFunction(() => !document.getElementById('horizon-note').hidden, { timeout: 5000 });
    const note = await page.$eval('#horizon-note', el => el.textContent);
    check('horizon: the O4 Pro caveat is shown', /O4 Pro/.test(note), note);
  }
} catch (e) {
  console.error(e);
  failures.push('exception: ' + (e?.message ?? e));
} finally {
  await browser.close().catch(() => {});
  await server.close();
  if (!KEEP) rmSync(dlRoot, { recursive: true, force: true });
  for (const f of ['negative.cube', 'identity.cube', 'curve.cube']) rmSync(join(OUT, f), { force: true });
  console.log(JSON.stringify({ results, failures }, null, 1));
  process.exit(failures.length ? 1 : 0);
}
