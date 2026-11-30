// FILE-UNAVAILABLE end-to-end scenarios: headless Chrome (never a visible window) drives the real app (vite dev server
// on 127.0.0.1). Mid-session the clip's bytes stop being readable — simulated with the window.__sp_readfault(n) test
// hook, which makes the next n Blob reads of the open File fail in the workers with the NotFoundError Chrome raises
// when a picked file is moved / its card is removed / iCloud evicts it (Infinity = the file is gone). Checks:
//
//   play-gone        the file disappears during playback -> the "file isn't available" card (not a decoder error),
//                    no decoder fallback, Copy details; "Choose the file again" with the same file -> carries on
//                    (same decoder, same clip, range kept), seek + play work again
//   play-transient   two failed reads during playback -> retried, playback continues, no error
//   export-gone      the file disappears mid-export -> the card says the export starts over; no decoder fallback;
//                    re-pick -> export again from the start -> every frame exported (ffprobe)
//   repick-other     re-picking a DIFFERENT file opens it as a new clip
//   oa4-play-gone    the reported case: Osmo Action 4 HEVC 10-bit 3840x2880 during playback (hardware decoder kept)
//
//   node test/fileread.e2e.mjs [--only a,b] [--skip a,b] [--out DIR]
// Clips: $STILLPOINT_O3_DIR/DJI_0034.MP4 (O3 H.264 4K60, 50 s), $STILLPOINT_OA4, an iPhone screen recording in
// ~/Downloads. Downloads go to <out>/downloads and are deleted.
import { createServer } from 'vite';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, rmSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { launch } from './chrome.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? (args[i + 1] && !args[i + 1].startsWith('--') ? args[i + 1] : true) : d; };
const ONLY = opt('only', '') ? String(opt('only')).split(',') : null;
const SKIP = opt('skip', '') ? String(opt('skip')).split(',') : [];
const O3 = join(process.env.STILLPOINT_O3_DIR ?? join(homedir(), 'Desktop/untitled folder 4'), 'DJI_0034.MP4');
const OA4 = process.env.STILLPOINT_OA4 ?? join(homedir(), 'Desktop/DJI_20260927091931_0012_D.MP4');
const OTHER = (() => { const d = join(homedir(), 'Downloads'); try { const f = readdirSync(d).filter(n => /^ScreenRecording.*\.MP4$/i.test(n)).sort()[0]; return f ? join(d, f) : ''; } catch { return ''; } })();
const OUT = opt('out', join(homedir(), 'Library/Application Support/Stillpoint/scratch/web8/fileread'));
const DL = join(OUT, 'downloads');
mkdirSync(DL, { recursive: true });

/** a clip that is really on this disk (an iCloud "dataless" placeholder would be downloaded by reading it: skip it) */
const local = p => !!p && existsSync(p) && statSync(p).blocks * 512 >= 0.5 * statSync(p).size;

const T0 = performance.now();
const log = (...a) => console.log(`[fileread ${((performance.now() - T0) / 1000).toFixed(1)}s]`, ...a);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const expect = (cond, msg) => { if (!cond) throw new Error('expectation failed: ' + msg); };

class Ctx {
  constructor(page, name) { this.page = page; this.name = name; this.evShown = 0; this.downloads = new Map(); }
  async state() { return this.page.evaluate(() => { const d = window.__stillpoint; return { error: d.error, view: d.view, decoder: d.decoder, clip: d.clip, planReady: d.planReady, exportState: d.exportState, lastFrame: d.lastFrame, playing: d.playing, playStats: d.playStats, result: d.result, details: d.errorDetails, gone: d.fileUnavailable, refiled: d.refiled ?? 0, events: d.events.slice() }; }); }
  async waitFor(label, src, timeout, { allowError = false } = {}) {
    const t0 = performance.now();
    for (;;) {
      const s = await this.page.evaluate(`(() => { const d = window.__stillpoint; return { ok: !!(${src}), err: d.error, ev: d.events.slice() }; })()`);
      for (const e of s.ev.slice(this.evShown)) log(`  [${this.name}]`, e.slice(0, 400));
      this.evShown = s.ev.length;
      if (s.ok) return;
      if (s.err && !allowError) throw new Error(`${label}: page error: ${s.err}`);
      if (performance.now() - t0 > timeout) throw new Error(`${label}: timeout after ${timeout} ms`);
      await sleep(200);
    }
  }
  async open(clip) {
    await (await this.page.$('#file-input')).uploadFile(clip);
    await this.waitFor('opened', 'd.clip?.frames > 0', 180000);
    return this.state();
  }
  async seek(p) {
    await this.page.evaluate(() => { window.__stillpoint.lastFrame = undefined; });
    await this.page.evaluate(p => window.__sp_seek(p), p);
    await this.waitFor(`seek ${p}`, `d.lastFrame?.pres === ${p}`, 30000);
  }
  async startPlay() {
    await this.page.evaluate(() => { window.__stillpoint.playStats = undefined; });
    await this.page.click('#btn-play');
    await this.waitFor('playing', 'd.playing', 20000);
  }
  async stopPlay() {
    if ((await this.state()).playing) await this.page.click('#btn-play');
    await this.waitFor('play stats', 'd.playStats && !d.playing', 20000, { allowError: true });
    return (await this.state()).playStats;
  }
  readFault(n) { return this.page.evaluate(n => window.__sp_readfault(n === 'inf' ? Infinity : n), n === Infinity ? 'inf' : n); }
  async card() {
    return this.page.evaluate(() => {
      const card = document.getElementById('card-error');
      const vis = id => { const el = document.getElementById(id); return !!el && !el.hidden && !el.closest('[hidden]'); };
      return {
        shown: !card.hidden, gone: card.classList.contains('is-file-gone'),
        label: card.querySelector('.card-label')?.textContent, text: document.getElementById('error-text').textContent,
        repick: vis('btn-error-repick'), repickLabel: document.getElementById('btn-error-repick')?.textContent, copy: vis('btn-error-copy'),
      };
    });
  }
  /** click "Choose the file again" and pick `clip` in the file chooser */
  async repick(clip) {
    const [chooser] = await Promise.all([this.page.waitForFileChooser({ timeout: 10000 }), this.page.click('#btn-error-repick')]);
    await chooser.accept([clip]);
  }
  async copyDetails() {
    await this.page.click('#btn-error-copy');
    await this.waitFor('diagnostics', 'd.lastDiagnostics', 10000, { allowError: true });
    return JSON.parse(await this.page.evaluate(() => window.__stillpoint.lastDiagnostics));
  }
  async exportRange(a, b, { stopAt = 0 } = {}) {
    await this.page.evaluate((a, b) => window.__sp_range(a, b), a, b);
    await this.waitFor('plan', 'd.planReady', 900000);
    await this.waitFor('export enabled', `!document.getElementById('btn-export').disabled`, 120000);
    for (const f of readdirSync(DL)) rmSync(join(DL, f), { force: true });
    this.downloads.clear();
    await this.page.click('#btn-export');
    const t0 = performance.now();
    let faulted = false;
    for (;;) {
      const s = await this.page.evaluate(() => ({ st: window.__stillpoint.exportState, e: window.__stillpoint.error, p: window.__stillpoint.progress }));
      if (stopAt && !faulted && (s.p?.done ?? 0) >= stopAt) { faulted = true; log(`  [${this.name}] export at ${s.p.done}/${s.p.total}: the file goes away`); await this.readFault(Infinity); }
      if (s.st === 'done') break;
      if (s.st === 'error') return { error: s.e, at: s.p?.done };
      if (performance.now() - t0 > 600000) throw new Error('export timeout');
      await sleep(150);
    }
    const r = (await this.state()).result;
    const t1 = performance.now();
    let file = null;
    while (performance.now() - t1 < 60000) {
      const done = [...this.downloads.values()].find(d => d.state === 'completed');
      if (done && existsSync(join(DL, done.name))) { file = join(DL, done.name); break; }
      await sleep(250);
    }
    if (!file) throw new Error('download did not complete');
    const probe = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames', '-of', 'json', file]).toString()).streams[0];
    rmSync(file, { force: true });
    return { frames: r.frames, decodedFrames: +probe.nb_read_frames };
  }
}

/** the failure must be the file, never the decoder: same decoder, no switch / retry / pre-flight in the history */
function noDecoderBlame(s, before, label) {
  expect(s.decoder?.variant === before.decoder.variant, `${label}: decoder unchanged (${before.decoder.variant} -> ${s.decoder?.variant})`);
  expect(!s.events.some(e => /decoder switched/.test(e)), `${label}: no decoder switch: ` + s.events.filter(e => /decoder switched/.test(e)).join(' | '));
  const h = s.details?.history ?? [];
  expect(!h.some(x => x.kind === 'switch' || x.kind === 'retry'), `${label}: no fallback in history: ` + JSON.stringify(h));
  expect(s.details?.kind === 'file-unavailable', `${label}: kind file-unavailable: ` + s.details?.kind);
  expect(!/decoder failed|Decoder: hardware/.test(s.error ?? ''), `${label}: message does not blame the decoder: ` + s.error);
}

async function goneCard(c, { exportFlow = false } = {}) {
  const k = await c.card();
  expect(k.shown && k.gone, 'file-unavailable card shown: ' + JSON.stringify(k));
  expect(/isn’t available/.test(k.label), 'card label: ' + k.label);
  expect(/moved or renamed/.test(k.text) && /still copying/.test(k.text) && /SD card was disconnected/.test(k.text) && /iCloud/.test(k.text), 'card explains why: ' + k.text);
  expect(/Movies folder/.test(k.text), 'card says keep it local: ' + k.text);
  expect(exportFlow ? /start again from the beginning/.test(k.text) : /settings and place/.test(k.text), 'card says what happens next: ' + k.text);
  expect(k.repick && k.repickLabel === 'Choose the file again', 'repick button: ' + JSON.stringify(k));
  expect(k.copy, 'Copy details shown');
  return k;
}

async function playGone(c, clip, { warmup = 1200 } = {}) {
  const s0 = await c.open(clip);
  expect(!s0.error, 'opened without error: ' + s0.error);
  await c.waitFor('telemetry', 'd.clip?.telemetry', 300000);
  await c.seek(Math.floor(s0.clip.frames * 0.3));
  await c.page.evaluate(() => window.__sp_range(100, 400));
  await c.startPlay();
  await sleep(warmup);
  log(`  [${c.name}] playing: the file goes away`);
  await c.readFault(Infinity);
  await c.waitFor('file-unavailable card', 'd.fileUnavailable', 30000, { allowError: true });
  await sleep(800); // let any (wrong) fallback show up
  const s1 = await c.state();
  noDecoderBlame(s1, s0, 'playback');
  const card = await goneCard(c);
  const diag = await c.copyDetails();
  expect(diag.error?.details?.kind === 'file-unavailable', 'Copy details carries the read failure: ' + JSON.stringify(diag.error).slice(0, 300));
  expect(/NotFoundError/.test(JSON.stringify(diag.error)), 'diagnostics name the browser error');
  // choose the same file again -> carry on
  await c.repick(clip);
  await c.waitFor('refiled', 'd.refiled >= 1 && !d.fileUnavailable', 60000, { allowError: true });
  await sleep(300);
  const s2 = await c.state();
  expect(!s2.error, 'error cleared after re-pick: ' + s2.error);
  expect(s2.clip.frames === s0.clip.frames && s2.clip.name === s0.clip.name, 'same clip kept');
  expect(s2.decoder.variant === s0.decoder.variant, 'same decoder kept');
  expect(!(await c.card()).shown, 'card hidden');
  const range = await c.page.evaluate(() => document.getElementById('tl-in')?.style.left + '|' + document.getElementById('tl-out')?.style.left);
  await c.seek(250);
  await c.startPlay();
  await sleep(1500);
  const ps = await c.stopPlay();
  const s3 = await c.state();
  expect(!s3.error, 'no error after resuming: ' + s3.error);
  expect(ps.drawn > 20, 'plays again after re-pick: ' + JSON.stringify(ps));
  return { decoder: s0.decoder.variant, message: s1.error.slice(0, 160), card: card.text.slice(0, 120), range, playAfter: ps };
}

const scenarios = [
  { name: 'play-gone', clip: O3, run: c => playGone(c, O3) },
  {
    name: 'play-transient', clip: O3,
    async run(c) {
      const s0 = await c.open(O3);
      await c.waitFor('telemetry', 'd.clip?.telemetry', 300000);
      await c.startPlay();
      await sleep(800);
      await c.readFault(2);
      await sleep(2500);
      const ps = await c.stopPlay();
      const s = await c.state();
      expect(!s.error, 'no error: ' + s.error);
      expect(s.decoder.variant === s0.decoder.variant, 'decoder unchanged');
      expect(ps.drawn > 60, 'kept playing: ' + JSON.stringify(ps));
      return { playStats: ps };
    },
  },
  {
    name: 'export-gone', clip: O3,
    async run(c) {
      const s0 = await c.open(O3);
      expect(!s0.error, 'opened: ' + s0.error);
      const r1 = await c.exportRange(0, 299, { stopAt: 60 });
      expect(r1.error, 'export stopped: ' + JSON.stringify(r1));
      await c.waitFor('card', 'd.fileUnavailable', 20000, { allowError: true });
      await sleep(800);
      const s1 = await c.state();
      expect(s1.exportState === 'error', 'export state error');
      noDecoderBlame(s1, s0, 'export');
      await goneCard(c, { exportFlow: true });
      await c.repick(O3);
      await c.waitFor('refiled', 'd.refiled >= 1 && !d.fileUnavailable', 60000, { allowError: true });
      const s2 = await c.state();
      expect(!s2.error && s2.exportState === 'idle', 'clean state after re-pick: ' + JSON.stringify({ e: s2.error, st: s2.exportState }));
      const r2 = await c.exportRange(0, 119);
      expect(r2.decodedFrames === 120 && r2.frames === 120, 'export from the start, every frame: ' + JSON.stringify(r2));
      const s3 = await c.state();
      expect(s3.decoder.variant === s0.decoder.variant, 'decoder unchanged');
      return { stoppedAt: r1.at, message: r1.error.slice(0, 160), again: r2 };
    },
  },
  {
    name: 'repick-other', clip: O3, needs: [OTHER],
    async run(c) {
      await c.open(O3);
      await c.waitFor('telemetry', 'd.clip?.telemetry', 300000);
      await c.readFault(Infinity);
      await c.page.evaluate(() => window.__sp_seek(500));
      await c.waitFor('card', 'd.fileUnavailable', 30000, { allowError: true });
      await goneCard(c);
      await c.repick(OTHER);
      await c.waitFor('new clip', `d.clip?.name !== 'DJI_0034.MP4' && d.clip?.frames > 0`, 120000, { allowError: true });
      const s = await c.state();
      expect(!s.gone && !(await c.card()).shown, 'opened as a new clip, no card');
      expect(s.events.some(e => /repick/.test(e)), 'went through the re-pick path');
      return { name: s.clip.name, frames: s.clip.frames };
    },
  },
  { name: 'oa4-play-gone', clip: OA4, run: c => playGone(c, OA4, { warmup: 2000 }) },
];

// ───────── runner ─────────

const root = fileURLToPath(new URL('..', import.meta.url));
const server = await createServer({ configFile: join(root, 'vite.config.ts'), root, server: { port: 0, host: '127.0.0.1', hmr: false, watch: { ignored: ['**/*'] } }, logLevel: 'error' });
await server.listen();
const base = server.resolvedUrls.local[0];
const origin = new URL(base).origin;
const report = { base, results: {} };
log('serving', base);
let failures = 0;
try {
  for (const sc of scenarios) {
    if (ONLY && !ONLY.includes(sc.name)) continue;
    if (SKIP.includes(sc.name)) continue;
    if (![sc.clip, ...(sc.needs ?? [])].every(local)) { report.results[sc.name] = { skipped: 'clip missing / not local' }; log(sc.name, 'SKIPPED (clip missing or not local)'); continue; }
    log('──', sc.name);
    const t0 = performance.now();
    const browser = await launch();
    try {
      await browser.defaultBrowserContext().overridePermissions(origin, ['clipboard-read', 'clipboard-write', 'clipboard-sanitized-write']).catch(() => {});
      const page = await browser.newPage();
      page.on('console', m => { const t = m.text(); if (m.type() === 'error') log(`  [${sc.name} page ${m.type()}]`, t.slice(0, 300)); });
      page.on('pageerror', e => log(`  [${sc.name} pageerror]`, e.message));
      const cdp = await browser.target().createCDPSession();
      await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: DL, eventsEnabled: true });
      const c = new Ctx(page, sc.name);
      cdp.on('Browser.downloadWillBegin', e => c.downloads.set(e.guid, { name: e.suggestedFilename, state: 'started' }));
      cdp.on('Browser.downloadProgress', e => { const d = c.downloads.get(e.guid); if (d) d.state = e.state; });
      await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });
      await page.goto(`${base}?sink=opfs&sp_timecal=off&sp_vision=off`, { waitUntil: 'load' });
      await page.waitForFunction(() => window.__stillpoint?.view === 'landing' && window.__stillpoint?.gpu, { timeout: 60000 });
      const out = await sc.run(c);
      report.results[sc.name] = { ok: true, s: +((performance.now() - t0) / 1000).toFixed(1), ...out };
      log(sc.name, 'PASS', JSON.stringify(out).slice(0, 1000));
    } catch (e) {
      failures++;
      report.results[sc.name] = { ok: false, error: String(e?.message ?? e) };
      log(sc.name, 'FAIL', e?.message ?? e);
    } finally {
      await browser.close().catch(() => {});
    }
  }
} finally {
  await server.close();
  for (const f of readdirSync(DL)) rmSync(join(DL, f), { force: true });
  console.log(JSON.stringify(report, null, 1));
  log(failures ? `${failures} FAILED` : 'all passed');
  process.exit(failures ? 1 : 0);
}
