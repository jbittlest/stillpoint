// Vision second pass on the GPU, in headless Chrome (driven by test/gpu.harness.ts):
//   vision                      synthetic: GPU KLT (gpu/klt.ts) on procedurally rendered frames with known sub-pixel
//                               motion (small and large, with and without a guess) -> track error < 0.05 px
//   vision DJI_0034.MP4[,...]   real clip: telemetry -> gyro plan -> the app's decoder session (hw -> auto -> sw) ->
//        [+frames=600]          runVisionPass -> foldVision; reports frames/s, corners, tracks, trusted fraction,
//                               the measured HF residual before / after, and the analysis time per minute of footage
import { GpuKlt, packTasks } from '../src/gpu/klt';
import { openMp4, mainVideoTrack, readSamples, readRanges } from '../src/mp4';
import { loadTelemetry } from '../src/telemetry';
import { buildPlan } from '../src/plan';
import { DecoderSession, FrameIndex, classifySyncSamples, decodeLimits, isApplePlatform, supportedVariants } from '../src/io/decode';
import { planIndexer } from '../src/io/pipeline';
import { runVisionPass } from '../src/vision/analyze';
import { PlanRows } from '../src/vision/measure';
import { defaultFoldParams, foldVision, frameOrientations } from '../src/vision/fold';
import type { HarnessCtx } from './gpu.scaled';

/** smooth random texture: sum of Gaussian blobs + a sinusoid grid, value 0..255 */
function pattern(seed = 3) {
  let s = seed;
  const rnd = () => ((s = (s * 1103515245 + 12345) >>> 0) / 4294967296);
  const blobs = Array.from({ length: 900 }, () => [rnd() * 2200 - 140, rnd() * 1300 - 110, 4 + 18 * rnd(), rnd() * 2 - 1]);
  return (x: number, y: number) => {
    let v = 128 + 20 * Math.sin(x * 0.05) * Math.cos(y * 0.043);
    for (const [bx, by, r, a] of blobs) {
      const dx = x - bx, dy = y - by;
      if (Math.abs(dx) > 3 * r || Math.abs(dy) > 3 * r) continue;
      v += 90 * a * Math.exp(-(dx * dx + dy * dy) / (2 * r * r));
    }
    return Math.max(0, Math.min(255, v));
  };
}

async function renderFrame(f: (x: number, y: number) => number, W: number, H: number, sx: number, sy: number, ts: number): Promise<VideoFrame> {
  const cv = new OffscreenCanvas(W, H);
  const ctx = cv.getContext('2d')!;
  const img = ctx.createImageData(W, H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const v = f(x - sx, y - sy);
    const i = 4 * (y * W + x);
    img.data[i] = img.data[i + 1] = img.data[i + 2] = v; img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return new VideoFrame(cv, { timestamp: ts });
}

async function synthetic(ctx: HarnessCtx) {
  const device = await ctx.gpuDevice();
  const W = 1920, H = 1080; // source; analysis 960 x 540 (s = 0.5)
  const f = pattern();
  const res: Record<string, unknown> = {};
  const fail: string[] = [];
  for (const [name, d, guess] of [['small', [1.3, -0.7], false], ['large', [21.4, 13.9], true], ['large-noguess', [9.6, -6.2], false]] as const) {
    const klt = await GpuKlt.create(device, W, H);
    // frames k-1, k, k+1 shifted by -d, 0, +d (source px)
    const frames = [await renderFrame(f, W, H, -d[0], -d[1], 0), await renderFrame(f, W, H, 0, 0, 1), await renderFrame(f, W, H, d[0], d[1], 2)];
    await klt.step(frames[0], 0, {});
    const r1 = await klt.step(frames[1], 1, { detect: true });
    await klt.step(frames[2], 2, {});
    const cells = r1.cells!;
    const xs: number[] = [], ys: number[] = [];
    let mx = 0; for (let i = 0; i < cells.length / 4; i++) mx = Math.max(mx, cells[4 * i]);
    for (let i = 0; i < cells.length / 4; i++) if (cells[4 * i] > 0.01 * mx) { xs.push(cells[4 * i + 1]); ys.push(cells[4 * i + 2]); }
    const n = xs.length, s = klt.W / W;
    const xa: number[] = [], ya: number[] = [], gx: number[] = [], gy: number[] = [], dir: number[] = [];
    for (let i = 0; i < n; i++) for (let k = 0; k < 2; k++) {
      const sg = k === 0 ? 1 : -1;
      xa.push(xs[i]); ya.push(ys[i]); dir.push(k);
      gx.push(xs[i] + (guess ? sg * d[0] * s + 0.4 : 0)); gy.push(ys[i] + (guess ? sg * d[1] * s - 0.3 : 0));
    }
    const t0 = performance.now();
    const r = await klt.step(null, 0, { tasks: packTasks(xa, ya, gx, gy, dir, 2 * n), middle: 1, next: 2, prev: 0 });
    const ms = performance.now() - t0;
    const tr = r.tracks!;
    const errs: number[] = [];
    let ok = 0;
    for (let i = 0; i < 2 * n; i++) {
      const sg = dir[i] === 0 ? 1 : -1;
      if (tr[8 * i + 4] < 0.5) continue;
      if (Math.hypot(tr[8 * i + 2] - xa[i], tr[8 * i + 3] - ya[i]) > 0.3) continue;
      ok++;
      errs.push(Math.hypot(tr[8 * i] - xa[i] - sg * d[0] * s, tr[8 * i + 1] - ya[i] - sg * d[1] * s));
    }
    errs.sort((a, b) => a - b);
    const med = errs[errs.length >> 1], p90 = errs[Math.floor(0.9 * errs.length)];
    res[name] = { corners: n, ok, okFrac: ok / (2 * n), medianErrPx: med, p90ErrPx: p90, lkMs: ms, analysis: [klt.W, klt.H] };
    ctx.log(name, JSON.stringify(res[name]));
    if (!(n > 400)) fail.push(`${name}: only ${n} corners`);
    if (!(ok > 0.8 * 2 * n)) fail.push(`${name}: only ${ok} of ${2 * n} tracks ok`);
    if (!(med < 0.03 && p90 < 0.08)) fail.push(`${name}: track error median ${med?.toFixed(4)} p90 ${p90?.toFixed(4)} px`);
    for (const fr of frames) fr.close();
    klt.destroy();
  }
  device.destroy();
  res.pass = fail.length === 0;
  if (fail.length) res.error = fail.join('; ');
  return res;
}

async function rangeBlob(url: string): Promise<Blob> {
  const r = await fetch(url, { headers: { Range: 'bytes=0-0' } });
  const m = /\/(\d+)$/.exec(r.headers.get('Content-Range') || '');
  if (r.status !== 206 || !m) throw new Error(`range probe ${url}: HTTP ${r.status}`);
  const size = +m[1];
  const mk = (s: number, e: number): any => ({
    size: e - s,
    slice: (a = 0, b = e - s) => mk(s + a, s + Math.min(b, e - s)),
    arrayBuffer: async () => {
      if (e <= s) return new ArrayBuffer(0);
      const q = await fetch(url, { headers: { Range: `bytes=${s}-${e - 1}` } });
      if (q.status !== 206) throw new Error(`range ${s}-${e}: HTTP ${q.status}`);
      return q.arrayBuffer();
    },
  });
  return mk(0, size) as Blob;
}

async function realClip(ctx: HarnessCtx, clipArg: string) {
  const opt = (k: string, d: number) => { const a = [...ctx.flags].find(f => f.startsWith(k + '=')); return a ? +a.split('=')[1] : d; };
  // clip[@start:frames]: a presentation range per clip (else +start= / +frames=)
  const [clip, rng] = clipArg.split('@');
  let nMax = opt('frames', 0), start = opt('start', 0);
  if (rng) [start, nMax] = rng.split(':').map(Number);
  const tag = rng ? `${clip}_${start}` : clip;
  const blob = await rangeBlob(`/__clips/${encodeURIComponent(clip)}`);
  const info = await openMp4(blob);
  const tel = await loadTelemetry(blob, info);
  const plan = buildPlan(tel, { smoothness: 1, footprint: 0.6, fill: false });
  const v = mainVideoTrack(info);
  const idx = new FrameIndex(v);
  idx.applyRapKinds(await classifySyncSamples(v, (o, s) => readRanges(blob, o, s, { concurrency: 16 })));
  const sup = await supportedVariants(v);
  const sess = new DecoderSession(blob as File, v, idx, readSamples, sup.variants, { limits: decodeLimits(isApplePlatform()), stallMs: 15000 });
  const pf = await sess.preflight();
  if (!pf.ok) throw new Error('preflight failed');
  const device = await ctx.gpuDevice();
  const p0 = Math.min(start, idx.n - 1), p1 = nMax > 0 ? Math.min(idx.n - 1, p0 + nMax - 1) : idx.n - 1;
  const stream = sess.frames(p0, p1, { purpose: 'export', gaps: 'skip', ...sess.opts.limits.export });
  const pi = planIndexer(plan);
  // +points: dump every measured frame's tracks (research: offline fits) and the plan's camera rows over the range
  const ptsDump: number[] = [];
  const onPoints = ctx.flags.has('points') ? (k: number, P: import('../src/vision/measure').FramePoints) => {
    ptsDump.push(k, P.n);
    for (let i = 0; i < P.n; i++) ptsDump.push(P.x[i], P.y[i], P.xf[i], P.yf[i], P.xb[i], P.yb[i]);
  } : undefined;
  const run = await runVisionPass({ device, plan, frames: stream, recordOf: p => pi(idx.pts[p]), total: p1 - p0 + 1, onPoints,
    onProgress: (d, t, fps) => { if (d % 600 < 20) ctx.log(clip, `${d}/${t} ${fps.toFixed(1)} fps`); } });
  const fps = 1 / idx.frameDur;
  const f1920 = plan.fx0 * 1920 / plan.outW;
  const t0 = performance.now();
  await ctx.post(`vision_${tag}_meas.f64`, run.meas);
  await ctx.post(`vision_${tag}_frameT.f64`, tel.frameT);
  await ctx.post(`vision_${tag}_frameQ.f64`, frameOrientations(tel, tel.frameT));
  const k0 = pi(idx.pts[p0]), k1 = pi(idx.pts[p1]);
  await ctx.post(`vision_${tag}_info.json`, JSON.stringify({ readoutS: tel.readoutS, H: tel.height, W: tel.width, f1920: plan.fx0 * 1920 / plan.outW, p0, p1, k0, k1,
    fps: 1 / idx.frameDur, camera: tel.camera, lens: tel.lens, nRows: plan.nRows, analysisW: run.stats.analysisW, analysisH: run.stats.analysisH, segments: tel.segments }));
  if (onPoints) {
    await ctx.post(`vision_${tag}_points.f32`, Float32Array.from(ptsDump));
    const rows = new PlanRows(plan), n = plan.nRows, R = new Float32Array((k1 - k0 + 1) * n * 9), tmp = new Float64Array(9);
    for (let k = k0; k <= k1; k++) for (let j = 0; j < n; j++) {
      rows.rowAt(k, j * (tel.height - 1) / (n - 1), tmp, 0);
      R.set(tmp, ((k - k0) * n + j) * 9);
    }
    await ctx.post(`vision_${tag}_rows.f32`, R);
  }
  const { corr, diag } = foldVision(run.meas, { frameT: tel.frameT, readoutS: tel.readoutS, srcH: tel.height, f1920, segments: tel.segments,
    frameQ: frameOrientations(tel, tel.frameT) }, defaultFoldParams());
  const foldMs = performance.now() - t0;
  await ctx.post(`vision_${tag}_corr_t.f64`, corr.t);
  await ctx.post(`vision_${tag}_corr_v.f64`, corr.v);
  device.destroy();
  const srcPix = tel.width * tel.height;
  return { camera: tel.camera, size: [tel.width, tel.height], clipFps: fps, decoder: sess.variant.id, ...run.stats, foldMs, diag,
    // analysis seconds per minute of footage at this clip's size and rate (and scaled to 4K60 by pixel rate)
    secPerMin: run.stats.seconds / (run.stats.frames / fps / 60),
    secPerMin4k60: run.stats.seconds / (run.stats.frames / fps / 60) * (3840 * 2160 * 60) / (srcPix * fps) };
}

export async function runVisionMode(ctx: HarnessCtx): Promise<Record<string, unknown>> {
  if (!ctx.args.length) return synthetic(ctx);
  const res: Record<string, unknown> = {};
  for (const c of ctx.args) { res[c] = await realClip(ctx, c); ctx.log(c, JSON.stringify(res[c])); }
  res.pass = true;
  return res;
}
