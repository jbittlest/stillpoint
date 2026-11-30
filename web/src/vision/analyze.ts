/**
 * Vision second pass, the analysis loop (runs in the engine worker, which owns the decoder session and the GPU):
 * streams every decoded frame once through the GPU KLT (gpu/klt.ts: grey pyramid at ~960 px, one corner per cell,
 * tracks of the middle frame into both neighbours from the gyro prediction) and measures each middle frame
 * (vision/measure.ts) against the plan's camera rows. Memory: 3 pyramids on the GPU + MEAS_STRIDE floats per frame.
 */
import type { Plan } from '../types';
import { scaleLens } from '../timecal';
import { GpuKlt, type KltTasks, packTasks } from '../gpu/klt';
import { defaultMeasureParams, type FramePoints, MEAS_STRIDE, measureFrame, PlanRows, reliableRadius, RowPredictor } from './measure';

export interface VisionFrameSource {
  next(): Promise<{ frame: VideoFrame; pres: number } | null>;
  close(): void;
}

export interface VisionRunStats {
  frames: number;
  measured: number;
  seconds: number;
  fps: number;
  /** mean corners per frame and tracked (forward and backward) per middle frame */
  corners: number;
  tracked: number;
  gpuMs: number;
  cpuMs: number;
  analysisW: number;
  analysisH: number;
}

export interface VisionRunOptions {
  device: GPUDevice;
  plan: Plan & { virtQ?: Float64Array };
  frames: VisionFrameSource;
  /** plan record of a presentation index */
  recordOf: (pres: number) => number;
  /** presentation frames the source will deliver (for progress) */
  total: number;
  signal?: AbortSignal;
  onProgress?: (done: number, total: number, fps: number) => void;
  width?: number;
  fbPx?: number;
  /** research hook: the tracked points of every measured middle frame (analysis px) */
  onPoints?: (k: number, pts: FramePoints) => void;
}

/** Run the pass; returns per-record measurements (plan.framePts.length x MEAS_STRIDE, NaN where not measured). */
export async function runVisionPass(o: VisionRunOptions): Promise<{ meas: Float64Array; stats: VisionRunStats }> {
  const plan = o.plan;
  const F = plan.framePts.length;
  const rows = new PlanRows(plan);
  const klt = await GpuKlt.create(o.device, plan.srcW, plan.srcH, { width: o.width ?? Math.min(960, plan.srcW) });
  const lensA = scaleLens(plan.lens, klt.W / plan.srcW);
  const pred = new RowPredictor(rows, lensA);
  const mp = defaultMeasureParams(klt.W);
  const rlim = reliableRadius(lensA);
  const fb = (o.fbPx ?? 0.3) * klt.W / 960;
  const meas = new Float64Array(F * MEAS_STRIDE).fill(NaN);
  const t0 = performance.now();
  let gpuMs = 0, cpuMs = 0, nCorners = 0, nTracked = 0, done = 0, measured = 0, lastProg = 0;
  // ring: record held in each slot, corners of the last record
  const slotRec = [-10, -10, -10];
  let corners: { k: number; x: Float32Array; y: Float32Array; n: number } | null = null;
  const bd = 8;
  const inside = (x: number, y: number) => x > bd && x < klt.W - 1 - bd && y > bd && y < klt.H - 1 - bd;
  const gx = new Float64Array(5);
  try {
    for (;;) {
      if (o.signal?.aborted) throw new DOMException('Vision pass cancelled', 'AbortError');
      const got = await o.frames.next();
      if (!got) break;
      const k = o.recordOf(got.pres);
      const slot = ((k % 3) + 3) % 3;
      // a gap: nothing of the ring can be used
      if (slotRec[(slot + 2) % 3] !== k - 1) { slotRec[0] = slotRec[1] = slotRec[2] = -10; corners = null; }
      const m = k - 1;
      const canTrack = corners !== null && corners.k === m && slotRec[(slot + 2) % 3] === m && slotRec[(slot + 1) % 3] === m - 1 && m >= 1;
      let tasks: KltTasks | undefined;
      let tc0 = performance.now();
      if (canTrack) {
        const c = corners!;
        const n = c.n;
        const xa = new Float32Array(2 * n), ya = new Float32Array(2 * n), gxs = new Float32Array(2 * n), gys = new Float32Array(2 * n), dir = new Uint32Array(2 * n);
        for (let i = 0; i < n; i++) {
          for (let d = 0; d < 2; d++) {
            const j = 2 * i + d;
            xa[j] = c.x[i]; ya[j] = c.y[i]; dir[j] = d;
            if (pred.predict(m, d === 0 ? m + 1 : m - 1, c.x[i], c.y[i], gx, 0)) { gxs[j] = gx[0]; gys[j] = gx[1]; }
            else { gxs[j] = c.x[i]; gys[j] = c.y[i]; }
          }
        }
        tasks = packTasks(xa, ya, gxs, gys, dir, 2 * n);
      }
      cpuMs += performance.now() - tc0;
      const tg = performance.now();
      let res;
      try {
        res = await klt.step(got.frame, slot, { detect: true, tasks, middle: (slot + 2) % 3, next: slot, prev: (slot + 1) % 3 });
      } finally {
        got.frame.close();
      }
      gpuMs += performance.now() - tg;
      tc0 = performance.now();
      slotRec[slot] = k;
      // corners of k
      if (res.cells) {
        const cl = res.cells, nc = cl.length / 4;
        let mx = 0;
        for (let i = 0; i < nc; i++) if (cl[4 * i] > mx) mx = cl[4 * i];
        const thr = Math.max(0.01 * mx, 1e-3);
        const xs: number[] = [], ys: number[] = [];
        for (let i = 0; i < nc; i++) {
          if (!(cl[4 * i] >= thr)) continue;
          const x = cl[4 * i + 1], y = cl[4 * i + 2];
          if (Math.hypot((x - lensA.cx) / lensA.fx, (y - lensA.cy) / lensA.fy) >= rlim) continue;
          xs.push(x); ys.push(y);
        }
        corners = { k, x: Float32Array.from(xs), y: Float32Array.from(ys), n: xs.length };
        nCorners += xs.length;
      }
      // tracks of m
      if (canTrack && res.tracks && tasks) {
        const n = tasks.n / 2, tr = res.tracks;
        const P: FramePoints = { n, x: new Float64Array(n), y: new Float64Array(n), xf: new Float64Array(n), yf: new Float64Array(n), xb: new Float64Array(n), yb: new Float64Array(n) };
        const td = new Float32Array(tasks.data);
        let nt = 0;
        for (let i = 0; i < n; i++) {
          const x = td[16 * i], y = td[16 * i + 1];
          P.x[i] = x; P.y[i] = y;
          for (let d = 0; d < 2; d++) {
            const r = 8 * (2 * i + d);
            const ok = tr[r + 4] > 0.5 && Math.hypot(tr[r + 2] - x, tr[r + 3] - y) < fb && inside(tr[r], tr[r + 1]);
            if (d === 0) { P.xf[i] = ok ? tr[r] : NaN; P.yf[i] = ok ? tr[r + 1] : NaN; }
            else { P.xb[i] = ok ? tr[r] : NaN; P.yb[i] = ok ? tr[r + 1] : NaN; }
          }
          if (Number.isFinite(P.xf[i]) && Number.isFinite(P.xb[i])) nt++;
        }
        nTracked += nt;
        o.onPoints?.(m, P);
        measureFrame(pred, m, P, meas, m * MEAS_STRIDE, mp, rlim);
        if (meas[m * MEAS_STRIDE + 2] > 0) measured++;
      }
      cpuMs += performance.now() - tc0;
      done++;
      const now = performance.now();
      if (o.onProgress && (now - lastProg > 250)) { lastProg = now; o.onProgress(done, o.total, done / ((now - t0) / 1000)); }
    }
  } finally {
    o.frames.close();
    klt.destroy();
  }
  const seconds = (performance.now() - t0) / 1000;
  return { meas, stats: { frames: done, measured, seconds, fps: done / Math.max(seconds, 1e-9), corners: nCorners / Math.max(done, 1),
    tracked: nTracked / Math.max(measured, 1), gpuMs, cpuMs, analysisW: klt.W, analysisH: klt.H } };
}
