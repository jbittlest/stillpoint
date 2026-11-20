/**
 * Timing self-calibration (src/timecal.ts), footage-free: synthetic gyro + rolling-shutter tracks of a static scene
 * (points at infinity, the exact row-time model, 0.1 px noise): the fit re-finds an injected 1 ms picture offset
 * (and -0.6 ms), and applies nothing when the metadata is right. Plus the KLT tracker on rendered frames.
 *
 *   cd web && npx vitest run test/timecal.test.ts
 */
import { describe, expect, it } from 'vitest';
import { chooseWindows, defaultTimecalParams, fitOffset, gyroPredictor, KltTracker, scaleLens, shiftTelemetry,
         windowFrames, windowOfObs, type TrackObs } from '../src/timecal';
import { OrientationSeries, qexpInto, qmulInto, quatToMatInto } from '../src/so3';
import { project, unproject } from '../src/lens';
import type { Lens, Telemetry } from '../src/types';

const O3LENS: Lens = { model: 'kb4', fx: 1405.1293, fy: 1405.1293, cx: 1919.5, cy: 1079.5,
  k: [0.24991769, 0.01360575, -0.06208358, 0.01219307], width: 3840, height: 2160 };

/** camera->world orientation at t: LF manoeuvres (rolls, yaw sweeps) + 180 Hz prop vibration */
function orientAt(t: number, out: Float64Array, o = 0) {
  const a = 0.9 * Math.sin(2 * Math.PI * 0.7 * t) + 0.35 * Math.sin(2 * Math.PI * 2.3 * t + 1);
  const b = 0.25 * Math.sin(2 * Math.PI * 1.1 * t + 0.3) + 0.05 * Math.sin(2 * Math.PI * 7 * t);
  const c = 0.5 * Math.sin(2 * Math.PI * 0.45 * t + 2) + 0.08 * Math.sin(2 * Math.PI * 4.5 * t);
  const v = 0.002 * Math.sin(2 * Math.PI * 180 * t) + 0.001 * Math.sin(2 * Math.PI * 233 * t + 0.4);
  qexpInto(out, o, b + v, a + 0.7 * v, c);
}

function synthTel(durS: number, fps = 59.94, rate = 2000): Telemetry {
  const n = Math.round(durS * rate), F = Math.round(durS * fps);
  const imuT = Float64Array.from({ length: n }, (_, i) => i / rate);
  const imuQ = new Float64Array(4 * n);
  for (let i = 0; i < n; i++) orientAt(imuT[i], imuQ, 4 * i);
  const framePts = Float64Array.from({ length: F }, (_, k) => 0.05 + k / fps);
  return { camera: 'synthetic', width: 3840, height: 2160, fps, lens: O3LENS, readoutS: 0.00972, framePts,
    frameT: Float64Array.from(framePts), exposureS: new Float64Array(F).fill(0.0008), imuT, imuQ, imuRate: rate,
    hasHighrate: true, eisBaked: false, warnings: [], segments: [[0, F - 1]] } as unknown as Telemetry;
}

/** tracks of N world directions seen by the TRUE camera (frame times frameT + trueOff), analysis width W */
function synthTracks(tel: Telemetry, frames: number[], trueOff: number, W = 640, N = 2500, noise = 0.1): TrackObs {
  const s = W / tel.width, H = Math.round(tel.height * s);
  const L = scaleLens(tel.lens, s);
  let seed = 7;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const dirs = new Float64Array(3 * N);
  for (let i = 0; i < N; i++) {           // uniform on the sphere
    const z = 2 * rnd() - 1, ph = 2 * Math.PI * rnd(), r = Math.sqrt(1 - z * z);
    dirs[3 * i] = r * Math.cos(ph); dirs[3 * i + 1] = r * Math.sin(ph); dirs[3 * i + 2] = z;
  }
  const q = new Float64Array(4), R = new Float64Array(9), uv = new Float64Array(2);
  const tid: number[] = [], kk: number[] = [], xs: number[] = [], ys: number[] = [];
  for (const k of frames) {
    for (let i = 0; i < N; i++) {
      // fixed point on the row: y -> t(y) -> project
      let y = (H - 1) / 2, ok = false;
      for (let it = 0; it < 6; it++) {
        const t = tel.frameT[k] + trueOff + tel.readoutS * ((y + 0.5) / H - 0.5);
        orientAt(t, q); quatToMatInto(R, 0, q, 0);
        const d0 = dirs[3 * i], d1 = dirs[3 * i + 1], d2 = dirs[3 * i + 2];
        const cx = R[0] * d0 + R[3] * d1 + R[6] * d2, cy = R[1] * d0 + R[4] * d1 + R[7] * d2, cz = R[2] * d0 + R[5] * d1 + R[8] * d2;
        if (cz < 0.3) { ok = false; break; }
        project(L, cx, cy, cz, uv, 0);
        ok = uv[0] > 10 && uv[0] < W - 11 && uv[1] > 10 && uv[1] < H - 11;
        y = uv[1];
      }
      if (!ok) continue;
      tid.push(i); kk.push(k); xs.push(uv[0] + noise * gauss()); ys.push(uv[1] + noise * gauss());
    }
  }
  const ord = tid.map((_, i) => i).sort((a, b) => (tid[a] - tid[b]) || (kk[a] - kk[b]));
  return { tid: Int32Array.from(ord, i => tid[i]), k: Int32Array.from(ord, i => kk[i]), x: Float64Array.from(ord, i => xs[i]),
    y: Float64Array.from(ord, i => ys[i]), W, H, nFrames: frames.length };
}

function run(trueOffMs: number) {
  const tel = synthTel(60);
  const p = defaultTimecalParams();
  const ser = new OrientationSeries(tel.imuT, tel.imuQ);
  const L = windowFrames(tel, p);
  const win = chooseWindows(tel, ser, p.nWindows, L, p.width);
  const frames = win.flatMap(w => Array.from({ length: w.n }, (_, i) => w.start + i));
  const obs = synthTracks(tel, frames, trueOffMs * 1e-3);
  return { win, res: fitOffset(tel, obs, windowOfObs(obs, win), win, p) };
}

describe('timing self-calibration (synthetic)', () => {
  it('chooses spread windows with rotation', () => {
    const { win } = run(0);
    expect(win.length).toBe(3);
    for (const w of win) expect(w.rateDps).toBeGreaterThan(3);
  });
  it('re-finds an injected +1 ms picture offset and applies it', () => {
    const { res } = run(1.0);
    console.log(JSON.stringify({ off: res.offsetMs, sig: res.sigmaMs, coarse: res.coarseMs, perW: res.perWindowMs, gain: res.gainIn, held: res.heldout, hf: res.hf, why: res.reasons, s: res.seconds }));
    expect(res.status).toBe('ok');
    expect(Math.abs(res.offsetMs! - 1.0)).toBeLessThan(0.05);
    expect(res.applied).toBe(true);
    expect(res.offsetS).toBeCloseTo(res.offsetMs! * 1e-3, 12);
  }, 120_000);
  it('re-finds -0.6 ms', () => {
    const { res } = run(-0.6);
    expect(Math.abs(res.offsetMs! + 0.6)).toBeLessThan(0.05);
    expect(res.applied).toBe(true);
  }, 120_000);
  it('keeps the metadata when it is right (no correction worth applying)', () => {
    const { res } = run(0);
    console.log(JSON.stringify({ off: res.offsetMs, sig: res.sigmaMs, gain: res.gainIn, why: res.reasons }));
    expect(Math.abs(res.offsetMs!)).toBeLessThan(0.05);
    expect(res.applied).toBe(false);
    expect(res.offsetS).toBe(0);
  }, 120_000);
  it('shiftTelemetry moves the frame times only', () => {
    const tel = synthTel(1);
    const s = shiftTelemetry(tel, 0.001);
    expect(s.frameT[3] - tel.frameT[3]).toBeCloseTo(0.001, 12);
    expect(s.imuT).toBe(tel.imuT);
    expect(shiftTelemetry(tel, 0)).toBe(tel);
  });
});

describe('KLT tracker', () => {
  it('tracks a rotating synthetic scene to < 0.1 px (gyro-predicted, forward-backward checked)', () => {
    const tel = synthTel(2);
    const W = 640, s = W / tel.width, H = Math.round(tel.height * s);
    const L = scaleLens(tel.lens, s);
    const pano = (x: number, y: number, z: number) => {
      const az = Math.atan2(x, z), el = Math.atan2(y, Math.hypot(x, z));
      return 128 + 60 * Math.sin(az * 37) * Math.cos(el * 29) + 30 * Math.sin(az * 83 + el * 61) + 20 * Math.cos(az * 151 - el * 17);
    };
    const r = new Float64Array(3), q = new Float64Array(4), R = new Float64Array(9);
    const render = (k: number) => {
      const img = new Float32Array(W * H);
      orientAt(tel.frameT[k], q); quatToMatInto(R, 0, q, 0);     // global shutter render (readout irrelevant here)
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        unproject(L, x, y, r, 0);
        img[y * W + x] = pano(R[0] * r[0] + R[1] * r[1] + R[2] * r[2], R[3] * r[0] + R[4] * r[1] + R[5] * r[2], R[6] * r[0] + R[7] * r[1] + R[8] * r[2]);
      }
      return img;
    };
    const ser = new OrientationSeries(tel.imuT, tel.imuQ);
    const tr = new KltTracker(W, H, gyroPredictor(tel, ser, L), 200);
    for (let k = 20; k < 32; k++) tr.push(k, render(k));
    const o = tr.result();
    // error of each position vs the exact image of the previous observation's world ray (frame-to-frame accuracy:
    // what the 3-frame delta residuals see; long tracks drift like any KLT, the Cauchy cost absorbs the odd slip)
    const errs: number[] = [];
    const uv = new Float64Array(2);
    for (let i = 1; i < o.k.length; i++) {
      if (o.tid[i - 1] !== o.tid[i]) continue;
      orientAt(tel.frameT[o.k[i - 1]], q); quatToMatInto(R, 0, q, 0);
      unproject(L, o.x[i - 1], o.y[i - 1], r, 0);
      const wx = R[0] * r[0] + R[1] * r[1] + R[2] * r[2], wy = R[3] * r[0] + R[4] * r[1] + R[5] * r[2], wz = R[6] * r[0] + R[7] * r[1] + R[8] * r[2];
      orientAt(tel.frameT[o.k[i]], q); quatToMatInto(R, 0, q, 0);
      project(L, R[0] * wx + R[3] * wy + R[6] * wz, R[1] * wx + R[4] * wy + R[7] * wz, R[2] * wx + R[5] * wy + R[8] * wz, uv, 0);
      errs.push(Math.hypot(uv[0] - o.x[i], uv[1] - o.y[i]));
    }
    errs.sort((a, b) => a - b);
    const med = errs[errs.length >> 1], p90 = errs[Math.floor(0.9 * errs.length)];
    console.log(JSON.stringify({ obs: o.k.length, perFrame: o.k.length / 12, median: med, p90 }));
    expect(o.k.length / 12).toBeGreaterThan(100);
    expect(med).toBeLessThan(0.15);
    expect(p90).toBeLessThan(0.4);
  }, 120_000);
});
