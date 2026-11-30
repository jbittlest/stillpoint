// Vision second pass (src/vision): the three-frame delta fitter and the fold on synthetic footage with a known gyro
// error. A rolling-shutter fisheye camera flies forward (translation parallax) while rotating; the "gyro" misses a
// high-frequency world-frame error d(t) (6 / 13 / 21 Hz). Tracks are exact projections + 0.05 px noise.
import { describe, expect, it } from 'vitest';
import type { Lens, Telemetry } from '../src/types';
import { project, unproject } from '../src/lens';
import { qexpInto, qmulInto, quatToMatInto } from '../src/so3';
import { defaultMeasureParams, HALF_OFFSET, MatrixRows, MEAS_STRIDE, measureFrame, N_KNOTS, RowPredictor, solveSpd, type FramePoints } from '../src/vision/measure';
import { applyCorrection, defaultFoldParams, foldVision, frameOrientations, repairSpikes, stepsAt, weightedIntegrate } from '../src/vision/fold';
import { Banded, butterSos, sosfiltfilt, Spline3 } from '../src/vision/dsp';

const W = 960, H = 540, FPS = 60, RO = 0.012;
const LENS: Lens = { model: 'kb4', fx: 420, fy: 420, cx: (W - 1) / 2, cy: (H - 1) / 2, k: [0.02, -0.005, 0.001, 0], width: W, height: H };
const deg = Math.PI / 180;

/** gyro error the image shows (world frame, rad) */
let ERR = 1;
function dTrue(t: number, out: number[] = [0, 0, 0]) {
  if (!ERR) { out[0] = out[1] = out[2] = 0; return out; }
  out[0] = 0.02 * deg * Math.sin(2 * Math.PI * 6 * t) + 0.012 * deg * Math.sin(2 * Math.PI * 21 * t + 1);
  out[1] = 0.025 * deg * Math.sin(2 * Math.PI * 13 * t + 0.3);
  out[2] = 0.03 * deg * Math.sin(2 * Math.PI * 9 * t + 2);
  return out;
}
/** smooth true camera motion before the error: yaw sweep + pitch / roll wander */
function qSmooth(t: number, out: Float64Array, o = 0) {
  const v = [0.15 * Math.sin(1.3 * t), 0.6 * t + 0.3 * Math.sin(0.7 * t), 0.1 * Math.sin(0.9 * t + 1)];
  qexpInto(out, o, v[0], v[1], v[2]);
}
/** truth: R_true = Exp(d) R_est, R_est = smooth (the gyro); -> q_true = Exp(d) q_smooth */
function qTrue(t: number, out: Float64Array, o = 0) {
  const a = new Float64Array(4), e = new Float64Array(4), d = dTrue(t);
  qSmooth(t, a); qexpInto(e, 0, d[0], d[1], d[2]); qmulInto(out, o, e, 0, a, 0);
}
const camPos = (t: number) => [0.3 * t, 0, 4.0 * t]; // m (world), forward-ish flight

let seed = 7;
const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

const frameT = (k: number) => k / FPS;
const rowT = (k: number, y: number) => frameT(k) + RO * ((y + 0.5) / H - 0.5);

/** world point X seen in frame k: pixel (rolling shutter by fixed point), or null */
function seeIn(k: number, X: number[], out: Float64Array): boolean {
  let y = H / 2;
  const q = new Float64Array(4), R = new Float64Array(9);
  for (let it = 0; it < 6; it++) {
    const t = rowT(k, y);
    qTrue(t, q); quatToMatInto(R, 0, q, 0);
    const c = camPos(t), dx = X[0] - c[0], dy = X[1] - c[1], dz = X[2] - c[2];
    const x = R[0] * dx + R[3] * dy + R[6] * dz, yy = R[1] * dx + R[4] * dy + R[7] * dz, z = R[2] * dx + R[5] * dy + R[8] * dz;
    if (z < 0.2) return false;
    project(LENS, x, yy, z, out, 0);
    y = out[1];
  }
  return out[0] > 10 && out[0] < W - 11 && out[1] > 10 && out[1] < H - 11;
}

function makePoints(k: number, n: number, noise = 0.05): FramePoints {
  const P: FramePoints = { n: 0, x: new Float64Array(n), y: new Float64Array(n), xf: new Float64Array(n), yf: new Float64Array(n), xb: new Float64Array(n), yb: new Float64Array(n) };
  const r = new Float64Array(3), q = new Float64Array(4), R = new Float64Array(9), uv = new Float64Array(2);
  let i = 0, tries = 0;
  while (i < n && tries++ < 20 * n) {
    const x = 20 + rnd() * (W - 40), y = 20 + rnd() * (H - 40);
    const t = rowT(k, y);
    qTrue(t, q); quatToMatInto(R, 0, q, 0);
    unproject(LENS, x, y, r, 0);
    const depth = 30 + 200 * rnd() ** 2;   // 30..230 m: real parallax
    const c = camPos(t);
    const X = [c[0] + depth * (R[0] * r[0] + R[1] * r[1] + R[2] * r[2]), c[1] + depth * (R[3] * r[0] + R[4] * r[1] + R[5] * r[2]),
      c[2] + depth * (R[6] * r[0] + R[7] * r[1] + R[8] * r[2])];
    const okF = seeIn(k + 1, X, uv); const xf = uv[0], yf = uv[1];
    const okB = seeIn(k - 1, X, uv); const xb = uv[0], yb = uv[1];
    if (!okF || !okB) continue;
    P.x[i] = x + noise * gauss(); P.y[i] = y + noise * gauss();
    P.xf[i] = xf + noise * gauss(); P.yf[i] = yf + noise * gauss();
    P.xb[i] = xb + noise * gauss(); P.yb[i] = yb + noise * gauss();
    i++;
  }
  P.n = i;
  return P;
}

/** the gyro's per-row camera rows (no exposure averaging) */
function gyroRows(F: number, nRows = 32): MatrixRows {
  const m = new Float64Array(F * nRows * 9), q = new Float64Array(4);
  for (let k = 0; k < F; k++) for (let j = 0; j < nRows; j++) {
    const y = j * (H - 1) / (nRows - 1);
    qSmooth(rowT(k, y), q);
    quatToMatInto(m, (k * nRows + j) * 9, q, 0);
  }
  return new MatrixRows(m, nRows, W, H, F);
}

describe('vision dsp', () => {
  it('banded Cholesky matches a dense solve', () => {
    const n = 12, bw = 3, A = new Banded(n, bw), D = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = i; j <= Math.min(n - 1, i + bw); j++) {
      const v = i === j ? 5 + i : 0.3 / (1 + j - i);
      A.add(i, j, v); D[n * i + j] += v; if (i !== j) D[n * j + i] += v;
    }
    const b = Float64Array.from({ length: n }, (_, i) => Math.sin(i));
    const x = A.solve(b, 1), y = new Float64Array(n);
    expect(solveSpd(Float64Array.from(D), b, n, y)).toBe(true);
    for (let i = 0; i < n; i++) expect(x[i]).toBeCloseTo(y[i], 10);
  });
  it('zero-phase Butterworth keeps the passband, removes the stopband, no delay', () => {
    const fs = 60, n = 600;
    const lo = Float64Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * 0.3 * i / fs));
    const hi = Float64Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * 10 * i / fs));
    const sos = butterSos(4, 1, fs, 'highpass');
    const yl = sosfiltfilt(sos, lo, 180), yh = sosfiltfilt(sos, hi, 180);
    const rms = (a: Float64Array, s = 100, e = n - 100) => Math.sqrt(a.slice(s, e).reduce((p, v) => p + v * v, 0) / (e - s));
    expect(rms(yl)).toBeLessThan(0.02);
    let err = 0; for (let i = 100; i < n - 100; i++) err = Math.max(err, Math.abs(yh[i] - hi[i]));
    expect(err).toBeLessThan(0.01);
  });
  it('weighted integration reproduces the increments where trusted and bridges gaps', () => {
    const P = 300, fs = 60;
    const x = Float64Array.from({ length: 3 * (P + 1) }, (_, i) => Math.sin(2 * Math.PI * 8 * Math.floor(i / 3) / fs + (i % 3)));
    const rel = Float64Array.from({ length: 3 * P }, (_, i) => x[i + 3] - x[i]);
    const w = new Float64Array(P).fill(1);
    for (let k = 140; k < 146; k++) w[k] = 0;
    const eps = weightedIntegrate(rel, w, 0.01, fs, 0.3);
    let e = 0, s = 0;
    for (let k = 10; k < P - 10; k++) {
      if (k >= 136 && k < 150) continue;
      for (let c = 0; c < 3; c++) { e += (eps[3 * k + 3 + c] - eps[3 * k + c] - rel[3 * k + c]) ** 2; s += rel[3 * k + c] ** 2; }
    }
    expect(Math.sqrt(e / s)).toBeLessThan(0.05);
    for (const v of eps) expect(Number.isFinite(v)).toBe(true);
  });
  it('natural spline interpolates its knots', () => {
    const t = Float64Array.from([0, 0.1, 0.25, 0.4, 0.5]);
    const v = Float64Array.from({ length: 15 }, (_, i) => Math.cos(i));
    const sp = new Spline3(t, v), o = [0, 0, 0];
    for (let i = 0; i < 5; i++) { sp.at(t[i], o); for (let c = 0; c < 3; c++) expect(o[c]).toBeCloseTo(v[3 * i + c], 12); }
  });
});

describe('vision measure + fold (synthetic)', () => {
  const F = 240; // 4 s
  const rows = gyroRows(F);
  const pred = new RowPredictor(rows, LENS);
  const meas = new Float64Array(F * MEAS_STRIDE).fill(NaN);
  for (let k = 1; k + 1 < F; k++) measureFrame(pred, k, makePoints(k, 400), meas, k * MEAS_STRIDE, defaultMeasureParams(W));

  it('the delta fit sees the second difference of the gyro error at the knots (parallax cancelled)', () => {
    let e2 = 0, s2 = 0, n = 0;
    for (let k = 2; k + 2 < F; k++) {
      const o = k * MEAS_STRIDE;
      expect(meas[o]).toBeGreaterThan(300);
      for (let j = 0; j < 3; j++) {
        const t = frameT(k) + RO * [-0.35, 0, 0.35][j];
        const a = dTrue(t + 1 / FPS), b = dTrue(t), c = dTrue(t - 1 / FPS);
        for (let q = 0; q < 3; q++) {
          const tru = a[q] - 2 * b[q] + c[q];
          e2 += (meas[o + 4 + 3 * j + q] - tru) ** 2; s2 += tru * tru; n++;
        }
      }
    }
    // relative error of the measured delta vs the truth
    expect(Math.sqrt(e2 / s2)).toBeLessThan(0.25);
  });

  const ft = Float64Array.from({ length: F }, (_, k) => frameT(k));
  // telemetry = the gyro (smooth), 1 kHz
  const N = Math.ceil((F / FPS + 0.2) * 1000);
  const imuT = Float64Array.from({ length: N }, (_, i) => -0.1 + i / 1000);
  const imuQ = new Float64Array(4 * N);
  for (let i = 0; i < N; i++) qSmooth(imuT[i], imuQ, 4 * i);
  const tel = { imuT, imuQ, frameT: ft } as unknown as Telemetry;
  /** RMS world-frame error vs the truth (1080p-eq px at f 900), away from the clip ends */
  const errPx = (q: Float64Array) => {
    const qa = new Float64Array(4), qt = new Float64Array(4), tmp = new Float64Array(4);
    let e = 0, n = 0;
    for (let i = 0; i < N; i++) {
      const t = imuT[i];
      if (t < 0.6 || t > F / FPS - 0.6) continue;
      qTrue(t, qt);
      qa[0] = q[4 * i]; qa[1] = -q[4 * i + 1]; qa[2] = -q[4 * i + 2]; qa[3] = -q[4 * i + 3];
      qmulInto(tmp, 0, qt, 0, qa, 0);
      e += 4 * (tmp[1] ** 2 + tmp[2] ** 2 + tmp[3] ** 2); n++;
    }
    return Math.sqrt(e / n) * 900;
  };
  const run = (over: Partial<ReturnType<typeof defaultFoldParams>>) => {
    const { corr, diag } = foldVision(meas, { frameT: ft, readoutS: RO, srcH: H, f1920: 900, frameQ: frameOrientations(tel, ft) },
      { ...defaultFoldParams(), ...over });
    expect(diag.trustedFrac).toBeGreaterThan(0.9);
    expect(corr.t.length).toBeGreaterThan(2 * F);
    return errPx(applyCorrection(tel, corr).imuQ);
  };

  it('the fold recovers the high-frequency gyro error (corrected telemetry closer to the truth)', () => {
    const before = errPx(imuQ);
    expect(before).toBeGreaterThan(0.4);
    // without the step limiter (this synthetic error steps > 0.3 px / frame at 21 Hz with no gyro event to allow it)
    expect(run({ stepFloorPx: 0 })).toBeLessThan(0.25 * before);
    // the shipped defaults: the second (linear) fold gives back most of what the limiter held back
    const two = run({}), one = run({ folds: 1 });
    expect(two).toBeLessThan(0.45 * before);
    expect(two).toBeLessThan(one);
  });

  it('reliability weighting keeps a correction both image halves agree on', () => {
    const before = errPx(imuQ);
    const { diag } = foldVision(meas, { frameT: ft, readoutS: RO, srcH: H, f1920: 900, frameQ: frameOrientations(tel, ft) },
      { ...defaultFoldParams(), relK: 2 });
    expect(diag.relGain!.length).toBe(6);   // 5 bands + the overall trust gate
    for (const g of diag.relGain!.slice(1)) expect(g).toBeGreaterThan(0.8);
    expect(run({ relK: 2 })).toBeLessThan(0.5 * before);
  });

  it('reliability weighting drops what the two halves disagree on (the image measuring its own error)', () => {
    // halves = full measurement +- a large independent error: the full correction is no better than that
    const m2 = Float64Array.from(meas);
    let sd = 1;
    const rn = () => ((sd = (sd * 1103515245 + 12345) >>> 0) / 4294967296 - 0.5);
    for (let k = 1; k + 1 < F; k++) {
      const o = k * MEAS_STRIDE;
      for (let q = 0; q < 3; q++) {
        const e = 3e-3 * rn(), es = 3e-3 * rn();
        for (let j = 0; j < 3; j++) m2[o + 4 + 3 * j + q] += e;
        m2[o + HALF_OFFSET + q] = m2[o + 4 + 3 + q] + 2 * e;
        m2[o + HALF_OFFSET + 3 + q] = m2[o + 4 + 3 + q] - 2 * e;
        m2[o + HALF_OFFSET + 6 + q] = m2[o + 13 + 3 + q] + es;
        m2[o + HALF_OFFSET + 9 + q] = m2[o + 13 + 3 + q] - es;
      }
    }
    const ctx = { frameT: ft, readoutS: RO, srcH: H, f1920: 900, frameQ: frameOrientations(tel, ft) };
    const off = foldVision(m2, ctx, { ...defaultFoldParams(), relK: 0 });
    const on = foldVision(m2, ctx, { ...defaultFoldParams(), relK: 4 });
    expect(Math.max(...on.diag.relGain!.slice(2, 5))).toBeLessThan(0.3);
    expect(on.diag.corrRmsPx).toBeLessThan(0.7 * off.diag.corrRmsPx);
  });

});

describe('vision fold without a gyro error (parallax only)', () => {
  it('leaves the camera path alone', () => {
    ERR = 0;
    try {
      const F = 180, rows = gyroRows(F), pred = new RowPredictor(rows, LENS);
      const meas = new Float64Array(F * MEAS_STRIDE).fill(NaN);
      for (let k = 1; k + 1 < F; k++) measureFrame(pred, k, makePoints(k, 400), meas, k * MEAS_STRIDE, defaultMeasureParams(W));
      const ft = Float64Array.from({ length: F }, (_, k) => frameT(k));
      const { corr, diag } = foldVision(meas, { frameT: ft, readoutS: RO, srcH: H, f1920: 900 }, defaultFoldParams());
      expect(diag.trustedFrac).toBeGreaterThan(0.9);
      let mx = 0;
      for (let i = 0; i < corr.v.length; i++) mx = Math.max(mx, Math.abs(corr.v[i]) * 900);
      let s2 = 0, n = 0, mxIn = 0;
      for (let i = 0; i < corr.t.length; i++) {
        const v = Math.hypot(corr.v[3 * i], corr.v[3 * i + 1], corr.v[3 * i + 2]) * 900;
        if (corr.t[i] > 0.5 && corr.t[i] < F / FPS - 0.5) { s2 += v * v; n++; mxIn = Math.max(mxIn, v); }
      }
      if (process.env.SP_DEBUG) throw new Error(JSON.stringify({ mx, mxIn, rms: Math.sqrt(s2 / n) }));
      expect(mx).toBeLessThan(0.2); // px (1080p-eq): residual parallax leak, no clip-end ringing
      expect(Math.sqrt(s2 / n)).toBeLessThan(0.06);
    } finally { ERR = 1; }
  });
});

describe('vision one-frame spike repair', () => {
  // per-pair error steps: smooth vibration (0.3 px at 9 Hz) + one isolated 1.5 px step at pair K; measured by the
  // single pairs (+ smooth parallax drift) and, as their difference, by the three-frame deltas
  const F = 240, K = 120, AX = 800, fs = 60;
  const step = (k: number, spike: boolean) => [0.3 * Math.sin(2 * Math.PI * 9 * k / fs) / AX, 0.1 * Math.cos(2 * Math.PI * 7 * k / fs) / AX,
    (k === K && spike ? 1.5 : 0) / AX];
  const build = (spikeSingle: boolean, spikeDelta: boolean) => {
    const meas = new Float64Array(F * MEAS_STRIDE).fill(NaN);
    for (let k = 0; k + 1 < F; k++) {
      const o = k * MEAS_STRIDE, s = step(k, spikeSingle), sd = step(k, spikeDelta), sdp = step(k - 1, spikeDelta);
      meas[o] = 300; meas[o + 1] = 0.8; meas[o + 2] = 300; meas[o + 3] = 0.25;
      for (let j = 0; j < N_KNOTS; j++) for (let c = 0; c < 3; c++) {
        meas[o + 13 + 3 * j + c] = s[c] + (c === 0 ? 2 / AX : 0); // + constant-velocity parallax (no one-frame part)
        meas[o + 4 + 3 * j + c] = k >= 1 ? sd[c] - sdp[c] : NaN;
      }
    }
    return meas;
  };
  // the gyro's one-frame event at K (px, world): the gyro moved 3 px in one frame, the image says it left 1.5 px
  const gvec = new Float64Array(3 * (F - 1));
  gvec[3 * K + 2] = -3;
  const run = (meas: Float64Array, g: Float64Array | null = gvec) => {
    const total = Array.from({ length: N_KNOTS }, () => new Float64Array(3 * F));
    const st = repairSpikes(total, meas, F, AX, fs, defaultFoldParams(), new Uint8Array(F - 1).fill(1), g);
    return { n: st.length, k: st[0]?.k, px: st.length ? Math.hypot(st[0].d[0], st[0].d[1], st[0].d[2]) * AX : 0, z: st[0]?.d[2] ?? 0 };
  };
  it('removes an isolated step both the single pair and the deltas see, at a gyro event', () => {
    const r = run(build(true, true));
    expect(r.n).toBe(1);
    expect(r.k).toBe(K);
    expect(r.px).toBeGreaterThan(1.3); // the 1.5 px step, in the error's direction
    expect(r.px).toBeLessThan(1.7);
    expect(r.z).toBeGreaterThan(0);
  });
  it('leaves a single-pair spike the deltas do not confirm', () => {
    expect(run(build(true, false)).n).toBe(0);
  });
  it('leaves a spike without a gyro one-frame event to explain it', () => {
    expect(run(build(true, true), new Float64Array(3 * (F - 1))).n).toBe(0);
  });
});

describe('vision correction steps', () => {
  it('a step is 0 before t0, complete by t1 and fades out over decayS', () => {
    const steps = [{ t0: 1, t1: 1.01, v: [0, 0, 0.002], decayS: 0.6 }];
    const at = (t: number) => { const o = [0, 0, 0]; stepsAt(steps, t, o); return o[2]; };
    expect(at(0.99)).toBe(0);
    expect(at(1.005)).toBeCloseTo(0.001, 6);
    expect(at(1.0101)).toBeCloseTo(0.002, 5);
    expect(at(1.31)).toBeCloseTo(0.001, 5);
    expect(at(1.62)).toBe(0);
  });
});
