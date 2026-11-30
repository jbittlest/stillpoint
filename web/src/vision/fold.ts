/**
 * Vision "second pass" — the folding half: per-frame measurements (vision/measure.ts, WORLD-frame knot vectors) ->
 * a robust world-frame orientation correction d(t), applied as q_cam'(t) = Exp(d(t)) q_cam(t) to the telemetry, so the
 * plan builder re-smooths the corrected camera path with the usual optimizer.
 *
 * Port of engine/stillpoint/pipeline.py delta_dense + _fold_bands and closedloop.fold_residuals (engine v8
 * OPTICAL_PRESET: three-frame delta, per-row-band fold at 3 knots each at its own rolling-shutter time, delta-support
 * trust, xover 4 Hz to the single-pair errors), per row knot j:
 *   1. rel_j = integral of the deltas (weighted, LF re-anchored), its < xover part replaced by the single-pair errors;
 *   2. pair weights (confidence ramp; the delta support also admits a pair), robust Hampel outlier rejection (a spike
 *      that equals the gyro's own one-frame event is the image refuting the gyro and is kept), weighted integration
 *      (untrusted pairs bridged), zero-phase high-pass (order 4, 1 Hz), smooth support weight, soft clamp, step limiter
 *      (no step larger than the gyro's own one-frame event allows), jump guard;
 *   2b. reliability weighting (web v9, reliabilityGains): the two diagonal quadrant pairs of the image are folded on
 *      their own; their disagreement is the measurement's own error, per frequency band and over time. An overall
 *      trust gate fades the whole correction out where the image mostly measures its own error (the 1 kHz-attitude
 *      cameras), and a fraction (relBandK) of the per-band Wiener suppression is applied;
 *   3. one-frame spike repair (repairSpikes): a step the single pair still sees after the folds, confirmed by the
 *      deltas, is added to the correction (the role of the desktop's jump guard re-measure, jumpguard.py);
 *   4. the three knot series merged by time (frame time + readout x knot row) into one natural cubic spline.
 * Differences from the desktop: measurement on the original frames (no previews), so the integration runs in the
 * world frame (exact for the measured increments); folds 2+ are LINEAR (the measurement minus what the previous folds
 * applied; tracks do not depend on the plan) and reuse fold 1's outlier decisions (re-running the Hampel test on the
 * much smaller linear remainder flagged pairs fold 1 had followed, and bridging them put back one-frame steps: the
 * DJI_0028 8-33 jumps of web v8), and there is no window-wise re-measure / acceptance.
 */
import type { Telemetry } from '../types';
import { OrientationSeries, qexpInto, qlogInto, qmulInto, qnormalizeInPlace } from '../so3';
import { Banded, butterSos, filtfilt3, hannSmooth, medianFilterNearest, runningMean, runningNanMedian, smoothstep, Spline3 } from './dsp';
import { HALF_OFFSET, KNOTS_YN, MEAS_STRIDE, N_KNOTS } from './measure';

export interface FoldParams {
  folds: number;
  xoverHz: number;
  hpHz: number;
  hpOrder: number;
  clampDeg: number;
  confLo: number;
  confMin: number;
  supportLo: number;
  supportHi: number;
  /** single-pair confidence = its inlier fraction mapped from [singleLo, singleHi] */
  singleLo: number;
  singleHi: number;
  lam: number;
  anchorS: number;
  supportMin: number;
  outlierK: number;
  outlierFloorPx: number;
  jumpPx: number;
  jumpSupport: number;
  notchS: number;
  stepFloorPx: number;
  stepGyroGain: number;
  stepRelaxS: number;
  explainGyro: boolean;
  /** fade the correction in / out over this from the ends of every measured stretch (s) */
  edgeFadeS: number;
  /** band knots = centre + bandStrength x (band - centre) (pipeline band_strength) */
  bandStrength: number;
  /** folds 2+ re-run the outlier test on the (much smaller) remaining residual (else they reuse fold 1's outliers) */
  refitOutliers: boolean;
  /** the edge fade starts only at runs of >= this many seconds of untrusted pairs (0: any two) */
  edgeGapS: number;
  /** one-frame spike repair (repairSpikes): min size px (0 = off), z over the local level, delta agreement cos and
   *  size ratio, max applied px, fade-out time s */
  spikeMinPx: number;
  spikeZ: number;
  spikeCos: number;
  spikeRatio: number;
  spikeMaxPx: number;
  spikeDecayS: number;
  /** ... only at a gyro one-frame event >= spikeGyroMinPx whose residual (-event) points the spike's way
   *  (cos >= spikeGyroCos; -1: no gyro condition) and spike <= spikeGyroGain x event + 0.5 px */
  spikeGyroCos: number;
  spikeGyroMinPx: number;
  spikeGyroGain: number;
  /** reliability weighting (reliabilityGains): per frequency band, the correction is scaled by the Wiener gain
   *  1 - relK x noise / power, noise = the disagreement of the two image halves' own folds; 0 = off */
  relK: number;
  /** band edges (Hz) of the reliability weighting, and the local power window (s, at least 4 cycles of the band) */
  relBands: number[];
  relWinS: number;
  /** overall trust gate: power-weighted mean gain over relGateS s; the correction fades out below relGateLo */
  relGateLo: number;
  relGateHi: number;
  relGateS: number;
  /** how much of the per-band suppression is applied (0: the overall gate only, 1: the full Wiener gains) */
  relBandK: number;
}

export function defaultFoldParams(): FoldParams {
  return { folds: 2, xoverHz: 4, hpHz: 1, hpOrder: 4, clampDeg: 0.5, confLo: 0.3, confMin: 0.6, supportLo: 0.1,
    supportHi: 0.3, singleLo: 0.3, singleHi: 0.7, lam: 0.01, anchorS: 0.3, supportMin: 0.25, outlierK: 5,
    outlierFloorPx: 0.15, jumpPx: 0.5, jumpSupport: 0.25, notchS: 0.2, stepFloorPx: 0.3, stepGyroGain: 1.5,
    stepRelaxS: 0.2, explainGyro: true, edgeFadeS: 0.4, bandStrength: 1, refitOutliers: false, edgeGapS: 0.1,
    spikeMinPx: 0.4, spikeZ: 2, spikeCos: 0.85, spikeRatio: 0.5, spikeMaxPx: 3, spikeDecayS: 0.6,
    spikeGyroCos: 0.5, spikeGyroMinPx: 0.3, spikeGyroGain: 3, relK: 1, relBands: [2, 4, 8, 16], relWinS: 2,
    relGateLo: 0.5, relGateHi: 0.8, relGateS: 4, relBandK: 0.3 };
}

export interface FoldContext {
  /** per record: centre-row mid-exposure time on the IMU timeline (frameT + calibrated offset) */
  frameT: Float64Array;
  readoutS: number;
  srcH: number;
  /** 1080p-equivalent output focal (px / rad): the px thresholds are in 1080p-eq px */
  f1920: number;
  /** continuous shots [first, lastInclusive] (never integrate across a boundary) */
  segments?: Array<[number, number]>;
  /** camera->world orientation at the centre row of each record (F x 4): gyro one-frame events */
  frameQ?: Float64Array;
}

export interface VisionCorrection {
  /** knot times (IMU timeline, ascending) and world-frame rotation vectors (n x 3) */
  t: Float64Array;
  v: Float64Array;
  /** one-frame steps (repairSpikes), added to the spline: 0 before t0, ramped in to v by t1, faded out over decayS */
  steps?: Array<{ t0: number; t1: number; v: number[]; decayS: number }>;
}

export interface FoldDiagnostics {
  frames: number;
  /** fraction of pairs with a usable delta / trusted weight */
  deltaFrac: number;
  trustedFrac: number;
  /** RMS of the measured >2 Hz residual path before / after (1080p-eq px, centre knot, linear model) */
  hfBeforePx: number;
  hfAfterPx: number;
  corrRmsPx: number;
  corrMaxDeg: number;
  outliers: number;
  stepsLimited: number;
  jumpsFixed: number;
  gyroRefuted: number;
  folds: number;
  spikesRepaired?: number;
  supportPct?: number[];
  /** reliability weighting: mean gain per band (low to high), then the mean overall trust gate */
  relGain?: number[];
}

// ───────────────────────────── closedloop.py pieces ─────────────────────────────

export function pairWeights(conf: Float64Array, lo: number, hi: number): Float64Array {
  return Float64Array.from(conf, c => (Number.isFinite(c) ? Math.min(1, Math.max(0, (c - lo) / Math.max(hi - lo, 1e-6))) ** 2 : 0));
}

/**
 * closedloop.weighted_integrate (anchor_s > 0): eps = L + H minimising sum w (D1 eps - rel)^2 + lam |D2 eps|^2
 * + mu |D2 L|^2 + rho |H|^2. rel (P x 3), w (P) -> eps ((P+1) x 3), zero-mean. Banded (interleaved L/H) Cholesky.
 */
export function weightedIntegrate(rel: Float64Array, w: Float64Array, lam: number, fs: number, anchorS = 0.3, lfHz = 1): Float64Array {
  const P = w.length, n = P + 1;
  const eps = new Float64Array(3 * n);
  if (P === 0) return eps;
  const ww = Float64Array.from(w, (x, i) => (Number.isFinite(rel[3 * i]) && Number.isFinite(rel[3 * i + 1]) && Number.isFinite(rel[3 * i + 2]) ? x : 0));
  const rr = Float64Array.from(rel, x => (Number.isFinite(x) ? x : 0));
  const anchored = anchorS > 0 && n >= 8;
  const mu = anchored ? (fs / (2 * Math.PI * lfHz)) ** 2 : 0;
  const T = Math.max(anchorS * fs, 2);
  const rho = anchored ? mu / T ** 4 : 0;
  const nv = anchored ? 2 * n : n;
  const A = new Banded(nv, anchored ? 5 : 2);
  const L = (i: number) => (anchored ? 2 * i : i), Hh = (i: number) => 2 * i + 1;
  // blocks: DD = D1^T W D1 (tri), S2 = D2^T D2 (penta)
  const addSym = (fn: (i: number, j: number, v: number) => void) => {
    for (let p = 0; p < P; p++) { const v = ww[p]; fn(p, p, v); fn(p + 1, p + 1, v); fn(p, p + 1, -v); }
  };
  const addS2 = (fn: (i: number, j: number, v: number) => void, s: number) => {
    if (s === 0) return;
    const c = [1, -2, 1];
    for (let r = 0; r + 2 < n; r++) for (let a = 0; a < 3; a++) for (let b = a; b < 3; b++) fn(r + a, r + b, s * c[a] * c[b]);
  };
  if (!anchored) {
    addSym((i, j, v) => A.add(i, j, v));
    addS2((i, j, v) => A.add(i, j, v), lam);
    for (let i = 0; i < n; i++) A.add(i, i, 1e-9);
  } else {
    // [[DD + (lam+mu) S2 + eps I, DD + lam S2], [DD + lam S2, DD + lam S2 + rho I]]
    addSym((i, j, v) => {
      A.add(L(i), L(j), v); A.add(Hh(i), Hh(j), v); A.add(L(i), Hh(j), v);
      if (i !== j) A.add(Hh(i), L(j), v);
    });
    addS2((i, j, v) => A.add(L(i), L(j), v), lam + mu);
    addS2((i, j, v) => {
      A.add(Hh(i), Hh(j), v); A.add(L(i), Hh(j), v);
      if (i !== j) A.add(Hh(i), L(j), v);
    }, lam);
    for (let i = 0; i < n; i++) { A.add(L(i), L(i), 1e-9); A.add(Hh(i), Hh(i), rho); }
  }
  const b = new Float64Array(3 * nv);
  for (let p = 0; p < P; p++) for (let c = 0; c < 3; c++) {
    const v = ww[p] * rr[3 * p + c];
    b[3 * L(p) + c] -= v; b[3 * L(p + 1) + c] += v;
    if (anchored) { b[3 * Hh(p) + c] -= v; b[3 * Hh(p + 1) + c] += v; }
  }
  const z = A.solve(b, 3);
  const mean = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) {
    const v = anchored ? z[3 * L(i) + c] + z[3 * Hh(i) + c] : z[3 * i + c];
    eps[3 * i + c] = v; mean[c] += v / n;
  }
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) eps[3 * i + c] -= mean[c];
  return eps;
}

/** closedloop._highpass: zero-phase Butterworth high-pass of an (n x 3) series (mean removed when hp <= 0). */
export function highpass3(x: Float64Array, fs: number, hpHz: number, order: number): Float64Array {
  const n = x.length / 3;
  if (hpHz <= 0 || n < 8) {
    const out = Float64Array.from(x);
    for (let c = 0; c < 3; c++) { let m = 0; for (let i = 0; i < n; i++) m += x[3 * i + c] / n; for (let i = 0; i < n; i++) out[3 * i + c] -= m; }
    return out;
  }
  const sos = butterSos(order, hpHz, fs, 'highpass');
  const padlen = Math.floor(Math.min(n - 1, Math.max(3 * fs / hpHz, 3 * (2 * sos.length + 1))));
  return filtfilt3(sos, x, padlen);
}

export function supportWeight(w: Float64Array, fs: number, winS = 0.25, lo = 0.15, hi = 0.35, fadeS = 0.15): Float64Array {
  const P = w.length;
  if (P === 0) return new Float64Array(1);
  const s = runningMean(w, Math.round(winS * fs) | 1);
  const g = new Float64Array(P + 1);
  for (let i = 0; i <= P; i++) {
    const sf = i === 0 ? s[0] : i === P ? s[P - 1] : 0.5 * (s[i - 1] + s[i]);
    g[i] = sf <= lo ? 0 : smoothstep((sf - lo) / Math.max(hi - lo, 1e-6));
  }
  return Float64Array.from(hannSmooth(g, Math.max(1, Math.round(fadeS * fs))), v => Math.min(1, Math.max(0, v)));
}

/** velocity-outlier size per pair (px) of a per-frame series x (F x 3, rad) */
export function stepSeries(x: Float64Array, axPx: number, half = 3): Float64Array {
  const F = x.length / 3;
  if (F < 2) return new Float64Array(0);
  const v = new Float64Array(3 * (F - 1));
  for (let i = 0; i + 1 < F; i++) for (let c = 0; c < 3; c++) v[3 * i + c] = (x[3 * i + 3 + c] - x[3 * i + c]) * axPx;
  const med = [0, 1, 2].map(c => medianFilterNearest(v, F - 1, 3, c, half));
  return Float64Array.from({ length: F - 1 }, (_, i) => Math.hypot(v[3 * i] - med[0][i], v[3 * i + 1] - med[1][i], v[3 * i + 2] - med[2][i]));
}

/** closedloop.reject_outliers (no pred_px; pred_vec = the gyro's one-frame event as the residual it would leave). */
export function rejectOutliers(rel: Float64Array, w: Float64Array, axPx: number, predVec: Float64Array | null,
                               k = 5, floorPx = 0.15, half = 4, scaleHalf = 30, wMin = 0.02, iters = 2,
                               explainCos = 0.7, explainMax = 1.4, explainMinPx = 0.3): { out: Uint8Array; refuted: number } {
  const P = w.length;
  let out = new Uint8Array(P);
  let refuted = 0;
  if (P < 2 * half + 1) return { out, refuted };
  const d = Float64Array.from(rel, v => v * axPx);
  const use = Uint8Array.from(w, (x, i) => (x >= wMin && Number.isFinite(d[3 * i]) && Number.isFinite(d[3 * i + 1]) && Number.isFinite(d[3 * i + 2]) ? 1 : 0));
  for (let it = 0; it < Math.max(1, iters); it++) {
    const dn = new Float64Array(3 * P);
    for (let i = 0; i < P; i++) for (let c = 0; c < 3; c++) dn[3 * i + c] = use[i] && !out[i] ? d[3 * i + c] : NaN;
    const med = [0, 1, 2].map(c => runningNanMedian(dn, P, 3, c, half));
    const dev = new Float64Array(P), dvec = new Float64Array(3 * P), devn = new Float64Array(P);
    const gl: number[] = [];
    for (let i = 0; i < P; i++) {
      for (let c = 0; c < 3; c++) { const m = Number.isFinite(med[c][i]) ? med[c][i] : 0; dvec[3 * i + c] = d[3 * i + c] - m; }
      dev[i] = Math.hypot(dvec[3 * i], dvec[3 * i + 1], dvec[3 * i + 2]);
      devn[i] = use[i] && !out[i] ? dev[i] : NaN;
      if (Number.isFinite(devn[i])) gl.push(devn[i]);
    }
    gl.sort((a, b) => a - b);
    const g = gl.length ? gl[gl.length >> 1] : floorPx;
    const scale = runningNanMedian(devn, P, 1, 0, scaleHalf);
    const nw = new Uint8Array(P);
    refuted = 0;
    for (let i = 0; i < P; i++) {
      const sc = Number.isFinite(scale[i]) ? scale[i] : g;
      let bad = use[i] === 1 && dev[i] > Math.max(k * sc, floorPx);
      if (bad && predVec) {
        const px = predVec[3 * i], py = predVec[3 * i + 1], pz = predVec[3 * i + 2];
        const pn = Math.hypot(px, py, pz);
        const cos = (dvec[3 * i] * px + dvec[3 * i + 1] * py + dvec[3 * i + 2] * pz) / Math.max(dev[i] * pn, 1e-12);
        if (pn >= explainMinPx && cos >= explainCos && dev[i] <= explainMax * pn) { bad = false; refuted++; }
      }
      nw[i] = bad ? 1 : 0;
    }
    let same = true;
    for (let i = 0; i < P; i++) if (nw[i] !== out[i]) { same = false; break; }
    out = nw;
    if (same) break;
  }
  return { out, refuted };
}

function notch(F: number, centres: number[], half: number): Float64Array {
  const m = new Float64Array(F).fill(1);
  for (const c of centres) for (let j = 0; j < F; j++) {
    const u = Math.abs(j - c) / Math.max(half, 1);
    if (u < 1) m[j] *= 1 - 0.5 * (1 + Math.cos(Math.PI * u));
  }
  return m;
}

export function jumpGuard(c: Float64Array, support: Float64Array, axPx: number, fs: number, jumpPx = 0.5,
                          supportMin = 0.5, notchS = 0.2, maxIter = 3): { c: Float64Array; fixed: number } {
  const F = c.length / 3;
  if (F < 8) return { c: Float64Array.from(c), fixed: 0 };
  const half = Math.max(2, Math.round(notchS * fs));
  const fixed: number[] = [];
  let fac = new Float64Array(F).fill(1);
  let cur = Float64Array.from(c);
  for (let it = 0; it < maxIter; it++) {
    const J = stepSeries(cur, axPx);
    const bad: number[] = [];
    for (let i = 0; i < J.length; i++) if (J[i] > jumpPx && support[i] < supportMin && !fixed.includes(i)) bad.push(i);
    if (!bad.length) break;
    fixed.push(...bad);
    const nt = notch(F, bad.map(b => b + 0.5), half);
    fac = Float64Array.from(fac, (v, i) => v * nt[i]);
    cur = Float64Array.from(c, (v, i) => v * fac[Math.floor(i / 3)]);
  }
  return { c: cur, fixed: fixed.length };
}

export function limitSteps(c0: Float64Array, axPx: number, allowPx: Float64Array, fs: number, relaxS = 0.2, half = 3,
                           iters = 3): { c: Float64Array; limited: number } {
  let c = Float64Array.from(c0);
  const F = c.length / 3;
  const limited = new Set<number>();
  if (F < 2 * half + 3) return { c, limited: 0 };
  const hs = Math.max(1, Math.round(relaxS * fs));
  for (let it = 0; it < Math.max(1, iters); it++) {
    const v = new Float64Array(3 * (F - 1));
    for (let i = 0; i + 1 < F; i++) for (let q = 0; q < 3; q++) v[3 * i + q] = (c[3 * i + 3 + q] - c[3 * i + q]) * axPx;
    const med = [0, 1, 2].map(q => medianFilterNearest(v, F - 1, 3, q, half));
    let any = false;
    const vn = new Float64Array(v.length);
    for (let i = 0; i + 1 < F; i++) {
      const dx = v[3 * i] - med[0][i], dy = v[3 * i + 1] - med[1][i], dz = v[3 * i + 2] - med[2][i];
      const n = Math.hypot(dx, dy, dz);
      const over = n > allowPx[i] * 1.02;
      const s = over ? allowPx[i] / Math.max(n, 1e-12) : 1;
      if (over) { any = true; limited.add(i); }
      vn[3 * i] = med[0][i] + dx * s; vn[3 * i + 1] = med[1][i] + dy * s; vn[3 * i + 2] = med[2][i] + dz * s;
    }
    if (!any) break;
    const cn = new Float64Array(3 * F);
    for (let q = 0; q < 3; q++) cn[q] = c[q];
    for (let i = 1; i < F; i++) for (let q = 0; q < 3; q++) cn[3 * i + q] = cn[3 * i - 3 + q] + vn[3 * i - 3 + q] / axPx;
    const e = Float64Array.from(cn, (x, i) => x - c[i]);
    const es = [0, 1, 2].map(q => hannSmooth(e, hs, 3, q, F));
    c = Float64Array.from(c, (x, i) => x + e[i] - es[i % 3][Math.floor(i / 3)]);
  }
  return { c, limited: limited.size };
}

/** Per pair: the gyro's one-frame event in the world frame (px): velocity outlier of the centre-row rotation. */
export function gyroEvents(frameQ: Float64Array, axPx: number, half = 3): Float64Array {
  const F = frameQ.length / 4;
  if (F < 2) return new Float64Array(0);
  const d = new Float64Array(3 * (F - 1)), tmp = new Float64Array(4), cq = new Float64Array(4);
  for (let i = 0; i + 1 < F; i++) {
    // world-frame increment q_{i+1} q_i^*
    cq[0] = frameQ[4 * i]; cq[1] = -frameQ[4 * i + 1]; cq[2] = -frameQ[4 * i + 2]; cq[3] = -frameQ[4 * i + 3];
    qmulInto(tmp, 0, frameQ, 4 * i + 4, cq, 0);
    qlogInto(d, 3 * i, tmp, 0);
    for (let c = 0; c < 3; c++) d[3 * i + c] *= axPx;
  }
  if (F - 1 < 2 * half + 1) return new Float64Array(d.length);
  const med = [0, 1, 2].map(c => medianFilterNearest(d, F - 1, 3, c, half));
  return Float64Array.from(d, (x, i) => x - med[i % 3][Math.floor(i / 3)]);
}

// ───────────────────────────── pipeline.py pieces ─────────────────────────────

/** Measurement accessors (meas: F x MEAS_STRIDE, row k = middle frame k). */
const nD = (m: Float64Array, k: number) => m[k * MEAS_STRIDE];
const supD = (m: Float64Array, k: number) => m[k * MEAS_STRIDE + 1];
const supS = (m: Float64Array, k: number) => m[k * MEAS_STRIDE + 3];
const dIdx = (k: number, j: number) => k * MEAS_STRIDE + 4 + 3 * j;
const sIdx = (k: number, j: number) => k * MEAS_STRIDE + 13 + 3 * j;
const fin3 = (m: Float64Array, i: number) => Number.isFinite(m[i]) && Number.isFinite(m[i + 1]) && Number.isFinite(m[i + 2]);

/** Pair confidence (P = F-1): the single pair's inlier fraction, raised by the delta fit's own support. */
export function pairConfidence(meas: Float64Array, F: number, p: FoldParams): { conf: Float64Array; deltaOk: Uint8Array; measured: Uint8Array } {
  const P = F - 1;
  const conf = new Float64Array(P), deltaOk = new Uint8Array(P), measured = new Uint8Array(P);
  for (let k = 0; k < P; k++) {
    const sOk = fin3(meas, sIdx(k, 1));
    const dOk = k >= 1 && fin3(meas, dIdx(k, 1)) && nD(meas, k) > 0;
    measured[k] = sOk ? 1 : 0;
    deltaOk[k] = dOk && sOk ? 1 : 0;
    let c = sOk ? p.confLo + (p.confMin - p.confLo) * Math.min(1, Math.max(0, (supS(meas, k) - p.singleLo) / (p.singleHi - p.singleLo))) : 0;
    if (dOk && sOk) {
      const ramp = Math.min(1, Math.max(0, (supD(meas, k) - p.supportLo) / Math.max(p.supportHi - p.supportLo, 1e-6)));
      c = Math.max(c, p.confLo + (p.confMin - p.confLo) * ramp);
    }
    conf[k] = c;
  }
  return { conf, deltaOk, measured };
}

/** pipeline.delta_dense for one knot j: per-pair errors (P x 3, world) from the integrated deltas + single LF. */
export function deltaDense(meas: Float64Array, F: number, j: number, fs: number, wpair: Float64Array, deltaOk: Uint8Array,
                           measured: Uint8Array, xoverHz: number): Float64Array {
  const P = F - 1;
  const single = new Float64Array(3 * P);
  for (let k = 0; k < P; k++) for (let c = 0; c < 3; c++) { const v = meas[sIdx(k, j) + c]; single[3 * k + c] = Number.isFinite(v) ? v : 0; }
  const rel = new Float64Array(3 * P);
  if (P > 8) {
    const inc = new Float64Array(3 * (P - 1)), wi = new Float64Array(P - 1);
    for (let k = 1; k < P; k++) {
      const ok = deltaOk[k] && fin3(meas, dIdx(k, j));
      for (let c = 0; c < 3; c++) inc[3 * (k - 1) + c] = ok ? meas[dIdx(k, j) + c] : 0;
      wi[k - 1] = ok && deltaOk[k - 1] ? Math.min(wpair[k], wpair[k - 1]) : 0;
    }
    const r = weightedIntegrate(inc, wi, 0.01, fs, 0.3);
    const diff = Float64Array.from(single, (v, i) => v - r[i]);
    const corr = P > 16 ? filtfilt3(butterSos(4, xoverHz, fs, 'lowpass'), diff, Math.min(P - 1, Math.floor(3 * fs))) : diff;
    for (let i = 0; i < 3 * P; i++) rel[i] = r[i] + corr[i];
  } else rel.set(single);
  for (let k = 0; k < P; k++) {
    const use = deltaOk[k] || (k + 1 < P && deltaOk[k + 1]);
    for (let c = 0; c < 3; c++) {
      if (!use) rel[3 * k + c] = single[3 * k + c];
      if (!measured[k]) rel[3 * k + c] = NaN;
    }
  }
  return rel;
}

/** closedloop.fold_residuals in the world frame for one knot series. rel (P x 3) -> correction (F x 3). */
export function foldSeries(rel: Float64Array, w0: Float64Array, fs: number, p: FoldParams, axPx: number,
                           gvec: Float64Array | null, outMask?: Uint8Array): { c: Float64Array; outliers: number; refuted: number; limited: number; jumps: number; support: Float64Array; out: Uint8Array } {
  const P = w0.length, F = P + 1;
  const w = Float64Array.from(w0, (x, i) => (fin3(rel, 3 * i) ? x : 0));
  let trusted = 0; for (const x of w) if (x > 0) trusted++;
  if (F < 3 || trusted < 2) return { c: new Float64Array(3 * F), outliers: 0, refuted: 0, limited: 0, jumps: 0, support: new Float64Array(F), out: new Uint8Array(P) };
  const relz = Float64Array.from(rel, x => (Number.isFinite(x) ? x : 0));
  const pv = gvec && p.explainGyro ? Float64Array.from(gvec, x => -x) : null;
  const { out, refuted } = outMask ? { out: outMask, refuted: 0 }
    : p.outlierK > 0 ? rejectOutliers(relz, w, axPx, pv, p.outlierK, p.outlierFloorPx) : { out: new Uint8Array(P), refuted: 0 };
  let nOut = 0;
  for (let i = 0; i < P; i++) if (out[i]) { w[i] = 0; nOut++; }
  const eps = weightedIntegrate(relz, w, p.lam, fs, p.anchorS);
  const hp = highpass3(eps, fs, p.hpHz, p.hpOrder);
  const wf = supportWeight(w, fs, 0.25, Math.max(0, p.supportMin - 0.1), p.supportMin + 0.1, 0.15);
  // the zero-phase filters and the anchored integration ring at the ends of a measured stretch (and of the clip):
  // fade the correction in / out over edgeFadeS from every such end (a synthetic parallax-only clip got 0.39 px there)
  {
    const L = Math.max(1, Math.round(p.edgeFadeS * fs));
    // a frame is OFF inside a run of >= G untrusted pairs (G = 2: any frame between two untrusted pairs)
    const G = Math.max(2, Math.round(p.edgeGapS * fs));
    const off = new Uint8Array(F);
    for (let a = 0; a < P;) {
      if (w[a] > 0) { a++; continue; }
      let b = a; while (b + 1 < P && !(w[b + 1] > 0)) b++;
      if (b - a + 1 >= G || a === 0 || b === P - 1) for (let i = a + 1; i <= b; i++) off[i] = 1;
      if (a === 0) off[0] = 1;
      if (b === P - 1) off[P] = 1;
      a = b + 1;
    }
    const dist = new Float64Array(F).fill(Infinity);
    let last = -1;
    for (let i = 0; i < F; i++) { if (off[i]) last = i; dist[i] = i - last; }
    last = F;
    for (let i = F - 1; i >= 0; i--) { if (off[i]) last = i; dist[i] = Math.min(dist[i], last - i); }
    for (let i = 0; i < F; i++) wf[i] *= smoothstep((dist[i] - 1) / L);
  }
  let c: Float64Array = new Float64Array(3 * F);
  const lim = p.clampDeg * Math.PI / 180, knee = 0.8 * lim;
  for (let i = 0; i < F; i++) {
    const x = wf[i] * hp[3 * i], y = wf[i] * hp[3 * i + 1], z = wf[i] * hp[3 * i + 2];
    const n = Math.hypot(x, y, z);
    const ncl = n <= knee ? n : knee + (lim - knee) * Math.tanh((n - knee) / (lim - knee));
    const s = n > 1e-12 ? ncl / n : 1;
    c[3 * i] = x * s; c[3 * i + 1] = y * s; c[3 * i + 2] = z * s;
  }
  let limited = 0;
  if (p.stepFloorPx > 0 && gvec) {
    const G = Float64Array.from({ length: P }, (_, i) => Math.hypot(gvec[3 * i], gvec[3 * i + 1], gvec[3 * i + 2]));
    const allow = Float64Array.from({ length: P }, (_, i) => Math.max(p.stepFloorPx, p.stepGyroGain * Math.max(G[i], i + 1 < P ? G[i + 1] : 0, i > 0 ? G[i - 1] : 0)));
    const r = limitSteps(c, axPx, allow, fs, p.stepRelaxS);
    c = r.c; limited = r.limited;
  }
  let jumps = 0;
  if (p.jumpPx > 0) {
    const sup = runningMean(w, 5);
    const r = jumpGuard(c, sup, axPx, fs, p.jumpPx, p.jumpSupport, p.notchS);
    c = r.c; jumps = r.fixed;
  }
  return { c, outliers: nOut, refuted, limited, jumps, support: wf, out };
}

/**
 * One-frame spike repair after the folds (on the centre knot). The remaining single-pair residual
 * r_k = single_k - (T_k+1 - T_k); its deviation from the +-3 neighbour median is the one-frame error the image still
 * sees (a lasting step at pair k). Parallax is smooth from frame to frame, so this deviation is parallax-robust even
 * where the single fit's inlier fraction is low (fast, low flight), where the fold's weights fade the correction out.
 * It is cross-checked against the three-frame deltas (an impulse I at pair k leaves +I at middle frame k and -I at
 * k+1): accepted only when both agree in direction and size, the spike stands out from the local level and a gyro
 * one-frame event explains it (the residual it would leave points the spike's way: the image refuting the gyro, as
 * jumpguard.py requires of the plan's own event; without it the step limiter's choice stands). The
 * accepted step (world rad) becomes a VisionCorrection step: it ramps in within the readout gap between frames k and
 * k+1 (every row of frame k+1 sees all of it, no row of frame k any: frame-rigid, and outside the knot spline, whose
 * natural-cubic ringing around a step would bend the rows of the neighbouring frames = jello) and fades out over
 * spikeDecayS with a raised cosine (as jumpguard.py: the return is < 1 Hz).
 */
export function repairSpikes(total: Float64Array[], meas: Float64Array, F: number, ax: number, fs: number, p: FoldParams,
                             measured: Uint8Array, gvec: Float64Array | null): Array<{ k: number; d: number[] }> {
  const P = F - 1, centre = N_KNOTS >> 1, half = 3;
  if (P < 2 * half + 8 || !(p.spikeMinPx > 0)) return [];
  const devOf = (j: number) => {
    const T = total[j], r = new Float64Array(3 * P).fill(NaN), rd = new Float64Array(3 * F).fill(NaN);
    for (let k = 0; k < P; k++) if (measured[k] && fin3(meas, sIdx(k, j)))
      for (let c = 0; c < 3; c++) r[3 * k + c] = (meas[sIdx(k, j) + c] - (T[3 * k + 3 + c] - T[3 * k + c])) * ax;
    for (let k = 1; k < P; k++) if (nD(meas, k) > 0 && fin3(meas, dIdx(k, j)))
      for (let c = 0; c < 3; c++) rd[3 * k + c] = (meas[dIdx(k, j) + c] - (T[3 * k + 3 + c] - 2 * T[3 * k + c] + T[3 * k - 3 + c])) * ax;
    const dev = new Float64Array(3 * P).fill(NaN), buf: number[] = [];
    for (let k = 0; k < P; k++) {
      if (!Number.isFinite(r[3 * k])) continue;
      for (let c = 0; c < 3; c++) {
        buf.length = 0;
        for (let i = k - half; i <= k + half; i++) if (i !== k && i >= 0 && i < P && Number.isFinite(r[3 * i + c])) buf.push(r[3 * i + c]);
        if (buf.length < half) break;
        buf.sort((a, b) => a - b);
        const m = buf.length % 2 ? buf[buf.length >> 1] : 0.5 * (buf[(buf.length >> 1) - 1] + buf[buf.length >> 1]);
        dev[3 * k + c] = r[3 * k + c] - m;
      }
    }
    return { dev, rd };
  };
  const C = devOf(centre);
  const mag = Float64Array.from({ length: P }, (_, k) => Math.hypot(C.dev[3 * k], C.dev[3 * k + 1], C.dev[3 * k + 2]));
  const accept: number[] = [];
  const lv: number[] = [];
  for (let k = 1; k + 1 < P; k++) {
    const m = mag[k];
    if (!(m > p.spikeMinPx)) continue;
    lv.length = 0;
    for (let i = k - 30; i <= k + 30; i++) if (i >= 0 && i < P && Math.abs(i - k) > 2 && Number.isFinite(mag[i])) lv.push(mag[i]);
    lv.sort((a, b) => a - b);
    const level = lv.length ? lv[lv.length >> 1] : 0;
    if (m < p.spikeZ * level) continue;
    // the deltas' view of an impulse at pair k: (rd_k - rd_k+1) / 2
    const iv = [0, 1, 2].map(c => 0.5 * (C.rd[3 * k + c] - C.rd[3 * k + 3 + c]));
    const ni = Math.hypot(iv[0], iv[1], iv[2]);
    if (!Number.isFinite(ni)) continue;
    const cos = (iv[0] * C.dev[3 * k] + iv[1] * C.dev[3 * k + 1] + iv[2] * C.dev[3 * k + 2]) / Math.max(ni * m, 1e-12);
    if (cos < p.spikeCos || ni < p.spikeRatio * m || ni > m / p.spikeRatio) continue;
    // ... at a one-frame event of the gyro (pair k or a neighbour) that would leave this residual: the image
    // refuting the gyro, as in the outlier test (pred = -gyro event). No gyro event: not repaired.
    if (p.spikeGyroCos > -1) {
      if (!gvec) continue;
      let ok = false;
      for (let i = k - 1; i <= k + 1; i++) {
        if (i < 0 || i >= P) continue;
        const gx = -gvec[3 * i], gy = -gvec[3 * i + 1], gz = -gvec[3 * i + 2], gn = Math.hypot(gx, gy, gz);
        if (gn < p.spikeGyroMinPx) continue;
        const cg = (gx * C.dev[3 * k] + gy * C.dev[3 * k + 1] + gz * C.dev[3 * k + 2]) / Math.max(gn * m, 1e-12);
        if (cg >= p.spikeGyroCos && m <= p.spikeGyroGain * gn + 0.5) { ok = true; break; }
      }
      if (!ok) continue;
    }
    accept.push(k);
  }
  return accept.map(k => {
    const d = [0, 1, 2].map(c => C.dev[3 * k + c]);
    const n = Math.hypot(d[0], d[1], d[2]), sc = (n > p.spikeMaxPx ? p.spikeMaxPx / n : 1) / ax;
    return { k, d: d.map(x => x * sc) };
  });
}

/**
 * Reliability weighting (web v9): how far the image measurement can be trusted, per frequency band and over time,
 * measured against itself. The two diagonal quadrant pairs of the image are measured and folded on their own
 * (measure.ts halves, the same weights and outlier decisions as the full fold); their disagreement n = (A - B) / 2
 * estimates the error of the full correction, including the region-dependent part (parallax, lens, rolling shutter)
 * a random split would hide. Per band (edges relBands) the correction is scaled by the local Wiener gain
 * g = clamp(1 - relK |n_b|^2 / |c_b|^2, 0, 1) (powers: running means over max(relWinS, 4 cycles)), on every knot.
 * Where the gyro error is large and common to the whole picture (DJI O3) g ~ 1; where the gyro is already good and
 * the correction is mostly the image's own error (1 kHz-attitude cameras), g -> 0 and the pass falls back to the gyro.
 * Modifies `total` in place; returns the mean gain per band, or null when the halves are missing.
 */
export function reliabilityGains(meas0: Float64Array, total: Float64Array[], foldKnot: (src: Float64Array, j: number, first: boolean) => Float64Array,
                                 F: number, fs: number, p: FoldParams): number[] | null {
  const centre = N_KNOTS >> 1;
  const half = (which: number) => {
    const m = Float64Array.from(meas0);
    let n = 0;
    for (let k = 0; k < F; k++) {
      const o = k * MEAS_STRIDE, h = o + HALF_OFFSET;
      for (let c = 0; c < 3; c++) {
        m[dIdx(k, centre) + c] = meas0[h + 3 * which + c];
        m[sIdx(k, centre) + c] = meas0[h + 6 + 3 * which + c];
      }
      if (Number.isFinite(meas0[h + 3 * which])) n++;
    }
    return n > 16 ? foldKnot(m, centre, false) : null;
  };
  const A = half(0), B = half(1);
  if (!A || !B) return null;
  const nyq = 0.5 * fs;
  const edges = p.relBands.filter(e => e < 0.9 * nyq);
  const pad = Math.min(F - 1, Math.floor(3 * fs));
  const lows = (x: Float64Array) => edges.map(e => filtfilt3(butterSos(4, e, fs, 'lowpass'), x, pad));
  const bands = (x: Float64Array) => {
    const L = lows(x), out: Float64Array[] = [];
    for (let b = 0; b <= edges.length; b++) {
      const hi = b < edges.length ? L[b] : x, lo = b > 0 ? L[b - 1] : null;
      out.push(lo ? Float64Array.from(hi, (v, i) => v - lo[i]) : Float64Array.from(hi));
    }
    return out;
  };
  const noise = Float64Array.from(A, (v, i) => 0.5 * (v - B[i]));
  const cb = bands(total[centre]), nb = bands(noise);
  const gains: Float64Array[] = [];
  const mean: number[] = [];
  for (let b = 0; b <= edges.length; b++) {
    const fLo = b > 0 ? edges[b - 1] : 1;
    const win = Math.max(p.relWinS, 4 / fLo) * fs;
    const pc = new Float64Array(F), pn = new Float64Array(F);
    for (let i = 0; i < F; i++) {
      pc[i] = cb[b][3 * i] ** 2 + cb[b][3 * i + 1] ** 2 + cb[b][3 * i + 2] ** 2;
      pn[i] = nb[b][3 * i] ** 2 + nb[b][3 * i + 1] ** 2 + nb[b][3 * i + 2] ** 2;
    }
    const sc = runningMean(pc, win), sn = runningMean(pn, win);
    const g = Float64Array.from(sc, (v, i) => (v > 1e-30 ? Math.min(1, Math.max(0, 1 - p.relK * sn[i] / v)) : 0));
    gains.push(g);
    let s = 0, c = 0;
    for (let i = 0; i < F; i++) if (sc[i] > 1e-30 && meas0[i * MEAS_STRIDE + 2] > 0) { s += g[i]; c++; }
    mean.push(c ? s / c : 0);
  }
  // overall trust: the mean gain of the bands from 4 Hz up over relGateS (the low bands carry most of the power but
  // also the parallax, so they do not vote); below relGateLo the image is mostly measuring its own error and the
  // whole correction fades out there (above relGateHi it is kept)
  if (p.relGateHi > p.relGateLo) {
    const num = new Float64Array(F), den = new Float64Array(F);
    for (let b = 0; b <= edges.length; b++) {
      if ((b > 0 ? edges[b - 1] : 0) < 4) continue;
      for (let i = 0; i < F; i++) { num[i] += gains[b][i]; den[i] += 1; }
    }
    const sn = runningMean(num, p.relGateS * fs), sd = runningMean(den, p.relGateS * fs);
    const gate = Float64Array.from(sn, (v, i) => (sd[i] > 1e-30 ? smoothstep((v / sd[i] - p.relGateLo) / (p.relGateHi - p.relGateLo)) : 0));
    let gs = 0, gn = 0;
    for (let i = 0; i < F; i++) if (meas0[i * MEAS_STRIDE + 2] > 0) { gs += gate[i]; gn++; }
    mean.push(gn ? gs / gn : 0);
    // the per-band gains applied (relBandK, as a fraction of the computed suppression); the gate always applies
    for (const g of gains) for (let i = 0; i < F; i++) g[i] = gate[i] * (1 - p.relBandK * (1 - g[i]));
  } else for (const g of gains) for (let i = 0; i < F; i++) g[i] = 1 - p.relBandK * (1 - g[i]);
  for (let j = 0; j < N_KNOTS; j++) {
    const bj = bands(total[j]);
    const t = new Float64Array(3 * F);
    for (let b = 0; b < bj.length; b++) for (let i = 0; i < 3 * F; i++) t[i] += gains[b][Math.floor(i / 3)] * bj[b][i];
    total[j].set(t);
  }
  return mean;
}

/** RMS (px) of the > 2 Hz part of the integrated centre-knot error path (closedloop.hf_path_px, trusted pairs only). */
function hfPathPx(rel: Float64Array, w: Float64Array, fs: number, axPx: number): number {
  const P = w.length, F = P + 1;
  if (F < 16) return NaN;
  const eps = new Float64Array(3 * F);
  for (let k = 0; k < P; k++) for (let c = 0; c < 3; c++) eps[3 * k + 3 + c] = eps[3 * k + c] + (w[k] > 0 && Number.isFinite(rel[3 * k + c]) ? rel[3 * k + c] : 0);
  const hp = filtfilt3(butterSos(4, 2, fs, 'highpass'), eps, Math.min(F - 1, Math.floor(3 * fs / 2)));
  let s = 0; for (let i = 0; i < hp.length; i++) s += (hp[i] * axPx) ** 2;
  return Math.sqrt(s / F);
}

/**
 * The whole fold: measurements (F x MEAS_STRIDE) -> world-frame correction knots + diagnostics. `folds` LINEAR folds:
 * fold i+1 folds what is left of the measurement after the correction so far.
 */
export function foldVision(meas0: Float64Array, ctx: FoldContext, p: FoldParams = defaultFoldParams()): { corr: VisionCorrection; diag: FoldDiagnostics } {
  const F = ctx.frameT.length, P = F - 1;
  const dts: number[] = [];
  for (let k = 0; k + 1 < F; k++) dts.push(ctx.frameT[k + 1] - ctx.frameT[k]);
  dts.sort((a, b) => a - b);
  const fs = 1 / (dts[dts.length >> 1] || 1 / 60);
  const ax = ctx.f1920;
  const tKnot = (k: number, j: number) => ctx.frameT[k] + ctx.readoutS * KNOTS_YN[j];
  const meas = Float64Array.from(meas0);
  const { conf, deltaOk, measured } = pairConfidence(meas, F, p);
  let wpair = pairWeights(conf, p.confLo, p.confMin);
  wpair = Float64Array.from(wpair, (x, k) => (measured[k] ? x : 0));
  for (const [a] of ctx.segments ?? []) if (a > 0 && a < F) wpair[a - 1] = 0;
  const gvec = ctx.frameQ ? gyroEvents(ctx.frameQ, ax) : null;
  // the correction so far, per knot (F x 3 each); applied in measurement space for folds 2+
  const total: Float64Array[] = Array.from({ length: N_KNOTS }, () => new Float64Array(3 * F));
  const diag: FoldDiagnostics = { frames: F, deltaFrac: 0, trustedFrac: 0, hfBeforePx: NaN, hfAfterPx: NaN, corrRmsPx: 0,
    corrMaxDeg: 0, outliers: 0, stepsLimited: 0, jumpsFixed: 0, gyroRefuted: 0, folds: 0 };
  let nd = 0, nt = 0, nm = 0;
  for (let k = 0; k < P; k++) { if (measured[k]) nm++; if (deltaOk[k]) nd++; if (wpair[k] > 0) nt++; }
  diag.deltaFrac = nd / Math.max(nm, 1);
  diag.trustedFrac = nt / Math.max(P, 1);
  const sp: number[] = [];
  for (let k = 0; k < P; k++) if (deltaOk[k]) sp.push(supD(meas, k));
  sp.sort((a, b) => a - b);
  if (sp.length) diag.supportPct = [0.1, 0.5, 0.9].map(q => sp[Math.min(sp.length - 1, Math.floor(q * sp.length))]);
  if (nt < 16) return { corr: { t: new Float64Array(0), v: new Float64Array(0) }, diag };
  const centre = N_KNOTS >> 1;
  const masks: Array<Uint8Array | undefined> = new Array(N_KNOTS);
  // LINEAR folds of one knot series: fold i+1 folds what is left of the measurement after the correction so far
  const foldKnot = (src: Float64Array, j: number, first: boolean): Float64Array => {
    const T = new Float64Array(3 * F);
    for (let fold = 0; fold < Math.max(1, p.folds); fold++) {
      const m = Float64Array.from(src);
      for (let k = 0; k < F; k++) for (let c = 0; c < 3; c++) {
        if (k + 1 < F) m[sIdx(k, j) + c] -= T[3 * (k + 1) + c] - T[3 * k + c];
        if (k >= 1 && k + 1 < F) m[dIdx(k, j) + c] -= T[3 * (k + 1) + c] - 2 * T[3 * k + c] + T[3 * (k - 1) + c];
      }
      const rel = deltaDense(m, F, j, fs, wpair, deltaOk, measured, p.xoverHz);
      if (first && j === centre && fold === 0) diag.hfBeforePx = hfPathPx(rel, wpair, fs, ax);
      const r = foldSeries(rel, wpair, fs, p, ax, gvec, p.refitOutliers ? undefined : masks[j]);
      if (first && fold === 0) masks[j] = r.out;
      for (let i = 0; i < 3 * F; i++) T[i] += r.c[i];
      if (first && j === centre) { diag.outliers += r.outliers; diag.stepsLimited += r.limited; diag.jumpsFixed += r.jumps; diag.gyroRefuted += r.refuted; }
    }
    return T;
  };
  for (let j = 0; j < N_KNOTS; j++) total[j] = foldKnot(meas0, j, true);
  diag.folds = Math.max(1, p.folds);
  if (p.relK > 0) {
    const g = reliabilityGains(meas0, total, foldKnot, F, fs, p);
    if (g) diag.relGain = g;
  }
  // (never across a shot boundary)
  const starts = new Set((ctx.segments ?? []).map(([a]) => a));
  const spikes = repairSpikes(total, meas0, F, ax, fs, p, measured, gvec).filter(({ k }) => !starts.has(k + 1));
  diag.spikesRepaired = spikes.length;
  {
    // remaining (linear) after all folds, centre knot
    const m = Float64Array.from(meas0);
    const T = total[centre];
    for (let k = 0; k < F; k++) for (let c = 0; c < 3; c++) {
      if (k + 1 < F) m[sIdx(k, centre) + c] -= T[3 * (k + 1) + c] - T[3 * k + c];
      if (k >= 1 && k + 1 < F) m[dIdx(k, centre) + c] -= T[3 * (k + 1) + c] - 2 * T[3 * k + c] + T[3 * (k - 1) + c];
    }
    diag.hfAfterPx = hfPathPx(deltaDense(m, F, centre, fs, wpair, deltaOk, measured, p.xoverHz), wpair, fs, ax);
  }
  if (p.bandStrength !== 1) for (let j = 0; j < N_KNOTS; j++) if (j !== centre)
    for (let i = 0; i < 3 * F; i++) total[j][i] = total[centre][i] + p.bandStrength * (total[j][i] - total[centre][i]);
  // merge the knot series by time
  const tt: number[] = [], vv: number[] = [];
  const order: Array<[number, number, number]> = [];
  for (let k = 0; k < F; k++) for (let j = 0; j < N_KNOTS; j++) order.push([tKnot(k, j), k, j]);
  order.sort((a, b) => a[0] - b[0]);
  let s2 = 0, mx = 0;
  for (const [t, k, j] of order) {
    if (tt.length && t - tt[tt.length - 1] <= 2e-4) continue;
    tt.push(t);
    const x = total[j][3 * k], y = total[j][3 * k + 1], z = total[j][3 * k + 2];
    vv.push(x, y, z);
    const n = Math.hypot(x, y, z);
    s2 += n * n; mx = Math.max(mx, n);
  }
  diag.corrRmsPx = Math.sqrt(s2 / Math.max(tt.length, 1)) * ax;
  diag.corrMaxDeg = mx * 180 / Math.PI;
  const steps = spikes.map(({ k, d }) => {
    let t0 = ctx.frameT[k] + 0.5 * ctx.readoutS, t1 = ctx.frameT[k + 1] - 0.5 * ctx.readoutS;
    if (!(t1 > t0)) t0 = t1 = 0.5 * (ctx.frameT[k] + ctx.frameT[k + 1]);
    return { t0, t1, v: d, decayS: p.spikeDecayS };
  });
  return { corr: { t: Float64Array.from(tt), v: Float64Array.from(vv), steps }, diag };
}

/** Sum of the correction's one-frame steps at time tq (world rad) into out (added). */
export function stepsAt(steps: NonNullable<VisionCorrection['steps']>, tq: number, out: Float64Array | number[]): void {
  for (const s of steps) {
    if (tq <= s.t0 || tq >= s.t1 + s.decayS) continue;
    const f = tq < s.t1 ? smoothstep((tq - s.t0) / (s.t1 - s.t0)) : 0.5 * (1 + Math.cos(Math.PI * (tq - s.t1) / s.decayS));
    out[0] += f * s.v[0]; out[1] += f * s.v[1]; out[2] += f * s.v[2];
  }
}

/** A copy of the telemetry with the correction applied to every IMU orientation: q' = Exp(d(t)) q. */
export function applyCorrection(tel: Telemetry, corr: VisionCorrection): Telemetry {
  if (!corr.t.length) return tel;
  const sp = new Spline3(corr.t, corr.v);
  const n = tel.imuT.length, q = new Float64Array(4 * n), d = new Float64Array(3), e = new Float64Array(4);
  for (let i = 0; i < n; i++) {
    sp.at(tel.imuT[i], d, 0);
    if (corr.steps?.length) stepsAt(corr.steps, tel.imuT[i], d);
    qexpInto(e, 0, d[0], d[1], d[2]);
    qmulInto(q, 4 * i, e, 0, tel.imuQ, 4 * i);
    qnormalizeInPlace(q, 4 * i);
  }
  return { ...tel, imuQ: q };
}

/** Centre-row camera->world orientation of every record (for the gyro one-frame events). */
export function frameOrientations(tel: Telemetry, frameT: Float64Array): Float64Array {
  const ser = new OrientationSeries(tel.imuT, tel.imuQ);
  const out = new Float64Array(4 * frameT.length);
  for (let k = 0; k < frameT.length; k++) ser.at(frameT[k], out, 4 * k);
  return out;
}
