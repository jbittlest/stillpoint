/**
 * Gyro health (port of engine/stillpoint/gyrohealth.py, engine v7): detect — and optionally repair — false
 * single-axis gyro bursts in the in-camera attitude stream.
 *
 * The defect: DJI O4 Air Unit Pro units built from about Feb 2026 (and every O4 / O4 Lite) carry a gyro that, under
 * motor vibration, records short false rotations on ONE sensor axis (a few ms, 0.25-12°); the camera's attitude
 * fusion then pulls each false step back exponentially (tau ~ 12.5 s). A stabilizer that trusts the attitude turns
 * them into a jerk followed by seconds of slow sway. Detection rule and thresholds follow the engine (impulse 60°/s
 * vs a 61 ms running median, axis purity 0.6, 2-25 ms wide, >= 0.25°, bursts merged across 80 ms, or 120 ms of
 * jittery gap). Repair: each burst becomes a straight line between the median rates just before and after it, the
 * fusion's pull-back of every removed step is removed too, and the rates are integrated back to quaternions on the
 * same samples (exactly the input when nothing changed).
 */
import type { Telemetry } from './types';
import { qconjMulInto, qexpInto, qlogInto, qmulInto, qnormalizeInPlace } from './so3';

export interface GyroHealthParams {
  impulseDps: number;
  purity: number;
  medianMs: number;
  padSamples: number;
  minWidthMs: number;
  maxWidthMs: number;
  minAreaDeg: number;
  mergeMs: number;
  noisyMergeMs: number;
  edgeMs: number;
  /** 0 = do not remove the fusion's pull-back */
  pullbackTauS: number;
  /** substrings of Telemetry.camera that are checked */
  cameras: string[];
}
export const GYRO_HEALTH_DEFAULTS: GyroHealthParams = {
  impulseDps: 60, purity: 0.6, medianMs: 61, padSamples: 3, minWidthMs: 2, maxWidthMs: 25, minAreaDeg: 0.25,
  mergeMs: 80, noisyMergeMs: 120, edgeMs: 15, pullbackTauS: 12.5, cameras: ['O4 Pro', 'O4 Air Unit', 'O4 Lite'],
};

export interface Burst {
  /** first / last sample (inclusive) */
  start: number;
  end: number;
  /** camera axis 0/1/2 (x pitch, y yaw, z roll) */
  axis: number;
  /** false rotation removed (deg, signed) */
  areaDeg: number;
  /** time of the burst centre (s, the telemetry's clock) */
  tS: number;
}

/** What the clip panel shows (gyrohealth.health_summary). */
export interface GyroHealthReport {
  checked: boolean;
  status: 'not_checked' | 'healthy' | 'false_bursts_found' | 'false_bursts_repaired';
  camera: string;
  nBursts: number;
  burstsPerMin: number;
  falseRotationDegTotal: number;
  maxBurstDeg: number;
  /** the five largest bursts */
  worst: Array<{ tS: number; axis: 'x' | 'y' | 'z'; deg: number; ms: number }>;
  /** largest change the repair makes to the attitude (deg) */
  maxAttitudeChangeDeg: number;
  message: string;
  reason?: string;
}

export const cameraChecked = (camera: string, prm: GyroHealthParams = GYRO_HEALTH_DEFAULTS) =>
  prm.cameras.some(c => !!c && camera.includes(c));

function medianOf(a: ArrayLike<number>, lo: number, hi: number): number {
  const v = Array.prototype.slice.call(a, lo, hi).sort((x: number, y: number) => x - y) as number[];
  const n = v.length;
  return n % 2 ? v[n >> 1] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/** scipy.ndimage.median_filter(x, size=win, mode='nearest') for odd win, by a sorted sliding window. */
export function runningMedian(x: Float64Array, win: number): Float64Array {
  const n = x.length, h = win >> 1, out = new Float64Array(n);
  if (!n) return out;
  const at = (i: number) => x[i < 0 ? 0 : i >= n ? n - 1 : i];
  const w: number[] = [];
  for (let i = -h; i <= h; i++) w.push(at(i));
  w.sort((a, b) => a - b);
  const find = (v: number) => { let lo = 0, hi = w.length; while (lo < hi) { const m = (lo + hi) >> 1; if (w[m] < v) lo = m + 1; else hi = m; } return lo; };
  for (let i = 0; i < n; i++) {
    out[i] = w[h];
    if (i + 1 < n) {
      w.splice(find(at(i - h)), 1);
      const v = at(i + h + 1);
      w.splice(find(v), 0, v);
    }
  }
  return out;
}

/** Body rates (deg/s, camera frame) between consecutive samples: out (N-1)*3, dt (N-1). q is sign-continuous. */
export function bodyRates(t: Float64Array, q: Float64Array): { w: Float64Array; dt: Float64Array } {
  const n = t.length;
  const w = new Float64Array(3 * Math.max(n - 1, 0)), dt = new Float64Array(Math.max(n - 1, 0));
  const tmp = new Float64Array(8);
  for (let i = 0; i + 1 < n; i++) {
    qconjMulInto(tmp, 0, q, 4 * i, q, 4 * i + 4);
    qlogInto(tmp, 4, tmp, 0);
    const d = Math.max(t[i + 1] - t[i], 1e-9);
    dt[i] = t[i + 1] - t[i];
    const k = 180 / Math.PI / d;
    w[3 * i] = tmp[4] * k; w[3 * i + 1] = tmp[5] * k; w[3 * i + 2] = tmp[6] * k;
  }
  return { w, dt };
}

/** False single-axis bursts in body rates w ((N)*3 deg/s) sampled at rateHz -> cleaned rates + bursts. */
export function detectBursts(w: Float64Array, rateHz: number, prm: GyroHealthParams = GYRO_HEALTH_DEFAULTS): { cleaned: Float64Array; bursts: Burst[] } {
  const n = w.length / 3;
  const cleaned = Float64Array.from(w);
  const bursts: Burst[] = [];
  if (n < 16) return { cleaned, bursts };
  const ms = rateHz / 1000;
  const win = Math.trunc(prm.medianMs * ms) | 1;
  const ax3 = [0, 1, 2].map(a => Float64Array.from({ length: n }, (_, i) => w[3 * i + a]));
  const base = ax3.map(x => runningMedian(x, win));
  const dev = ax3.map((x, a) => Float64Array.from(x, (v, i) => Math.abs(v - base[a][i])));
  const thr = prm.impulseDps;
  const mergeN = Math.trunc(prm.mergeMs * ms), noisyN = Math.trunc(prm.noisyMergeMs * ms);
  const edge = Math.max(Math.trunc(prm.edgeMs * ms), 1);
  const last = n - 1;
  for (let ax = 0; ax < 3; ax++) {
    const d = dev[ax], r = ax3[ax], bs = base[ax];
    const o1 = dev[(ax + 1) % 3], o2 = dev[(ax + 2) % 3];
    const hit: number[] = [];
    for (let i = 0; i < n; i++) if (d[i] > thr && Math.max(o1[i], o2[i]) < prm.purity * d[i]) hit.push(i);
    if (!hit.length) continue;
    const spans: Array<[number, number]> = [];
    let rs = 0;
    for (let j = 1; j <= hit.length; j++) {
      if (j < hit.length && hit[j] - hit[j - 1] <= 2) continue;
      let a = hit[rs], b = hit[j - 1];
      rs = j;
      while (a > 0 && d[a - 1] > thr / 5) a--;
      while (b < last && d[b + 1] > thr / 5) b++;
      const width = (b - a + 1) / ms;
      let area = 0;
      for (let i = a; i <= b; i++) area += r[i] - bs[i];
      area /= rateHz;
      const half = 0.5 / ms;
      if (prm.minWidthMs - half <= width && width <= prm.maxWidthMs + half && Math.abs(area) >= prm.minAreaDeg) {
        spans.push([Math.max(a - prm.padSamples, 0), Math.min(b + prm.padSamples, last)]);
      }
    }
    spans.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    const merged: Array<[number, number]> = [];
    const mergeable = (lo: number, hi: number) => {     // gap rates r[lo..hi]
      const gap = hi - lo;
      if (gap <= mergeN) return true;
      if (gap > noisyN) return false;
      let s = 0;
      for (let i = lo; i < hi; i++) s += Math.abs(r[i + 1] - r[i]);
      return s / gap > thr / 8;
    };
    for (const [a, b] of spans) {
      const m = merged[merged.length - 1];
      if (m && (a <= m[1] || mergeable(m[1], a))) m[1] = Math.max(m[1], b);
      else merged.push([a, b]);
    }
    for (const [a, b] of merged) {
      let r0: number | null = a > 0 ? medianOf(r, Math.max(a - edge, 0), a) : null;
      let r1: number | null = b + 1 <= last ? medianOf(r, b + 1, Math.min(b + 1 + edge, n)) : null;
      if (r0 === null && r1 === null) continue;
      r0 = r0 ?? r1!; r1 = r1 ?? r0;
      const L = b - a + 1;
      let area = 0;
      for (let i = 0; i < L; i++) {
        const line = L > 1 ? r0 + (r1 - r0) * i / (L - 1) : r0;
        area += r[a + i] - line;
        cleaned[3 * (a + i) + ax] = line;
      }
      bursts.push({ start: a, end: b, axis: ax, areaDeg: area / rateHz, tS: 0 });
    }
  }
  bursts.sort((p, q) => p.start - q.start);
  return { cleaned, bursts };
}

/** Add back the fusion's pull-back of the removed false steps: s' = r - s/tau (per axis), rate += s/tau. */
export function removePullback(rates: Float64Array, removed: Float64Array, dt: Float64Array, tauS: number): Float64Array {
  const out = Float64Array.from(rates);
  if (!tauS || tauS <= 0 || !dt.length) return out;
  const dtm = medianOf(dt, 0, dt.length);
  const dec = Math.exp(-dtm / tauS);
  const s = [0, 0, 0];
  for (let i = 0; i < dt.length; i++) {
    for (let c = 0; c < 3; c++) {
      s[c] = dtm * removed[3 * i + c] + dec * s[c];
      out[3 * i + c] += s[c] / tauS;
    }
  }
  return out;
}

/** Inverse of bodyRates: q_{i+1} = q_i·Exp(w_i dt_i), renormalised. */
export function integrateRates(q0: ArrayLike<number>, w: Float64Array, dt: Float64Array): Float64Array {
  const n = dt.length + 1;
  const out = new Float64Array(4 * n);
  out[0] = q0[0]; out[1] = q0[1]; out[2] = q0[2]; out[3] = q0[3];
  const inc = new Float64Array(4);
  const k = Math.PI / 180;
  for (let i = 0; i + 1 < n; i++) {
    qexpInto(inc, 0, w[3 * i] * k * dt[i], w[3 * i + 1] * k * dt[i], w[3 * i + 2] * k * dt[i]);
    qmulInto(out, 4 * i + 4, out, 4 * i, inc, 0);
    if (i % 1024 === 1023) qnormalizeInPlace(out, 4 * i + 4);
  }
  for (let i = 0; i < n; i++) qnormalizeInPlace(out, 4 * i);
  return out;
}

function fixSign(q: Float64Array): Float64Array {
  for (let i = 1; i < q.length / 4; i++) {
    const d = q[4 * i] * q[4 * i - 4] + q[4 * i + 1] * q[4 * i - 3] + q[4 * i + 2] * q[4 * i - 2] + q[4 * i + 3] * q[4 * i - 1];
    if (d < 0) for (let c = 0; c < 4; c++) q[4 * i + c] = -q[4 * i + c];
  }
  return q;
}

/** Continuous [a, b) sample ranges (split at gaps > 3 x the median spacing). */
function streams(t: Float64Array): Array<[number, number]> {
  if (t.length < 2) return [[0, t.length]];
  const dt = new Float64Array(t.length - 1);
  for (let i = 0; i + 1 < t.length; i++) dt[i] = t[i + 1] - t[i];
  const md = medianOf(dt, 0, dt.length);
  const out: Array<[number, number]> = [];
  let a = 0;
  for (let i = 0; i < dt.length; i++) if (dt[i] > 3 * md) { out.push([a, i + 1]); a = i + 1; }
  out.push([a, t.length]);
  return out.filter(([x, y]) => y > x);
}

/**
 * Check a clip's attitude (cameras in prm.cameras with a high-rate stream). Returns the report and, when bursts were
 * found, the repaired imuQ (gravityQ follows when it is the same fused stream). The input is never modified.
 */
export function checkTelemetry(tel: Telemetry, prm: GyroHealthParams = GYRO_HEALTH_DEFAULTS, force = false):
    { report: GyroHealthReport; repairedQ: Float64Array | null } {
  const base = { camera: tel.camera, nBursts: 0, burstsPerMin: 0, falseRotationDegTotal: 0, maxBurstDeg: 0, worst: [], maxAttitudeChangeDeg: 0 };
  if (!tel.hasHighrate || !(force || cameraChecked(tel.camera, prm))) {
    return { report: { ...base, checked: false, status: 'not_checked', message: 'Gyro health check not needed for this camera.',
      reason: !tel.hasHighrate ? 'no high-rate attitude' : 'camera not affected by this defect' }, repairedQ: null };
  }
  const t = tel.imuT, q = fixSign(Float64Array.from(tel.imuQ));
  const qNew = Float64Array.from(q);
  const all: Burst[] = [];
  let rate0 = 0;
  for (const [a, b] of streams(t)) {
    if (b - a < 32) continue;
    const ts = t.subarray(a, b), qs = q.subarray(4 * a, 4 * b);
    const { w, dt } = bodyRates(ts, qs);
    const rate = 1 / medianOf(dt, 0, dt.length);
    if (!rate0) rate0 = rate;
    const { cleaned, bursts } = detectBursts(w, rate, prm);
    for (const z of bursts) { z.tS = 0.5 * (ts[z.start] + ts[Math.min(z.end + 1, ts.length - 1)]); z.start += a; z.end += a; }
    all.push(...bursts);
    if (!bursts.length) continue;
    const removed = Float64Array.from(w, (v, i) => v - cleaned[i]);
    const fixed = removePullback(cleaned, removed, dt, prm.pullbackTauS);
    const qn = fixSign(integrateRates(qs.subarray(0, 4), fixed, dt));
    if (qn[0] * qs[0] + qn[1] * qs[1] + qn[2] * qs[2] + qn[3] * qs[3] < 0) for (let i = 0; i < qn.length; i++) qn[i] = -qn[i];
    qNew.set(qn, 4 * a);
  }
  const dur = t.length > 1 ? t[t.length - 1] - t[0] : 0;
  const degs = all.map(z => Math.abs(z.areaDeg));
  let maxChange = 0;
  if (all.length) {
    const tmp = new Float64Array(8);
    for (let i = 0; i < t.length; i++) {
      qconjMulInto(tmp, 0, q, 4 * i, qNew, 4 * i);
      qlogInto(tmp, 4, tmp, 0);
      maxChange = Math.max(maxChange, Math.hypot(tmp[4], tmp[5], tmp[6]) * 180 / Math.PI);
    }
  }
  const n = all.length;
  const total = degs.reduce((s, v) => s + v, 0), mx = degs.reduce((s, v) => Math.max(s, v), 0);
  const r2 = (v: number) => Math.round(v * 100) / 100;
  const report: GyroHealthReport = {
    ...base, checked: true, status: n ? 'false_bursts_found' : 'healthy', nBursts: n,
    burstsPerMin: r2(n / Math.max(dur / 60, 1e-9)), falseRotationDegTotal: r2(total), maxBurstDeg: r2(mx),
    worst: [...all].sort((p, q2) => Math.abs(q2.areaDeg) - Math.abs(p.areaDeg)).slice(0, 5).map(z => ({
      tS: Math.round(z.tS * 1e4) / 1e4, axis: (['x', 'y', 'z'] as const)[z.axis], deg: Math.round(z.areaDeg * 1000) / 1000,
      ms: Math.round((z.end - z.start + 1) / Math.max(rate0 || 1000, 1) * 1e4) / 10 })),
    maxAttitudeChangeDeg: r2(maxChange),
    message: n ? `This unit’s gyro recorded ${n} false rotation burst${n !== 1 ? 's' : ''} (${total.toFixed(1)}° in total, largest ${mx.toFixed(1)}°). `
      + 'This is a known O4 Pro / O4 gyro fault under motor vibration.' : 'No false gyro bursts found.',
  };
  return { report, repairedQ: n ? qNew : null };
}

/** The telemetry with the repaired attitude (gravityQ follows when it is the fused stream itself). */
export function withRepairedAttitude(tel: Telemetry, q: Float64Array): Telemetry {
  return { ...tel, imuQ: q, gravityQ: tel.gravityQ && tel.gravityQ === tel.imuQ ? q : tel.gravityQ };
}
