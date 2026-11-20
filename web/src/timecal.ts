/**
 * Per-clip picture <-> gyro timing self-calibration, in the browser (owner: PATH agent) — a lightweight port of
 * engine/stillpoint/timecal.py (desktop engine v5). It fits ONE parameter, the time offset of the picture against the
 * gyro, and applies it only when it is confident; readout / focal / exposure-slope / exposure-box nuisances are not
 * fitted (the desktop fits them jointly and applies them rarely).
 *
 * Measurement (as the desktop): KLT tracks on the ORIGINAL (fisheye) frames of a few automatically chosen windows
 * (most gyro excitation per second, little motion blur, spread over the clip), gyro-predicted and forward-backward
 * checked (KltTracker below, plain TypeScript on 640-px grey frames). For every track through three consecutive frames
 * the rotation-only transfer error of the pair (k+1, k+2) MINUS that of (k, k+1): the "delta residual" (it cancels
 * each track's own translation parallax and keeps the timing signal).
 *   row time   t(k, y) = frameT[k] + offset + readout * ((y + 0.5)/H - 0.5),  orientation box-averaged over the
 *              row's exposure window (plan.ts exposureAvgWindow), lens scaled to the analysis width.
 * Fit (Cauchy-robust cost, mean log(1 + |d|^2 / c^2)):
 *   1. coarse: +-5 ms in 0.25 ms steps with the gyro's HF (> 40 Hz) removed (prop vibration makes the full-band cost
 *      periodic with ~4 ms local minima),
 *   2. fine: full band, +-1 ms in 0.1 ms steps around it, parabolic vertex,
 *   3. uncertainty: 1-s block jackknife; per-window vertices,
 *   4. HF check: the LF part held at the offset, the HF part swept: its optimum must agree,
 *   5. validation: in-sample cost gain vs the metadata (offset 0) and the gain of every held-out window at the offset
 *      fitted without it.
 * Decision (thresholds = TimecalParams of the desktop): applied iff |offset| <= 5 ms, sigma <= max(0.1 ms, 10 %),
 * >= 2/3 of the windows agree (max(0.25 ms, 4 sigma_w)), the fine minimum is interior, the HF optimum agrees
 * (max(0.15 ms, 25 %)) with an HF gain >= 0.1 %, in-sample gain >= 0.2 %, held-out windows better in >= 66 % with a
 * mean gain >= 0.15 %. Otherwise the metadata timing is kept (the usual outcome on correctly timed clips).
 */
import type { Lens, Telemetry } from './types';
import { project, unproject } from './lens';
import { OrientationSeries, qconjMulInto, qexpInto, qlogInto, qmulInto, qnormalizeInPlace, quatToMatInto } from './so3';
import { exposureAvgWindow } from './plan';

export const TIMECAL_WEB_VERSION = 1;

export interface TimecalParams {
  nWindows: number;
  windowS: number;
  minWindowS: number;
  budgetFrac: number;
  width: number;
  maxPoints: number;
  maxDeltas: number;
  minDeltas: number;
  lfHz: number;
  coarseMs: number;
  coarseStepMs: number;
  fineMs: number;
  fineStepMs: number;
  /** Cauchy scale of the delta residual at 960 px */
  cauchyPx: number;
  blockS: number;
  boundMs: number;
  sigmaMaxMs: number;
  sigmaRel: number;
  windowAgreeMs: number;
  gainMin: number;
  heldoutFrac: number;
  heldoutGainMin: number;
  hfCheckMs: number;
  hfAgreeMs: number;
  hfAgreeRel: number;
  hfGainMin: number;
}

export function defaultTimecalParams(): TimecalParams {
  return { nWindows: 3, windowS: 4, minWindowS: 2, budgetFrac: 0.03, width: 640, maxPoints: 300, maxDeltas: 24000,
    minDeltas: 2000, lfHz: 40, coarseMs: 5, coarseStepMs: 0.25, fineMs: 1, fineStepMs: 0.1, cauchyPx: 0.5, blockS: 1,
    boundMs: 5, sigmaMaxMs: 0.1, sigmaRel: 0.1, windowAgreeMs: 0.25, gainMin: 0.002, heldoutFrac: 0.66,
    heldoutGainMin: 0.0015, hfCheckMs: 1.5, hfAgreeMs: 0.15, hfAgreeRel: 0.25, hfGainMin: 0.001 };
}

export interface TimecalWindow { start: number; n: number; score: number; rateDps: number }

/** Lens of an image resized by factor s (geom.Lens.scaled: pixel-centre convention preserved). */
export function scaleLens(L: Lens, s: number): Lens {
  return { ...L, k: [...L.k] as Lens['k'], fx: L.fx * s, fy: L.fy * s, cx: (L.cx + 0.5) * s - 0.5, cy: (L.cy + 0.5) * s - 0.5,
    width: Math.round(L.width * s), height: Math.round(L.height * s) };
}

/** Window length (frames) for a clip (calibrate_timing: short clips get shorter windows; run-time budget). */
export function windowFrames(tel: Telemetry, p: TimecalParams): number {
  const F = tel.framePts.length;
  const usable = Math.max(0, F / tel.fps - 0.6);
  let w = Math.min(p.windowS, Math.max(p.minWindowS, usable / (1.5 * p.nWindows - 0.5)));
  if (p.budgetFrac > 0) w = Math.min(w, Math.max(p.minWindowS, p.budgetFrac * F / tel.fps / p.nWindows));
  return Math.round(w * tel.fps);
}

/**
 * Up to n windows [start, start + L) with the most timing information per frame (timecal.choose_windows): score =
 * f |w(k+2) - 2w(k+1) + w(k)| x blur penalty, static windows (< 3 deg/s) skipped, inside one segment and the IMU span,
 * spread over the clip.
 */
export function chooseWindows(tel: Telemetry, ser: OrientationSeries, n: number, L: number, width: number,
                              guardS = 0.035): TimecalWindow[] {
  const F = tel.framePts.length;
  if (F < L + 4) return [];
  const ro = tel.readoutS || 0;
  const ex = tel.exposureS;
  const imu0 = tel.imuT[0], imu1 = tel.imuT[tel.imuT.length - 1];
  const ok = new Uint8Array(F);
  const margin = Math.round(0.25 * tel.fps);
  for (let k = 0; k < F; k++) {
    const e = 1.75 * Math.min(Math.max(Number.isFinite(ex[k]) ? ex[k] : 0, 0), 0.05);
    ok[k] = tel.frameT[k] - 0.5 * ro - e - guardS > imu0 && tel.frameT[k] + 0.5 * ro + e + guardS < imu1 && k >= margin && k < F - margin ? 1 : 0;
  }
  const seg = new Int32Array(F).fill(-1);
  (tel.segments ?? [[0, F - 1]]).forEach(([a, b], i) => { for (let k = a; k <= b; k++) seg[k] = i; });
  const w = new Float64Array(3 * F);
  const qa = new Float64Array(4), qb = new Float64Array(4), tmp = new Float64Array(4), v = new Float64Array(3);
  for (let k = 0; k < F; k++) {
    ser.at(tel.frameT[k] - 0.5e-3, qa, 0); ser.at(tel.frameT[k] + 0.5e-3, qb, 0);
    qconjMulInto(tmp, 0, qa, 0, qb, 0); qlogInto(v, 0, tmp, 0);
    for (let c = 0; c < 3; c++) w[3 * k + c] = v[c] / 1e-3;
  }
  const fa = tel.lens.fx * width / tel.width;
  const info = new Float64Array(F), sp2 = new Float64Array(F);
  for (let k = 0; k < F; k++) {
    const s = Math.hypot(w[3 * k], w[3 * k + 1], w[3 * k + 2]);
    sp2[k] = s * s;
    if (k === 0 || k === F - 1) continue;
    const d2 = Math.hypot(w[3 * k + 3] - 2 * w[3 * k] + w[3 * k - 3], w[3 * k + 4] - 2 * w[3 * k + 1] + w[3 * k - 2],
      w[3 * k + 5] - 2 * w[3 * k + 2] + w[3 * k - 1]);
    const blur = fa * s * (Number.isFinite(ex[k]) ? ex[k] : 0);
    info[k] = fa * d2 * 1e-3 / (1 + (blur / 4) ** 2);
  }
  const cs = (x: ArrayLike<number>) => { const c = new Float64Array(x.length + 1); for (let i = 0; i < x.length; i++) c[i + 1] = c[i] + x[i]; return c; };
  const Ci = cs(info), Cs = cs(sp2), Co = cs(Array.from(ok, o => 1 - o));
  const cands: TimecalWindow[] = [];
  const stride = Math.max(1, Math.floor(L / 6));
  for (let s = 0; s < F - L; s += stride) {
    const e = s + L;
    if (Co[e] - Co[s] > 0 || seg[s] < 0 || seg[s] !== seg[e - 1]) continue;
    const rr = Math.sqrt((Cs[e] - Cs[s]) / L);
    if (rr < 3 * Math.PI / 180) continue;
    cands.push({ start: s, n: L, score: (Ci[e] - Ci[s]) / L * Math.min(1, rr / 0.5), rateDps: rr * 180 / Math.PI });
  }
  if (!cands.length) return [];
  cands.sort((a, b) => b.score - a.score);
  const chosen: TimecalWindow[] = [];
  const far = (c: TimecalWindow) => chosen.every(o => Math.abs(c.start - o.start) >= Math.floor(3 * L / 2));
  for (let pi = 0; pi < n; pi++) {
    const lo = pi * F / n, hi = (pi + 1) * F / n;
    const best = cands.find(c => c.start >= lo && c.start < hi && far(c));
    if (best && best.score >= 0.35 * cands[0].score) chosen.push(best);
  }
  for (const c of cands) { if (chosen.length >= n) break; if (far(c) && !chosen.includes(c)) chosen.push(c); }
  return chosen.slice(0, n).sort((a, b) => a.start - b.start);
}

// ================================================================================================ tracking
interface Level { w: number; h: number; I: Float32Array; gx: Float32Array; gy: Float32Array }

function pyramid(gray: Uint8Array | Float32Array, W: number, H: number, levels: number): Level[] {
  const out: Level[] = [];
  let I = Float32Array.from(gray), w = W, h = H;
  for (let l = 0; l < levels; l++) {
    const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const ym = Math.max(0, y - 1) * w, yp = Math.min(h - 1, y + 1) * w, yr = y * w;
      for (let x = 0; x < w; x++) {
        const xm = Math.max(0, x - 1), xp = Math.min(w - 1, x + 1);
        gx[yr + x] = 0.5 * (I[yr + xp] - I[yr + xm]);
        gy[yr + x] = 0.5 * (I[yp + x] - I[ym + x]);
      }
    }
    out.push({ w, h, I, gx, gy });
    if (l === levels - 1) break;
    const w2 = w >> 1, h2 = h >> 1;
    const J = new Float32Array(w2 * h2);
    for (let y = 0; y < h2; y++) for (let x = 0; x < w2; x++) {
      const a = 2 * y * w + 2 * x;
      J[y * w2 + x] = 0.25 * (I[a] + I[a + 1] + I[a + w] + I[a + w + 1]);
    }
    I = J; w = w2; h = h2;
  }
  return out;
}

function bil(A: Float32Array, w: number, h: number, x: number, y: number): number {
  if (x < 0) x = 0; else if (x > w - 1.001) x = w - 1.001;
  if (y < 0) y = 0; else if (y > h - 1.001) y = h - 1.001;
  const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0;
  return (A[i] * (1 - fx) + A[i + 1] * fx) * (1 - fy) + (A[i + w] * (1 - fx) + A[i + w + 1] * fx) * fy;
}

const R_WIN = 5;            // 11 x 11 window at 640 px (the desktop: 21 x 21 at 960)
const tA = new Float32Array((2 * R_WIN + 1) ** 2), tX = new Float32Array(tA.length), tY = new Float32Array(tA.length);

/** Pyramidal LK of point (px,py) of pyramid A into B from the initial guess (gx0, gy0); returns [x, y] or null. */
function lk(A: Level[], B: Level[], px: number, py: number, gx0: number, gy0: number): [number, number] | null {
  const L = A.length;
  let dx = (gx0 - px) / 2 ** (L - 1), dy = (gy0 - py) / 2 ** (L - 1);
  for (let l = L - 1; l >= 0; l--) {
    const a = A[l], b = B[l], s = 2 ** l;
    const x0 = (px + 0.5) / s - 0.5, y0 = (py + 0.5) / s - 0.5;
    let gxx = 0, gxy = 0, gyy = 0, n = 0;
    for (let j = -R_WIN; j <= R_WIN; j++) for (let i = -R_WIN; i <= R_WIN; i++) {
      const X = x0 + i, Y = y0 + j;
      const ix = bil(a.gx, a.w, a.h, X, Y), iy = bil(a.gy, a.w, a.h, X, Y);
      tA[n] = bil(a.I, a.w, a.h, X, Y); tX[n] = ix; tY[n] = iy; n++;
      gxx += ix * ix; gxy += ix * iy; gyy += iy * iy;
    }
    const det = gxx * gyy - gxy * gxy;
    const tr = gxx + gyy, mineig = 0.5 * (tr - Math.sqrt(Math.max(tr * tr - 4 * det, 0))) / n;
    if (!(mineig > 1e-2) || !(Math.abs(det) > 1e-9)) return null;
    for (let it = 0; it < 12; it++) {
      let bx = 0, by = 0, m = 0;
      for (let j = -R_WIN; j <= R_WIN; j++) for (let i = -R_WIN; i <= R_WIN; i++) {
        const e = tA[m] - bil(b.I, b.w, b.h, x0 + i + dx, y0 + j + dy);
        bx += e * tX[m]; by += e * tY[m]; m++;
      }
      const ux = (gyy * bx - gxy * by) / det, uy = (gxx * by - gxy * bx) / det;
      dx += ux; dy += uy;
      if (ux * ux + uy * uy < 1e-4) break;
    }
    if (l > 0) { dx *= 2; dy *= 2; }
  }
  const x = px + dx, y = py + dy;
  return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
}

/** Shi-Tomasi corners (min eigenvalue of the 7x7 structure tensor, stride 2), per-cell quota, away from `taken`. */
function corners(lv: Level, need: Int32Array, gx: number, gy: number, quota: number, taken: Uint8Array, border: number,
                 minDist: number): Array<[number, number]> {
  const { w, h, gx: Ix, gy: Iy } = lv;
  const cw = w / gx, ch = h / gy;
  const cand: Array<[number, number, number, number]> = [];
  let mx = 0;
  for (let y = border + 3; y < h - border - 3; y += 2) for (let x = border + 3; x < w - border - 3; x += 2) {
    const cell = Math.min(gy - 1, Math.floor(y / ch)) * gx + Math.min(gx - 1, Math.floor(x / cw));
    if (need[cell] <= 0 || taken[(y >> 3) * Math.ceil(w / 8) + (x >> 3)]) continue;
    let a = 0, b = 0, c = 0;
    for (let j = -3; j <= 3; j++) for (let i = -3; i <= 3; i++) {
      const q = (y + j) * w + x + i;
      a += Ix[q] * Ix[q]; b += Ix[q] * Iy[q]; c += Iy[q] * Iy[q];
    }
    const r = 0.5 * (a + c - Math.sqrt((a - c) ** 2 + 4 * b * b));
    if (r > mx) mx = r;
    cand.push([r, x, y, cell]);
  }
  cand.sort((p, q) => q[0] - p[0]);
  const out: Array<[number, number]> = [];
  const used = new Int32Array(gx * gy);
  for (const [r, x, y, cell] of cand) {
    if (r < 0.01 * mx || r < 1e-3) break;
    if (used[cell] >= need[cell]) continue;
    if (out.some(([u, v]) => Math.abs(u - x) < minDist && Math.abs(v - y) < minDist)) continue;
    out.push([x, y]); used[cell]++;
    if (out.length >= quota * gx * gy) break;
  }
  return out;
}

/** Observations of tracked points: per observation its track id, frame and position (analysis px). */
export interface TrackObs { tid: Int32Array; k: Int32Array; x: Float64Array; y: Float64Array; W: number; H: number; nFrames: number }

/**
 * Gyro-predicted, forward-backward checked pyramidal KLT through a frame sequence (timecal.track_frames; a gap in k
 * restarts the tracks). predict(ka, kb, x, y) -> predicted [x, y] in frame kb of a point of frame ka.
 */
export class KltTracker {
  private prev: Level[] | null = null;
  private prevK = -10;
  private px: number[] = [];
  private py: number[] = [];
  private ids: number[] = [];
  private nid = 0;
  private nfr = 0;
  private readonly O = { tid: [] as number[], k: [] as number[], x: [] as number[], y: [] as number[] };
  constructor(readonly W: number, readonly H: number,
              private readonly predict: (ka: number, kb: number, x: number, y: number) => [number, number],
              private readonly maxPoints = 300, private readonly levels = 3, private readonly fbThr = 0.5,
              private readonly border = 8) {}

  push(k: number, gray: Uint8Array | Float32Array): void {
    const W = this.W, H = this.H, bd = this.border;
    const pyr = pyramid(gray, W, H, this.levels);
    if (this.prev && this.px.length && k === this.prevK + 1) {
      const nx: number[] = [], ny: number[] = [], ni: number[] = [];
      for (let i = 0; i < this.px.length; i++) {
        const [gx, gy] = this.predict(this.prevK, k, this.px[i], this.py[i]);
        const f = lk(this.prev, pyr, this.px[i], this.py[i], gx, gy);
        if (!f) continue;
        const b = lk(pyr, this.prev, f[0], f[1], this.px[i], this.py[i]);
        if (!b || Math.hypot(b[0] - this.px[i], b[1] - this.py[i]) >= this.fbThr) continue;
        if (!(f[0] > bd && f[0] < W - 1 - bd && f[1] > bd && f[1] < H - 1 - bd)) continue;
        nx.push(f[0]); ny.push(f[1]); ni.push(this.ids[i]);
      }
      this.px = nx; this.py = ny; this.ids = ni;
    } else if (k !== this.prevK + 1) { this.px = []; this.py = []; this.ids = []; }
    const n = this.px.length, mp = this.maxPoints;
    if (n < 0.7 * mp || (this.nfr % 3 === 0 && n < 0.9 * mp)) {
      const gx = 12, gy = 9, quota = Math.max(2, Math.ceil(mp / (gx * gy)));
      const cnt = new Int32Array(gx * gy);
      const tw = Math.ceil(W / 8), taken = new Uint8Array(tw * Math.ceil(H / 8));
      for (let i = 0; i < n; i++) {
        cnt[Math.min(gy - 1, Math.floor(this.py[i] / (H / gy))) * gx + Math.min(gx - 1, Math.floor(this.px[i] / (W / gx)))]++;
        const cx = this.px[i] >> 3, cy = this.py[i] >> 3;
        for (let j = -1; j <= 1; j++) for (let q = -1; q <= 1; q++) {
          const X = cx + q, Y = cy + j;
          if (X >= 0 && Y >= 0 && X < tw && Y < taken.length / tw) taken[Y * tw + X] = 1;
        }
      }
      const need = Int32Array.from(cnt, c => Math.max(quota - c, 0));
      for (const [x, y] of corners(pyr[0], need, gx, gy, quota, taken, bd + 2, 9)) {
        this.px.push(x); this.py.push(y); this.ids.push(this.nid++);
      }
    }
    for (let i = 0; i < this.px.length; i++) {
      this.O.tid.push(this.ids[i]); this.O.k.push(k); this.O.x.push(this.px[i]); this.O.y.push(this.py[i]);
    }
    this.prev = pyr; this.prevK = k; this.nfr++;
  }

  /** observations sorted by (tid, k) */
  result(): TrackObs {
    const n = this.O.tid.length;
    const ord = Array.from({ length: n }, (_, i) => i).sort((a, b) => (this.O.tid[a] - this.O.tid[b]) || (this.O.k[a] - this.O.k[b]));
    return { tid: Int32Array.from(ord, i => this.O.tid[i]), k: Int32Array.from(ord, i => this.O.k[i]),
      x: Float64Array.from(ord, i => this.O.x[i]), y: Float64Array.from(ord, i => this.O.y[i]), W: this.W, H: this.H,
      nFrames: this.nfr };
  }
}

/** Gyro prediction of a point of frame ka in frame kb (rotation only, analysis lens). */
export function gyroPredictor(tel: Telemetry, ser: OrientationSeries, lensA: Lens) {
  const cache = new Map<number, Float64Array>();
  const R = (k: number) => {
    let m = cache.get(k);
    if (!m) {
      const q = new Float64Array(4); ser.at(tel.frameT[k], q, 0);
      m = new Float64Array(9); quatToMatInto(m, 0, q, 0); cache.set(k, m);
      if (cache.size > 64) cache.delete(cache.keys().next().value!);
    }
    return m;
  };
  const r = new Float64Array(3), uv = new Float64Array(2);
  return (ka: number, kb: number, x: number, y: number): [number, number] => {
    const A = R(ka), B = R(kb);
    unproject(lensA, x, y, r, 0);
    // world = A r ; camera b = Bᵀ world
    const wx = A[0] * r[0] + A[1] * r[1] + A[2] * r[2], wy = A[3] * r[0] + A[4] * r[1] + A[5] * r[2], wz = A[6] * r[0] + A[7] * r[1] + A[8] * r[2];
    project(lensA, B[0] * wx + B[3] * wy + B[6] * wz, B[1] * wx + B[4] * wy + B[7] * wz, B[2] * wx + B[5] * wy + B[8] * wz, uv, 0);
    return [uv[0], uv[1]];
  };
}

// ================================================================================================ the fit
/** Gaussian low-pass (-3 dB at fc, in samples of spacing dt) of an (n x 3) series, edges clamped. */
function gauss3(x: Float64Array, n: number, fc: number, dt: number): Float64Array {
  const sig = 0.1325 / fc / dt, R = Math.ceil(3 * sig);
  const ker = Float64Array.from({ length: 2 * R + 1 }, (_, i) => Math.exp(-0.5 * ((i - R) / sig) ** 2));
  let ks = 0; for (const v of ker) ks += v;
  const out = new Float64Array(3 * n);
  for (let i = 0; i < n; i++) {
    let s0 = 0, s1 = 0, s2 = 0;
    for (let j = -R; j <= R; j++) {
      const m = Math.min(Math.max(i + j, 0), n - 1), kw = ker[j + R];
      s0 += kw * x[3 * m]; s1 += kw * x[3 * m + 1]; s2 += kw * x[3 * m + 2];
    }
    out[3 * i] = s0 / ks; out[3 * i + 1] = s1 / ks; out[3 * i + 2] = s2 / ks;
  }
  return out;
}

/** timecal._lowpass_orientation: h = integrated high-passed body rate (> fc), drift removed by a second, 4x lower
 *  high-pass; q_lf = q (x) Exp(-h), so q = q_lf (x) Exp(h). (Gaussian filters instead of Butterworth.) */
function lowpass(t: Float64Array, q: Float64Array, fc: number): { qlf: Float64Array; h: Float64Array } {
  const n = t.length;
  const dtm = (t[n - 1] - t[0]) / Math.max(n - 1, 1);
  const w = new Float64Array(3 * n), tmp = new Float64Array(4), v = new Float64Array(3);
  for (let i = 0; i + 1 < n; i++) {
    qconjMulInto(tmp, 0, q, 4 * i, q, 4 * i + 4); qlogInto(v, 0, tmp, 0);
    const dt = Math.max(t[i + 1] - t[i], 1e-9);
    for (let c = 0; c < 3; c++) w[3 * i + c] = v[c] / dt;
  }
  if (n > 1) for (let c = 0; c < 3; c++) w[3 * (n - 1) + c] = w[3 * (n - 2) + c];
  const wl = gauss3(w, n, fc, dtm);
  const h = new Float64Array(3 * n);
  for (let i = 0; i + 1 < n; i++) {
    const dt = t[i + 1] - t[i];
    for (let c = 0; c < 3; c++) h[3 * i + 3 + c] = h[3 * i + c] + (w[3 * i + c] - wl[3 * i + c]) * dt;
  }
  const hl = gauss3(h, n, fc / 4, dtm);
  for (let i = 0; i < 3 * n; i++) h[i] -= hl[i];
  const qlf = new Float64Array(4 * n);
  for (let i = 0; i < n; i++) {
    qexpInto(tmp, 0, -h[3 * i], -h[3 * i + 1], -h[3 * i + 2]);
    qmulInto(qlf, 4 * i, q, 4 * i, tmp, 0);
    qnormalizeInPlace(qlf, 4 * i);
  }
  return { qlf, h };
}

interface Span { ser: OrientationSeries; lf: OrientationSeries; t: Float64Array; h: Float64Array }

export interface TimecalResult {
  version: number;
  status: string;
  applied: boolean;
  /** offset applied to the frame times (s); 0 when not applied */
  offsetS: number;
  /** the fitted offset and its 1-s block jackknife sigma (ms) */
  offsetMs?: number;
  sigmaMs?: number;
  coarseMs?: number;
  perWindowMs?: number[];
  gainIn?: number;
  heldout?: number[];
  hf?: { offsetMs: number; gain: number; interior: boolean };
  reasons: string[];
  nDeltas?: number;
  windows?: TimecalWindow[];
  seconds?: number;
}

/** The delta-residual model of the observations (offset-only). */
class Model {
  readonly nD: number;
  private readonly i0: Int32Array; private readonly i1: Int32Array; private readonly i2: Int32Array;
  private readonly rays: Float64Array; private readonly tBase: Float64Array; private readonly box: Float64Array;
  private readonly win: Int32Array;
  readonly dWin: Int32Array; readonly dBlock: Int32Array;
  private readonly q: Float64Array;
  constructor(private readonly tel: Telemetry, private readonly lensA: Lens, obs: TrackObs, d: Int32Array,
              obsWin: Int32Array, private readonly spans: Span[], private readonly c2: number, blockS: number) {
    // keep only the observations the deltas use
    const nD = d.length / 3;
    const used = new Int32Array(obs.k.length).fill(-1);
    let n = 0;
    for (const i of d) if (used[i] < 0) used[i] = n++;
    this.nD = nD;
    this.i0 = new Int32Array(nD); this.i1 = new Int32Array(nD); this.i2 = new Int32Array(nD);
    for (let j = 0; j < nD; j++) { this.i0[j] = used[d[3 * j]]; this.i1[j] = used[d[3 * j + 1]]; this.i2[j] = used[d[3 * j + 2]]; }
    this.rays = new Float64Array(3 * n); this.tBase = new Float64Array(n); this.box = new Float64Array(n);
    this.win = new Int32Array(n);
    const ro = tel.readoutS, H = obs.H;
    const xy = new Float64Array(2 * n);
    const r = new Float64Array(3);
    for (let i = 0; i < obs.k.length; i++) {
      const u = used[i];
      if (u < 0) continue;
      const k = obs.k[i];
      unproject(lensA, obs.x[i], obs.y[i], r, 0);
      this.rays.set(r, 3 * u);
      this.tBase[u] = tel.frameT[k] + ro * ((obs.y[i] + 0.5) / H - 0.5);
      this.box[u] = tel.hasHighrate ? exposureAvgWindow(tel.exposureS[k]) : 0;
      this.win[u] = obsWin[i];
      xy[2 * u] = obs.x[i]; xy[2 * u + 1] = obs.y[i];
    }
    this.xy = xy;
    this.q = new Float64Array(4 * n);
    this.dWin = Int32Array.from({ length: nD }, (_, j) => this.win[this.i0[j]]);
    const tmid = Float64Array.from({ length: nD }, (_, j) => this.tBase[this.i1[j]]);
    this.dBlock = new Int32Array(nD);
    const nw = Math.max(...Array.from(this.dWin)) + 1;
    let base = 0;
    for (let w = 0; w < nw; w++) {
      let t0 = Infinity, mxb = 0;
      for (let j = 0; j < nD; j++) if (this.dWin[j] === w) t0 = Math.min(t0, tmid[j]);
      for (let j = 0; j < nD; j++) if (this.dWin[j] === w) { const b = Math.floor((tmid[j] - t0) / blockS); this.dBlock[j] = base + b; mxb = Math.max(mxb, b); }
      base += mxb + 1;
    }
  }
  private readonly xy: Float64Array;
  private readonly tq = new Float64Array(4); private readonly ta = new Float64Array(4); private readonly hv = new Float64Array(3);
  private readonly lfq = new Float64Array(4);

  /** orientation of observation u at offset off (s): box-averaged (5 taps) full band, LF, or LF(off) (x) Exp(h(hfOff)) */
  private orient(u: number, off: number, mode: 0 | 1 | 2, hfOff: number, out: Float64Array, o: number) {
    const sp = this.spans[this.win[u]];
    const t = this.tBase[u] + off, w = this.box[u];
    const taps = w > 0 ? 5 : 1;
    const ta = this.ta, tq = this.tq;
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (let m = 0; m < taps; m++) {
      const tt = t + (taps > 1 ? w * ((m + 0.5) / taps - 0.5) : 0);
      if (mode === 0) sp.ser.at(tt, ta, 0);
      else {
        sp.lf.at(tt, ta, 0);
        if (mode === 2) {
          // h at tt + (hfOff - off): linear interpolation on the span grid
          const th = tt + hfOff - off, T = sp.t, n = T.length;
          let i = Math.floor((th - T[0]) / ((T[n - 1] - T[0]) / (n - 1)));
          i = Math.min(Math.max(i, 0), n - 2);
          const f = Math.min(Math.max((th - T[i]) / (T[i + 1] - T[i]), 0), 1);
          const h = sp.h, hv = this.hv;
          for (let c = 0; c < 3; c++) hv[c] = h[3 * i + c] + (h[3 * i + 3 + c] - h[3 * i + c]) * f;
          qexpInto(tq, 0, hv[0], hv[1], hv[2]);
          const lfq = this.lfq;
          lfq.set(ta);
          qmulInto(ta, 0, lfq, 0, tq, 0);
        }
      }
      if (m === 0 || s0 * ta[0] + s1 * ta[1] + s2 * ta[2] + s3 * ta[3] >= 0) { s0 += ta[0]; s1 += ta[1]; s2 += ta[2]; s3 += ta[3]; }
      else { s0 -= ta[0]; s1 -= ta[1]; s2 -= ta[2]; s3 -= ta[3]; }
    }
    const nn = Math.hypot(s0, s1, s2, s3);
    out[o] = s0 / nn; out[o + 1] = s1 / nn; out[o + 2] = s2 / nn; out[o + 3] = s3 / nn;
  }

  /** per-delta Cauchy cost at offset offMs (ms); mode 0 full band, 1 LF, 2 LF at offMs + HF at hfMs */
  costs(offMs: number, mode: 0 | 1 | 2 = 0, hfMs = 0, sel?: Uint8Array): Float64Array {
    const nObs = this.tBase.length, q = this.q, off = offMs * 1e-3, hfo = hfMs * 1e-3;
    const need = new Uint8Array(nObs);
    for (let j = 0; j < this.nD; j++) if (!sel || sel[j]) { need[this.i0[j]] = need[this.i1[j]] = need[this.i2[j]] = 1; }
    for (let u = 0; u < nObs; u++) if (need[u]) this.orient(u, off, mode, hfo, q, 4 * u);
    const out = new Float64Array(this.nD);
    const Ra = new Float64Array(9), Rb = new Float64Array(9), uv = new Float64Array(2);
    const pair = (a: number, b: number, res: Float64Array, o: number) => {
      quatToMatInto(Ra, 0, q, 4 * a); quatToMatInto(Rb, 0, q, 4 * b);
      const r = this.rays;
      const x = r[3 * a], y = r[3 * a + 1], z = r[3 * a + 2];
      const wx = Ra[0] * x + Ra[1] * y + Ra[2] * z, wy = Ra[3] * x + Ra[4] * y + Ra[5] * z, wz = Ra[6] * x + Ra[7] * y + Ra[8] * z;
      const cx = Rb[0] * wx + Rb[3] * wy + Rb[6] * wz, cy = Rb[1] * wx + Rb[4] * wy + Rb[7] * wz, cz = Rb[2] * wx + Rb[5] * wy + Rb[8] * wz;
      if (cz < 0.05) { res[o] = 0; res[o + 1] = 0; return; }
      project(this.lensA, cx, cy, cz, uv, 0);
      res[o] = uv[0] - this.xy[2 * b]; res[o + 1] = uv[1] - this.xy[2 * b + 1];
    };
    const r1 = new Float64Array(2), r2 = new Float64Array(2);
    for (let j = 0; j < this.nD; j++) {
      if (sel && !sel[j]) continue;
      pair(this.i0[j], this.i1[j], r1, 0);
      pair(this.i1[j], this.i2[j], r2, 0);
      const dx = r2[0] - r1[0], dy = r2[1] - r1[1];
      out[j] = Math.log1p((dx * dx + dy * dy) / this.c2);
    }
    return out;
  }
}

const mean = (a: Float64Array, sel?: (j: number) => boolean) => {
  let s = 0, n = 0;
  for (let j = 0; j < a.length; j++) if (!sel || sel(j)) { s += a[j]; n++; }
  return n ? s / n : NaN;
};

/** parabolic vertex of the minimum of ys over xs; interior = the minimum is not at an end */
function vertex(xs: number[], ys: number[]): { x: number; interior: boolean } {
  let i = 0;
  for (let j = 1; j < ys.length; j++) if (ys[j] < ys[i]) i = j;
  if (i === 0 || i === ys.length - 1) return { x: xs[i], interior: false };
  const [x0, x1, x2] = [xs[i - 1], xs[i], xs[i + 1]], [y0, y1, y2] = [ys[i - 1], ys[i], ys[i + 1]];
  const den = (x0 - x1) * (x0 - x2) * (x1 - x2);
  const a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den;
  const b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den;
  if (!(a > 0)) return { x: x1, interior: true };
  return { x: Math.min(Math.max(-b / (2 * a), x0), x2), interior: true };
}

/** Delta triples (obs indices i, i+1, i+2 of one track in consecutive frames) of observations sorted by (tid, k). */
export function buildDeltas(obs: TrackObs): Int32Array {
  const out: number[] = [];
  for (let i = 0; i + 2 < obs.k.length; i++) {
    if (obs.tid[i + 2] === obs.tid[i] && obs.k[i + 1] === obs.k[i] + 1 && obs.k[i + 2] === obs.k[i] + 2 && obs.tid[i + 1] === obs.tid[i]) out.push(i, i + 1, i + 2);
  }
  return Int32Array.from(out);
}

/**
 * Fit + decide (see the module comment). `obs`: tracks at analysis size; `obsWin`: window index of every
 * observation (by frame); `windows` for the IMU spans.
 */
export function fitOffset(tel: Telemetry, obs: TrackObs, obsWin: Int32Array, windows: TimecalWindow[],
                          p: TimecalParams = defaultTimecalParams()): TimecalResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const res: TimecalResult = { version: TIMECAL_WEB_VERSION, status: 'ok', applied: false, offsetS: 0, reasons: [], windows };
  const lensA = scaleLens(tel.lens, obs.W / tel.width);
  // reliable fisheye domain (calib._max_theta_d): drop observations near the corners
  let lim = Math.tan(85 * Math.PI / 180) * 0.95;
  if (lensA.model === 'kb4') {
    const k = lensA.k;
    let prev = 0, ok = 0;
    for (let i = 0; i < 2000; i++) {
      const th = (85 * Math.PI / 180) * i / 1999, t2 = th * th;
      const thd = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
      if (i > 0 && (thd - prev) / ((85 * Math.PI / 180) / 1999) < 0.3) break;
      ok = thd; prev = thd;
    }
    lim = ok * 0.95;
  }
  let d = buildDeltas(obs);
  {
    const keep: number[] = [];
    const inside = (i: number) => Math.hypot((obs.x[i] - lensA.cx) / lensA.fx, (obs.y[i] - lensA.cy) / lensA.fy) < lim;
    for (let j = 0; j < d.length; j += 3) if (inside(d[j]) && inside(d[j + 1]) && inside(d[j + 2])) keep.push(d[j], d[j + 1], d[j + 2]);
    d = Int32Array.from(keep);
  }
  const nAll = d.length / 3;
  res.nDeltas = nAll;
  if (nAll < p.minDeltas) { res.status = `too few delta residuals (${nAll} < ${p.minDeltas})`; res.reasons.push(res.status); return res; }
  // random subset of whole tracks (deterministic)
  if (nAll > p.maxDeltas) {
    let seed = 1;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
    const tids = [...new Set(Array.from({ length: nAll }, (_, j) => obs.tid[d[3 * j]]))];
    const rank = new Map(tids.map(t => [t, rnd()]));
    const order = Array.from({ length: nAll }, (_, j) => j).sort((a, b) => rank.get(obs.tid[d[3 * a]])! - rank.get(obs.tid[d[3 * b]])!);
    const keep = order.slice(0, p.maxDeltas).sort((a, b) => a - b);
    d = Int32Array.from(keep.flatMap(j => [d[3 * j], d[3 * j + 1], d[3 * j + 2]]));
  }
  // IMU spans per window (+ the sweep range + exposure box) with LF / HF series
  const spans: Span[] = windows.map(w => {
    const ta = tel.frameT[w.start] - 0.1, tb = tel.frameT[w.start + w.n - 1] + 0.1;
    let i0 = 0, i1 = tel.imuT.length;
    while (i0 < tel.imuT.length - 1 && tel.imuT[i0 + 1] < ta) i0++;
    while (i1 > i0 + 2 && tel.imuT[i1 - 2] > tb) i1--;
    const t = tel.imuT.slice(i0, i1), q = tel.imuQ.slice(4 * i0, 4 * i1);
    const ser = new OrientationSeries(t, q);
    const lp = lowpass(t, ser.q, p.lfHz);
    return { ser, lf: new OrientationSeries(t, lp.qlf, false), t, h: lp.h };
  });
  const ws = obs.W / 960;
  const M = new Model(tel, lensA, obs, d, obsWin, spans, (p.cauchyPx * ws) ** 2, Math.min(p.blockS, Math.min(...windows.map(w => w.n)) / tel.fps / 3));
  const nW = windows.length;
  const grid = (c: number, r: number, s: number) => { const g: number[] = []; for (let x = c - r; x <= c + r + 1e-9; x += s) g.push(+x.toFixed(6)); return g; };
  // 1. coarse (LF)
  const cg = grid(0, p.coarseMs, p.coarseStepMs);
  const cc = cg.map(x => mean(M.costs(x, 1)));
  const cv = vertex(cg, cc);
  res.coarseMs = cv.x;
  // 2. fine (full band): per-delta costs on the grid (jackknife / windows / held-out reuse them)
  const fg = grid(Math.round(cv.x / p.fineStepMs) * p.fineStepMs, p.fineMs, p.fineStepMs);
  const C = fg.map(x => M.costs(x, 0));
  const curve = (sel?: (j: number) => boolean) => C.map(c => mean(c, sel));
  const fv = vertex(fg, curve());
  const off = fv.x;
  res.offsetMs = off;
  // 3. jackknife over blocks, per-window vertices
  const blocks = [...new Set(Array.from(M.dBlock))];
  const jk = blocks.map(b => vertex(fg, curve(j => M.dBlock[j] !== b)).x);
  const B = jk.length;
  const jm = jk.reduce((a, b) => a + b, 0) / Math.max(B, 1);
  const sigma = B >= 3 ? Math.sqrt((B - 1) / B * jk.reduce((a, b) => a + (b - jm) ** 2, 0)) : Infinity;
  res.sigmaMs = sigma;
  const perW: number[] = [], perWs: number[] = [];
  for (let w = 0; w < nW; w++) {
    perW.push(vertex(fg, curve(j => M.dWin[j] === w)).x);
    const bw = [...new Set(Array.from(M.dBlock).filter((_, j) => M.dWin[j] === w))];
    const jw = bw.map(b => vertex(fg, curve(j => M.dWin[j] === w && M.dBlock[j] !== b)).x);
    const m = jw.reduce((a, b) => a + b, 0) / Math.max(jw.length, 1);
    perWs.push(jw.length >= 3 ? Math.sqrt((jw.length - 1) / jw.length * jw.reduce((a, b) => a + (b - m) ** 2, 0)) : Infinity);
  }
  res.perWindowMs = perW;
  // 4. validation against the metadata (offset 0)
  const c0 = M.costs(0, 0), cx = M.costs(off, 0);
  const gainIn = 1 - mean(cx) / Math.max(mean(c0), 1e-12);
  res.gainIn = gainIn;
  const held: number[] = [];
  if (nW >= 2) {
    for (let w = 0; w < nW; w++) {
      const ow = vertex(fg, curve(j => M.dWin[j] !== w)).x;
      const sel = Uint8Array.from({ length: M.nD }, (_, j) => M.dWin[j] === w ? 1 : 0);
      const cw = M.costs(ow, 0, 0, sel);
      held.push(1 - mean(cw, j => sel[j] === 1) / Math.max(mean(c0, j => sel[j] === 1), 1e-12));
    }
  }
  res.heldout = held;
  // 5. HF check: LF at the offset, HF part swept
  const hg = grid(Math.round(off / p.fineStepMs) * p.fineStepMs, p.hfCheckMs, p.fineStepMs);
  const hc = hg.map(x => mean(M.costs(off, 2, x)));
  const hv = vertex(hg, hc);
  const hf0 = mean(M.costs(off, 2, 0));
  const hfGain = 1 - Math.min(...hc) / Math.max(hf0, 1e-12);
  res.hf = { offsetMs: hv.x, gain: hfGain, interior: hv.interior };
  // decision
  const why = res.reasons;
  const smax = Math.max(p.sigmaMaxMs, p.sigmaRel * Math.abs(off));
  if (!(sigma <= smax)) why.push(`offset sigma ${sigma.toFixed(3)} ms > ${smax.toFixed(3)}`);
  if (Math.abs(off) > p.boundMs) why.push(`offset ${off.toFixed(2)} ms outside +-${p.boundMs}`);
  if (!fv.interior || Math.abs(off - cv.x) > p.fineMs + 0.25) why.push('offset left the coarse basin');
  const agree = perW.filter((x, w) => Math.abs(x - off) <= Math.max(p.windowAgreeMs, 4 * perWs[w])).length;
  const needW = Math.max(Math.min(2, nW), Math.ceil(2 * nW / 3));
  if (agree < needW) why.push('windows disagree: ' + perW.map(x => `${x >= 0 ? '+' : ''}${x.toFixed(3)}`).join(', '));
  const tol = Math.max(p.hfAgreeMs, p.hfAgreeRel * Math.abs(off));
  if (!hv.interior || Math.abs(hv.x - off) > tol || hfGain < p.hfGainMin)
    why.push(`the gyro's HF part does not confirm it (HF optimum ${hv.x.toFixed(3)} ms, gain ${(hfGain * 100).toFixed(2)} %)`);
  if (!(gainIn >= p.gainMin)) why.push(`in-sample cost gain ${(gainIn * 100).toFixed(2)} % < ${(p.gainMin * 100).toFixed(2)} %`);
  const pos = held.filter(g => g > 0).length / Math.max(held.length, 1);
  const hm = held.reduce((a, b) => a + b, 0) / Math.max(held.length, 1);
  if (!held.length) why.push('no held-out window');
  else if (!(pos >= p.heldoutFrac && hm >= p.heldoutGainMin)) why.push('held-out windows do not confirm it: ' + held.map(g => `${(g * 100).toFixed(2)} %`).join(', '));
  res.applied = why.length === 0;
  res.offsetS = res.applied ? off * 1e-3 : 0;
  res.seconds = ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0) / 1000;
  return res;
}

/** Observation -> window index (by frame) for windows `w`. */
export function windowOfObs(obs: TrackObs, windows: TimecalWindow[]): Int32Array {
  return Int32Array.from(obs.k, k => Math.max(0, windows.findIndex(w => k >= w.start && k < w.start + w.n)));
}

/** A copy of the telemetry with every frame time shifted by `offsetS` (the calibrated picture offset). */
export function shiftTelemetry(tel: Telemetry, offsetS: number): Telemetry {
  if (!offsetS) return tel;
  return { ...tel, frameT: Float64Array.from(tel.frameT, t => t + offsetS) };
}
