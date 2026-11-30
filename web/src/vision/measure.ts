/**
 * Vision "second pass" — the measuring half (engine v8 optical closed loop, ported to the browser's source frames).
 *
 * The desktop engine (engine/stillpoint/residual.py `_delta_klt` / `_delta_fit`) renders stabilized previews and
 * measures, at every middle frame k, the three-frame DELTA of the residual rotation: KLT corners of frame k tracked
 * forward into k+1 and backward into k-1, both started at the expected-rotation prediction; the SUM of the two
 * residual displacements cancels constant-velocity translation parallax and leaves J (err_k - err_k-1). The rotation is
 * modelled as a quadratic in the normalised row (rolling-shutter time within the frame) and reported at three row knots.
 *
 * Here the same measurement runs on the ORIGINAL (fisheye, rolling-shutter) frames against the gyro plan's own camera
 * rows (no preview render): a corner at row y of frame k is predicted into frame k±1 through the plan's camera
 * orientation of THAT row (lens unproject -> camera->world of row y -> world->camera of the row it lands on, found by
 * fixed-point iteration -> lens project). If the true camera is R_true(t) = Exp(d(t)) R_est(t) (d: small world-frame
 * error), the tracked ray t and the predicted ray p of a far-field point satisfy, to first order,
 *     t = p + p x e,   e = R_est(t_b)^T (d(t_b) - d(t_a))   (camera frame of the target frame)
 * so b = tracked - predicted (px) = J_lens(p) [p]x e. Forward (k->k+1) plus backward (k->k-1) gives
 * e_f + e_b ~ R_k^T (d_{k+1} - 2 d_k + d_{k-1}) without the parallax; the single forward pair gives d_{k+1} - d_k.
 * Both are fitted row-quadratic (theta(yn) = a + b yn + c (yn^2 - 1/12), yn = (y - cy) / H of the middle-frame row),
 * IRLS-Cauchy (scale 1 -> 0.2 px at 960 px), ridge on b and c (web v9: 0.005; the desktop's 0.05 shrank the row slope
 * ~40 % and pushed the yaw skew into roll: 8-30 Hz roll -35 % in the offline judge proxy), and returned in the WORLD frame at the knots
 * (rotated by the camera row of the knot), so the fold (vision/fold.ts) integrates them without frame transport.
 *
 * Geometry conventions: types.ts / lens.ts (camera x right, y down, z forward; pixel centres at integers).
 */
import type { Lens, Plan } from '../types';
import { project, projectJac, unproject } from '../lens';
import { quatToMatInto } from '../so3';

/** Row knots (normalised source rows) the measurement is reported at (residual.ResidualParams.delta_knots_yn). */
export const KNOTS_YN = [-0.35, 0.0, 0.35] as const;
export const N_KNOTS = KNOTS_YN.length;

/** Per middle frame: [nDelta, supDelta, nSingle, supSingle, delta world knots (3x3), single world knots (3x3),
 *  split halves (centre knot, world): delta A, delta B, single A, single B (4x3)]. The halves are the two diagonal
 *  quadrant pairs of the image (top-left + bottom-right vs top-right + bottom-left): their disagreement is the
 *  measurement's own error, including the region-dependent part (parallax, lens) a random split would not show. */
export const MEAS_STRIDE = 4 + 9 + 9 + 12;
export const HALF_OFFSET = 22;

export interface MeasureParams {
  /** Cauchy scale schedule (px at the analysis width): start, factor per iteration, floor */
  cauchy0: number;
  cauchyFactor: number;
  cauchyMin: number;
  iters: number;
  /** ridge on the row-slope / curvature terms relative to the constant terms (residual.delta_ridge) */
  ridge: number;
  /** ridge on the curvature terms alone (default: ridge) */
  ridgeC?: number;
  /** IRLS iterations of the split-half fits (they start at the scale the full fit reaches after iters - halfIters) */
  halfIters?: number;
  /** fit the split halves too (default true; the fold's reliability weighting needs them) */
  halves?: boolean;
  /** a point is "supported" by the delta fit within this residual (px at the analysis width) */
  supportPx: number;
  /** ... by the single-pair fit within this residual */
  supportSinglePx: number;
  minPoints: number;
}

export function defaultMeasureParams(width = 960): MeasureParams {
  const s = width / 960;
  return { cauchy0: 1.0 * s, cauchyFactor: 0.7, cauchyMin: 0.2 * s, iters: 8, ridge: 0.005, supportPx: 0.3 * s,
    supportSinglePx: 1.0 * s, minPoints: 100 };
}

/** Camera->world rotation of any source row of any plan record (row-major 3x3 into out[o..o+8]). */
export interface CameraRows {
  readonly srcW: number;
  readonly srcH: number;
  readonly frames: number;
  rowAt(k: number, ySrc: number, out: Float64Array, o?: number): void;
}

/**
 * Camera rows of a render plan: R_cam(k, row j) = V_k M_kj^T (plan.ts: M_kj = R_kj^T V_k), rows lerped like the
 * renderer. Needs the plan's virtual path (PlanEx.virtQ, carried by the plans the analysis worker posts).
 */
export class PlanRows implements CameraRows {
  readonly srcW: number; readonly srcH: number; readonly frames: number;
  private readonly nRows: number;
  private readonly cache = new Map<number, Float64Array>();
  private readonly V = new Float64Array(9);
  constructor(private readonly plan: Plan & { virtQ?: Float64Array }) {
    if (!plan.virtQ || plan.virtQ.length !== 4 * plan.framePts.length) throw new Error('plan has no virtual path');
    this.srcW = plan.srcW; this.srcH = plan.srcH; this.frames = plan.framePts.length; this.nRows = plan.nRows;
  }
  private rows(k: number): Float64Array {
    let r = this.cache.get(k);
    if (r) return r;
    const n = this.nRows, M = this.plan.rowMats, V = this.V;
    quatToMatInto(V, 0, this.plan.virtQ!, 4 * k);
    r = new Float64Array(9 * n);
    for (let j = 0; j < n; j++) {
      const m = (k * n + j) * 9, o = 9 * j;
      // (V M^T)[a][b] = sum_c V[a][c] M[b][c]
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++)
        r[o + 3 * a + b] = V[3 * a] * M[m + 3 * b] + V[3 * a + 1] * M[m + 3 * b + 1] + V[3 * a + 2] * M[m + 3 * b + 2];
    }
    this.cache.set(k, r);
    if (this.cache.size > 16) this.cache.delete(this.cache.keys().next().value!);
    return r;
  }
  rowAt(k: number, ySrc: number, out: Float64Array, o = 0): void {
    const n = this.nRows, r = this.rows(k);
    let u = ySrc / (this.srcH - 1) * (n - 1);
    if (!(u > 0)) u = 0; else if (u > n - 1) u = n - 1;
    let j = Math.floor(u);
    if (j > n - 2) j = n - 2;
    const f = u - j, a = 9 * j, b = a + 9;
    for (let c = 0; c < 9; c++) out[o + c] = r[a + c] * (1 - f) + r[b + c] * f;
  }
}

/** Camera rows from explicit per-row matrices (F*nRows*9 camera->world, row j at j*(H-1)/(nRows-1)); for tests. */
export class MatrixRows implements CameraRows {
  constructor(readonly mats: Float64Array | Float32Array, readonly nRows: number, readonly srcW: number,
              readonly srcH: number, readonly frames: number) {}
  rowAt(k: number, ySrc: number, out: Float64Array, o = 0): void {
    const n = this.nRows;
    let u = ySrc / (this.srcH - 1) * (n - 1);
    if (!(u > 0)) u = 0; else if (u > n - 1) u = n - 1;
    let j = Math.floor(u);
    if (j > n - 2) j = n - 2;
    const f = u - j, a = (k * n + j) * 9, b = a + 9, m = this.mats;
    for (let c = 0; c < 9; c++) out[o + c] = m[a + c] * (1 - f) + m[b + c] * f;
  }
}

/** Largest reliable distorted radius (normalised) of a kb4 lens (calib._max_theta_d, timecal.ts) x 0.95. */
export function reliableRadius(L: Lens): number {
  if (L.model !== 'kb4') return Math.tan(85 * Math.PI / 180) * 0.95;
  const k = L.k, thMax = 85 * Math.PI / 180;
  let prev = 0, ok = 0;
  for (let i = 0; i < 2000; i++) {
    const th = thMax * i / 1999, t2 = th * th;
    const thd = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
    if (i > 0 && (thd - prev) / (thMax / 1999) < 0.3) break;
    ok = thd; prev = thd;
  }
  return ok * 0.95;
}

/**
 * Predicts points between frames through the camera rows (rotation only, rolling shutter per row) and returns the
 * pixel-space design of the residual rotation. Analysis images are the source scaled by `s` (lensA = scaleLens).
 */
export class RowPredictor {
  private readonly Ra = new Float64Array(9);
  private readonly Rb = new Float64Array(9);
  private readonly r = new Float64Array(3);
  private readonly uv = new Float64Array(2);
  private readonly J = new Float64Array(6);
  readonly s: number;
  constructor(readonly rows: CameraRows, readonly lensA: Lens) {
    this.s = lensA.width / rows.srcW;
  }
  /** analysis row -> source row */
  srcRow(y: number): number { return (y + 0.5) / this.s - 0.5; }

  /**
   * Point (x, y) of frame ka into frame kb: writes [u, v, px, py, pz] (predicted pixel + unit ray in camera kb) and,
   * when `G` is given, the 2x3 design G = J_lens(p) [p]x (px per rad of e) into G[g..g+5]. Returns false when the
   * point leaves the front hemisphere.
   */
  predict(ka: number, kb: number, x: number, y: number, out: Float64Array, o: number, G?: Float64Array, g = 0): boolean {
    const { Ra, Rb, r, uv } = this;
    this.rows.rowAt(ka, this.srcRow(y), Ra, 0);
    unproject(this.lensA, x, y, r, 0);
    const wx = Ra[0] * r[0] + Ra[1] * r[1] + Ra[2] * r[2];
    const wy = Ra[3] * r[0] + Ra[4] * r[1] + Ra[5] * r[2];
    const wz = Ra[6] * r[0] + Ra[7] * r[1] + Ra[8] * r[2];
    let yb = y, cx = 0, cy = 0, cz = 1;
    for (let it = 0; it < 4; it++) {
      this.rows.rowAt(kb, this.srcRow(yb), Rb, 0);
      cx = Rb[0] * wx + Rb[3] * wy + Rb[6] * wz;
      cy = Rb[1] * wx + Rb[4] * wy + Rb[7] * wz;
      cz = Rb[2] * wx + Rb[5] * wy + Rb[8] * wz;
      if (cz < 0.05) return false;
      project(this.lensA, cx, cy, cz, uv, 0);
      if (Math.abs(uv[1] - yb) < 1e-3) { yb = uv[1]; break; }
      yb = uv[1];
    }
    const n = Math.hypot(cx, cy, cz);
    const px = cx / n, py = cy / n, pz = cz / n;
    out[o] = uv[0]; out[o + 1] = uv[1]; out[o + 2] = px; out[o + 3] = py; out[o + 4] = pz;
    if (G) {
      const J = this.J;
      projectJac(this.lensA, px, py, pz, uv, 0, J, 0);
      // [p]x e = p x e: rows [[0,-pz,py],[pz,0,-px],[-py,px,0]]
      for (let i = 0; i < 2; i++) {
        const j0 = J[3 * i], j1 = J[3 * i + 1], j2 = J[3 * i + 2];
        G[g + 3 * i] = j1 * pz - j2 * py;
        G[g + 3 * i + 1] = -j0 * pz + j2 * px;
        G[g + 3 * i + 2] = j0 * py - j1 * px;
      }
    }
    return true;
  }
}

/** Points of one middle frame k: position in k and the tracked positions in k+1 / k-1 (NaN = lost). Analysis px. */
export interface FramePoints {
  n: number;
  x: Float32Array | Float64Array; y: Float32Array | Float64Array;
  xf: Float32Array | Float64Array; yf: Float32Array | Float64Array;
  xb: Float32Array | Float64Array; yb: Float32Array | Float64Array;
}

/**
 * Robust row-quadratic fit of theta (NP = 9: 3 basis x 3 axes) to rows A (m x NP) and
 * targets b, point-wise Cauchy weights on the 2-D residual. Rows come in pairs (x then y of a point). Returns the
 * support fraction (theta in th[0..NP-1]) or null.
 */
function robustFit(A: Float64Array, b: Float64Array, m: number, p: MeasureParams, supPx: number,
                   th: Float64Array): number | null {
  const np = m >> 1, NP = 9, R2 = 2 * NP;
  th.fill(0);
  let c = p.cauchy0;
  const N = new Float64Array(NP * NP), rhs = new Float64Array(NP), reg = new Float64Array(NP);
  const w = new Float64Array(np);
  for (let it = 0; it < p.iters; it++) {
    for (let i = 0; i < np; i++) {
      let r0 = b[2 * i], r1 = b[2 * i + 1];
      if (it > 0) {
        const a0 = R2 * i, a1 = a0 + NP;
        for (let q = 0; q < NP; q++) { r0 -= A[a0 + q] * th[q]; r1 -= A[a1 + q] * th[q]; }
      }
      const rr = (r0 * r0 + r1 * r1) / (c * c);
      w[i] = 1 / (1 + rr);
    }
    N.fill(0); rhs.fill(0);
    for (let i = 0; i < np; i++) {
      const wi = w[i];
      for (let h = 0; h < 2; h++) {
        const a = R2 * i + NP * h, bb = b[2 * i + h];
        for (let q = 0; q < NP; q++) {
          const v = wi * A[a + q];
          if (v === 0) continue;
          rhs[q] += v * bb;
          for (let s = q; s < NP; s++) N[NP * q + s] += v * A[a + s];
        }
      }
    }
    for (let q = 0; q < NP; q++) for (let s = 0; s < q; s++) N[NP * q + s] = N[NP * s + q];
    if (it === 0) {
      // basis-major layout: th[3*basis + axis]; constant terms = indices 0..2
      const d0 = (N[0] + N[NP + 1] + N[2 * NP + 2]) / 3;
      for (let q = 3; q < 9; q++) reg[q] = (q >= 6 ? p.ridgeC ?? p.ridge : p.ridge) * d0;
    }
    let tr = 0; for (let q = 0; q < NP; q++) tr += N[(NP + 1) * q];
    for (let q = 0; q < NP; q++) N[(NP + 1) * q] += reg[q] + 1e-12 * tr;
    if (!solveSpd(N, rhs, NP, th)) return null;
    c = Math.max(p.cauchyMin, p.cauchyFactor * c);
  }
  let sup = 0;
  for (let i = 0; i < np; i++) {
    let r0 = b[2 * i], r1 = b[2 * i + 1];
    const a0 = R2 * i, a1 = a0 + NP;
    for (let q = 0; q < NP; q++) { r0 -= A[a0 + q] * th[q]; r1 -= A[a1 + q] * th[q]; }
    if (r0 * r0 + r1 * r1 < supPx * supPx) sup++;
  }
  return sup / Math.max(np, 1);
}

/** Cholesky solve of an SPD n x n system (row-major N, overwritten); false if not positive definite. */
export function solveSpd(N: Float64Array, rhs: Float64Array, n: number, x: Float64Array): boolean {
  const L = N;
  for (let j = 0; j < n; j++) {
    let s = L[n * j + j];
    for (let k = 0; k < j; k++) s -= L[n * j + k] * L[n * j + k];
    if (!(s > 0)) return false;
    const d = Math.sqrt(s);
    L[n * j + j] = d;
    for (let i = j + 1; i < n; i++) {
      let t = L[n * i + j];
      for (let k = 0; k < j; k++) t -= L[n * i + k] * L[n * j + k];
      L[n * i + j] = t / d;
    }
  }
  for (let i = 0; i < n; i++) {
    let t = rhs[i];
    for (let k = 0; k < i; k++) t -= L[n * i + k] * x[k];
    x[i] = t / L[n * i + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let t = x[i];
    for (let k = i + 1; k < n; k++) t -= L[n * k + i] * x[k];
    x[i] = t / L[n * i + i];
  }
  return true;
}

/**
 * Measure one middle frame k (records k-1, k, k+1 must exist in `pred.rows`). Writes MEAS_STRIDE values into
 * out[o..]: counts / supports and the WORLD-frame knot vectors (NaN when a fit had too few points).
 */
export function measureFrame(pred: RowPredictor, k: number, pts: FramePoints, out: Float64Array, o: number,
                             p: MeasureParams = defaultMeasureParams(pred.lensA.width), radiusLim = reliableRadius(pred.lensA)): void {
  const L = pred.lensA, H = pred.rows.srcH, cyS = (H - 1) / 2;
  const n = pts.n;
  const NP = 9, R2 = 2 * NP;
  const Ad = new Float64Array(R2 * n), bd = new Float64Array(2 * n);
  const As = new Float64Array(18 * n), bs = new Float64Array(2 * n);
  const hd = new Uint8Array(n), hs = new Uint8Array(n);
  const P = new Float64Array(5), Q = new Float64Array(5), Gf = new Float64Array(6), Gb = new Float64Array(6);
  let md = 0, ms = 0;
  for (let i = 0; i < n; i++) {
    const x = pts.x[i], y = pts.y[i];
    if (!(Number.isFinite(x) && Number.isFinite(y))) continue;
    if (Math.hypot((x - L.cx) / L.fx, (y - L.cy) / L.fy) >= radiusLim) continue;
    const okF = Number.isFinite(pts.xf[i]) && Number.isFinite(pts.yf[i]) && pred.predict(k, k + 1, x, y, P, 0, Gf, 0);
    if (!okF) continue;
    const yn = (pred.srcRow(y) - cyS) / H;
    const b0 = 1, b1 = yn, b2 = yn * yn - 1 / 12;
    const rfx = pts.xf[i] - P[0], rfy = pts.yf[i] - P[1];
    // single pair (forward)
    {
      const a = 18 * ms;
      for (let ax = 0; ax < 3; ax++) {
        As[a + ax] = Gf[ax] * b0; As[a + 3 + ax] = Gf[ax] * b1; As[a + 6 + ax] = Gf[ax] * b2;
        As[a + 9 + ax] = Gf[3 + ax] * b0; As[a + 12 + ax] = Gf[3 + ax] * b1; As[a + 15 + ax] = Gf[3 + ax] * b2;
      }
      bs[2 * ms] = rfx; bs[2 * ms + 1] = rfy;
      hs[ms] = (x - L.cx) * (y - L.cy) >= 0 ? 0 : 1; ms++;
    }
    const okB = Number.isFinite(pts.xb[i]) && Number.isFinite(pts.yb[i]) && pred.predict(k, k - 1, x, y, Q, 0, Gb, 0);
    if (!okB) continue;
    const rbx = pts.xb[i] - Q[0], rby = pts.yb[i] - Q[1];
    const a = R2 * md;
    for (let ax = 0; ax < 3; ax++) {
      const g0 = 0.5 * (Gf[ax] + Gb[ax]), g1 = 0.5 * (Gf[3 + ax] + Gb[3 + ax]);
      Ad[a + ax] = g0 * b0; Ad[a + 3 + ax] = g0 * b1; Ad[a + 6 + ax] = g0 * b2;
      Ad[a + NP + ax] = g1 * b0; Ad[a + NP + 3 + ax] = g1 * b1; Ad[a + NP + 6 + ax] = g1 * b2;
    }
    bd[2 * md] = rfx + rbx; bd[2 * md + 1] = rfy + rby;
    hd[md] = (x - L.cx) * (y - L.cy) >= 0 ? 0 : 1;
    md++;
  }
  out.fill(NaN, o, o + MEAS_STRIDE);
  out[o] = md; out[o + 2] = ms; out[o + 1] = 0; out[o + 3] = 0;
  const th = new Float64Array(NP), R = new Float64Array(9);
  const knots = (tgtK: number, base: number) => {
    for (let j = 0; j < N_KNOTS; j++) {
      const yk = KNOTS_YN[j];
      const ex = th[0] + th[3] * yk + th[6] * (yk * yk - 1 / 12);
      const ey = th[1] + th[4] * yk + th[7] * (yk * yk - 1 / 12);
      const ez = th[2] + th[5] * yk + th[8] * (yk * yk - 1 / 12);
      pred.rows.rowAt(tgtK, cyS + yk * H, R, 0);
      out[base + 3 * j] = R[0] * ex + R[1] * ey + R[2] * ez;
      out[base + 3 * j + 1] = R[3] * ex + R[4] * ey + R[5] * ez;
      out[base + 3 * j + 2] = R[6] * ex + R[7] * ey + R[8] * ez;
    }
  };
  const halves = p.halves !== false;
  const hi = p.halfIters ?? p.iters, halfP: MeasureParams = { ...p, iters: hi, cauchy0: p.cauchy0 * Math.pow(p.cauchyFactor, p.iters - hi) };
  if (md >= p.minPoints) {
    const sup = robustFit(Ad, bd, 2 * md, p, p.supportPx, th);
    if (sup !== null) { out[o + 1] = sup; knots(k, o + 4); }
  }
  if (ms >= p.minPoints) {
    const sup = robustFit(As, bs, 2 * ms, p, p.supportSinglePx, th);
    if (sup !== null) { out[o + 3] = sup; knots(k + 1, o + 13); }
  }
  // the split halves (centre knot only)
  const half = (A: Float64Array, b: Float64Array, m: number, h: Uint8Array, which: number, np: number, tgtK: number, base: number, supPx: number) => {
    if (m < p.minPoints) return;
    let c = 0;
    for (let i = 0; i < m; i++) if (h[i] === which) c++;
    if (c < p.minPoints / 2) return;
    const R2h = 2 * np, Ah = new Float64Array(R2h * c), bh = new Float64Array(2 * c);
    let j = 0;
    for (let i = 0; i < m; i++) {
      if (h[i] !== which) continue;
      Ah.set(A.subarray(R2h * i, R2h * (i + 1)), R2h * j); bh[2 * j] = b[2 * i]; bh[2 * j + 1] = b[2 * i + 1]; j++;
    }
    // an independent robust fit (its own outlier decisions: shared weights hide the region-dependent error), shorter
    if (robustFit(Ah, bh, 2 * c, halfP, supPx, th) === null) return;
    const ex = th[0] - th[6] / 12, ey = th[1] - th[7] / 12, ez = th[2] - th[8] / 12;
    pred.rows.rowAt(tgtK, cyS, R, 0);
    out[base] = R[0] * ex + R[1] * ey + R[2] * ez;
    out[base + 1] = R[3] * ex + R[4] * ey + R[5] * ez;
    out[base + 2] = R[6] * ex + R[7] * ey + R[8] * ez;
  };
  if (halves) {
    half(Ad, bd, md, hd, 0, NP, k, o + HALF_OFFSET, p.supportPx);
    half(Ad, bd, md, hd, 1, NP, k, o + HALF_OFFSET + 3, p.supportPx);
    half(As, bs, ms, hs, 0, 9, k + 1, o + HALF_OFFSET + 6, p.supportSinglePx);
    half(As, bs, ms, hs, 1, 9, k + 1, o + HALF_OFFSET + 9, p.supportSinglePx);
  }
}
