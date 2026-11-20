/**
 * Full-frame border fill, in the browser (owner: PATH agent) — TypeScript port of the geometry passes of
 * engine/stillpoint/fill.py (workstream C, desktop engine v5/v6; default ON for the DJI O3 like the Mac app).
 *
 * The path optimizer may let the output border leave the source frame by a bounded OVERSCAN (coverageOverscan: per
 * frame, edge and point along the edge, only as far as a neighbouring frame actually saw), and the renderer pulls
 * those pixels from neighbouring frames (gpu/warp.wgsl warp_fill / warp_ss_fill, the WGSL twin of warp.metal's
 * sp_warp_*_fill kernels). Geometry is exact and rotation-only: output ray r_v of record k -> source ray of frame j
 *   r_c = M_j(y) · G_kj · r_v,   G_kj = Rv_jᵀ Rv_k
 * so a fill source is just frame j's row matrices right-multiplied by G_kj (compositeRowsInto).
 *
 * Differences from the desktop engine (all on the side of fewer, nearer sources):
 *  - candidate record offsets +-1..6 (engine +-1..20): the renderer keeps every candidate frame on the GPU (a ring
 *    of converted frames, ~25 MB per 4K frame in f16), so the window is the browser's memory budget. The overscan
 *    uses the same offsets, so the path only leaves the source where these neighbours saw the scene;
 *  - no align pass (parallax mesh, per-source NCC check, auto-exposure gain): that needs a decoded 480-px preview of
 *    every frame and optical flow. The kernel's per-pixel consistency test (Gaussian re-weighting against the
 *    nearest source) still rejects candidates that disagree, and the soft edge extension covers what nothing saw.
 */
import type { Lens, Plan } from './types';
import { project, unproject } from './lens';
import { quatToMatInto } from './so3';

export const MAX_SOURCES = 4;
/** overscan levels (source px) tested from the edge outwards (fill.OVERSCAN_LEVELS) */
export const OVERSCAN_LEVELS = [8, 16, 32, 48, 64, 80, 96, 128, 160, 192, 256];
/** fill_overscan with fill on (app_bridge.FILL_OVERSCAN_ON, the 2026-09-29 scoreboard setting) */
export const FILL_OVERSCAN_ON = 0.06;

export interface FillParams {
  maxSources: number;
  /** candidate |record offsets| (both signs) */
  offsets: number[];
  /** temporal preference 1 / (1 + |d| / tau) */
  tau: number;
  /** selection grid over the output (border-dense cosine spacing) */
  grid: [number, number];
  /** x src_w: blend band inside the current frame's border (source px) */
  featherMain: number;
  /** x src_w: weight ramp at a neighbour's border (source px) */
  featherNb: number;
  /** per-pixel consistency (normalised levels); 0 = off */
  sigma: number;
  /** weight of the soft edge extension (wins only where nothing else covers) */
  fallbackWeight: number;
  /** blur radius per source px of overshoot (soft edge extension) */
  fallbackBlur: number;
  hysteresis: number;
  minGain: number;
  /** selection grid: only the outer band of the output (fraction of the size) */
  gridBand: number;
}

export const WEB_FILL_OFFSETS = [1, 2, 3, 4, 5, 6];
/** GPU memory the renderer's slot ring may use (bytes) */
export const FILL_RING_BUDGET = 420e6;

/** Candidate offsets for a source size: as many of 1..6, 8, 10, 12 as the renderer's ring (2 x max offset + 2
 *  slots of 3 B per source pixel) fits in FILL_RING_BUDGET: 3840x2160 -> 1..6 (14 slots, 350 MB), 2.7K -> ..12. */
export function webFillOffsets(srcW: number, srcH: number, budget = FILL_RING_BUDGET): number[] {
  const slots = Math.floor(budget / (3 * srcW * srcH));
  const d = Math.max(1, Math.floor((slots - 2) / 2));
  const o = [1, 2, 3, 4, 5, 6, 8, 10, 12].filter(v => v <= d);
  return o.length ? o : [1];
}

export function defaultFillParams(): FillParams {
  return { maxSources: 4, offsets: WEB_FILL_OFFSETS.slice(), tau: 3.0, grid: [40, 24], featherMain: 0.008,
    featherNb: 0.006, sigma: 0.05, fallbackWeight: 0.002, fallbackBlur: 0.35, hysteresis: 1.3, minGain: 0.02,
    gridBand: 0.2 };
}

/** Per plan record: up to MAX_SOURCES fill sources (src = absolute plan record, -1 = none). Arrays are flat. */
export interface FillTable {
  K: number;
  nSrc: Int32Array;            // (F)
  src: Int32Array;             // (F*4)
  weight: Float32Array;        // (F*4)
  G: Float32Array;             // (F*4*9) output ray of k -> virtual ray of the source (row-major)
  fracFill: Float32Array;      // (F) fraction of the output outside the current frame's source
  fracUncovered: Float32Array; // (F) fraction that no source covers (soft edge extension only)
  featherMainPx: number;
  featherNbPx: number;
  sigma: number;
  fallbackWeight: number;
  fallbackBlur: number;
  /** largest |record offset| any source uses (the renderer's look-ahead / ring size) */
  maxOffset: number;
  meta: Record<string, unknown>;
}

/** Path-optimizer overscan (source px) for a fraction of the source's short side. */
export function overscanPx(srcW: number, srcH: number, frac: number): number {
  return frac * Math.min(srcW, srcH);
}

/** Segment id per record: a new segment where the PTS step exceeds 1.5x the median step (fill._segments_from_pts). */
export function segmentsFromPts(pts: ArrayLike<number>): Int32Array {
  const n = pts.length;
  const seg = new Int32Array(n);
  if (n < 2) return seg;
  const d = new Float64Array(n - 1);
  for (let i = 0; i + 1 < n; i++) d[i] = pts[i + 1] - pts[i];
  const s = Float64Array.from(d).sort();
  const med = s.length % 2 ? s[s.length >> 1] : 0.5 * (s[s.length / 2 - 1] + s[s.length / 2]);
  for (let i = 1; i < n; i++) seg[i] = seg[i - 1] + (d[i - 1] > 1.5 * med ? 1 : 0);
  return seg;
}

function signedOffsets(offs: number[]): number[] {
  const u = [...new Set(offs.map(o => Math.round(o)).filter(o => o !== 0).map(Math.abs))].sort((a, b) => a - b);
  return [...u.map(o => -o).reverse(), ...u];
}

/**
 * Coverage-aware overscan (fill.coverage_overscan): Float64Array (F*4*nAlong) of source px by which the output border
 * of frame k may leave source k beyond the [left, top, right, bottom] edge, as a profile of nAlong points along each
 * edge (left/right: y = 0..H-1, top/bottom: x = 0..W-1). A level counts when every strip point from the edge out to
 * it was seen by a neighbour k +- offsets (same segment) at least featherNb*W + 8 px inside it; box corners beyond two
 * edges must be seen too (else both profile ends are zeroed). camQ: F*4 camera->world at frame centres.
 */
export function coverageOverscan(camQ: Float64Array, lens: Lens, W: number, H: number, capPx: number, seg: Int32Array,
                                 prm: FillParams = defaultFillParams(), nAlong = 17, stride = 2):
  { E: Float64Array; info: Record<string, unknown> } {
  const F = camQ.length >> 2;
  const E = new Float64Array(F * 4 * nAlong);
  const levels = OVERSCAN_LEVELS.filter(l => l <= capPx + 1e-9);
  const info: Record<string, unknown> = { capPx, levels, nAlong };
  if (F === 0 || !levels.length) return { E, info };
  const t0 = performance.now();
  const R = new Float64Array(9 * F);
  for (let k = 0; k < F; k++) quatToMatInto(R, 9 * k, camQ, 4 * k);
  const offs = signedOffsets(prm.offsets);
  const inset = prm.featherNb * W + 8.0;
  const L = levels.length;
  // rays: (edge, level, along)
  const P = 4 * L * nAlong;
  const rays = new Float64Array(3 * P);
  const tmp = new Float64Array(3);
  for (let e = 0; e < 4; e++) {
    for (let li = 0; li < L; li++) {
      const l = levels[li];
      for (let a = 0; a < nAlong; a++) {
        const xs = a * (W - 1) / (nAlong - 1), ys = a * (H - 1) / (nAlong - 1);
        const [u, v] = e === 0 ? [-l, ys] : e === 1 ? [xs, -l] : e === 2 ? [W - 1 + l, ys] : [xs, H - 1 + l];
        unproject(lens, u, v, tmp, 0);
        rays.set(tmp, 3 * ((e * L + li) * nAlong + a));
      }
    }
  }
  const uv = new Float64Array(2);
  const Rrel = new Float64Array(9);
  // is camera-k ray r seen by some neighbour?
  const seen = (k: number, rx: number, ry: number, rz: number): boolean => {
    for (const d of offs) {
      const j = k + d;
      if (j < 0 || j >= F || seg[j] !== seg[k]) continue;
      // Rrel = R_jᵀ R_k
      const a = 9 * j, b = 9 * k;
      for (let i = 0; i < 3; i++) for (let c = 0; c < 3; c++)
        Rrel[3 * i + c] = R[a + i] * R[b + c] + R[a + 3 + i] * R[b + 3 + c] + R[a + 6 + i] * R[b + 6 + c];
      const X = Rrel[0] * rx + Rrel[1] * ry + Rrel[2] * rz;
      const Y = Rrel[3] * rx + Rrel[4] * ry + Rrel[5] * rz;
      const Z = Rrel[6] * rx + Rrel[7] * ry + Rrel[8] * rz;
      if (!(Z > 0)) continue;
      project(lens, X, Y, Z, uv, 0);
      if (uv[0] >= inset && uv[0] <= W - 1 - inset && uv[1] >= inset && uv[1] <= H - 1 - inset) return true;
    }
    return false;
  };
  const st = Math.max(1, Math.round(stride));
  const ev: number[] = [];
  for (let k = 0; k < F; k += st) ev.push(k);
  if (ev[ev.length - 1] !== F - 1) ev.push(F - 1);
  const Ee = new Float64Array(ev.length * 4 * nAlong);
  for (let n = 0; n < ev.length; n++) {
    const k = ev[n];
    for (let e = 0; e < 4; e++) {
      for (let a = 0; a < nAlong; a++) {
        let lv = 0;
        for (let li = 0; li < L; li++) {
          const o = 3 * ((e * L + li) * nAlong + a);
          if (!seen(k, rays[o], rays[o + 1], rays[o + 2])) break;
          lv = levels[li];
        }
        Ee[(n * 4 + e) * nAlong + a] = lv;
      }
    }
    // box corners: (x edge, its end, y edge, its end, sx, sy)
    const corners: Array<[number, number, number, number, number, number]> = [
      [0, 0, 1, 0, -1, -1], [2, 0, 1, nAlong - 1, 1, -1], [2, nAlong - 1, 3, nAlong - 1, 1, 1], [0, nAlong - 1, 3, 0, -1, 1]];
    for (const [ex, ix, ey, iy, sx, sy] of corners) {
      const ia = (n * 4 + ex) * nAlong + ix, ib = (n * 4 + ey) * nAlong + iy;
      const ea = Ee[ia], eb = Ee[ib];
      if (!(ea > 0 && eb > 0)) continue;
      const x0 = sx < 0 ? 0 : W - 1, y0 = sy < 0 ? 0 : H - 1;
      let ok = true;
      for (const [fa, fb] of [[1, 1], [1, 0.5], [0.5, 1]]) {
        unproject(lens, x0 + sx * fa * ea, y0 + sy * fb * eb, tmp, 0);
        if (!seen(k, tmp[0], tmp[1], tmp[2])) { ok = false; break; }
      }
      if (!ok) { Ee[ia] = 0; Ee[ib] = 0; }
    }
  }
  // evaluated frames, then the others = min of the two nearest evaluated ones
  let p = 0;
  for (let k = 0; k < F; k++) {
    while (p < ev.length && ev[p] < k) p++;
    const hi = Math.min(p, ev.length - 1), lo = Math.max(0, ev[hi] === k ? hi : p - 1);
    for (let c = 0; c < 4 * nAlong; c++) {
      E[k * 4 * nAlong + c] = ev[hi] === k ? Ee[hi * 4 * nAlong + c] : Math.min(Ee[lo * 4 * nAlong + c], Ee[hi * 4 * nAlong + c]);
    }
  }
  const mean = [0, 0, 0, 0];
  for (let k = 0; k < F; k++) for (let e = 0; e < 4; e++) for (let a = 0; a < nAlong; a++) mean[e] += E[(k * 4 + e) * nAlong + a];
  info.meanPx = mean.map(v => v / (F * nAlong));
  info.seconds = (performance.now() - t0) / 1000;
  return { E, info };
}

// ================================================================================================ geometry
/** G = Rv_jᵀ Rv_k (output virtual ray of record k -> virtual ray of record j) into out[o..o+8]. */
export function relativeRotationInto(virtQ: Float64Array, k: number, j: number, out: Float64Array | Float32Array, o = 0): void {
  const A = new Float64Array(9), B = new Float64Array(9);
  quatToMatInto(A, 0, virtQ, 4 * j);
  quatToMatInto(B, 0, virtQ, 4 * k);
  for (let i = 0; i < 3; i++) for (let c = 0; c < 3; c++) out[o + 3 * i + c] = A[i] * B[c] + A[3 + i] * B[3 + c] + A[6 + i] * B[6 + c];
}

/** Composite row matrices M_j(y) · G (nRows*9) into out[o..]: what the fill kernels evaluate for a source. */
export function compositeRowsInto(rowMats: ArrayLike<number>, nRows: number, j: number, G: ArrayLike<number>, go: number,
                                  out: Float32Array | Float64Array, o = 0): void {
  for (let r = 0; r < nRows; r++) {
    const m = (j * nRows + r) * 9, q = o + 9 * r;
    for (let i = 0; i < 3; i++) {
      const a0 = rowMats[m + 3 * i], a1 = rowMats[m + 3 * i + 1], a2 = rowMats[m + 3 * i + 2];
      for (let c = 0; c < 3; c++) out[q + 3 * i + c] = a0 * G[go + c] + a1 * G[go + 3 + c] + a2 * G[go + 6 + c];
    }
  }
}

/** Kernel mapping of output pixel (x,y) with focal fo through the row stack rows[base..] -> source (u,v); returns z. */
function mapRows(rows: ArrayLike<number>, base: number, nr: number, plan: Plan, fo: number, x: number, y: number,
                 out: Float64Array): number {
  const srch = plan.srcH;
  const rx = (x - (plan.outW - 1) / 2) / fo, ry = (y - (plan.outH - 1) / 2) / fo;
  let yy = 0.5 * (srch - 1), ya = 0, ga = 0, z = 1;
  for (let e = 0; e < 3; e++) {
    const g = Math.min(Math.max(yy * (nr - 1) / (srch - 1), 0), nr - 1);
    const j0 = Math.min(Math.floor(g), nr - 2);
    const f = g - j0;
    const A = base + j0 * 9, B = A + 9;
    const ax = rows[A] * rx + rows[A + 1] * ry + rows[A + 2], ay = rows[A + 3] * rx + rows[A + 4] * ry + rows[A + 5];
    const az = rows[A + 6] * rx + rows[A + 7] * ry + rows[A + 8];
    const bx = rows[B] * rx + rows[B + 1] * ry + rows[B + 2], by = rows[B + 3] * rx + rows[B + 4] * ry + rows[B + 5];
    const bz = rows[B + 6] * rx + rows[B + 7] * ry + rows[B + 8];
    z = az + (bz - az) * f;
    project(plan.lens, ax + (bx - ax) * f, ay + (by - ay) * f, z, out, 0);
    const gg = out[1] - yy;
    let yn = out[1];
    if (e >= 1) {
      const d = yy - ya;
      if (d !== 0) { const s = (gg - ga) / d; if (s <= -0.1 && s >= -2.0) yn = yy - gg / s; }
    }
    ya = yy; ga = gg; yy = yn;
  }
  return z;
}

/** Signed distance (source px) of a source coordinate inside the valid source area (<0 outside; -1e30 behind). */
export function insideDistance(srcW: number, srcH: number, u: number, v: number, z: number): number {
  if (!(z > 0)) return -1e30;
  return Math.min(u + 0.5, srcW - 0.5 - u, v + 0.5, srcH - 0.5 - v);
}

const smooth01 = (e1: number, x: number) => { const t = Math.min(1, Math.max(0, x / Math.max(e1, 1e-12))); return t * t * (3 - 2 * t); };

/** Border-dense grid of output points (cosine spacing) + per-point area weights (sum 1) (fill.fill_grid). */
export function fillGrid(outW: number, outH: number, gx: number, gy: number): { X: Float64Array; Y: Float64Array; A: Float64Array } {
  const ax = (n: number, L: number) => {
    const p = new Float64Array(n), w = new Float64Array(n);
    for (let i = 0; i < n; i++) p[i] = (0.5 - 0.5 * Math.cos(Math.PI * i / (n - 1))) * (L - 1);
    for (let i = 0; i < n; i++) w[i] = i === 0 ? p[1] - p[0] : i === n - 1 ? p[n - 1] - p[n - 2] : 0.5 * (p[i + 1] - p[i - 1]);
    let s = 0; for (const v of w) s += v;
    for (let i = 0; i < n; i++) w[i] /= s;
    return { p, w };
  };
  const a = ax(gx, outW), b = ax(gy, outH);
  const X = new Float64Array(gx * gy), Y = new Float64Array(gx * gy), A = new Float64Array(gx * gy);
  for (let j = 0; j < gy; j++) for (let i = 0; i < gx; i++) { const n = j * gx + i; X[n] = a.p[i]; Y[n] = b.p[j]; A[n] = b.w[j] * a.w[i]; }
  return { X, Y, A };
}

/**
 * Geometry pass (fill.select_sources): per record whose output leaves its source frame, the fill sources (greedy
 * cover of the output within featherMain of / outside the source, temporal preference + hysteresis) and their G.
 * `virtQ`: F*4 virtual camera->world orientations of the plan (PlanEx.virtQ).
 */
export function selectSources(plan: Plan, virtQ: Float64Array, prm: FillParams = defaultFillParams(),
                              onProgress?: (f: number) => void): FillTable {
  const F = plan.framePts.length, nr = plan.nRows;
  const K = Math.min(prm.maxSources, MAX_SOURCES);
  if (virtQ.length !== 4 * F) throw new Error(`selectSources: virtQ has ${virtQ.length / 4} rows, plan has ${F}`);
  const tab: FillTable = {
    K, nSrc: new Int32Array(F), src: new Int32Array(4 * F).fill(-1), weight: new Float32Array(4 * F),
    G: new Float32Array(36 * F), fracFill: new Float32Array(F), fracUncovered: new Float32Array(F),
    featherMainPx: prm.featherMain * plan.srcW, featherNbPx: prm.featherNb * plan.srcW, sigma: prm.sigma,
    fallbackWeight: prm.fallbackWeight, fallbackBlur: prm.fallbackBlur, maxOffset: 0, meta: {},
  };
  const t0 = performance.now();
  const g = fillGrid(plan.outW, plan.outH, prm.grid[0], prm.grid[1]);
  const pts: number[] = [];
  for (let n = 0; n < g.X.length; n++) {
    const x = g.X[n] / (plan.outW - 1), y = g.Y[n] / (plan.outH - 1);
    if (Math.min(x, 1 - x, y, 1 - y) <= prm.gridBand) pts.push(n);
  }
  const N = pts.length;
  const X = Float64Array.from(pts, n => g.X[n]), Y = Float64Array.from(pts, n => g.Y[n]), A = Float64Array.from(pts, n => g.A[n]);
  const seg = segmentsFromPts(plan.framePts);
  const offs = signedOffsets(prm.offsets);
  const fm = tab.featherMainPx, fnb = tab.featherNbPx;
  const uv = new Float64Array(2);
  const d0 = new Float64Array(N);
  const Gk = new Float64Array(9);
  const comp = new Float64Array(9 * nr);
  const C = offs.length;
  const cov = new Float64Array(C * N);
  const cands = new Int32Array(C);
  const Gs = new Float64Array(9 * C);
  let prevSrc = new Set<number>(), prevK = -10;
  let nFill = 0, maxOff = 0;
  for (let k = 0; k < F; k++) {
    const fo = plan.outFx[k];
    let anyOut = false;
    for (let n = 0; n < N; n++) {
      const z = mapRows(plan.rowMats, k * nr * 9, nr, plan, fo, X[n], Y[n], uv);
      d0[n] = insideDistance(plan.srcW, plan.srcH, uv[0], uv[1], z);
      if (d0[n] < 0) anyOut = true;
    }
    if (!anyOut) { prevSrc = new Set(); prevK = k; continue; }
    nFill++;
    let fracFill = 0;
    for (let n = 0; n < N; n++) if (d0[n] < 0) fracFill += A[n];
    tab.fracFill[k] = fracFill;
    // demand: 1 outside, ramping to 0 at featherMain inside (what the main frame does not provide)
    const need: number[] = [];
    for (let n = 0; n < N; n++) if (d0[n] < fm) need.push(n);
    const Nn = need.length;
    const dem = new Float64Array(Nn), An = new Float64Array(Nn);
    let tot = 0;
    for (let i = 0; i < Nn; i++) { const n = need[i]; dem[i] = 1 - smooth01(fm, Math.max(d0[n], 0)); An[i] = A[n]; tot += dem[i] * An[i]; }
    let nc = 0;
    for (const d of offs) {
      const j = k + d;
      if (j < 0 || j >= F || seg[j] !== seg[k]) continue;
      cands[nc] = j;
      relativeRotationInto(virtQ, k, j, Gk);
      Gs.set(Gk, 9 * nc);
      compositeRowsInto(plan.rowMats, nr, j, Gk, 0, comp, 0);
      for (let i = 0; i < Nn; i++) {
        const n = need[i];
        const z = mapRows(comp, 0, nr, plan, fo, X[n], Y[n], uv);
        cov[nc * N + i] = smooth01(fnb, insideDistance(plan.srcW, plan.srcH, uv[0], uv[1], z));
      }
      nc++;
    }
    if (nc === 0) { tab.fracUncovered[k] = fracFill; prevSrc = new Set(); prevK = k; continue; }
    const tw = new Float64Array(nc), hy = new Float64Array(nc);
    for (let c = 0; c < nc; c++) {
      tw[c] = 1 / (1 + Math.abs(cands[c] - k) / Math.max(prm.tau, 1e-6));
      hy[c] = prevSrc.has(cands[c]) && prevK === k - 1 ? prm.hysteresis : 1;
    }
    const cc = new Float64Array(Nn);
    const chosen: number[] = [];
    for (let it = 0; it < K; it++) {
      let best = -1, bs = 0, bg = 0;
      for (let c = 0; c < nc; c++) {
        if (chosen.includes(c)) continue;
        let gain = 0;
        for (let i = 0; i < Nn; i++) gain += Math.max(cov[c * N + i] - cc[i], 0) * dem[i] * An[i];
        const sc = gain * tw[c] * hy[c];
        if (sc > bs) { bs = sc; best = c; bg = gain; }
      }
      if (best < 0 || !(bs > 0) || bg < prm.minGain * Math.max(tot, 1e-12)) break;
      chosen.push(best);
      for (let i = 0; i < Nn; i++) cc[i] = Math.max(cc[i], cov[best * N + i]);
    }
    chosen.sort((a, b) => tw[b] - tw[a]);
    tab.nSrc[k] = chosen.length;
    chosen.forEach((c, i) => {
      tab.src[4 * k + i] = cands[c];
      tab.weight[4 * k + i] = tw[c] / tw[chosen[0]];
      for (let m = 0; m < 9; m++) tab.G[36 * k + 9 * i + m] = Gs[9 * c + m];
      maxOff = Math.max(maxOff, Math.abs(cands[c] - k));
    });
    let unc = 0;
    for (let i = 0; i < Nn; i++) if (d0[need[i]] < 0) unc += (1 - cc[i]) * An[i];
    tab.fracUncovered[k] = unc;
    prevSrc = new Set(chosen.map(c => cands[c])); prevK = k;
    if (onProgress && (k & 127) === 0) onProgress(k / F);
  }
  tab.maxOffset = maxOff;
  tab.meta = { selectS: (performance.now() - t0) / 1000, gridPoints: N, offsets: offs, K, recordsWithFill: nFill };
  return tab;
}

/** Summary numbers (fill.fill_stats). */
export function fillStats(tab: FillTable): Record<string, number> {
  const F = tab.nSrc.length;
  let ff = 0, fu = 0, n = 0, srcs = 0, mx = 0;
  for (let k = 0; k < F; k++) {
    ff += tab.fracFill[k]; fu += tab.fracUncovered[k]; mx = Math.max(mx, tab.fracFill[k]);
    if (tab.fracFill[k] > 0) n++;
    srcs += tab.nSrc[k];
  }
  return { frames: F, framesWithFill: n, meanFracFill: F ? ff / F : 0, maxFracFill: mx, meanFracUncovered: F ? fu / F : 0,
    meanSources: n ? srcs / n : 0, maxOffset: tab.maxOffset };
}
