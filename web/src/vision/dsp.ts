/**
 * Small numerical helpers of the vision fold (scipy / numpy equivalents used by engine/stillpoint/closedloop.py):
 * Butterworth SOS design + zero-phase sosfiltfilt, running (nan)median / mean / Hann smoothing, a banded SPD solver
 * (the sparse weighted integration) and a natural cubic spline.
 */

// ───────────────────────────── Butterworth (scipy.signal.butter(..., output='sos')) ─────────────────────────────

/** Second-order sections [b0 b1 b2 a0(=1) a1 a2] of an even-order digital Butterworth (bilinear, prewarped). */
export function butterSos(order: number, fc: number, fs: number, type: 'lowpass' | 'highpass'): Float64Array[] {
  if (order % 2) throw new Error('butterSos: even order only');
  const K = 2 * fs;
  const wc = K * Math.tan(Math.PI * fc / fs);
  const out: Float64Array[] = [];
  for (let k = 0; k < order / 2; k++) {
    const ang = Math.PI * (2 * k + order + 1) / (2 * order);
    const re = Math.cos(ang);                         // left half plane: re < 0
    const a1 = -2 * wc * re, a0 = wc * wc;
    const [b2, b1, b0] = type === 'lowpass' ? [0, 0, wc * wc] : [1, 0, 0];
    const K2 = K * K;
    const d0 = K2 + a1 * K + a0, d1 = -2 * K2 + 2 * a0, d2 = K2 - a1 * K + a0;
    const n0 = b2 * K2 + b1 * K + b0, n1 = -2 * b2 * K2 + 2 * b0, n2 = b2 * K2 - b1 * K + b0;
    out.push(Float64Array.of(n0 / d0, n1 / d0, n2 / d0, 1, d1 / d0, d2 / d0));
  }
  return out;
}

/** scipy.signal.sosfilt_zi (steady state of a unit step), (nSec x 2). */
function sosZi(sos: Float64Array[]): Float64Array[] {
  let scale = 1;
  return sos.map(s => {
    const [b0, b1, b2, , a1, a2] = s;
    // (I - companion(a).T) zi = b[1:] - a[1:] b0 ;  I - C^T = [[1 + a1, -1], [a2, 1]]
    const B0 = b1 - a1 * b0, B1 = b2 - a2 * b0;
    const det = (1 + a1) * 1 + a2;
    const z0 = (B0 * 1 + B1) / det;
    const z1 = ((1 + a1) * B1 - a2 * B0) / det;
    const zi = Float64Array.of(scale * z0, scale * z1);
    scale *= (b0 + b1 + b2) / (1 + a1 + a2);
    return zi;
  });
}

/** Zero-phase filtering of one channel (scipy.signal.sosfiltfilt, padtype 'odd'). */
export function sosfiltfilt(sos: Float64Array[], x: ArrayLike<number>, padlen: number): Float64Array {
  const n = x.length;
  const pl = Math.max(0, Math.min(padlen, n - 1));
  const m = n + 2 * pl;
  const e = new Float64Array(m);
  for (let i = 0; i < n; i++) e[pl + i] = x[i];
  for (let i = 0; i < pl; i++) {
    e[pl - 1 - i] = 2 * x[0] - x[i + 1];
    e[pl + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  }
  const zi = sosZi(sos);
  const run = (v: Float64Array) => {
    // every section's zi scaled by the (extended) first sample, as scipy does (zi * x0)
    const z = zi.map(q => Float64Array.from(q, c => c * v[0]));
    for (let s = 0; s < sos.length; s++) {
      const [b0, b1, b2, , a1, a2] = sos[s];
      let z0 = z[s][0], z1 = z[s][1];
      for (let i = 0; i < v.length; i++) {
        const xi = v[i];
        const y = b0 * xi + z0;
        z0 = b1 * xi - a1 * y + z1;
        z1 = b2 * xi - a2 * y;
        v[i] = y;
      }
    }
  };
  run(e);
  e.reverse();
  run(e);
  e.reverse();
  return e.slice(pl, pl + n);
}

/** sosfiltfilt of each column of an (n x 3) row-major series. */
export function filtfilt3(sos: Float64Array[], x: Float64Array, padlen: number): Float64Array {
  const n = x.length / 3, out = new Float64Array(x.length), col = new Float64Array(n);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < n; i++) col[i] = x[3 * i + c];
    const y = sosfiltfilt(sos, col, padlen);
    for (let i = 0; i < n; i++) out[3 * i + c] = y[i];
  }
  return out;
}

// ───────────────────────────── running statistics ─────────────────────────────

function median(a: number[]): number {
  if (!a.length) return NaN;
  a.sort((p, q) => p - q);
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : 0.5 * (a[m - 1] + a[m]);
}

/** Running median over +-half samples of a strided series, ignoring NaN (NaN when the window is all NaN). */
export function runningNanMedian(x: Float64Array, n: number, stride: number, col: number, half: number): Float64Array {
  const out = new Float64Array(n);
  const buf: number[] = [];
  for (let i = 0; i < n; i++) {
    buf.length = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(n - 1, i + half); j++) {
      const v = x[j * stride + col];
      if (Number.isFinite(v)) buf.push(v);
    }
    out[i] = median(buf);
  }
  return out;
}

/** scipy.ndimage.median_filter(size=2h+1, mode='nearest') of one strided column. */
export function medianFilterNearest(x: Float64Array, n: number, stride: number, col: number, half: number): Float64Array {
  const out = new Float64Array(n);
  const buf: number[] = [];
  for (let i = 0; i < n; i++) {
    buf.length = 0;
    for (let j = i - half; j <= i + half; j++) buf.push(x[Math.min(n - 1, Math.max(0, j)) * stride + col]);
    out[i] = median(buf);
  }
  return out;
}

/** closedloop._running_mean: centred running mean over n samples, edge-replicated. */
export function runningMean(x: Float64Array, n: number): Float64Array {
  n = Math.max(1, Math.round(n));
  const N = x.length, out = new Float64Array(N);
  if (n === 1) { out.set(x); return out; }
  const lp = n >> 1;
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) s += x[Math.min(N - 1, Math.max(0, i - lp + j))];
    out[i] = s / n;
  }
  return out;
}

/** closedloop._hann_smooth: Hann-weighted running mean over +-half samples (np.hanning(2h+3)[1:-1]), edge-replicated. */
export function hannSmooth(x: Float64Array, half: number, stride = 1, col = 0, n = x.length / stride): Float64Array {
  const out = new Float64Array(n);
  if (half < 1) { for (let i = 0; i < n; i++) out[i] = x[i * stride + col]; return out; }
  const M = 2 * half + 3;
  const ker = new Float64Array(2 * half + 1);
  let ks = 0;
  for (let i = 1; i < M - 1; i++) { ker[i - 1] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (M - 1)); ks += ker[i - 1]; }
  for (let i = 0; i < ker.length; i++) ker[i] /= ks;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = -half; j <= half; j++) s += ker[j + half] * x[Math.min(n - 1, Math.max(0, i + j)) * stride + col];
    out[i] = s;
  }
  return out;
}

export function smoothstep(x: number): number {
  const c = Math.min(1, Math.max(0, x));
  return c * c * (3 - 2 * c);
}

// ───────────────────────────── banded SPD solver ─────────────────────────────

/** Symmetric banded matrix (upper band of half-width bw) with an in-place Cholesky solve. */
export class Banded {
  readonly a: Float64Array;
  constructor(readonly n: number, readonly bw: number) { this.a = new Float64Array(n * (bw + 1)); }
  /** A[i][j] += v (|i - j| <= bw; stored once for i <= j) */
  add(i: number, j: number, v: number) {
    if (j < i) { const t = i; i = j; j = t; }
    const d = j - i;
    if (d > this.bw) throw new Error('Banded.add: outside the band');
    this.a[i * (this.bw + 1) + d] += v;
  }
  /** Solve A x = b for several right-hand sides (columns of b, n x m row-major); A is factorised in place once. */
  solve(b: Float64Array, m: number): Float64Array {
    const { n, bw, a } = this, W = bw + 1;
    // Cholesky A = U^T U, U upper banded, stored in a (row i: U[i][i..i+bw])
    for (let i = 0; i < n; i++) {
      let d = a[i * W];
      for (let k = Math.max(0, i - bw); k < i; k++) { const u = a[k * W + (i - k)]; d -= u * u; }
      if (!(d > 0)) throw new Error('Banded.solve: not positive definite');
      const r = Math.sqrt(d);
      a[i * W] = r;
      for (let j = i + 1; j <= Math.min(n - 1, i + bw); j++) {
        let s = a[i * W + (j - i)];
        for (let k = Math.max(0, j - bw); k < i; k++) s -= a[k * W + (i - k)] * a[k * W + (j - k)];
        a[i * W + (j - i)] = s / r;
      }
    }
    const x = Float64Array.from(b);
    for (let c = 0; c < m; c++) {
      // U^T y = b
      for (let i = 0; i < n; i++) {
        let s = x[i * m + c];
        for (let k = Math.max(0, i - bw); k < i; k++) s -= a[k * W + (i - k)] * x[k * m + c];
        x[i * m + c] = s / a[i * W];
      }
      // U x = y
      for (let i = n - 1; i >= 0; i--) {
        let s = x[i * m + c];
        for (let j = i + 1; j <= Math.min(n - 1, i + bw); j++) s -= a[i * W + (j - i)] * x[j * m + c];
        x[i * m + c] = s / a[i * W];
      }
    }
    return x;
  }
}

// ───────────────────────────── natural cubic spline (scipy CubicSpline bc 'natural') ─────────────────────────────

/** Natural cubic spline through (t_i, v_i) for 3-vectors; held constant outside [t_0, t_n-1]. */
export class Spline3 {
  private readonly m: Float64Array; // second derivatives (n x 3)
  constructor(readonly t: Float64Array, readonly v: Float64Array) {
    const n = t.length;
    this.m = new Float64Array(3 * n);
    if (n < 3) return;
    // tridiagonal system for the interior second derivatives
    const a = new Float64Array(n), b = new Float64Array(n), c = new Float64Array(n), d = new Float64Array(3 * n);
    for (let i = 1; i < n - 1; i++) {
      const h0 = t[i] - t[i - 1], h1 = t[i + 1] - t[i];
      a[i] = h0 / 6; b[i] = (h0 + h1) / 3; c[i] = h1 / 6;
      for (let q = 0; q < 3; q++) d[3 * i + q] = (v[3 * (i + 1) + q] - v[3 * i + q]) / h1 - (v[3 * i + q] - v[3 * (i - 1) + q]) / h0;
    }
    // Thomas algorithm on rows 1..n-2 (m_0 = m_{n-1} = 0)
    const cp = new Float64Array(n), dp = new Float64Array(3 * n);
    for (let i = 1; i < n - 1; i++) {
      const den = b[i] - (i > 1 ? a[i] * cp[i - 1] : 0);
      cp[i] = c[i] / den;
      for (let q = 0; q < 3; q++) dp[3 * i + q] = (d[3 * i + q] - (i > 1 ? a[i] * dp[3 * (i - 1) + q] : 0)) / den;
    }
    for (let i = n - 2; i >= 1; i--) for (let q = 0; q < 3; q++)
      this.m[3 * i + q] = dp[3 * i + q] - (i < n - 2 ? cp[i] * this.m[3 * (i + 1) + q] : 0);
  }
  private seg = 0;
  /** value at time tq into out[o..o+2] */
  at(tq: number, out: Float64Array | number[], o = 0): void {
    const t = this.t, n = t.length, v = this.v;
    if (n === 0) { out[o] = out[o + 1] = out[o + 2] = 0; return; }
    if (n === 1 || tq <= t[0]) { out[o] = v[0]; out[o + 1] = v[1]; out[o + 2] = v[2]; return; }
    if (tq >= t[n - 1]) { out[o] = v[3 * n - 3]; out[o + 1] = v[3 * n - 2]; out[o + 2] = v[3 * n - 1]; return; }
    let i = this.seg;
    if (!(i < n - 1 && t[i] <= tq && tq < t[i + 1])) {
      let lo = 0, hi = n - 1;
      while (hi - lo > 1) { const md = (lo + hi) >> 1; if (t[md] <= tq) lo = md; else hi = md; }
      i = lo; this.seg = i;
    }
    const h = t[i + 1] - t[i], A = (t[i + 1] - tq) / h, B = 1 - A;
    const C = (A * A * A - A) * h * h / 6, D = (B * B * B - B) * h * h / 6, m = this.m;
    for (let q = 0; q < 3; q++) out[o + q] = A * v[3 * i + q] + B * v[3 * i + 3 + q] + C * m[3 * i + q] + D * m[3 * i + 3 + q];
  }
}
