// Horizon lock v2 (smooth.ts, port of engine smooth.py 'Horizon lock v2'): helpers + behaviour on synthetic telemetry.
import { describe, expect, it } from 'vitest';
import type { Lens } from '../src/types';
import { buildPlan } from '../src/plan';
import { erodeRamp, HORIZON_DEFAULTS, horizonAngles, horizonAvailability, horizonJacobianInto, smoothstep } from '../src/smooth';
import { qexpInto, qmulInto, quatToMatInto } from '../src/so3';

const D2R = Math.PI / 180;
const LENS: Lens = { model: 'kb4', fx: 1405.13, fy: 1405.13, cx: 1919.5, cy: 1079.5, k: [0.2499, 0.0136, -0.0621, 0.0122], width: 3840, height: 2160 };
// camera looking along world +x, image down = world z (down): columns [e_y, e_z, e_x]
const R0 = (() => {
  const M0 = [0, 0, 1, 1, 0, 0, 0, 1, 0];
  const w = Math.sqrt(1 + M0[0] + M0[4] + M0[8]) / 2;
  return Float64Array.from([w, (M0[7] - M0[5]) / (4 * w), (M0[2] - M0[6]) / (4 * w), (M0[3] - M0[1]) / (4 * w)]);
})();

/** Synthetic gravity-aligned telemetry: camera R0 · Exp(pitch e_x) · Exp(roll(t) e_z). */
function synthTel(rollDeg: (t: number) => number, F = 400, fps = 60, pitchDeg = 0) {
  const N = Math.ceil((F / fps + 1) * 400);
  const imuT = new Float64Array(N), imuQ = new Float64Array(4 * N);
  const a = new Float64Array(4), b = new Float64Array(4), c = new Float64Array(4);
  qexpInto(a, 0, pitchDeg * D2R, 0, 0);
  qmulInto(c, 0, R0, 0, a, 0);
  for (let i = 0; i < N; i++) {
    imuT[i] = i / 400;
    qexpInto(b, 0, 0, 0, rollDeg(imuT[i]) * D2R);
    qmulInto(imuQ, 4 * i, c, 0, b, 0);
  }
  const framePts = Float64Array.from({ length: F }, (_, k) => k / fps);
  return {
    camera: 'synthetic', width: 3840, height: 2160, fps, framePts, frameT: Float64Array.from(framePts, (t) => t + 0.2),
    exposureS: new Float64Array(F).fill(0.001), readoutS: 0.009, lens: LENS, imuT, imuQ, imuRate: 400, hasHighrate: false,
    eisBaked: false, warnings: [], gravityQ: Float64Array.from(imuQ),
  } as any;
}

/** mean |horizon angle| (deg) of a plan's virtual path over frames [a, b) */
function meanRoll(plan: { virtQ: Float64Array }, a: number, b: number): number {
  const F = plan.virtQ.length / 4;
  const gW = new Float64Array(3 * F);
  for (let k = 0; k < F; k++) gW[3 * k + 2] = 1;
  const { rho } = horizonAngles(plan.virtQ, gW);
  let s = 0;
  for (let k = a; k < b; k++) s += Math.abs(rho[k]);
  return s / (b - a) / D2R;
}

describe('horizon helpers', () => {
  it('horizonJacobian matches finite differences of rho under V -> V·Exp(delta)', () => {
    const q = new Float64Array(4), d = new Float64Array(4), qd = new Float64Array(4), J = new Float64Array(3);
    const gW = Float64Array.from([0, 0, 1]);
    for (const [rx, ry, rz] of [[0.1, 0.2, 0.3], [-0.5, 0.1, 1.2], [0.7, -0.3, -2.0]]) {
      qexpInto(d, 0, rx, ry, rz);
      qmulInto(q, 0, R0, 0, d, 0);
      const { g, rho } = horizonAngles(q, gW);
      horizonJacobianInto(g[0], g[1], g[2], J, 0);
      const h = 1e-6;
      for (let ax = 0; ax < 3; ax++) {
        qexpInto(d, 0, ax === 0 ? h : 0, ax === 1 ? h : 0, ax === 2 ? h : 0);
        qmulInto(qd, 0, q, 0, d, 0);
        const r2 = horizonAngles(qd, gW).rho[0];
        expect((r2 - rho[0]) / h).toBeCloseTo(J[ax], 4);
      }
    }
  });

  it('a roll about the optical axis changes rho one-to-one; level camera has rho 0 and elevation 0', () => {
    const q = new Float64Array(4), d = new Float64Array(4);
    qexpInto(d, 0, 0, 0, 10 * D2R);
    qmulInto(q, 0, R0, 0, d, 0);
    const gW = Float64Array.from([0, 0, 1]);
    expect(horizonAngles(R0, gW).rho[0]).toBeCloseTo(0, 12);
    expect(horizonAngles(R0, gW).elev[0]).toBeCloseTo(0, 12);
    expect(Math.abs(horizonAngles(q, gW).rho[0]) / D2R).toBeCloseTo(10, 9);
  });

  it('erodeRamp never exceeds its input, anticipates a drop n frames early, and keeps segments apart', () => {
    const x = new Float64Array(100).fill(1);
    for (let k = 50; k < 60; k++) x[k] = 0;
    const y = erodeRamp(x, 10);
    for (let k = 0; k < 100; k++) expect(y[k]).toBeLessThanOrEqual(x[k] + 1e-15);
    expect(y[25]).toBeCloseTo(1, 9);          // far before the drop: untouched
    expect(y[50]).toBeCloseTo(0, 9);          // fully off where the drop starts (no pull inside a flip)
    expect(y[40]).toBeGreaterThan(0.1);       // ramping out over the n..2n frames before it
    expect(y[40]).toBeLessThan(0.9);
    for (let k = 26; k <= 50; k++) expect(y[k]).toBeLessThanOrEqual(y[k - 1] + 1e-15);
    // two segments: a drop in the second never reaches into the first
    const seg = new Int32Array(100); seg.fill(1, 50);
    const z = erodeRamp(x, 10, seg);
    expect(z[49]).toBeCloseTo(1, 9);
    expect(smoothstep(0.5, 0, 1)).toBeCloseTo(0.5, 12);
  });

  it('availability: on for a level flight, off when inverted, off when looking straight down, on through a flat yaw spin', () => {
    const F = 240, fps = 60;
    const mk = (fn: (k: number, out: Float64Array, o: number) => void) => {
      const R = new Float64Array(4 * F);
      for (let k = 0; k < F; k++) fn(k, R, 4 * k);
      return R;
    };
    const gW = new Float64Array(3 * F);
    for (let k = 0; k < F; k++) gW[3 * k + 2] = 1;
    const seg = new Int32Array(F);
    const d = new Float64Array(4), e = new Float64Array(4);
    const level = mk((_k, R, o) => R.set(R0, o));
    expect(horizonAvailability(level, gW, fps, seg, HORIZON_DEFAULTS).a.every(v => v > 0.999)).toBe(true);
    // inverted for the middle second: off there (and ramped around it)
    const inv = mk((k, R, o) => { qexpInto(d, 0, 0, 0, k >= 90 && k < 150 ? Math.PI : 0); qmulInto(R, o, R0, 0, d, 0); });
    const ai = horizonAvailability(inv, gW, fps, seg, HORIZON_DEFAULTS).a;
    expect(ai[120]).toBeLessThan(1e-6);
    expect(ai[10]).toBeGreaterThan(0.999);
    // looking straight down
    const down = mk((_k, R, o) => { qexpInto(d, 0, -89 * D2R, 0, 0); qmulInto(R, o, R0, 0, d, 0); });
    expect(Math.max(...horizonAvailability(down, gW, fps, seg, HORIZON_DEFAULTS).a)).toBeLessThan(1e-6);
    // a fast flat yaw spin (720 deg/s about gravity): the horizon stays defined, the lock stays on
    const spin = mk((k, R, o) => { qexpInto(e, 0, 0, 0, 4 * Math.PI * k / fps); qmulInto(R, o, e, 0, R0, 0); });
    expect(horizonAvailability(spin, gW, fps, seg, HORIZON_DEFAULTS).a.every(v => v > 0.999)).toBe(true);
    // a fast barrel roll (720 deg/s about the optical axis): off
    const roll = mk((k, R, o) => { qexpInto(d, 0, 0, 0, 4 * Math.PI * k / fps); qmulInto(R, o, R0, 0, d, 0); });
    expect(horizonAvailability(roll, gW, fps, seg, HORIZON_DEFAULTS).a[120]).toBeLessThan(1e-6);
  });
});

describe('horizon lock v2 in buildPlan', () => {
  // a steady 12° bank with a little 2 Hz wobble
  const tel = synthTel(t => 12 + 0.5 * Math.sin(2 * Math.PI * 2 * t));

  it('off: unchanged path (no horizon term, no stage 2)', () => {
    const a = buildPlan(tel, { smoothness: 1 });
    const b = buildPlan(tel, { smoothness: 1, horizonLock: false, horizonStrength: 1, rollLimitDeg: 10 });
    expect(Array.from(b.virtQ)).toEqual(Array.from(a.virtQ));
    expect(a.smoothInfo.horizon).toBeUndefined();
    expect(meanRoll(a, 50, 350)).toBeGreaterThan(11);
  }, 60_000);

  it('full strength levels the bank; the roll limit keeps that much of it; strength removes a fraction', () => {
    // (a tight crop: room to level all 12°)
    const full = buildPlan(tel, { smoothness: 1, footprint: 0.45, horizonLock: true });
    const lim = buildPlan(tel, { smoothness: 1, footprint: 0.45, horizonLock: true, rollLimitDeg: 8 });
    const half = buildPlan(tel, { smoothness: 1, footprint: 0.45, horizonLock: true, horizonStrength: 0.5 });
    const r = [meanRoll(full, 80, 320), meanRoll(lim, 80, 320), meanRoll(half, 80, 320)];
    console.log(`[horizon] mean |roll| full ${r[0].toFixed(2)}°, limit 8° ${r[1].toFixed(2)}°, strength 0.5 ${r[2].toFixed(2)}°`,
      JSON.stringify(full.smoothInfo.horizon));
    expect(r[0]).toBeLessThan(0.3);
    expect(full.smoothInfo.horizon?.fracFullLevel).toBeGreaterThan(0.99);
    expect(Math.abs(r[1] - 8)).toBeLessThan(0.8);
    expect(Math.abs(r[2] - 6)).toBeLessThan(0.8);
    expect(full.smoothInfo.horizon?.stage2).toBe(true);
    expect(full.smoothInfo.horizon?.fracAvailable).toBeGreaterThan(0.99);
    // the crop stays satisfied
    expect(full.smoothInfo.maxViolationPx).toBeLessThanOrEqual(0.25);
  }, 60_000);

  it('levels only what the crop allows: a 25° bank at the default field of view is levelled partially, never zooming further', () => {
    const steep = synthTel(() => 25);
    const free = buildPlan(steep, { smoothness: 1 });
    const lock = buildPlan(steep, { smoothness: 1, horizonLock: true });
    const r = [meanRoll(free, 80, 320), meanRoll(lock, 80, 320)];
    console.log(`[horizon] 25° bank: free ${r[0].toFixed(2)}°, locked ${r[1].toFixed(2)}°`,
      `zoom ${free.smoothInfo.maxZoom.toFixed(3)} -> ${lock.smoothInfo.maxZoom.toFixed(3)}`, JSON.stringify(lock.smoothInfo.horizon));
    expect(r[1]).toBeLessThan(r[0] - 3);
    expect(r[1]).toBeGreaterThan(1);
    expect(lock.smoothInfo.maxZoom).toBeLessThanOrEqual(free.smoothInfo.maxZoom + 1e-9);
    expect(lock.smoothInfo.maxViolationPx).toBeLessThanOrEqual(0.25);
  }, 60_000);
});
