// Gyro health (port of engine gyrohealth.py): false single-axis bursts are found and repaired, healthy clips untouched.
import { describe, expect, it } from 'vitest';
import { bodyRates, checkTelemetry, detectBursts, integrateRates, runningMedian } from '../src/gyrohealth';
import { qconjMulInto, qlogInto } from '../src/so3';

const RATE = 1000;
/** smooth 'flight' body rates (deg/s) at 1 kHz for `secs`, optional injected bursts (+ the fusion's pull-back) */
function synth(secs: number, bursts: Array<{ t: number; axis: number; deg: number; ms: number }> = []) {
  const n = Math.round(secs * RATE);
  const w = new Float64Array(3 * n), clean = new Float64Array(3 * n);
  for (let i = 0; i < n; i++) {
    const t = i / RATE;
    clean[3 * i] = 30 * Math.sin(2 * Math.PI * 0.7 * t) + 3 * Math.sin(2 * Math.PI * 9 * t);
    clean[3 * i + 1] = 45 * Math.sin(2 * Math.PI * 0.3 * t + 1);
    clean[3 * i + 2] = 20 * Math.sin(2 * Math.PI * 0.5 * t + 2) + 2 * Math.sin(2 * Math.PI * 13 * t);
  }
  w.set(clean);
  const s = [0, 0, 0];
  const tau = 12.5, dt = 1 / RATE;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      let rf = 0;     // the false rate the sensor reports on this axis
      for (const b of bursts) {
        const i0 = Math.round(b.t * RATE), L = Math.round(b.ms * RATE / 1000);
        if (b.axis === c && i >= i0 && i < i0 + L) rf += b.deg / (L / RATE);
      }
      // the fusion pulls every false step back exponentially: s' = rf - s/tau, the attitude rate gets -s/tau
      s[c] = s[c] * Math.exp(-dt / tau) + rf * dt;
      w[3 * i + c] = clean[3 * i + c] + rf - s[c] / tau;
    }
  }
  const t = Float64Array.from({ length: n + 1 }, (_, i) => i / RATE);
  const dts = new Float64Array(n).fill(dt);
  return { t, q: integrateRates([1, 0, 0, 0], w, dts), qClean: integrateRates([1, 0, 0, 0], clean, dts) };
}
const tel = (t: Float64Array, q: Float64Array, camera = 'DJI O4 Pro') =>
  ({ camera, imuT: t, imuQ: q, gravityQ: q, hasHighrate: true } as any);
const maxAngleDeg = (a: Float64Array, b: Float64Array) => {
  const tmp = new Float64Array(8);
  let m = 0;
  for (let i = 0; i < a.length / 4; i++) {
    qconjMulInto(tmp, 0, a, 4 * i, b, 4 * i);
    qlogInto(tmp, 4, tmp, 0);
    m = Math.max(m, Math.hypot(tmp[4], tmp[5], tmp[6]) * 180 / Math.PI);
  }
  return m;
};

describe('gyro health', () => {
  it('runningMedian = scipy median_filter (nearest edges)', () => {
    const x = Float64Array.from([5, 1, 9, 3, 7, 2, 8]);
    expect(Array.from(runningMedian(x, 3))).toEqual([5, 5, 3, 7, 3, 7, 8]);
    expect(Array.from(runningMedian(x, 5))).toEqual([5, 5, 5, 3, 7, 7, 8]);
  });

  it('bodyRates / integrateRates are inverses', () => {
    const { t, q } = synth(2);
    const { w, dt } = bodyRates(t, q);
    expect(maxAngleDeg(integrateRates(q.subarray(0, 4), w, dt), q)).toBeLessThan(1e-6);
  });

  it('a healthy O4 attitude: no bursts, no repair', () => {
    const { t, q } = synth(10);
    const r = checkTelemetry(tel(t, q));
    expect(r.report.checked).toBe(true);
    expect(r.report.status).toBe('healthy');
    expect(r.repairedQ).toBeNull();
  });

  it('other cameras are not checked', () => {
    const { t, q } = synth(2);
    const r = checkTelemetry(tel(t, q, 'DJI O3'));
    expect(r.report.status).toBe('not_checked');
    expect(r.repairedQ).toBeNull();
  });

  it('finds injected single-axis bursts and repairs the attitude (burst + pull-back removed)', () => {
    const inj = [{ t: 2.0, axis: 2, deg: 3, ms: 5 }, { t: 5.5, axis: 0, deg: -1.2, ms: 8 }, { t: 8.0, axis: 1, deg: 6, ms: 12 }];
    const { t, q, qClean } = synth(12, inj);
    const before = maxAngleDeg(q, qClean);
    const r = checkTelemetry(tel(t, q));
    console.log('[gyrohealth]', JSON.stringify(r.report), `attitude error ${before.toFixed(2)}° -> ${maxAngleDeg(r.repairedQ!, qClean).toFixed(3)}°`);
    expect(r.report.status).toBe('false_bursts_found');
    expect(r.report.nBursts).toBe(3);
    const found = r.report.worst.map(b => [b.axis, Math.round(b.tS * 10) / 10, Math.round(b.deg * 10) / 10]).sort((a, b) => +a[1] - +b[1]);
    expect(found.map(f => f[0])).toEqual(['z', 'x', 'y']);
    for (let i = 0; i < 3; i++) expect(Math.abs(+found[i][2] - inj[i].deg)).toBeLessThan(0.25);
    expect(before).toBeGreaterThan(5);
    expect(maxAngleDeg(r.repairedQ!, qClean)).toBeLessThan(0.15);
  });

  it('detectBursts leaves a real (wide, smooth) manoeuvre alone', () => {
    const n = 4000, w = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) w[3 * i + 2] = 400 * Math.exp(-0.5 * ((i - 2000) / 60) ** 2);   // a 0.15 s, 400°/s roll
    expect(detectBursts(w, RATE).bursts.length).toBe(0);
  });
});
