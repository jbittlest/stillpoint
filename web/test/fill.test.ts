/**
 * Full-frame fill (src/fill.ts): geometry unit checks + a real-clip smoke test (O3 DJI_0026 when present).
 *
 *   cd web && npx vitest run test/fill.test.ts
 */
import { afterAll, describe, expect, it } from 'vitest';
import { existsSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { buildPlan, mapPlanPoint, orientationSeries } from '../src/plan';
import { compositeRowsInto, coverageOverscan, defaultFillParams, fillGrid, insideDistance, overscanPx, relativeRotationInto,
         segmentsFromPts, webFillOffsets } from '../src/fill';
import { pathJitterPx } from '../src/smooth';
import { openMp4 } from '../src/mp4';
import { loadTelemetry } from '../src/telemetry';
import { closeFileBlobs, fileBlob } from './telemetry.nodeblob';

const O3 = join(process.env.STILLPOINT_O3_DIR ?? join(homedir(), 'Desktop', 'untitled folder 4'), 'DJI_0026.MP4');

describe('fill geometry', () => {
  it('segments, grid weights, inside distance', () => {
    expect(Array.from(segmentsFromPts([0, 1, 2, 3, 10, 11, 12]))).toEqual([0, 0, 0, 0, 1, 1, 1]);
    const g = fillGrid(100, 50, 40, 24);
    let s = 0; for (const a of g.A) s += a;
    expect(Math.abs(s - 1)).toBeLessThan(1e-12);
    expect(g.X[0]).toBe(0); expect(g.X[39]).toBeCloseTo(99, 9);
    expect(insideDistance(100, 50, 10, 20, 1)).toBe(10.5);
    expect(insideDistance(100, 50, -3, 20, 1)).toBe(-2.5);
    expect(insideDistance(100, 50, 10, 20, -1)).toBe(-1e30);
  });
  it('relative rotation of identical orientations is the identity; composite rows = M for G = I', () => {
    const q = Float64Array.from([0.9, 0.1, -0.3, 0.2, 0.9, 0.1, -0.3, 0.2]);
    const n = Math.hypot(0.9, 0.1, 0.3, 0.2);
    for (let i = 0; i < 8; i++) q[i] /= n;
    const G = new Float64Array(9);
    relativeRotationInto(q, 0, 1, G);
    for (let i = 0; i < 9; i++) expect(Math.abs(G[i] - (i % 4 === 0 ? 1 : 0))).toBeLessThan(1e-12);
    const M = Float64Array.from({ length: 18 }, (_, i) => Math.sin(i + 1));
    const out = new Float64Array(18);
    compositeRowsInto(M, 2, 0, G, 0, out, 0);
    for (let i = 0; i < 18; i++) expect(Math.abs(out[i] - M[i])).toBeLessThan(1e-12);
  });
});

const O3_34 = join(process.env.STILLPOINT_O3_DIR ?? join(homedir(), 'Desktop', 'untitled folder 4'), 'DJI_0034.MP4');
const local = (p: string) => existsSync(p) && statSync(p).blocks * 512 >= 0.5 * statSync(p).size;

describe('fill on a real O3 clip', () => {
  (local(O3) ? it : it.skip)('DJI_0026 (calm, 4.5 s): no neighbour saw beyond the edges -> no overscan, no sources, same path', async () => {
    const blob = await fileBlob(O3);
    const tel = await loadTelemetry(blob, await openMp4(blob));
    const base = buildPlan(tel, { smoothness: 1 });
    const plan = buildPlan(tel, { smoothness: 1, fill: true });
    expect((plan.fill!.meta.stats as Record<string, number>).framesWithFill).toBe(0);
    expect(Array.from(plan.virtQ)).toEqual(Array.from(base.virtQ));
  }, 120_000);
  (local(O3_34) ? it : it.skip)('DJI_0034: overscan = the Python engine (coverage_overscan), path inside source + overscan, sources found, steadier path', async () => {
    const blob = await fileBlob(O3_34);
    const tel = await loadTelemetry(blob, await openMp4(blob));
    const F = tel.framePts.length;
    const ser = orientationSeries(tel);
    const camQ = new Float64Array(4 * F);
    for (let k = 0; k < F; k++) ser.at(tel.frameT[k], camQ, 4 * k);
    // engine/stillpoint/fill.coverage_overscan on the same clip, offsets 1..6 (cap 0.06 x 2160 px): mean [l,t,r,b] px
    const offs = webFillOffsets(tel.width, tel.height);
    expect(offs).toEqual([1, 2, 3, 4, 5, 6]);
    const cov = coverageOverscan(camQ, tel.lens, tel.width, tel.height, overscanPx(tel.width, tel.height, 0.06),
      segmentsFromPts(tel.framePts), { ...defaultFillParams(), offsets: offs });
    const py = [12.97, 8.01, 13.29, 8.62];
    (cov.info.meanPx as number[]).forEach((v, e) => expect(Math.abs(v - py[e])).toBeLessThan(0.01));
    const base = buildPlan(tel, { smoothness: 1 });
    const plan = buildPlan(tel, { smoothness: 1, fill: true });
    const tab = plan.fill!;
    const st = tab.meta.stats as Record<string, number>;
    console.log(JSON.stringify({ timings: plan.timings, stats: st, baseZoom: base.smoothInfo.maxZoom, zoom: plan.smoothInfo.maxZoom }));
    expect(st.framesWithFill).toBeGreaterThan(20);
    expect(st.meanFracUncovered).toBeLessThan(0.2 * st.meanFracFill);
    expect(tab.maxOffset).toBeLessThanOrEqual(6);
    // the path leaves the source only by the coverage overscan (+ the solver tolerance)
    const prob = { nFrames: F, fps: tel.fps, srcW: tel.width, srcH: tel.height, outW: plan.outW, outH: plan.outH, lens: plan.lens,
      camQ, camRows: new Float32Array(0), nRows: plan.nRows };
    void prob;
    const uv = new Float64Array(2);
    let worst = -Infinity;
    for (let k = 0; k < F; k += 3) {
      for (const [x, y] of [[0, 0], [plan.outW - 1, 0], [0, plan.outH - 1], [plan.outW - 1, plan.outH - 1], [(plan.outW - 1) / 2, 0], [0, (plan.outH - 1) / 2]]) {
        const z = mapPlanPoint(plan, k, x, y, uv);
        const out = -insideDistance(plan.srcW, plan.srcH, uv[0], uv[1], z);
        let cap = 0;
        for (let e = 0; e < 4; e++) for (let a = 0; a < 17; a++) cap = Math.max(cap, cov.E[(k * 4 + e) * 17 + a]);
        worst = Math.max(worst, out - cap);
      }
    }
    expect(worst).toBeLessThan(1.0);
    // a wider crop box can only make the path steadier (same weights, looser constraint)
    const fpx = plan.fx0;
    const jb = pathJitterPx(base.virtQ, tel.fps, fpx).rms, jf = pathJitterPx(plan.virtQ, tel.fps, fpx).rms;
    console.log(JSON.stringify({ jitterBase: jb, jitterFill: jf }));
    expect(jf).toBeLessThanOrEqual(jb * 1.001);
  }, 300_000);
});

afterAll(closeFileBlobs);
