// Full-frame fill on the GPU (src/fill.ts + warp.wgsl warp_fill / warp_ss_fill). Driven by test/gpu.harness.ts:
//   fill   footage-free, pass/fail. A synthetic panorama is "filmed" by a pinhole camera that yaws back and forth
//          (NV12 CPU frames); the plan's virtual camera stays still, so the output of every record leaves its own
//          source frame on one side. Checks (float luma readback vs the panorama's exact value at each output ray):
//            - interior (inside the record's own frame, beyond the feather): fill path == plain warp (f16 slots),
//            - fill region (outside the own frame, seen by a neighbour): small error; the plain warp is black there,
//            - seam band (the feather_main blend inside the own border): error no larger than the interior's x a
//              small factor and no step across the border (row profile),
//            - no sources ingested: the soft edge extension (never black),
//            - supersampled path (4K-like source -> 640x360 output): same fill behaviour,
//            - timing: fill vs plain warp ms/frame.
import { Warper } from '../src/gpu/warp';
import { selectSources, fillStats } from '../src/fill';
import type { Plan } from '../src/types';
import type { HarnessCtx } from './gpu.scaled';

const D2R = Math.PI / 180;

function yawQ(a: number): [number, number, number, number] { return [Math.cos(a / 2), 0, Math.sin(a / 2), 0]; }
function yawM(a: number): number[] { const c = Math.cos(a), s = Math.sin(a); return [c, 0, s, 0, 1, 0, -s, 0, c]; }

/** panorama luma code at world ray (x, y, z) */
function pano(x: number, y: number, z: number): number {
  const az = Math.atan2(x, z), el = Math.atan2(y, Math.hypot(x, z));
  return 120 + 50 * Math.sin(az * 40) * Math.cos(el * 30) + 20 * Math.sin(az * 97 + el * 53);
}

export async function runFill(ctx: HarnessCtx): Promise<Record<string, unknown>> {
  const device = await ctx.gpuDevice();
  const res: Record<string, any> = { checks: {} };
  const fail: string[] = [];
  const check = (name: string, v: number, lim: number, lower = false) => {
    res.checks[name] = { value: +v.toPrecision(4), limit: lim };
    if (!(lower ? v > lim : v < lim)) fail.push(`${name}=${v} (limit ${lower ? '>' : '<'} ${lim})`);
  };
  for (const [W, H, outW, outH, label] of [[1280, 720, 1280, 720, 'direct'], [1920, 1080, 640, 360, 'ss']] as const) {
    const fx = 0.78 * W;
    const F = 13;
    const yaw = Array.from({ length: F }, (_, j) => (j % 2 ? -1 : 1) * (3 + (j % 3)) * D2R);
    const nRows = 4;
    const virtQ = new Float64Array(4 * F);
    const rowMats = new Float32Array(F * nRows * 9);
    for (let k = 0; k < F; k++) {
      virtQ.set([1, 0, 0, 0], 4 * k);
      // M = R_camᵀ R_virt = R_cam(yaw)ᵀ
      const R = yawM(yaw[k]);
      const Mt = [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]];
      for (let r = 0; r < nRows; r++) rowMats.set(Mt, (k * nRows + r) * 9);
    }
    const outFx0 = fx * outW / W;
    const plan: Plan = {
      srcW: W, srcH: H, outW, outH, lens: { model: 'pinhole', fx, fy: fx, cx: (W - 1) / 2, cy: (H - 1) / 2, k: [0, 0, 0, 0], width: W, height: H },
      framePts: Float64Array.from({ length: F }, (_, k) => k / 60), outFx: new Float32Array(F).fill(outFx0), nRows, rowMats, readoutS: 0,
    };
    plan.fill = selectSources(plan, virtQ);
    res[`${label}_table`] = fillStats(plan.fill);
    // frames: camera k sees world ray R_cam r_c
    const mk = (k: number) => {
      const R = yawM(yaw[k]);
      const nv = new Uint8Array(W * H * 3 / 2);
      for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
        const rx = (u - (W - 1) / 2) / fx, ry = (v - (H - 1) / 2) / fx;
        nv[v * W + u] = Math.round(pano(R[0] * rx + R[1] * ry + R[2], R[3] * rx + R[4] * ry + R[5], R[6] * rx + R[7] * ry + R[8]));
      }
      nv.fill(128, W * H);
      return new VideoFrame(nv, { format: 'NV12', codedWidth: W, codedHeight: H, timestamp: k * 16683, duration: 16683,
        colorSpace: { primaries: 'bt709', transfer: 'bt709', matrix: 'bt709', fullRange: false } });
    };
    const frames = Array.from({ length: F }, (_, k) => mk(k));
    const wf = await Warper.create(device, plan, { kernel: 'lanczos3', fill: true, fillSlots: F + 1 });
    const wp = await Warper.create(device, { ...plan, fill: undefined }, { kernel: 'lanczos3' });
    for (let k = 0; k < F; k++) wf.ingest(frames[k], k);
    const k = 6;
    const yf = await wf.readbackLuma(frames[k], k);
    const yp = await wp.readbackLuma(frames[k], k);
    // classify output pixels by where they land in the record's own source frame
    const R = yawM(yaw[k]);
    const featherPx = plan.fill.featherMainPx;
    let eInt = 0, nInt = 0, dInt = 0, eFill = 0, nFill = 0, ePlainFill = 0, eSeam = 0, nSeam = 0, maxSeam = 0;
    for (let y = 0; y < outH; y += 2) for (let x = 0; x < outW; x += 2) {
      const rx = (x - (outW - 1) / 2) / outFx0, ry = (y - (outH - 1) / 2) / outFx0;
      const ref = (pano(rx, ry, 1) - 16) / 219;
      // own source coordinate: r_c = R_camᵀ r_v
      const cx = R[0] * rx + R[3] * ry + R[6], cy = R[1] * rx + R[4] * ry + R[7], cz = R[2] * rx + R[5] * ry + R[8];
      const u = fx * cx / cz + (W - 1) / 2, v = fx * cy / cz + (H - 1) / 2;
      const d = Math.min(u + 0.5, W - 0.5 - u, v + 0.5, H - 0.5 - v);
      if (Math.min(v, H - 1 - v) < 20) continue;            // keep to rows where only the yaw matters
      const i = y * outW + x;
      const ef = Math.abs(yf[i] - ref) * 219, ep = Math.abs(yp[i] - ref) * 219;
      if (d > featherPx + 6) { eInt += ef; nInt++; dInt = Math.max(dInt, Math.abs(yf[i] - yp[i]) * 219); }
      else if (d >= 0) { eSeam += ef; nSeam++; maxSeam = Math.max(maxSeam, ef); }
      else if (d < -6) { eFill += ef; nFill++; ePlainFill += ep; }
    }
    res[`${label}_pixels`] = { interior: nInt, seam: nSeam, fill: nFill };
    check(`${label}_fill_region_px`, nFill, 100, true);
    check(`${label}_interior_fill_vs_plain_max_codes`, dInt, 0.35);
    check(`${label}_interior_mean_err_codes`, eInt / nInt, 1.0);
    check(`${label}_seam_mean_err_codes`, eSeam / Math.max(nSeam, 1), Math.max(1.5, 2 * eInt / nInt));
    check(`${label}_seam_max_err_codes`, maxSeam, 8);
    check(`${label}_fill_mean_err_codes`, eFill / Math.max(nFill, 1), 2.0);
    check(`${label}_plain_fill_region_mean_err_codes`, ePlainFill / Math.max(nFill, 1), 40, true);   // black there
    // no neighbours in the ring: soft edge extension, never black
    const we = await Warper.create(device, plan, { kernel: 'lanczos3', fill: true });
    const ye = await we.readbackLuma(frames[k], k);
    let minE = Infinity;
    for (let i = 0; i < ye.length; i++) minE = Math.min(minE, ye[i] * 219 + 16);
    check(`${label}_edge_ext_min_luma_codes`, minE, 40, true);
    res[`${label}_fillStats`] = wf.fillStats;
    // timing (GPU, ms/frame, steady state): plain warp vs fill warp of the same record
    const time = async (w: Warper, n: number) => {
      for (let i = 0; i < 3; i++) w.warp(frames[k], k).close();
      await device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let i = 0; i < n; i++) { if (w.fillActive) w.ingest(frames[k], k); w.warp(frames[k], k).close(); }
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t0) / n;
    };
    res[`${label}_ms_plain`] = +(await time(wp, 30)).toFixed(2);
    res[`${label}_ms_fill`] = +(await time(wf, 30)).toFixed(2);
    for (const f of frames) f.close();
    wf.destroy(); wp.destroy(); we.destroy();
  }
  device.destroy();
  res.pass = fail.length === 0;
  if (fail.length) res.error = 'fill selftest failed: ' + fail.join('; ');
  return res;
}
