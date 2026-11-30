/// <reference lib="webworker" />
/**
 * Analysis worker: openMp4 -> loadTelemetry -> buildPlan, off the UI thread. Keeps the Telemetry here and answers
 * re-plan requests (coalesced: while a plan is being built only the newest pending request is kept).
 */
import type { Telemetry } from '../types';
import type { StabParams } from '../ui/contracts';
import { mainVideoTrack, openMp4 } from '../mp4';
import { injectReadFault, isReadFailure } from '../fileread';
import { loadTelemetry } from '../telemetry';
import { checkTelemetry, withRepairedAttitude, type GyroHealthReport } from '../gyrohealth';
import { buildPlan } from '../plan';
import { shiftTelemetry } from '../timecal';
import { applyCorrection, defaultFoldParams, foldVision, frameOrientations } from '../vision/fold';
import { MEAS_STRIDE } from '../vision/measure';
import type { TimecalOut } from './timecal.worker';
import type { AnalysisIn, AnalysisOut, PlanSummary, TelemetrySummary } from './protocol';

type Body = AnalysisOut extends infer T ? (T extends unknown ? Omit<T, 'gen'> : never) : never;
/** current clip generation; results of an older clip are dropped */
let curGen = 0;
const postFor = (gen: number, m: Body, transfer: Transferable[] = []) => {
  if (gen !== curGen) return;
  (self as unknown as DedicatedWorkerGlobalScope).postMessage({ ...m, gen }, transfer);
};

let tel: Telemetry | null = null;
/** gyro health (gyrohealth.ts): the attitude as recorded, and with its false bursts repaired (null: none found) */
let telAsRecorded: Telemetry | null = null;
let telRepaired: Telemetry | null = null;
let health: GyroHealthReport | null = null;
let clipFile: File | null = null;
let clipInfo: import('../types').Mp4Info | null = null;
/** calibrated picture offset of the current clip (s; 0 = the camera's own timing) */
let timeOffsetS = 0;
let timecalWorker: Worker | null = null;
/** the calibration worker has not answered yet */
let timecalBusy = false;
/** the last calibration stopped because the file could not be read */
let timecalUnreadable = false;
let ready: Promise<void> | null = null;
/** the telemetry with the vision correction folded in (plans requested with params.vision use it), and the 1080p-eq
 *  output focal of the latest plan (the fold's px thresholds) */
let visionTel: Telemetry | null = null;
let lastF1920 = 0;
let busy = false;
let pending: { gen: number; id: number; params: StabParams } | null = null;

function median(a: ArrayLike<number>) {
  if (!a.length) return 0;
  const s = Array.from(a).sort((x, y) => x - y);
  return s[s.length >> 1];
}

function summarize(t: Telemetry): TelemetrySummary {
  return {
    camera: t.camera, width: t.width, height: t.height, fps: t.fps, frames: t.framePts.length, imuRate: t.imuRate,
    hasHighrate: t.hasHighrate, eisBaked: t.eisBaked, readoutS: t.readoutS, lensModel: t.lens.model, warnings: t.warnings,
    medianExposureS: median(t.exposureS), gravity: !!t.gravityQ && t.gravityQ.length === t.imuQ.length,
  };
}

async function analyze(gen: number, file: File) {
  const post = (m: Body, t: Transferable[] = []) => postFor(gen, m, t);
  tel = null; telAsRecorded = null; telRepaired = null; health = null;
  clipFile = file; clipInfo = null; timeOffsetS = 0; visionTel = null;
  timecalWorker?.terminate(); timecalWorker = null; timecalBusy = false; timecalUnreadable = false;
  let info;
  try {
    info = await openMp4(file);
  } catch (e) {
    post({ type: 'error', stage: 'open', message: (e as Error).message ?? String(e), unavailable: isReadFailure(e) });
    return;
  }
  post({ type: 'info', info });
  clipInfo = info;
  try {
    let last = 0;
    const t = await loadTelemetry(file, info, f => {
      const now = performance.now();
      if (now - last > 100 || f >= 1) { last = now; post({ type: 'progress', stage: 'telemetry', f }); }
    });
    if (gen !== curGen) return;
    tel = telAsRecorded = t;
    // O4 Pro / O4 false gyro bursts: always checked (report), repaired only for plans asking for it (params.gyroRepair)
    if (!t.eisBaked) {
      try {
        const g = checkTelemetry(t);
        health = g.report;
        telRepaired = g.repairedQ ? withRepairedAttitude(t, g.repairedQ) : null;
      } catch (e) { console.warn('[stillpoint] gyro health check failed', e); }
    }
    post({ type: 'telemetry', summary: { ...summarize(tel), ...(health ? { gyroHealth: health } : {}) } });
  } catch (e) {
    console.error(e);
    post({ type: 'error', stage: 'telemetry', message: (e as Error).message ?? String(e), unavailable: isReadFailure(e) });
  }
}

function planSummary(p: import('../types').Plan): PlanSummary {
  const fx = median(p.outFx);
  const hz = (p as Partial<import('../plan').PlanEx>).smoothInfo?.horizon;
  return { outW: p.outW, outH: p.outH, srcW: p.srcW, srcH: p.srcH, frames: p.framePts.length, outFx: fx, hfovDeg: (2 * Math.atan((p.outW / 2) / fx) * 180) / Math.PI,
    ...(hz ? { horizon: { fracAvailable: hz.fracAvailable, fracFullLevel: hz.fracFullLevel, finalAbsRollP50: hz.finalAbsRollDeg?.[0] ?? null,
      stage1AbsRollP50: hz.stage1AbsRollDeg?.[0] ?? null } } : {}) };
}

async function runPlans() {
  if (busy) return;
  busy = true;
  try {
    while (pending) {
      const req = pending;
      pending = null;
      const post = (m: Body, t: Transferable[] = []) => postFor(req.gen, m, t);
      if (ready) await ready;
      if (req.gen !== curGen) continue;
      if (!tel) { post({ type: 'error', stage: 'plan', id: req.id, message: 'No telemetry loaded' }); continue; }
      // the attitude this plan wants (recorded / bursts repaired): switching it drops a vision fold of the other one
      const want = req.params.gyroRepair && telRepaired ? telRepaired : telAsRecorded ?? tel;
      if (want !== tel) { tel = want; visionTel = null; }
      const t0 = performance.now();
      try {
        let last = 0;
        const base = req.params.vision && visionTel ? visionTel : tel;
        const built = buildPlan(shiftTelemetry(base, timeOffsetS), req.params, f => {
          const now = performance.now();
          if (now - last > 100) { last = now; post({ type: 'progress', stage: 'plan', f, id: req.id }); }
        });
        const ms = performance.now() - t0;
        if (built.fx0 > 0 && built.outW > 0) lastF1920 = built.fx0 * 1920 / built.outW;
        // copy the small arrays (they may alias Telemetry arrays); transfer rowMats when it owns its buffer
        const plan = { ...built, framePts: Float64Array.from(built.framePts), outFx: Float32Array.from(built.outFx), lens: { ...built.lens } };
        const ownsBuffer = plan.rowMats.byteOffset === 0 && plan.rowMats.byteLength === plan.rowMats.buffer.byteLength && plan.rowMats.buffer instanceof ArrayBuffer;
        if (!ownsBuffer) plan.rowMats = Float32Array.from(plan.rowMats);
        const summary = planSummary(plan);
        post({ type: 'plan', id: req.id, plan, summary, ms }, [plan.rowMats.buffer as ArrayBuffer, plan.framePts.buffer, plan.outFx.buffer]);
      } catch (e) {
        console.error(e);
        post({ type: 'error', stage: 'plan', id: req.id, message: (e as Error).message ?? String(e) });
      }
      // yield so newer requests that arrived meanwhile replace `pending`
      await new Promise(r => setTimeout(r, 0));
    }
  } finally {
    busy = false;
  }
}

/** The same clip picked again (after it became unreadable): same video samples + duration -> read from it from now on. */
async function refile(gen: number, file: File) {
  const post = (m: Body) => postFor(gen, m);
  if (ready) { try { await ready; } catch { /* analyze reports its own errors */ } }
  let info;
  try {
    info = await openMp4(file);
  } catch (e) {
    post({ type: 'refiled', ok: false, message: (e as Error).message ?? String(e), unavailable: isReadFailure(e) });
    return;
  }
  const same = (() => {
    if (!clipInfo) return false;
    try {
      const a = mainVideoTrack(clipInfo), b = mainVideoTrack(info);
      const dur = (t: typeof a) => (t.sampleCount ? t.cts[t.sampleCount - 1] - t.cts[0] : 0);
      return a.sampleCount === b.sampleCount && Math.abs(dur(a) - dur(b)) < 1e-3 && a.width === b.width && a.height === b.height;
    } catch { return false; }
  })();
  if (!same) { post({ type: 'refiled', ok: false, message: 'a different clip (its video length differs)' }); return; }
  clipFile = file; clipInfo = info;
  // a calibration still running on the old file, or one that stopped because the file was unreadable: run it again
  if (timecalWorker && (timecalBusy || timecalUnreadable)) {
    timecalWorker.terminate(); timecalWorker = null; timecalBusy = false; timecalUnreadable = false;
    void startTimecal(gen);
  }
  post({ type: 'refiled', ok: true, info });
}

/** timing self-calibration in its own worker (decoding + tracking must not hold up re-plans) */
async function startTimecal(gen: number) {
  if (ready) await ready;
  if (gen !== curGen || !tel || !clipFile || !clipInfo || timecalWorker) return;
  const w = timecalWorker = new Worker(new URL('./timecal.worker.ts', import.meta.url), { type: 'module', name: 'stillpoint-timecal' });
  timecalBusy = true;
  w.onmessage = (ev: MessageEvent<TimecalOut>) => {
    const m = ev.data;
    if (m.type === 'progress') { postFor(gen, { type: 'progress', stage: 'timecal', f: m.f }); return; }
    w.terminate();
    if (timecalWorker === w) { timecalBusy = false; timecalUnreadable = /could not be read/.test(m.result.status); }
    if (gen !== curGen) return;
    if (m.result.applied) timeOffsetS = m.result.offsetS;
    postFor(gen, { type: 'timecal', result: m.result });
  };
  w.onerror = e => {
    w.terminate();
    if (timecalWorker === w) timecalBusy = false;
    postFor(gen, { type: 'timecal', result: { version: 1, status: `failed: ${e.message || 'worker error'}`, applied: false, offsetS: 0, reasons: [] } });
  };
  w.postMessage({ file: clipFile, info: clipInfo, tel });
}

/** Fold the engine's vision measurements into a corrected camera path (vision/fold.ts). */
function foldVisionPass(gen: number, meas: Float64Array | null, over?: Partial<import('../vision/fold').FoldParams>) {
  if (gen !== curGen) return;
  visionTel = null;
  if (!meas) return;
  const post = (m: Body) => postFor(gen, m);
  if (!tel) { post({ type: 'vision', ok: false, message: 'No telemetry loaded' }); return; }
  const t0 = performance.now();
  try {
    const t = tel;
    const F = t.frameT.length;
    if (meas.length !== F * MEAS_STRIDE) throw new Error(`measurement for ${meas.length / MEAS_STRIDE} frames, clip has ${F}`);
    const frameT = Float64Array.from(t.frameT, x => x + timeOffsetS);
    const f1920 = lastF1920 > 0 ? lastF1920 : t.lens.fx * 1920 / t.width;
    const { corr, diag } = foldVision(meas, { frameT, readoutS: t.readoutS, srcH: t.height, f1920, segments: t.segments,
      frameQ: frameOrientations(t, frameT) }, { ...defaultFoldParams(), ...(over ?? {}) });
    if (!corr.t.length) { post({ type: 'vision', ok: false, diag, message: 'too few frames could be measured (too little texture or too much blur)' }); return; }
    visionTel = applyCorrection(t, corr);
    post({ type: 'vision', ok: true, diag, ms: performance.now() - t0 });
  } catch (e) {
    console.error(e);
    post({ type: 'vision', ok: false, message: (e as Error).message ?? String(e) });
  }
}

self.onmessage = (ev: MessageEvent<AnalysisIn>) => {
  const m = ev.data;
  if (m.type === 'analyze') {
    curGen = m.gen;
    ready = analyze(m.gen, m.file);
  } else if (m.type === 'timecal') {
    void startTimecal(m.gen);
  } else if (m.type === 'refile') {
    if (m.gen === curGen) void refile(m.gen, m.file);
  } else if (m.type === 'read-fault') {
    injectReadFault(clipFile, m.failures);
  } else if (m.type === 'vision') {
    const go = () => foldVisionPass(m.gen, m.meas, m.fold);
    if (ready) void ready.then(go, go); else go();
  } else if (m.type === 'plan') {
    pending = { gen: m.gen, id: m.id, params: m.params };
    void runPlans();
  }
};
