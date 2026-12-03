/**
 * The batch's look-ahead analysis lane: a second analysis worker + a headless engine worker (no canvases, its own
 * GPUDevice and decoder lock) that take a clip through everything before its export — gyro parse, plan, timing
 * self-calibration, the "Max smoothness" vision pass and its fold — while the page's own engine exports the previous
 * clip. The analysis worker then holds the clip's telemetry and vision correction; the page adopts it (swaps it in as
 * its own analysis worker) when the clip's export starts, so the export plans exactly as an interactive session would.
 *
 * Memory: one clip at a time; the engine streams frames (never the whole clip) and is closed after each clip.
 */
import type { Mp4Info, Plan, OutputGeometry } from '../types';
import type { StabParams } from './contracts';
import type { AnalysisIn, AnalysisOut, DecoderInfo, EngineIn, EngineOut, PlanSummary, TelemetrySummary } from '../io/protocol';
import type { TimecalResult } from '../timecal';
import type { VisionRunStats } from '../vision/analyze';
import type { FoldDiagnostics, FoldParams } from '../vision/fold';

export interface PrepRequest {
  file: File;
  /** clip generation (unique across both analysis workers) */
  gen: number;
  /** stabilization settings (the batch's, fixed while it runs) */
  params: StabParams;
  /** the geometry the camera path is solved for, from the source size (undefined = the source's own aspect) */
  output: (w: number, h: number) => OutputGeometry | undefined;
  vision: boolean;
  timecal: boolean;
  visionRange?: [number, number];
  fold?: Partial<FoldParams>;
}

export interface PrepVision {
  state: 'idle' | 'done' | 'failed';
  message?: string;
  stats?: VisionRunStats;
  diag?: FoldDiagnostics;
  seconds?: number;
}

export interface PrepOk {
  ok: true;
  gen: number;
  /** the analysis worker that holds this clip (telemetry, timing, vision correction): the page adopts it */
  worker: Worker;
  info: Mp4Info;
  tel: TelemetrySummary;
  timecal?: TimecalResult;
  vision: PrepVision;
  plan: PlanSummary;
  opened: { frames: number; fps: number; duration: number; decoder: DecoderInfo; notes: string[] };
  seconds: number;
}

export interface PrepFail {
  ok: false;
  /** 'skip': the clip can't be stabilized (no gyro, EIS on, can't be decoded); 'fail': it can't be read / planned;
   *  'lane': the look-ahead lane itself had a problem — analyse this clip again in the page (one after another) */
  kind: 'skip' | 'fail' | 'lane';
  reason: string;
}

export type PrepResult = PrepOk | PrepFail;

export type PrepStage = 'opening' | 'gyro' | 'planning' | 'timing' | 'vision' | 'folding';

class LaneError extends Error {}
class Cancelled extends Error {}

type Ev = { src: 'a'; m: AnalysisOut } | { src: 'e'; m: EngineOut };

export class PrepLane {
  analysis: Worker;
  private engine: Worker;
  private inbox: Ev[] = [];
  private wake: (() => void) | null = null;
  private lastActivity = 0;
  private cancelled = false;
  private visionSeq = 0;
  /** a problem that makes the lane untrustworthy (GPU lost, worker crash): the batch goes sequential */
  fatal: string | null = null;
  /** the lane's decoder fell back to software after a hardware error (likely contention with the export) */
  degraded = false;
  private onProgress: ((fa: number, stage: PrepStage) => void) | null = null;
  private progStage: PrepStage = 'opening';
  private progF = 0;
  private withVision = false;
  /** 'open's whose answer was not waited for (the clip was skipped first): their answers are dropped */
  private skipOpens = 0;

  /** analysis workers handed back by the page (its previous one), reused for the next clips */
  private spares: Worker[] = [];

  constructor(private makeAnalysis: () => Worker, private nextPlanId: () => number, private log: (s: string) => void, private stallMs = 120e3) {
    this.analysis = makeAnalysis();
    this.attach(this.analysis);
    this.engine = new Worker(new URL('../io/engine.worker.ts', import.meta.url), { type: 'module', name: 'stillpoint-batch-engine' });
    this.engine.onmessage = e => this.onEngine(e.data as EngineOut);
    this.engine.onerror = e => { this.fatal = 'the analysis engine crashed: ' + (e.message || 'unknown error'); this.kick(); };
  }

  /** An analysis worker the page no longer needs: reused for a later clip (one is kept; others are ended). */
  giveSpare(w: Worker) {
    w.onmessage = null; w.onerror = null;
    if (this.spares.length) w.terminate(); else this.spares.push(w);
  }

  /** Take an analysis worker: its messages now come here. */
  private attach(w: Worker) {
    this.analysis = w;
    w.onmessage = e => this.onAnalysis(e.data as AnalysisOut);
    w.onerror = e => { this.fatal = 'the analysis worker crashed: ' + (e.message || 'unknown error'); this.kick(); };
  }

  /** Start the headless engine; false = no WebGPU there (the lane can't run the vision pass). */
  async init(debug: import('../io/protocol').EngineDebug, timeoutMs = 30e3): Promise<boolean> {
    this.postE({ type: 'init', debug });
    try {
      const caps = await this.take(ev => (ev.src === 'e' && ev.m.type === 'ready' ? ev.m.caps : undefined), timeoutMs);
      if (!caps.webgpu) this.log(`batch lane: no WebGPU (${caps.error ?? '?'})`);
      return caps.webgpu;
    } catch (e) {
      this.log(`batch lane init failed: ${(e as Error).message}`);
      return false;
    }
  }

  private postE(m: EngineIn, t: Transferable[] = []) { this.engine.postMessage(m, t); }
  private postA(m: AnalysisIn, t: Transferable[] = []) { this.analysis.postMessage(m, t); }

  private kick() { const w = this.wake; this.wake = null; w?.(); }

  private progress(stage: PrepStage, f: number) {
    this.progStage = stage;
    // analysis fraction of the clip: the gyro + plans are quick; with the vision pass it is most of the work
    const v = this.withVision;
    const span: Record<PrepStage, [number, number]> = v
      ? { opening: [0, 0.02], gyro: [0.02, 0.1], planning: [0.1, 0.14], timing: [0.14, 0.2], vision: [0.2, 0.97], folding: [0.97, 1] }
      : { opening: [0, 0.05], gyro: [0.05, 0.6], planning: [0.6, 0.75], timing: [0.75, 1], vision: [1, 1], folding: [1, 1] };
    const [a, b] = span[stage];
    this.progF = Math.max(this.progF, a + (b - a) * Math.max(0, Math.min(1, f)));
    this.onProgress?.(this.progF, stage);
  }

  private onAnalysis(m: AnalysisOut) {
    this.lastActivity = performance.now();
    if (m.type === 'progress') {
      if (m.stage === 'telemetry') this.progress('gyro', m.f);
      else if (m.stage === 'timecal') this.progress('timing', m.f);
      else this.progress('planning', m.f);
      return;
    }
    this.inbox.push({ src: 'a', m });
    this.kick();
  }

  private onEngine(m: EngineOut) {
    this.lastActivity = performance.now();
    if (m.type === 'vision-progress') { this.progress('vision', m.total ? m.done / m.total : 0); return; }
    if (m.type === 'frame' || m.type === 'playing' || m.type === 'encoder') return;
    if ((m.type === 'opened' || m.type === 'open-error') && this.skipOpens > 0) { this.skipOpens--; return; }
    if (m.type === 'decoder') { if (m.decoder.software) { this.degraded = true; this.log(`batch lane: decoder switched to ${m.decoder.label}`); } return; }
    if (m.type === 'error') {
      // the engine's general errors are GPU loss / warp failures: the lane can't be trusted any more
      this.log(`batch lane engine error: ${m.message}`);
      if (/GPU|device|Warp/i.test(m.message)) this.fatal = m.message;
    }
    this.inbox.push({ src: 'e', m });
    this.kick();
  }

  /** Wait for the first message `pick` accepts (removed from the inbox). Throws on cancel, a fatal lane error or a stall. */
  private async take<T>(pick: (ev: Ev) => T | undefined, stallMs = this.stallMs): Promise<T> {
    this.lastActivity = performance.now();
    for (;;) {
      for (let i = 0; i < this.inbox.length; i++) {
        const r = pick(this.inbox[i]);
        if (r !== undefined) { this.inbox.splice(i, 1); return r; }
      }
      if (this.cancelled) throw new Cancelled('cancelled');
      if (this.fatal) throw new LaneError(this.fatal);
      if (performance.now() - this.lastActivity > stallMs) throw new LaneError(`no progress for ${Math.round(stallMs / 1000)} s`);
      await new Promise<void>(res => { this.wake = res; setTimeout(res, 1000); });
    }
  }

  cancel() {
    this.cancelled = true;
    this.postE({ type: 'vision-cancel' });
    this.kick();
  }

  /** End the lane: its engine, its analysis worker and spares (workers handed out with a PrepOk are not its own). */
  dispose() {
    this.cancelled = true;
    this.kick();
    this.engine.terminate();
    this.analysis.terminate();
    for (const w of this.spares.splice(0)) w.terminate();
  }

  /** Analyse one clip. Never throws: every outcome is a PrepResult. */
  async prepare(req: PrepRequest, onProgress: (fa: number, stage: PrepStage) => void): Promise<PrepResult> {
    const t0 = performance.now();
    this.inbox = [];
    this.cancelled = false;
    this.onProgress = onProgress;
    this.progF = 0;
    this.withVision = req.vision;
    this.progress('opening', 0);
    const gen = req.gen;
    const aMsg = <K extends AnalysisOut['type']>(type: K, extra?: (m: Extract<AnalysisOut, { type: K }>) => boolean) => (ev: Ev) =>
      ev.src === 'a' && ev.m.gen === gen && (ev.m.type === type || (ev.m.type === 'error')) && (ev.m.type === 'error' || !extra || extra(ev.m as Extract<AnalysisOut, { type: K }>))
        ? (ev.m as Extract<AnalysisOut, { type: K } | { type: 'error' }>) : undefined;
    let opened = false, openAnswered = false;
    try {
      this.postA({ type: 'analyze', gen, file: req.file });
      const info = await this.take(aMsg('info'));
      if (info.type === 'error') {
        const incomplete = /no moov|truncat|unexpected end|beyond the end/i.test(info.message);
        return { ok: false, kind: 'fail', reason: info.unavailable ? `couldn’t read the file (${info.message})` : incomplete ? 'the file is incomplete (it may not have finished copying)' : `couldn’t read this file (${info.message})` };
      }
      this.postE({ type: 'open', file: req.file, info: info.info });
      opened = true;
      const tm = await this.take(aMsg('telemetry'));
      if (tm.type === 'error') {
        return tm.unavailable ? { ok: false, kind: 'fail', reason: `couldn’t read the file (${tm.message})` } : { ok: false, kind: 'skip', reason: 'no gyro data' };
      }
      const tel = tm.summary;
      if (tel.eisBaked) return { ok: false, kind: 'skip', reason: 'in-camera EIS was on' };
      this.progress('gyro', 1);
      const op = await this.take(ev => (ev.src === 'e' && (ev.m.type === 'opened' || ev.m.type === 'open-error') ? ev.m : undefined));
      openAnswered = true;
      if (op.type === 'open-error') {
        const k = op.details?.kind;
        if (k === 'unsupported') return { ok: false, kind: 'skip', reason: 'can’t be decoded on this computer' };
        if (k === 'truncated') return { ok: false, kind: 'fail', reason: 'the file is incomplete (its video data is missing)' };
        return { ok: false, kind: 'lane', reason: op.message };
      }
      const src = { w: tel.width || info.info.tracks.find(t => t.kind === 'video')?.width || 0, h: tel.height || info.info.tracks.find(t => t.kind === 'video')?.height || 0 };
      const plan = async (): Promise<PlanSummary> => {
        const id = this.nextPlanId();
        const output = src.w && src.h ? req.output(src.w, src.h) : undefined;
        this.postA({ type: 'plan', gen, id, params: { ...req.params, ...(output ? { output } : {}) } });
        const pm = await this.take(aMsg('plan', m => m.id === id));
        if (pm.type === 'error') throw new PlanError(pm.message);
        const p: Plan = pm.plan;
        this.postE({ type: 'plan', plan: p, id }, [p.rowMats.buffer as ArrayBuffer]);
        await this.take(ev => (ev.src === 'e' && ev.m.type === 'plan-applied' && ev.m.id === id ? true : undefined));
        return pm.summary;
      };
      this.progress('planning', 0);
      let summary = await plan();
      // The timing self-calibration (CPU) and the vision pass (decoder + GPU) run side by side. The pass measures
      // against the current plan, so it is only kept when the calibration leaves the timing as it is (the usual
      // case); when the calibration shifts it, the pass runs again on the re-planned path — the same result as
      // running them one after the other, as the page does.
      let timecal: TimecalResult | undefined;
      const wantTimecal = req.timecal && tel.hasHighrate;
      let vid = 0;
      const startVision = () => {
        vid = ++this.visionSeq;
        this.postE({ type: 'vision', id: vid, first: req.visionRange?.[0], last: req.visionRange?.[1] });
      };
      const visionAnswer = (id: number) => this.take(ev => (ev.src === 'e' && (ev.m.type === 'vision-done' || ev.m.type === 'vision-error') && ev.m.id === id ? ev.m : undefined));
      if (wantTimecal) { this.progress('timing', 0); this.postA({ type: 'timecal', gen }); }
      if (req.vision) { this.progress('vision', 0); startVision(); }
      if (wantTimecal) {
        const r = await this.take(ev => (ev.src === 'a' && ev.m.gen === gen && ev.m.type === 'timecal' ? ev.m.result : undefined));
        timecal = r;
        this.log(`batch lane timecal ${r.status} applied=${r.applied}`);
        if (r.applied) {
          if (req.vision) {
            // the pass in flight measured against the old timing: drop it, re-plan, measure again
            const old = vid;
            this.postE({ type: 'vision-cancel' });
            await visionAnswer(old);
            this.progF = 0.14;
          }
          summary = await plan();
          if (req.vision) startVision();
        }
      }
      this.progress('timing', 1);
      const vision: PrepVision = { state: 'idle' };
      if (req.vision) {
        const vm = await visionAnswer(vid);
        if (vm.type === 'vision-error') {
          if (vm.cancelled) throw new Cancelled('cancelled');
          if (vm.unavailable) return { ok: false, kind: 'fail', reason: 'couldn’t read the file (it was moved, or iCloud removed the local copy)' };
          // a decoder / GPU failure here may be the two lanes fighting over the hardware: let the page do this clip
          return { ok: false, kind: 'lane', reason: `vision pass: ${vm.message}` };
        }
        this.progress('folding', 0);
        vision.stats = vm.stats;
        vision.seconds = vm.stats.seconds;
        this.postA({ type: 'vision', gen, meas: vm.meas, stats: vm.stats, fold: req.fold }, [vm.meas.buffer]);
        const fm = await this.take(ev => (ev.src === 'a' && ev.m.gen === gen && ev.m.type === 'vision' ? ev.m : undefined));
        vision.diag = fm.diag;
        if (fm.ok) { vision.state = 'done'; vision.seconds = (vision.seconds ?? 0) + (fm.ms ?? 0) / 1000; }
        else { vision.state = 'failed'; vision.message = `Max smoothness isn’t available for this clip (${fm.message}). Using the gyro alone.`; }
        this.log(`batch lane vision ok=${fm.ok} ${fm.message ?? ''}`);
      }
      this.progress('folding', 1);
      // this clip's analysis worker goes with the result; the lane takes another for the next clip
      const worker = this.analysis;
      worker.onmessage = null; worker.onerror = null;
      this.attach(this.spares.pop() ?? this.makeAnalysis());
      return { ok: true, gen, worker, info: info.info, tel, timecal, vision, plan: summary, opened: { frames: op.frames, fps: op.fps, duration: op.duration, decoder: op.decoder, notes: op.notes }, seconds: (performance.now() - t0) / 1000 };
    } catch (e) {
      if (e instanceof Cancelled) return { ok: false, kind: 'lane', reason: 'cancelled' };
      if (e instanceof PlanError) return { ok: false, kind: 'fail', reason: `couldn’t plan a stabilized path (${e.message})` };
      return { ok: false, kind: 'lane', reason: (e as Error).message ?? String(e) };
    } finally {
      // free the decoder, the held frame and the GPU plan of this clip (the analysis worker keeps the telemetry)
      if (opened && !openAnswered) this.skipOpens++;
      if (opened) this.postE({ type: 'close' });
      this.onProgress = null;
    }
  }
}

class PlanError extends Error {}
