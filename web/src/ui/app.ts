/**
 * Stillpoint web UI controller (main thread). Owns no heavy work: the analysis worker parses the file and builds the
 * camera plan; the engine worker owns the GPU, the preview canvases and the export pipeline.
 */
import type { AspectChoice, Mp4Info, Mp4Track, OutputGeometry, Plan, SizeChoice } from '../types';
import type { StabParams } from './contracts';
import type { AnalysisIn, AnalysisOut, DecoderInfo, EngineDebug, EngineIn, EngineOut, ErrorDetails, PlanSummary, TelemetrySummary } from '../io/protocol';
import type { RenderProgress, RenderResult } from '../io/pipeline';
import type { SinkKind } from '../io/mux';
import { getOpfsExport } from '../io/mux';
import { bitratePresets, CODEC_LABEL, type CodecOption, type OutCodec, type QualityPreset } from '../io/encode';
import { outputGeometry } from '../plan';
import { normalizeFps, SAME_RATE_TOL } from '../retime';
import { CUSTOM_FPS, CUSTOM_W, doneAudioNote, evenClamp, exportFileName, exportTiming, fpsClamp, readNumberField, slowmoLabel, uniqueName, type TimingState } from './exportopts';
import { detectCaps, verdict, type Caps } from './caps';
import { aspectLabel, fmtBytes, fmtDuration, fmtEta, fmtFps, fmtRate, fmtShutter, fmtTime } from './format';
import { fillDefaultFor, gyroHealthNotes, timingFact, visionDefaultFor } from './health';
import type { TimecalResult } from '../timecal';
import { LutError, parseCube, type CubeLut } from '../lut';
import { batchIdle, batchProgress, choosePolicy, decide, isFinished, isSkipReason, SEQUENTIAL, type ItemState, type Policy } from './batchsched';
import { PrepLane, type PrepOk } from './batchprep';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

type SizeKey = 'source' | '2.7k' | '1440p' | '1080p' | '720p' | 'custom';
type FpsKey = 'source' | '60' | '59.94' | '50' | '30' | '29.97' | '25' | '24' | '23.976' | 'custom';

/** The export choices, remembered between visits (localStorage; every access guarded). */
interface ExportPrefs {
  size: SizeKey;
  customW: number;
  aspect: AspectChoice;
  fps: FpsKey;
  customFps: number;
  timing: 'realtime' | 'slowmo';
  blur: boolean;
  quality: QualityPreset;
  codec: OutCodec;
}
const PREFS_KEY = 'stillpoint.export.v1';
const DEFAULT_PREFS: ExportPrefs = { size: 'source', customW: 1600, aspect: 'source', fps: 'source', customFps: 48, timing: 'realtime', blur: false, quality: 'high', codec: 'hevc' };
const SIZE_KEYS: SizeKey[] = ['source', '2.7k', '1440p', '1080p', '720p', 'custom'];
const ASPECT_KEYS: AspectChoice[] = ['source', '16:9', '4:3', '1:1', '4:5', '9:16'];
const FPS_KEYS: FpsKey[] = ['source', '60', '59.94', '50', '30', '29.97', '25', '24', '23.976', 'custom'];

function loadPrefs(): ExportPrefs {
  const p = { ...DEFAULT_PREFS };
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return p;
    const q = JSON.parse(raw) as Partial<ExportPrefs>;
    if (SIZE_KEYS.includes(q.size as SizeKey)) p.size = q.size!;
    if (Number.isFinite(q.customW)) p.customW = evenClamp(q.customW!);
    if (ASPECT_KEYS.includes(q.aspect as AspectChoice)) p.aspect = q.aspect!;
    if (FPS_KEYS.includes(q.fps as FpsKey)) p.fps = q.fps!;
    if (Number.isFinite(q.customFps)) p.customFps = fpsClamp(q.customFps!);
    if (q.timing === 'realtime' || q.timing === 'slowmo') p.timing = q.timing;
    if (typeof q.blur === 'boolean') p.blur = q.blur;
    if (q.quality === 'small' || q.quality === 'high' || q.quality === 'max') p.quality = q.quality;
    if (q.codec === 'hevc' || q.codec === 'avc' || q.codec === 'av1') p.codec = q.codec;
  } catch { /* storage blocked or corrupt: defaults */ }
  return p;
}
function savePrefs(p: ExportPrefs) {
  try { localStorage.setItem(PREFS_KEY, JSON.stringify(p)); } catch { /* storage blocked: not remembered */ }
}
const evenFloor = (x: number) => Math.max(2, 2 * Math.floor(x / 2));
const ASPECT_NAME: Record<AspectChoice, string> = { source: 'source', '16:9': '16:9', '4:3': '4:3', '1:1': '1:1', '4:5': '4:5', '9:16': '9:16' };

interface ClipState {
  file: File;
  info?: Mp4Info;
  video?: Mp4Track;
  audio?: Mp4Track;
  tel?: TelemetrySummary;
  telError?: string;
  frames: number;
  fps: number;
  duration: number;
  pts?: Float64Array;
  plan?: PlanSummary;
  planId: number;
  appliedPlanId: number;
  encoder?: { codec: string | null; label: string; hardware: boolean; width: number; height: number; fps: number; options?: CodecOption[] };
  /** reference output size ('WxH') the latest plan request was built for (changes with the aspect only) */
  planKey?: string;
  inP: number;
  outP: number;
  pres: number;
  /** the engine's video decoder for this clip (hardware / software, why) */
  decoder?: DecoderInfo;
  /** the clip can't be decoded on this computer (friendly reason): no preview, no export */
  decodeError?: string;
  /** engine notes about the file (e.g. incomplete copy) */
  engineNotes?: string[];
  /** timing self-calibration: requested / its result */
  timecalAsked?: boolean;
  timecal?: TimecalResult;
  /** vision second pass ("Max smoothness"): idle -> running (engine measures) -> folding (analysis) -> done | failed */
  vision: VisionState;
}

type BatchState = ItemState;
interface BatchItem {
  file: File;
  state: BatchState;
  note?: string;
  out?: string;
  /** where it was analysed: the page itself ('main') or the look-ahead lane ('prep', results held there until adopted) */
  lane?: 'main' | 'prep';
  prep?: PrepOk;
  /** analysis / export fractions */
  fa: number;
  fe: number;
  /** analysis + export start / end (s since the batch started) */
  t: { a0?: number; a1?: number; e0?: number; e1?: number };
  /** the export was retried once without the look-ahead lane */
  retried?: boolean;
}
interface Batch {
  items: BatchItem[];
  running: boolean;
  cancel: boolean;
  dir: FileSystemDirectoryHandle | null;
  names: Set<string>;
  policy: Policy;
  lane: PrepLane | null;
  /** the vision pass runs on every clip (Max smoothness on) */
  vision: boolean;
  t0: number;
  /** overall fraction already done at the start (the open clip is analysed) */
  baseF: number;
  /** total wall time of the last run (s) */
  seconds?: number;
}
type BatchDebugItem = { name: string; state: BatchState; note?: string; out?: string; f?: number; lane?: string; t?: BatchItem['t'] };

interface VisionState {
  state: 'idle' | 'running' | 'folding' | 'done' | 'failed';
  id: number;
  done?: number;
  total?: number;
  fps?: number;
  message?: string;
  stats?: import('../vision/analyze').VisionRunStats;
  diag?: import('../vision/fold').FoldDiagnostics;
  /** analysis wall time (s): engine pass + fold */
  seconds?: number;
}

/** test / debugging hook */
export interface DebugHook {
  view: string;
  caps?: Caps;
  gpu?: { webgpu: boolean; adapter: string; error?: string };
  clip?: { name: string; frames: number; fps: number; telemetry?: TelemetrySummary; plan?: PlanSummary; encoder?: ClipState['encoder']; planMs?: number; timecal?: TimecalResult };
  planReady: boolean;
  exportState: 'idle' | 'running' | 'done' | 'error';
  progress?: RenderProgress;
  result?: RenderResult;
  error?: string;
  events: string[];
  lastFrame?: { pres: number; ms: number; hasWarp: boolean };
  playStats?: { drawn: number; dropped: number; seconds: number };
  downloadUrl?: string;
  /** the decoder in use (from the engine) */
  decoder?: DecoderInfo;
  /** diagnostics attached to the last error (what "Copy details" copies, with browser facts) */
  errorDetails?: ErrorDetails;
  /** the last diagnostics text built by "Copy details" */
  lastDiagnostics?: string;
  playing?: boolean;
  /** what the export panel would produce right now */
  exportPlan?: { width?: number; height?: number; fps: number; frames: number; seconds: number; bitrate: number; audio: boolean; blur: boolean };
  /** the settings of the last export started */
  exportSettings?: import('../io/protocol').ExportSettings;
  /** the error card is the "file became unavailable" one (offers to choose the file again) */
  fileUnavailable?: boolean;
  /** times the same file was picked again and the session carried on with it */
  refiled?: number;
  /** vision second pass state of the open clip */
  vision?: VisionState;
  /** gyro health check of the open clip, and whether its repair is on */
  gyroHealth?: { status: string; nBursts: number; repair: boolean };
  /** batch queue (several clips dropped / picked at once) */
  batch?: { running: boolean; policy?: Policy; progress?: { f: number; etaS: number }; seconds?: number; items: BatchDebugItem[] } | null;
  /** colour LUT loaded / applied to exports / shown in the viewer */
  lut?: { name: string; title: string; size: number; on: boolean; preview: boolean } | null;
}

export class App {
  private analysis!: Worker;
  private engine!: Worker;
  /** ?sink=opfs|memory|fsa forces a sink; 'fsa-test' = the File System Access code path with an OPFS handle (headless tests) */
  private forcedSink = new URLSearchParams(location.search).get('sink') as SinkKind | 'fsa-test' | null;
  private wakeLock: { release(): Promise<void> } | null = null;
  private caps?: Caps;
  private clip: ClipState | null = null;
  /** clip generation (bumped per opened file) */
  private gen = 0;
  private planSeq = 0;
  private prefs: ExportPrefs = loadPrefs();
  private probeSeq = 0;
  private probeTimer = 0;
  private params: StabParams = { smoothness: 1, footprint: 0.6, horizonLock: false, fill: false };
  /** the user set the full-frame fill switch (else it follows the camera default: on for the DJI O3, as the Mac app) */
  private fillTouched = false;
  /** the user set the "Max smoothness" switch (else it follows the camera default: on for the DJI O3) */
  private visionTouched = false;
  private visionSeq = 0;
  private syncParams: (() => void) | null = null;
  private planTimer = 0;
  private seekBusy = false;
  private seekPending: number | null = null;
  private seekTimer = 0;
  private playing = false;
  private exporting = false;
  /** a custom field holds a value outside its range (while typing): show the range instead of the derived value */
  private fieldHint = { w: false, fps: false };
  private downloadUrl: string | null = null;
  private aspect = 16 / 9;
  private errorDetails: ErrorDetails | null = null;
  /** the same clip, picked again after it became unreadable, waiting for the workers to confirm it */
  private refilePending: File | null = null;
  /** the file became unavailable during an export (after picking it again, the export starts over) */
  private goneDuringExport = false;
  private uaData: Record<string, unknown> | null = null;
  /** colour LUT (.cube): loaded file, applied to exports, shown on the stabilized side of the viewer */
  private lut: CubeLut | null = null;
  private lutOn = true;
  private lutPreview = true;
  private lutError: string | null = null;
  /** batch queue: several clips picked / dropped at once, exported one after another with the same settings */
  private batch: Batch | null = null;
  /** clip generations are allocated here for both analysis workers (the page's and the batch lane's) */
  private genSeq = 0;
  private batchRenderTimer = 0;
  readonly debug: DebugHook = { view: 'boot', planReady: false, exportState: 'idle', events: [] };

  async start() {
    (window as any).__stillpoint = this.debug;
    // test hooks (headless e2e)
    (window as any).__sp_seek = (p: number) => { this.pause(); this.seek(p); };
    (window as any).__sp_params = (p: Partial<StabParams>) => { this.params = { ...this.params, ...p }; this.requestPlan(true); };
    (window as any).__sp_range = (a: number, b: number) => {
      const c = this.clip; if (!c) return;
      c.inP = Math.max(0, Math.min(c.frames - 2, a)); c.outP = Math.max(c.inP + 1, Math.min(c.frames - 1, b));
      this.renderTimeline(); this.renderExportFacts();
    };
    // test hook: the next N reads of the open clip fail with NotFoundError in both workers (Infinity = the file is gone)
    (window as any).__sp_readfault = (n: number) => {
      this.postEngine({ type: 'read-fault', failures: n });
      this.postAnalysis({ type: 'read-fault', failures: n });
    };
    window.addEventListener('beforeunload', e => { if (this.exporting || this.batch?.running) { e.preventDefault(); e.returnValue = ''; } });
    void this.loadUaData();
    this.bindLanding();
    this.bindWorkspace();
    this.startWorkers();
    this.caps = await detectCaps();
    this.debug.caps = this.caps;
    this.showCaps(this.caps);
    this.setView('landing');
  }

  private log(e: string) {
    this.debug.events.push(`${(performance.now() / 1000).toFixed(2)} ${e}`);
    if (this.debug.events.length > 400) this.debug.events.splice(0, 100);
  }

  private setView(v: 'landing' | 'work') {
    document.body.dataset.view = v;
    this.debug.view = v;
    $('landing').hidden = v !== 'landing';
    $('workspace').hidden = v !== 'work';
    $('btn-open-another').hidden = v !== 'work';
    if (v === 'work') requestAnimationFrame(() => this.resizeCanvases());
  }

  // ───────────────────────── workers ─────────────────────────

  private startWorkers() {
    this.bindAnalysis(newAnalysisWorker());
    this.engine = new Worker(new URL('../io/engine.worker.ts', import.meta.url), { type: 'module', name: 'stillpoint-engine' });
    this.engine.onmessage = e => this.onEngine(e.data as EngineOut);
    this.engine.onerror = e => this.fail('The render engine crashed: ' + (e.message || 'unknown error'));
    const before = ($('cv-before') as HTMLCanvasElement).transferControlToOffscreen();
    const after = ($('cv-after') as HTMLCanvasElement).transferControlToOffscreen();
    // test / support switches: ?sp_fault=hw-first (simulate a failing hardware decoder), ?sp_stall=3000 (watchdog ms)
    const q = new URLSearchParams(location.search);
    const debug: EngineDebug = {};
    if (q.get('sp_fault')) debug.fault = q.get('sp_fault')!;
    if (q.get('sp_stall')) debug.stallMs = Math.max(500, +q.get('sp_stall')! || 0);
    if (q.get('sp_blur') === 'frames' || q.get('sp_blur') === 'shutter') debug.blur = q.get('sp_blur') as 'frames' | 'shutter';
    this.postEngine({ type: 'init', before, after, debug }, [before, after]);
  }

  /** The page's analysis worker (the batch swaps in its look-ahead lane's worker, which holds the next clip). */
  private bindAnalysis(w: Worker) {
    this.analysis = w;
    w.onmessage = e => this.onAnalysis(e.data as AnalysisOut);
    w.onerror = e => this.fail('The analysis worker crashed: ' + (e.message || 'unknown error'));
  }

  private postEngine(m: EngineIn, transfer: Transferable[] = []) { this.engine.postMessage(m, transfer); }
  private postAnalysis(m: AnalysisIn) { this.analysis.postMessage(m); }

  private onAnalysis(m: AnalysisOut) {
    const c = this.clip;
    if (!c || m.gen !== this.gen) return; // a previous clip's late result
    switch (m.type) {
      case 'info': {
        this.log('info');
        c.info = m.info;
        c.video = m.info.tracks.find(t => t.kind === 'video' && !!t.codecString && (t.width ?? 0) >= 320) ?? m.info.tracks.find(t => t.kind === 'video');
        c.audio = m.info.tracks.find(t => t.kind === 'audio' && t.sampleCount > 0);
        if (c.video?.width && c.video.height) this.setAspect(c.video.width / c.video.height);
        this.postEngine({ type: 'open', file: c.file, info: m.info });
        this.renderFacts();
        this.status('Reading gyro…', 0);
        break;
      }
      case 'progress':
        if (m.stage === 'telemetry') { this.status('Reading gyro…', m.f); this.batchMainProgress(this.batch?.vision ? 0.1 * m.f : 0.6 * m.f); }
        else if (m.id === c.planId) { this.status('Planning the camera path…', m.f); }
        break;
      case 'telemetry':
        this.log('telemetry');
        c.tel = m.summary;
        // (a running batch keeps the settings it started with: no per-camera defaults)
        if (!this.fillTouched && !this.batch?.running) {
          ($('in-fill') as HTMLInputElement).checked = fillDefaultFor(m.summary.camera);
          this.syncParams?.();
        }
        if (!this.visionTouched && !this.batch?.running) {
          ($('in-vision') as HTMLInputElement).checked = visionDefaultFor(m.summary.camera) && !m.summary.eisBaked;
          this.syncParams?.();
        }
        this.renderVision();
        this.debug.clip = { ...this.debug.clip!, telemetry: m.summary };
        this.renderBadge();
        this.renderFacts();
        this.renderExportOptions();
        if (!c.decodeError) this.requestPlan(true);
        break;
      case 'plan': {
        if (m.id !== c.planId) return; // stale
        this.log(`plan ${m.id} ${m.ms.toFixed(0)} ms`);
        c.plan = m.summary;
        this.debug.clip = { ...this.debug.clip!, plan: m.summary, planMs: m.ms };
        this.setAspect(m.summary.outW / m.summary.outH);
        const p: Plan = m.plan;
        this.postEngine({ type: 'plan', plan: p, id: m.id }, [p.rowMats.buffer as ArrayBuffer]);
        this.setPlanState(`≈${Math.round(m.summary.hfovDeg)}° wide${this.prefs.aspect !== 'source' ? ` · ${this.prefs.aspect}` : ''}`, false);
        this.renderHorizon();
        this.renderExportOptions();
        this.probeEncoder(true);
        break;
      }
      case 'timecal': {
        c.timecal = m.result;
        this.debug.clip = { ...this.debug.clip!, timecal: m.result };
        this.log(`timecal ${m.result.status} applied=${m.result.applied} offset=${m.result.offsetMs?.toFixed(3) ?? '-'} ms`);
        this.renderFacts();
        if (m.result.applied) this.requestPlan(true); // the pass starts once that plan is applied
        else this.maybeStartVision();
        break;
      }
      case 'vision': {
        const v = c.vision;
        if (v.state !== 'folding') return;
        v.diag = m.diag;
        this.log(`vision fold ok=${m.ok} ${m.message ?? ''} ${m.diag ? JSON.stringify(m.diag) : ''}`);
        if (m.ok) {
          v.state = 'done';
          v.seconds = (v.seconds ?? 0) + (m.ms ?? 0) / 1000;
          if (this.params.vision) this.requestPlan(true);
        } else {
          v.state = 'failed';
          v.message = `Max smoothness isn’t available for this clip (${m.message}). Using the gyro alone.`;
        }
        this.renderVision();
        break;
      }
      case 'refiled': {
        const f = this.refilePending;
        if (!f) return;
        this.refilePending = null;
        this.log(`refile analysis ok=${m.ok} ${m.message ?? ''}`);
        if (!m.ok) {
          this.status(null);
          if (m.unavailable) { this.fail(`Still can’t read the file: ${m.message}`, { kind: 'file-unavailable', stage: 'refile', purpose: this.goneDuringExport ? 'export' : 'refile', pres: -1, timeS: -1, error: { name: 'FileReadError', message: m.message ?? '' } }); return; }
          this.toast(`That isn’t the same clip (${m.message}) — opening it as a new one.`);
          this.openFile(f);
          return;
        }
        c.file = f;
        if (m.info) {
          c.info = m.info;
          c.video = m.info.tracks.find(t => t.kind === 'video' && !!t.codecString && (t.width ?? 0) >= 320) ?? m.info.tracks.find(t => t.kind === 'video');
          c.audio = m.info.tracks.find(t => t.kind === 'audio' && t.sampleCount > 0);
          this.postEngine({ type: 'refile', file: f, info: m.info });
        }
        break;
      }
      case 'error':
        this.log(`analysis error ${m.stage}: ${m.message}`);
        if (m.unavailable && (m.stage === 'open' || m.stage === 'telemetry')) {
          // the file became unreadable while reading the gyro: not "no gyro data" — offer to choose it again
          this.status(null);
          this.fail(`Couldn’t read this file: ${m.message}`, { kind: 'file-unavailable', stage: `analysis-${m.stage}`, purpose: m.stage, pres: -1, timeS: -1, error: { name: 'FileReadError', message: m.message } });
        }
        else if (m.stage === 'open') {
          // DJI cameras write the file's index (moov) last: a copy that stopped early has none
          const incomplete = /no moov|truncat|unexpected end|beyond the end/i.test(m.message);
          this.fail(incomplete
            ? `This file looks incomplete — it may not have finished copying from the card, or the recording was cut off (the camera writes the file’s index at the very end). Copy the clip from the SD card again. (${m.message})`
            : `Couldn’t read this file: ${m.message}`, { stage: 'analysis-open', error: { name: 'Error', message: m.message } });
          this.status(null);
        }
        else if (m.stage === 'telemetry') {
          c.telError = m.message;
          this.renderBadge();
          this.renderFacts();
          this.status(null);
        } else if (m.id === c.planId) {
          this.setPlanState('Planning failed', false);
          this.fail(`Couldn’t plan a stabilized path: ${m.message}`);
          this.status(null);
        }
        break;
    }
  }

  private onEngine(m: EngineOut) {
    switch (m.type) {
      case 'ready':
        this.debug.gpu = m.caps;
        this.log(`engine ready webgpu=${m.caps.webgpu} ${m.caps.adapter} ${m.caps.error ?? ''}`);
        if (!m.caps.webgpu && this.caps?.webgpu) this.toast('WebGPU could not start in the render worker: ' + (m.caps.error ?? 'unknown'));
        break;
      case 'opened': {
        const c = this.clip; if (!c) return;
        const d = m.decoder;
        this.log(`opened ${m.frames} frames, decoder ${d.codec} ${d.variant} (${d.label}) sw=${d.software} fallback=${d.fallback} keyframes=${JSON.stringify(d.rap)} preflight=${d.preflight ? `${d.preflight.ms} ms ${d.preflight.tried.map(t => `${t.variant}:${t.ok ? 'ok' : 'fail'}`).join(',')}` : '-'}`);
        c.decoder = d; this.debug.decoder = d;
        c.engineNotes = m.notes;
        if (d.note) this.toast(d.software ? 'Using software video decoding for this clip (slower) — details in the clip notes.' : d.note);
        c.frames = m.frames; c.fps = m.fps; c.duration = m.duration;
        c.inP = 0; c.outP = m.frames - 1;
        if (c.video) c.pts = Float64Array.from(c.video.cts).sort();
        this.debug.clip = { ...this.debug.clip!, frames: m.frames, fps: m.fps };
        ($('btn-play') as HTMLButtonElement).disabled = false;
        this.renderTimeline();
        this.renderFacts();
        this.renderExportOptions();
        this.probeEncoder();
        break;
      }
      case 'decoder': {
        const c = this.clip; if (!c) return;
        const was = c.decoder;
        c.decoder = m.decoder; this.debug.decoder = m.decoder;
        this.log(`decoder switched ${was?.variant ?? '?'} -> ${m.decoder.variant} (${m.decoder.label})`);
        if (m.decoder.software && !was?.software) this.toast('The hardware video decoder failed — switched to software decoding (slower).');
        this.renderFacts();
        break;
      }
      case 'open-error': {
        this.status(null);
        const c = this.clip;
        if (c) {
          c.decodeError = m.message;
          clearTimeout(this.planTimer);
          ($('btn-play') as HTMLButtonElement).disabled = true;
          this.setPlanState('', false);
          this.renderFacts();
          this.updateExportButton();
        }
        this.fail(m.message, m.details ?? { stage: 'open' });
        break;
      }
      case 'frame': {
        const c = this.clip; if (!c) return;
        c.pres = m.pres;
        this.debug.lastFrame = { pres: m.pres, ms: m.ms, hasWarp: m.hasWarp };
        this.renderPlayhead();
        if (!this.playing && !this.exporting) this.seekDone();
        break;
      }
      case 'playing':
        this.playing = m.playing;
        this.debug.playing = m.playing;
        if (m.stats) { this.debug.playStats = m.stats; this.log(`play stopped: ${m.stats.drawn} drawn, ${m.stats.dropped} dropped in ${m.stats.seconds.toFixed(2)} s`); }
        $('btn-play').classList.toggle('is-playing', m.playing);
        $('btn-play').setAttribute('aria-label', m.playing ? 'Pause preview' : 'Play preview');
        break;
      case 'plan-applied': {
        const c = this.clip; if (!c) return;
        if (m.id > c.planId) return;
        c.appliedPlanId = Math.max(c.appliedPlanId, m.id);
        if (m.id === c.planId) { this.debug.planReady = true; this.status(null); $('viewer').classList.remove('no-split'); this.renderHorizon(); }
        this.renderExportOptions();
        // once the first path is on screen: check the clip's picture <-> gyro timing in the background (?sp_timecal=off)
        if (!c.timecalAsked && c.tel && !c.tel.eisBaked && c.tel.hasHighrate && new URLSearchParams(location.search).get('sp_timecal') !== 'off') {
          c.timecalAsked = true;
          this.postAnalysis({ type: 'timecal', gen: this.gen });
        }
        this.maybeStartVision();
        break;
      }
      case 'vision-progress': {
        const c = this.clip; if (!c || m.id !== c.vision.id || c.vision.state !== 'running') return;
        c.vision.done = m.done; c.vision.total = m.total; c.vision.fps = m.fps;
        this.renderVision();
        this.batchMainProgress(0.2 + 0.77 * (m.total ? m.done / m.total : 0));
        break;
      }
      case 'vision-done': {
        const c = this.clip; if (!c || m.id !== c.vision.id || c.vision.state !== 'running') return;
        c.vision.state = 'folding';
        c.vision.stats = m.stats;
        c.vision.seconds = m.stats.seconds;
        this.log(`vision pass ${JSON.stringify(m.stats)}`);
        let fold: Record<string, number> | undefined;
        try { const f = new URLSearchParams(location.search).get('sp_vision_fold'); if (f) fold = JSON.parse(f); } catch { /* ignore */ }
        this.analysis.postMessage({ type: 'vision', gen: this.gen, meas: m.meas, stats: m.stats, fold } satisfies AnalysisIn, [m.meas.buffer]);
        this.renderVision();
        break;
      }
      case 'vision-error': {
        const c = this.clip; if (!c || m.id !== c.vision.id || c.vision.state !== 'running') return;
        this.log(`vision error cancelled=${m.cancelled} ${m.message}`);
        if (m.cancelled) { c.vision.state = 'idle'; }
        else {
          c.vision.state = 'failed';
          c.vision.message = m.unavailable ? 'Max smoothness stopped: the video file could not be read. Using the gyro alone.'
            : `Max smoothness couldn’t analyse this clip (${m.message}). Using the gyro alone.`;
        }
        this.renderVision();
        this.updateExportButton();
        break;
      }
      case 'encoder': {
        const c = this.clip; if (!c) return;
        if (m.id !== this.probeSeq) return; // an older probe (settings changed since)
        c.encoder = m;
        this.log(`encoder ${m.width}x${m.height}@${m.fps.toFixed(3)} -> ${m.codec ?? 'none'} (${m.options.filter(o => o.supported).map(o => o.codec + (o.hardware ? '/hw' : '/sw')).join(',')})`);
        this.renderExportOptions();
        this.debug.clip = { ...this.debug.clip!, encoder: m };
        this.renderExportFacts();
        this.updateExportButton();
        break;
      }
      case 'export-progress':
        this.debug.progress = m.p;
        this.renderProgress(m.p);
        if (this.batch?.running) {
          const it = this.batch.items.find(i => i.state === 'exporting' && i.file === this.clip?.file);
          if (it) { it.fe = m.p.total ? m.p.done / m.p.total : 0; this.renderBatchSoon(); }
        }
        break;
      case 'export-done':
        this.log(`export done ${m.result.frames} frames ${m.result.fps.toFixed(1)} fps`);
        void this.exportDone(m.result);
        break;
      case 'export-error':
        this.log(`export error: ${m.message}`);
        if (!m.cancelled && m.details?.kind === 'file-unavailable') this.goneDuringExport = true;
        this.exporting = false;
        this.releaseWakeLock();
        document.title = 'Stillpoint — stabilize DJI footage in your browser';
        this.debug.exportState = m.cancelled ? 'idle' : 'error';
        if (!m.cancelled) this.fail(m.message, m.details ?? { stage: 'export' });
        else { this.showCard('export'); this.toast('Export cancelled.'); }
        this.lockControls(false);
        this.updateExportButton();
        break;
      case 'refiled': {
        if (!this.clip) return;
        this.log(`refiled ok=${m.ok}`);
        this.status(null);
        this.debug.refiled = (this.debug.refiled ?? 0) + 1;
        this.debug.error = undefined; this.debug.errorDetails = undefined; this.errorDetails = null; this.debug.fileUnavailable = false;
        if (this.debug.exportState === 'error') this.debug.exportState = 'idle';
        this.showCard('export');
        this.updateExportButton();
        this.toast(this.goneDuringExport ? 'Found it — press Stabilize to export again (it starts over from the beginning).' : 'Found it — carrying on where you left off.');
        this.goneDuringExport = false;
        break;
      }
      case 'error':
        this.log(`engine error: ${m.message}`);
        this.seekDone();
        // decode failures come with diagnostics: show them in the error card (with "Copy details"), not a toast
        if (m.details && !this.exporting) this.fail(m.message, m.details);
        else this.toast(m.message);
        break;
    }
  }

  // ───────────────────────── landing ─────────────────────────

  private showCaps(c: Caps) {
    const set = (k: string, v: 'yes' | 'no' | 'partial', label?: string) => {
      const el = document.querySelector<HTMLElement>(`.cap[data-cap="${k}"]`)!;
      el.dataset.ok = v;
      if (label) el.querySelector('span')!.textContent = label;
    };
    set('gpu', c.webgpu ? 'yes' : 'no');
    set('hevc', c.decodeHevc10 ? 'yes' : c.decodeH264 ? 'partial' : 'no', c.decodeHevc10 ? 'HEVC 10-bit decode' : c.decodeH264 ? 'H.264 decode only' : 'No video decoder');
    set('enc', c.encodeHevc ? 'yes' : c.encodeH264 ? 'yes' : c.encodeAny ? 'partial' : 'no', c.encodeHevc ? 'HEVC encode' : c.encodeH264 ? 'H.264 encode' : c.encodeAny ? 'Software encode' : 'No encoder');
    set('save', c.saveToDisk ? 'yes' : c.opfs ? 'partial' : 'partial', c.saveToDisk ? 'Streams to disk' : 'Downloads when done');
    const v = verdict(c);
    const box = $('unsupported');
    if (!v.ok || v.partial) {
      box.hidden = false;
      box.classList.toggle('is-warn', v.ok);
      $('unsupported-title').textContent = v.title;
      $('unsupported-body').innerHTML = v.body;
    }
    if (!v.ok) {
      $('drop').setAttribute('aria-disabled', 'true');
      ($('file-input') as HTMLInputElement).disabled = true;
      $('drop').style.opacity = '0.55';
    }
  }

  private bindLanding() {
    const input = $('file-input') as HTMLInputElement;
    input.addEventListener('change', () => { const fs = Array.from(input.files ?? []); input.value = ''; this.openFiles(fs); });
    // drag & drop anywhere
    let depth = 0;
    const veil = $('drag-veil');
    const hasFiles = (e: DragEvent) => !!e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files');
    window.addEventListener('dragenter', e => { if (!hasFiles(e)) return; e.preventDefault(); depth++; document.body.classList.add('dragging'); if (this.debug.view === 'work') veil.hidden = false; });
    window.addEventListener('dragover', e => { if (!hasFiles(e)) return; e.preventDefault(); e.dataTransfer!.dropEffect = this.exporting ? 'none' : 'copy'; });
    window.addEventListener('dragleave', e => { if (!hasFiles(e)) return; depth = Math.max(0, depth - 1); if (!depth) { document.body.classList.remove('dragging'); veil.hidden = true; } });
    window.addEventListener('drop', e => {
      if (!hasFiles(e)) return;
      e.preventDefault(); depth = 0; document.body.classList.remove('dragging'); veil.hidden = true;
      $('field-lut').classList.remove('is-over');
      const all = Array.from(e.dataTransfer!.files);
      // a .cube dropped anywhere (the Colour row lights up as a target) loads it as the LUT
      const cubes = all.filter(f => /\.cube$/i.test(f.name));
      if (cubes.length) {
        if (!this.clip) { this.toast('Open a clip first, then drop the .cube on Colour.'); return; }
        if (this.locked()) { this.toast('Finish or cancel the current export first.'); return; }
        void this.loadLutFile(cubes[0]);
        if (all.length === cubes.length) return;
      }
      if (this.exporting) { this.toast('Finish or cancel the current export first.'); return; }
      if (this.caps && !verdict(this.caps).ok) return;
      const vids = all.filter(f => !/\.cube$/i.test(f.name));
      if (vids.length) this.openFiles(vids);
    });
    const lutField = $('field-lut');
    // over the Colour row: drop the blur veil so the row is visible, and light it up
    lutField.addEventListener('dragover', e => { if (!hasFiles(e)) return; lutField.classList.add('is-over'); veil.hidden = true; });
    lutField.addEventListener('dragleave', e => {
      if (lutField.contains(e.relatedTarget as Node)) return;
      lutField.classList.remove('is-over');
      if (depth && this.debug.view === 'work') veil.hidden = false;
    });
    const another = () => { if (this.exporting) { this.toast('Finish or cancel the current export first.'); return; } input.click(); };
    $('btn-open-another').addEventListener('click', another);
    $('btn-another').addEventListener('click', another);
  }

  // ───────────────────────── open a clip ─────────────────────────

  /** One file: open it. Several: a batch queue (the first opens to set up on), exported in turn with "Stabilize all". */
  openFiles(files: File[]) {
    const vids = files.filter(f => /\.(mp4|mov|m4v)$/i.test(f.name) || /^video\//.test(f.type));
    if (files.length && !vids.length) { this.toast(`“${files[0].name}” doesn’t look like a video file.`); return; }
    if (this.batch?.running) { this.toast('A batch is running — stop it first.'); return; }
    if (vids.length <= 1) { if (vids[0]) { this.setBatch(null); this.openFile(vids[0]); } return; }
    vids.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    this.setBatch(vids);
    this.openFile(vids[0]);
  }

  openFile(file: File) {
    if (!/\.(mp4|mov|m4v)$/i.test(file.name) && !/^video\//.test(file.type)) {
      this.toast(`“${file.name}” doesn’t look like a video file.`);
      return;
    }
    this.log(`open ${file.name} ${file.size}`);
    this.resetClip(file);
    this.gen = ++this.genSeq;
    this.postAnalysis({ type: 'analyze', gen: this.gen, file });
    this.renderBatch();
  }

  /** A fresh clip state + UI for `file` (opening it, or adopting it from the batch's look-ahead lane). */
  private resetClip(file: File) {
    this.clip = { file, frames: 0, fps: 0, duration: 0, planId: 0, appliedPlanId: -1, inP: 0, outP: 0, pres: 0, vision: { state: 'idle', id: 0 } };
    this.debug.clip = { name: file.name, frames: 0, fps: 0 };
    this.debug.planReady = false;
    this.debug.exportState = 'idle';
    this.debug.result = undefined; this.debug.error = undefined; this.debug.progress = undefined;
    this.debug.decoder = undefined; this.debug.errorDetails = undefined; this.errorDetails = null;
    this.debug.fileUnavailable = false; this.refilePending = null; this.goneDuringExport = false;
    this.playing = false;
    $('clip-name').textContent = file.name;
    $('clip-meta').innerHTML = '';
    $('facts').innerHTML = '';
    $('warnings').innerHTML = '';
    $('card-notes').hidden = true;
    $('export-facts').innerHTML = '';
    $('viewer').classList.add('no-split');
    ($('btn-play') as HTMLButtonElement).disabled = true;
    this.setPlanState('', false);
    this.renderBadge();
    this.showCard('export');
    this.renderExportOptions();
    this.updateExportButton();
    this.setView('work');
    this.status('Opening…', 0);
  }

  private requestPlan(immediate = false) {
    const c = this.clip;
    if (!c || !c.tel || c.decodeError) return;
    clearTimeout(this.planTimer);
    if (c.tel.eisBaked) { this.setPlanState('Not available for this clip', false); this.status(null); return; }
    const go = () => {
      c.planId = ++this.planSeq; // globally increasing, so a stale reply from an older clip can never match
      this.debug.planReady = false;
      const output = this.planOutput();
      const replan = !!c.planKey && c.planKey !== this.planKeyOf(output);
      c.planKey = this.planKeyOf(output);
      this.setPlanState(replan ? `Re-planning for ${this.aspectText()}…` : 'Planning…', true);
      this.updateExportButton();
      this.renderExportOptions();
      this.postAnalysis({ type: 'plan', gen: this.gen, id: c.planId, params: { ...this.params, ...(output ? { output } : {}) } });
    };
    if (immediate) go(); else this.planTimer = window.setTimeout(go, 220);
  }

  // ───────────────────────── workspace UI ─────────────────────────

  private bindWorkspace() {
    // split slider: drag anywhere on the picture
    const viewer = $('viewer');
    const split = $('split');
    const setSplit = (f: number) => {
      f = Math.max(0, Math.min(1, f));
      viewer.style.setProperty('--split', `${(f * 100).toFixed(2)}%`);
      split.setAttribute('aria-valuenow', String(Math.round(f * 100)));
    };
    let dragging = false;
    viewer.addEventListener('pointerdown', e => {
      if (viewer.classList.contains('no-split')) return;
      dragging = true; split.classList.add('is-drag'); viewer.setPointerCapture(e.pointerId);
      const r = viewer.getBoundingClientRect(); setSplit((e.clientX - r.left) / r.width);
    });
    viewer.addEventListener('pointermove', e => { if (!dragging) return; const r = viewer.getBoundingClientRect(); setSplit((e.clientX - r.left) / r.width); });
    const end = () => { dragging = false; split.classList.remove('is-drag'); };
    viewer.addEventListener('pointerup', end); viewer.addEventListener('pointercancel', end);
    split.addEventListener('keydown', e => {
      const cur = parseFloat(viewer.style.getPropertyValue('--split')) / 100 || 0.5;
      if (e.key === 'ArrowLeft') { setSplit(cur - 0.05); e.preventDefault(); e.stopPropagation(); }
      if (e.key === 'ArrowRight') { setSplit(cur + 0.05); e.preventDefault(); e.stopPropagation(); }
    });
    new ResizeObserver(() => this.resizeCanvases()).observe(viewer);

    // timeline
    const tl = $('timeline');
    let mode: 'seek' | 'in' | 'out' | null = null;
    const presAt = (x: number) => {
      const c = this.clip; if (!c || c.frames < 1) return 0;
      const r = tl.getBoundingClientRect();
      return Math.round(Math.max(0, Math.min(1, (x - r.left) / r.width)) * (c.frames - 1));
    };
    tl.addEventListener('pointerdown', e => {
      const c = this.clip; if (!c || !c.frames) return;
      const t = e.target as HTMLElement;
      if (this.exporting && !t.classList.contains('tl-handle')) return;
      mode = t.id === 'tl-in' ? 'in' : t.id === 'tl-out' ? 'out' : 'seek';
      if (this.exporting && mode !== 'seek') { mode = null; return; }
      tl.setPointerCapture(e.pointerId);
      if (mode === 'seek') { this.pause(); this.seek(presAt(e.clientX)); }
    });
    tl.addEventListener('pointermove', e => {
      const c = this.clip; if (!mode || !c) return;
      const p = presAt(e.clientX);
      if (mode === 'seek') this.seek(p);
      else if (mode === 'in') { c.inP = Math.min(p, c.outP - 1); this.renderTimeline(); this.renderExportFacts(); this.seek(c.inP); }
      else { c.outP = Math.max(p, c.inP + 1); this.renderTimeline(); this.renderExportFacts(); this.seek(c.outP); }
    });
    const tlEnd = () => { mode = null; };
    tl.addEventListener('pointerup', tlEnd); tl.addEventListener('pointercancel', tlEnd);

    // transport
    $('btn-play').addEventListener('click', () => this.togglePlay());
    window.addEventListener('keydown', e => {
      if (this.debug.view !== 'work' || !this.clip) return;
      const tag = (e.target as HTMLElement).tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if ((tag === 'BUTTON' || tag === 'A' || tag === 'SUMMARY') && (e.key === ' ' || e.key === 'Enter')) return; // let the control act
      const c = this.clip;
      if (e.key === ' ') { e.preventDefault(); this.togglePlay(); }
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault(); this.pause();
        const step = e.shiftKey ? Math.round(c.fps || 30) : 1;
        this.seek(c.pres + (e.key === 'ArrowLeft' ? -step : step));
      } else if ((e.key === 'i' || e.key === 'I') && !this.exporting) { c.inP = Math.min(c.pres, c.outP - 1); this.renderTimeline(); this.renderExportFacts(); }
      else if ((e.key === 'o' || e.key === 'O') && !this.exporting) { c.outP = Math.max(c.pres, c.inP + 1); this.renderTimeline(); this.renderExportFacts(); }
    });

    // stabilization controls
    const smooth = $('in-smooth') as HTMLInputElement, fov = $('in-fov') as HTMLInputElement, hz = $('in-horizon') as HTMLInputElement;
    const fillEl = $('in-fill') as HTMLInputElement, visEl = $('in-vision') as HTMLInputElement;
    const hs = $('in-hstrength') as HTMLInputElement, hl = $('in-hlimit') as HTMLInputElement;
    const repairEl = $('in-repair') as HTMLInputElement;
    const fill = (el: HTMLInputElement) => el.style.setProperty('--fill', `${((+el.value - +el.min) / (+el.max - +el.min)) * 100}%`);
    const sync = () => {
      this.params = { smoothness: +smooth.value, footprint: +fov.value, horizonLock: hz.checked, horizonStrength: +hs.value,
        rollLimitDeg: +hl.value, fill: fillEl.checked, vision: visEl.checked, gyroRepair: repairEl.checked };
      $('out-smooth').textContent = (+smooth.value).toFixed(2);
      $('out-fov').textContent = `${Math.round(+fov.value * 100)}% of sensor`;
      $('out-hstrength').textContent = `${Math.round(+hs.value * 100)}%`;
      $('out-hlimit').textContent = +hl.value === 0 ? '0° · fully level' : `±${hl.value}° kept`;
      $('horizon-controls').hidden = !hz.checked;
      fill(smooth); fill(fov); fill(hs); fill(hl);
      this.renderHorizon();
    };
    sync();
    for (const el of [smooth, fov, hs, hl]) el.addEventListener('input', () => { sync(); this.requestPlan(); });
    hz.addEventListener('change', () => { sync(); this.requestPlan(true); });
    fillEl.addEventListener('change', () => { this.fillTouched = true; sync(); this.requestPlan(true); });
    repairEl.addEventListener('change', () => {
      sync();
      // a vision pass measured against the other attitude no longer applies: run it again on the new plan
      const v = this.clip?.vision;
      if (v && v.state === 'running') this.postEngine({ type: 'vision-cancel' });
      if (v && v.state !== 'idle' && this.clip) this.clip.vision = { state: 'idle', id: v.id };
      this.renderVision();
      this.renderFacts();
      this.requestPlan(true);
    });
    visEl.addEventListener('change', () => { this.visionTouched = true; sync(); this.visionToggled(); });
    this.syncParams = sync;

    this.bindExportOptions();
    this.bindLut();
    $('btn-batch-run').addEventListener('click', () => void this.runBatch());
    $('btn-batch-cancel').addEventListener('click', () => this.cancelBatch());
    $('btn-batch-clear').addEventListener('click', () => { if (!this.batch?.running) this.setBatch(null); });
    $('batch-list').addEventListener('click', e => {
      const li = (e.target as HTMLElement).closest<HTMLElement>('li[data-i]');
      const b = this.batch;
      if (!li || !b || b.running || this.exporting) return;
      if ((e.target as HTMLElement).closest('.batch-remove')) { this.removeFromBatch(+li.dataset.i!); return; }
      const it = b.items[+li.dataset.i!];
      if (it && it.file !== this.clip?.file) this.openFile(it.file);
    });

    $('btn-export').addEventListener('click', () => void this.startExport());
    $('btn-cancel').addEventListener('click', () => this.postEngine({ type: 'cancel' }));
    $('btn-again').addEventListener('click', () => { this.showCard('export'); this.updateExportButton(); });
    $('btn-error-ok').addEventListener('click', () => { this.showCard('export'); this.updateExportButton(); });
  }

  private resizeCanvases() {
    const v = $('viewer');
    if (!v.clientWidth) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.min(2560, Math.round(v.clientWidth * dpr));
    const h = Math.round(w / this.aspect);
    this.postEngine({ type: 'resize', w, h });
  }

  private setAspect(a: number) {
    if (!Number.isFinite(a) || a <= 0 || Math.abs(a - this.aspect) < 1e-3) return;
    this.aspect = a;
    $('viewer').style.setProperty('--ar', String(a));
    $('viewer').classList.toggle('is-tall', a < 0.9);
    this.resizeCanvases();
  }

  // ───────────────────────── vision second pass ("Max smoothness") ─────────────────────────

  private visionBusy(): boolean {
    const v = this.clip?.vision;
    return !!v && !!this.params.vision && (v.state === 'running' || v.state === 'folding');
  }

  /** Start the pass when it is wanted and the clip is ready: telemetry + a gyro plan on screen + timing settled. */
  private maybeStartVision() {
    const c = this.clip;
    if (!c || !this.params.vision || c.vision.state !== 'idle' || this.exporting) return;
    // the latest requested plan must be on the engine (its camera rows are what the pass measures against)
    if (!c.tel || c.tel.eisBaked || c.telError || c.decodeError || !c.decoder || c.appliedPlanId < 1 || c.appliedPlanId !== c.planId) return;
    if (new URLSearchParams(location.search).get('sp_vision') === 'off') return;
    // the timing self-calibration first (it changes the camera rows the pass measures against)
    if (c.timecalAsked && !c.timecal) return;
    const q = new URLSearchParams(location.search);
    const rng = q.get('sp_vision_range');
    let first: number | undefined, last: number | undefined;
    if (rng) { const [a, b] = rng.split(':').map(Number); if (Number.isFinite(a) && Number.isFinite(b)) { first = a; last = b; } }
    c.vision = { state: 'running', id: ++this.visionSeq, done: 0, total: c.frames };
    this.log(`vision start ${c.vision.id}${rng ? ' range ' + rng : ''}`);
    this.postEngine({ type: 'vision', id: c.vision.id, first, last });
    this.renderVision();
    this.updateExportButton();
  }

  private visionToggled() {
    const c = this.clip;
    if (!c) return;
    if (this.params.vision) {
      if (c.vision.state === 'failed') c.vision = { state: 'idle', id: c.vision.id };
      if (c.vision.state === 'done') this.requestPlan(true);
      else this.maybeStartVision();
    } else {
      if (c.vision.state === 'running') this.postEngine({ type: 'vision-cancel' });
      if (c.vision.state === 'done') this.requestPlan(true);
    }
    this.renderVision();
    this.updateExportButton();
  }

  private renderVision() {
    const c = this.clip;
    const v = c?.vision;
    this.debug.vision = v ? { ...v } : undefined;
    const sub = $('vision-sub'), note = $('mode-note');
    const on = !!this.params.vision;
    let subText = 'A second pass reads the picture once and removes the last micro-jitter the gyro leaves';
    let noteHtml = '<strong>Gyro-precise mode.</strong> Steered by the camera’s gyro alone.';
    if (v && on) {
      if (v.state === 'running') {
        const f = v.total ? (v.done ?? 0) / v.total : 0;
        subText = `Measuring the picture… ${Math.round(f * 100)}%${v.fps ? ` · ${Math.round(v.fps)} frames/s` : ''}`;
        this.status(`Max smoothness: measuring motion… ${Math.round(f * 100)}% (preview paused)`, f);
      } else if (v.state === 'folding') {
        subText = 'Folding the measurement into the camera path…';
        this.status('Max smoothness: refining the camera path…', 1);
      } else if (v.state === 'done') {
        subText = `Second pass done${v.seconds ? ` in ${v.seconds < 90 ? Math.round(v.seconds) + ' s' : (v.seconds / 60).toFixed(1) + ' min'}` : ''}`;
        noteHtml = '<strong>Max smoothness.</strong> Gyro path refined by a vision pass over the whole clip.';
      } else if (v.state === 'failed') {
        subText = 'Not available for this clip — using the gyro alone';
        noteHtml = `<strong>Gyro-precise mode.</strong> ${esc(v.message ?? '')}`;
      }
    }
    if (v && (v.state !== 'running' && v.state !== 'folding') && $('viewer-status-text').textContent?.startsWith('Max smoothness')) this.status(null);
    sub.textContent = subText;
    note.innerHTML = noteHtml;
  }

  /** "Repair gyro bursts": shown only when the gyro health check found false bursts in this clip. */
  private renderRepair() {
    const gh = this.clip?.tel?.gyroHealth;
    $('row-repair').hidden = !gh?.nBursts;
    if (gh?.nBursts) $('repair-sub').textContent = `${gh.nBursts} false rotation burst${gh.nBursts > 1 ? 's' : ''} found (${gh.falseRotationDegTotal.toFixed(1)}° in total) — a known O4 Pro gyro fault`;
    this.debug.gyroHealth = gh ? { status: gh.status, nBursts: gh.nBursts, repair: !!this.params.gyroRepair } : undefined;
  }

  /** Level horizon: the per-camera caveat (O4 Pro) and what the lock did on the current plan. */
  private renderHorizon() {
    const c = this.clip;
    const on = !!this.params.horizonLock;
    const note = $('horizon-note');
    const cam = c?.tel?.camera ?? '';
    const noGravity = !!c?.tel && c.tel.gravity === false;
    let text = '', warn = false;
    // engine knowledge (app_bridge CAMERA_OPTION_NOTES): the O4 Pro's gravity estimate is off in turns
    if (/O4 Pro|O4 Air Unit|O4 Lite/.test(cam)) { text = 'Not reliable on the O4 Pro yet: its gravity estimate is 6–10° off in turns.'; warn = true; }
    if (noGravity) { text = 'This clip has no gravity data, so the horizon can’t be levelled.'; warn = true; }
    const h = c?.plan?.horizon;
    let sub = 'Hold the horizon flat through rolls';
    if (on && h && !this.replanning()) {
      const parts = [`level on ${Math.round(h.fracAvailable * 100)}% of the clip`];
      if (h.fracFullLevel !== null && h.fracFullLevel < 0.95) parts.push(`fully levelled on ${Math.round(h.fracFullLevel * 100)}% (the crop limits the rest)`);
      sub = parts.join(' · ');
      sub = sub[0].toUpperCase() + sub.slice(1);
    }
    $('horizon-sub').textContent = sub;
    note.hidden = !on || !text;
    note.textContent = text;
    note.classList.toggle('is-warn', warn);
  }

  private status(text: string | null, f?: number) {
    const el = $('viewer-status');
    if (text === null) { el.hidden = true; return; }
    el.hidden = false;
    $('viewer-status-text').textContent = text;
    ($('viewer-status-bar') as HTMLElement).style.width = `${Math.round(Math.max(0, Math.min(1, f ?? 0)) * 100)}%`;
  }

  private setPlanState(text: string, busy: boolean) {
    const el = $('plan-state');
    el.textContent = text;
    el.classList.toggle('is-busy', busy);
  }

  private toast(msg: string) {
    const t = $('toast');
    t.textContent = msg;
    t.hidden = false;
    clearTimeout((t as any)._timer);
    (t as any)._timer = setTimeout(() => (t.hidden = true), 4200);
  }

  private fail(msg: string, details?: ErrorDetails) {
    this.debug.error = msg;
    this.errorDetails = details ?? null;
    this.debug.errorDetails = details;
    const gone = details?.kind === 'file-unavailable';
    this.debug.fileUnavailable = gone;
    if (gone && details?.purpose === 'export') this.goneDuringExport = true;
    this.log('fail: ' + msg);
    if (this.debug.view !== 'work') { this.toast(msg); return; }
    this.ensureErrorExtras();
    const card = $('card-error');
    card.classList.toggle('is-file-gone', gone);
    card.querySelector<HTMLElement>('.card-label')!.textContent = gone ? 'The video file isn’t available' : 'Something went wrong';
    $('error-text').textContent = gone ? this.fileGoneText(details!) : msg;
    ($('btn-error-repick') as HTMLButtonElement).hidden = !gone;
    const copy = $('btn-error-copy') as HTMLButtonElement;
    copy.hidden = !details;
    copy.textContent = 'Copy details';
    $('error-details-pre').hidden = true;
    this.showCard('error');
  }

  /** The friendly explanation when the clip could no longer be read (it is not a decoder problem). */
  private fileGoneText(d: ErrorDetails): string {
    const name = this.clip?.file.name ?? 'the clip';
    const t = typeof d.timeS === 'number' && d.timeS >= 0 ? ` (at ${fmtTime(d.timeS)})` : '';
    const after = this.goneDuringExport || d.purpose === 'export'
      ? 'The export will start again from the beginning.'
      : 'Your settings and place in the clip are kept.';
    return `Stillpoint lost access to “${name}” while reading it${t}. The file was moved or renamed, is still copying, its SD card was disconnected, or iCloud removed the local copy to save space. `
      + `Keep the clip somewhere local, like your Movies folder, then choose it again. ${after}`;
  }

  /** The same clip picked again after it became unreadable: carry on with it (or open it afresh if it differs). */
  repick(file: File) {
    const c = this.clip;
    this.log(`repick ${file.name} ${file.size}`);
    if (!c) { this.openFile(file); return; }
    if (file.name !== c.file.name || file.size !== c.file.size) {
      this.toast(`“${file.name}” isn’t the same file as “${c.file.name}” (${file.name !== c.file.name ? 'different name' : 'different size'}) — opening it as a new clip.`);
      this.openFile(file);
      return;
    }
    // never got as far as a decoder + gyro: open it again from scratch (the stabilization settings stay)
    if (!c.info || !c.frames || !c.tel || c.decodeError) { this.openFile(file); return; }
    this.refilePending = file;
    this.status('Checking the file…', 0);
    this.postAnalysis({ type: 'refile', gen: this.gen, file });
  }

  /** "Copy details" + a fallback text box in the error card (built here so the page markup stays unchanged). */
  private ensureErrorExtras() {
    if (document.getElementById('btn-error-copy')) return;
    const card = $('card-error');
    const ok = $('btn-error-ok');
    const row = document.createElement('div');
    row.className = 'error-actions';
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.id = 'btn-error-copy';
    copy.className = 'btn btn-ghost';
    copy.textContent = 'Copy details';
    copy.title = 'Copies technical details (browser, graphics card, clip format, the decoder’s error) to send to whoever helps you';
    copy.hidden = true;
    // "Choose the file again": shown when the clip became unreadable (moved / card removed / iCloud evicted it)
    const repick = document.createElement('button');
    repick.type = 'button';
    repick.id = 'btn-error-repick';
    repick.className = 'btn btn-primary btn-block';
    repick.textContent = 'Choose the file again';
    repick.hidden = true;
    const input = document.createElement('input');
    input.type = 'file';
    input.id = 'file-repick';
    input.accept = ($('file-input') as HTMLInputElement).accept;
    input.hidden = true;
    input.addEventListener('change', () => { const f = input.files?.[0]; input.value = ''; if (f) this.repick(f); });
    repick.addEventListener('click', () => input.click());
    ok.replaceWith(row);
    ok.classList.remove('btn-block');
    row.append(copy, ok);
    row.before(repick, input);
    const pre = document.createElement('pre');
    pre.id = 'error-details-pre';
    pre.className = 'error-details';
    pre.hidden = true;
    pre.tabIndex = 0;
    card.append(pre);
    copy.addEventListener('click', () => void this.copyDetails(copy));
  }

  private async loadUaData() {
    try {
      const ud = (navigator as any).userAgentData;
      if (!ud) return;
      this.uaData = { brands: ud.brands, mobile: ud.mobile, platform: ud.platform };
      const hi = await ud.getHighEntropyValues?.(['platformVersion', 'architecture', 'bitness', 'model', 'fullVersionList']);
      if (hi) this.uaData = { ...this.uaData, ...hi };
    } catch { /* optional */ }
  }

  /** Everything someone helping remotely needs to know about a failure, as pretty JSON. */
  diagnostics(): string {
    const c = this.clip;
    const nav = navigator as any;
    const v = c?.video;
    const out = {
      app: 'Stillpoint web',
      page: location.origin + location.pathname,
      time: new Date().toISOString(),
      browser: {
        userAgent: navigator.userAgent, uaData: this.uaData ?? undefined, platform: navigator.platform, language: navigator.language,
        cores: navigator.hardwareConcurrency, memoryGB: nav.deviceMemory, screen: `${screen.width}×${screen.height} @${window.devicePixelRatio}x`,
      },
      gpu: this.debug.gpu,
      caps: this.caps,
      clip: c ? {
        name: c.file.name, bytes: c.file.size, codec: v?.codecString, width: v?.width, height: v?.height, frames: c.frames, fps: c.fps,
        duration: c.duration, camera: c.tel?.camera, colr: v?.colr, samples: v?.sampleCount,
      } : undefined,
      decoder: c?.decoder,
      error: { message: this.debug.error, details: this.errorDetails ?? undefined },
      events: this.debug.events.slice(-30),
    };
    return JSON.stringify(out, (_k, val) => (val instanceof Float64Array || val instanceof Uint8Array || val instanceof Uint32Array ? `[${val.length} values]` : val), 2);
  }

  private async copyDetails(btn: HTMLButtonElement) {
    const text = this.diagnostics();
    this.debug.lastDiagnostics = text;
    let ok = false;
    try { await navigator.clipboard.writeText(text); ok = true; } catch { /* fall back below */ }
    if (!ok) {
      const ta = document.createElement('textarea');
      ta.value = text; ta.readOnly = true;
      ta.style.position = 'fixed'; ta.style.opacity = '0'; ta.style.pointerEvents = 'none';
      document.body.append(ta);
      ta.select();
      try { ok = document.execCommand('copy'); } catch { ok = false; }
      ta.remove();
    }
    const pre = $('error-details-pre');
    if (!ok) {
      pre.textContent = text;
      pre.hidden = false;
      const r = document.createRange(); r.selectNodeContents(pre);
      const sel = window.getSelection(); sel?.removeAllRanges(); sel?.addRange(r);
    }
    btn.textContent = ok ? 'Copied — paste it in a message' : 'Select the text below and copy it';
    this.log(`copy details ${ok ? 'ok' : 'fallback'} (${text.length} chars)`);
    setTimeout(() => { btn.textContent = 'Copy details'; }, 3000);
  }

  private showCard(which: 'export' | 'progress' | 'done' | 'error') {
    $('card-export').hidden = which !== 'export';
    $('card-progress').hidden = which !== 'progress';
    $('card-done').hidden = which !== 'done';
    $('card-error').hidden = which !== 'error';
  }

  private renderBadge() {
    const b = $('gyro-badge');
    const c = this.clip;
    let level = 'pending', text = 'Reading gyro…';
    if (c?.telError) { level = 'bad'; text = 'No gyro data found'; }
    else if (c?.tel) {
      const t = c.tel;
      if (t.eisBaked) { level = 'bad'; text = 'In-camera EIS on — not supported'; }
      else if (t.hasHighrate && t.imuRate > 0) { level = 'good'; text = `${fmtRate(t.imuRate)} gyro`; }
      else if (t.imuRate > 0) { level = 'limited'; text = `${fmtRate(t.imuRate)} attitude — limited`; }
      else { level = 'bad'; text = 'No gyro data'; }
    }
    b.dataset.level = level;
    b.querySelector('span')!.textContent = text;
  }

  private codecName(t?: Mp4Track): string {
    const s = t?.codecString ?? '';
    if (s.startsWith('avc1') || s.startsWith('avc3')) {
      const p = parseInt(s.slice(5, 7), 16);
      return `H.264 ${p === 100 ? 'High' : p === 77 ? 'Main' : p === 66 ? 'Baseline' : p === 110 ? 'High 10' : ''}`.trim();
    }
    if (s.startsWith('hvc1') || s.startsWith('hev1')) {
      const prof = s.split('.')[1]?.replace(/^[ABC]/, '');
      return prof === '2' ? 'HEVC Main 10' : prof === '1' ? 'HEVC Main' : 'HEVC';
    }
    return s || t?.fourcc || '—';
  }

  private renderFacts() {
    const c = this.clip; if (!c) return;
    const v = c.video;
    const chips: string[] = [];
    if (v?.width) chips.push(`${v.width}×${v.height}`);
    if (c.fps) chips.push(`${fmtFps(c.fps)} fps`);
    else if (v && v.sampleCount > 1 && v.durationS) chips.push(`${fmtFps((v.sampleCount) / v.durationS)} fps`);
    if (c.duration || c.info) chips.push(fmtTime(c.duration || c.info!.durationS, false));
    if (v) chips.push(this.codecName(v));
    chips.push(fmtBytes(c.file.size));
    $('clip-meta').innerHTML = chips.map(x => `<span class="chip">${esc(x)}</span>`).join('');

    const rows: Array<[string, string]> = [];
    const t = c.tel;
    rows.push(['Camera', t ? t.camera : c.telError ? 'Unknown' : '…']);
    if (v?.width) rows.push(['Resolution', `${v.width}×${v.height} · ${aspectLabel(v.width, v.height!)}`]);
    if (c.fps) rows.push(['Frame rate', `${fmtFps(c.fps)} fps`]);
    if (c.frames) rows.push(['Length', `${fmtDuration(c.duration)} · ${c.frames.toLocaleString()} frames`]);
    if (v) rows.push(['Video', `${this.codecName(v)}${v.colr?.transfer === 18 ? ' · HLG' : v.colr?.transfer === 16 ? ' · PQ' : ''}`]);
    if (c.decoder) rows.push(['Decoding', c.decoder.software ? 'Software · slower' : c.decoder.label.startsWith('hardware') ? 'Graphics card (hardware)' : 'Automatic']);
    else if (c.decodeError) rows.push(['Decoding', 'Not possible on this computer']);
    rows.push(['Audio', c.audio ? `AAC · ${Math.round((c.audio.sampleRate ?? 48000) / 1000)} kHz${c.audio.channels === 2 ? ' stereo' : c.audio.channels === 1 ? ' mono' : ''}` : 'None']);
    if (t) {
      rows.push(['Gyro', t.imuRate > 0 ? `${fmtRate(t.imuRate)}${t.hasHighrate ? '' : ' (per-frame)'}` : 'None']);
      if (t.medianExposureS > 0) rows.push(['Shutter', fmtShutter(t.medianExposureS)]);
      if (t.readoutS > 0) rows.push(['Readout', `${(t.readoutS * 1000).toFixed(1)} ms`]);
      rows.push(['Lens', t.lensModel === 'kb4' ? 'Fisheye (KB4)' : 'Rectilinear']);
      const tf = timingFact(c.timecal, !!c.timecalAsked);
      if (tf) rows.push(['Timing', tf]);
      const gh = t.gyroHealth;
      if (gh?.checked) rows.push(['Gyro health', gh.nBursts ? `${gh.nBursts} false burst${gh.nBursts > 1 ? 's' : ''} · ${gh.falseRotationDegTotal.toFixed(1)}° (largest ${gh.maxBurstDeg.toFixed(1)}°)${this.params.gyroRepair ? ' · repaired' : ''}` : 'Checked · no false bursts']);
    }
    $('facts').innerHTML = rows.map(([k, val]) => `<dt>${esc(k)}</dt><dd title="${esc(val)}">${esc(val)}</dd>`).join('');

    const w: string[] = [];
    if (c.decodeError) w.push(`<li class="is-bad">${esc(c.decodeError)}</li>`);
    for (const n of c.engineNotes ?? []) w.push(`<li>${esc(n)}</li>`);
    if (c.decoder?.note) w.push(`<li class="is-info">${esc(c.decoder.note)}</li>`);
    if (c.telError) w.push(`<li class="is-bad">This file has no gyro data Stillpoint can use. It may be an edited or already-stabilized copy, or not from a DJI O3, O4 Pro or Osmo Action 4. Open the original MP4 from the camera’s card (recorded with EIS off).</li>`);
    if (t?.eisBaked) w.push('<li class="is-bad">This clip was recorded with in-camera stabilization (RockSteady / HorizonSteady) on. Its gyro no longer matches the picture, so it can’t be stabilized. Record with EIS off.</li>');
    else if (t && !t.hasHighrate && t.imuRate > 0) w.push('<li>Only per-frame attitude is stored in this clip (no high-rate gyro), so fast vibration and rolling-shutter jello can’t be fully removed. For the best result record 4:3 with EIS off.</li>');
    if (t && !t.eisBaked) for (const n of gyroHealthNotes(t.warnings)) w.push(`<li${n.level === 'warn' ? '' : ' class="is-info"'}>${esc(n.text)}</li>`);
    const gh = t && !t.eisBaked ? t.gyroHealth : undefined;
    if (gh?.nBursts) {
      w.push(this.params.gyroRepair
        ? `<li class="is-info">${esc(gh.message)} They are removed before stabilizing.</li>`
        : `<li>${esc(gh.message)} Turn on <strong>Repair gyro bursts</strong> under Stabilization to remove them.</li>`);
    }
    // engine diagnostics are informational: they live in the collapsible clip details, not the top of the panel
    const diag = [...(t?.warnings ?? []), ...(c.telError ? [`Telemetry: ${c.telError}`] : [])];
    $('clip-notes').innerHTML = diag.map(x => `<li>${esc(x)}</li>`).join('');
    $('clip-notes').hidden = !diag.length;
    const noStab = !!c.telError || !!t?.eisBaked;
    for (const id of ['in-smooth', 'in-fov', 'in-horizon', 'in-hstrength', 'in-hlimit', 'in-repair', 'in-fill', 'in-vision']) ($(id) as HTMLInputElement).disabled = noStab || this.locked();
    this.renderRepair();
    this.renderHorizon();
    $('warnings').innerHTML = w.join('');
    $('card-notes').hidden = w.length === 0;
    $('clip-summary').textContent = t ? t.camera : '';
  }

  // ───────────────────────── export options ─────────────────────────

  private bindExportOptions() {
    const seg = (id: string, attr: string, on: (v: string) => void) => {
      for (const b of Array.from(document.querySelectorAll<HTMLButtonElement>(`#${id} button`))) {
        b.addEventListener('click', () => { if (!b.disabled) on(b.dataset[attr]!); });
      }
    };
    const changed = (replan = false) => {
      savePrefs(this.prefs);
      if (replan) this.maybeReplan();
      this.renderExportOptions();
      this.probeEncoder();
    };
    seg('seg-size', 'size', v => {
      this.prefs.size = v as SizeKey;
      changed();
      if (v === 'custom') requestAnimationFrame(() => ($('in-custom-w') as HTMLInputElement).focus());
    });
    seg('seg-aspect', 'aspect', v => { this.prefs.aspect = v as AspectChoice; changed(true); });
    seg('seg-timing', 'timing', v => { this.prefs.timing = v as ExportPrefs['timing']; changed(); });
    seg('seg-quality', 'q', v => { this.prefs.quality = v as QualityPreset; changed(); });
    seg('seg-codec', 'c', v => { this.prefs.codec = v as OutCodec; changed(); });
    // custom number fields: an in-range value applies as it is typed; a commit (Enter / leaving the field) clamps
    // whatever was typed to the range (9000 px -> 7680, 300 fps -> 240) and clears the error state
    const cw = $('in-custom-w') as HTMLInputElement;
    const readW = (commit: boolean) => {
      const r = readNumberField(cw.value, CUSTOM_W, this.prefs.customW, evenClamp);
      const next = commit ? r.commit : r.live;
      this.fieldHint.w = !commit && r.hint;
      cw.classList.toggle('is-bad', !commit && r.bad);
      cw.setAttribute('aria-invalid', String(!commit && r.bad));
      if (commit) cw.value = String(r.commit);
      if (next !== null && next !== this.prefs.customW) { this.prefs.customW = next; changed(); }
      else this.renderExportOptions();
    };
    cw.addEventListener('input', () => readW(false));
    cw.addEventListener('change', () => readW(true));
    const sel = $('sel-fps') as HTMLSelectElement;
    sel.addEventListener('change', () => {
      this.prefs.fps = sel.value as FpsKey;
      changed();
      if (sel.value === 'custom') requestAnimationFrame(() => ($('in-custom-fps') as HTMLInputElement).focus());
    });
    const cf = $('in-custom-fps') as HTMLInputElement;
    const readF = (commit: boolean) => {
      const r = readNumberField(cf.value, CUSTOM_FPS, this.prefs.customFps, fpsClamp);
      const next = commit ? r.commit : r.live;
      this.fieldHint.fps = !commit && r.hint;
      cf.classList.toggle('is-bad', !commit && r.bad);
      cf.setAttribute('aria-invalid', String(!commit && r.bad));
      if (commit) cf.value = String(r.commit);
      if (next !== null && next !== this.prefs.customFps) { this.prefs.customFps = next; changed(); }
      else this.renderExportOptions();
    };
    cf.addEventListener('input', () => readF(false));
    cf.addEventListener('change', () => readF(true));
    const blur = $('in-blur') as HTMLInputElement;
    blur.addEventListener('change', () => { this.prefs.blur = blur.checked; changed(); });
    cw.value = String(this.prefs.customW);
    cf.value = String(this.prefs.customFps);
    this.renderExportOptions();
  }

  /** source picture size (telemetry, else the track) */
  private srcDims(): [number, number] | null {
    const c = this.clip;
    const w = c?.tel?.width || c?.video?.width, h = c?.tel?.height || c?.video?.height;
    return w && h ? [w, h] : null;
  }

  private srcFps(): number {
    const c = this.clip;
    return c?.fps || c?.tel?.fps || 0;
  }

  private sizeChoice(): SizeChoice {
    return this.prefs.size === 'custom' ? { width: this.prefs.customW } : this.prefs.size;
  }

  /** the export's output frame size (null before the clip's size is known) */
  private outGeo(): OutputGeometry | null {
    const d = this.srcDims();
    if (!d) return null;
    try { return outputGeometry(d[0], d[1], this.sizeChoice(), this.prefs.aspect); } catch { return null; }
  }

  private fpsChoice(): number | 'source' {
    const f = this.prefs.fps;
    if (f === 'source') return 'source';
    return f === 'custom' ? this.prefs.customFps : +f;
  }

  /** output frame rate actually used (NTSC rates snap to N·1000/1001), 0 when unknown */
  private outFps(): number {
    const f = this.fpsChoice();
    if (f === 'source') return this.srcFps();
    try { return normalizeFps(f); } catch { return 0; }
  }

  /** the timing the export uses at the current rate (slow motion only below the source rate) and its speed */
  private timing(): TimingState {
    return exportTiming(this.srcFps(), this.outFps(), this.fpsChoice(), this.prefs.timing);
  }

  /** playback speed of the export (output rate / source rate in slow motion, else 1) */
  private speed(): number { return this.timing().speed; }

  /** why motion blur can't be used with the current settings (null = it can) */
  private blurBlocker(): string | null {
    if (this.timing().timing === 'slowmo') return 'Slow motion shows every frame — nothing to blend';
    const src = this.srcFps(), out = this.outFps();
    // the gyro shutter blurs any rate below the source's (a 180° window of 0.5/out s, traced along the camera path)
    if (this.fpsChoice() === 'source' || (src && out >= src * 0.999)) return 'Needs a lower frame rate than the source';
    return null;
  }

  private blurActive(): boolean { return this.prefs.blur && !this.blurBlocker(); }

  /** geometry the camera path is solved for: the largest rectangle of the chosen aspect inside the source (undefined
   *  = the source's own aspect: the default plan) */
  private planOutput(dims?: [number, number]): OutputGeometry | undefined {
    const d = dims ?? this.srcDims();
    if (!d || this.prefs.aspect === 'source') return undefined;
    const g = outputGeometry(d[0], d[1], 'source', this.prefs.aspect);
    if (g.outW === evenFloor(d[0]) && g.outH === evenFloor(d[1])) return undefined;
    return g;
  }

  private planKeyOf(g: OutputGeometry | undefined): string {
    const d = this.srcDims();
    return g ? `${g.outW}x${g.outH}` : d ? `${evenFloor(d[0])}x${evenFloor(d[1])}` : 'source';
  }

  private aspectText(): string {
    const d = this.srcDims();
    return this.prefs.aspect === 'source' ? (d ? aspectLabel(d[0], d[1]) : 'source') : ASPECT_NAME[this.prefs.aspect];
  }

  /** aspect changed: re-plan when the camera path's rectangle changes (sizes of one aspect share a path) */
  private maybeReplan() {
    const c = this.clip;
    if (!c || !c.tel || c.decodeError || c.telError || c.tel.eisBaked) return;
    if (c.planKey === this.planKeyOf(this.planOutput())) return;
    this.requestPlan(true);
  }

  /** a plan request for the current aspect is on its way (its result has not been applied yet) */
  private replanning(): boolean {
    const c = this.clip;
    return !!c && !!c.plan && c.appliedPlanId !== c.planId;
  }

  /** Probe the encoder (and which codecs work) for the current output size / rate; debounced. */
  private probeEncoder(now = false) {
    clearTimeout(this.probeTimer);
    const go = () => {
      const c = this.clip, g = this.outGeo(), fps = this.outFps();
      if (!c || !g || !fps || c.decodeError) return;
      this.postEngine({ type: 'probe-encoder', id: ++this.probeSeq, bitrate: this.bitrate(), prefer: this.prefs.codec, width: g.outW, height: g.outH, fps });
    };
    if (now) go(); else this.probeTimer = window.setTimeout(go, 150);
  }

  /** the codec the encoder will actually use (the probe's answer), else the preferred one */
  private effectiveCodec(): OutCodec {
    const e = this.clip?.encoder?.codec;
    if (e) return /^(avc1|avc3)/.test(e) ? 'avc' : /^(hvc1|hev1)/.test(e) ? 'hevc' : /^av01/.test(e) ? 'av1' : /^vp09/.test(e) ? 'vp9' : this.prefs.codec;
    return this.prefs.codec;
  }

  private bitrate(): number {
    const g = this.outGeo();
    return this.presets(g?.outW ?? 3840, g?.outH ?? 2160, this.outFps() || 59.94)[this.prefs.quality];
  }

  /** bitrate presets for the output size x rate, for the preferred codec (H.264 needs ~40 % more than HEVC) */
  private presets(w: number, h: number, fps: number) {
    return bitratePresets(w, h, fps, this.prefs.codec);
  }

  private rangeSeconds(): number {
    const c = this.clip;
    if (!c?.pts || !c.frames) return c?.duration ?? 0;
    return c.pts[c.outP] - c.pts[c.inP] + 1 / (c.fps || 30);
  }

  /** output frames and playback length of the export */
  private outLength(): { frames: number; seconds: number } {
    const c = this.clip;
    const n = c ? c.outP - c.inP + 1 : 0, secs = this.rangeSeconds(), fps = this.outFps();
    if (this.fpsChoice() === 'source' || !fps) return { frames: n, seconds: secs };
    if (this.timing().timing === 'slowmo') return { frames: n, seconds: n / fps };
    return { frames: Math.max(1, Math.round(secs * fps)), seconds: secs };
  }

  private audioKept(): boolean { return !!this.clip?.audio && this.speed() === 1; }

  private setSeg(id: string, attr: string, value: string) {
    for (const b of Array.from(document.querySelectorAll<HTMLButtonElement>(`#${id} button`))) b.setAttribute('aria-checked', String(b.dataset[attr] === value));
  }

  /** Sync every export control with the choices and the clip. */
  private renderExportOptions() {
    const p = this.prefs, c = this.clip;
    this.setSeg('seg-size', 'size', p.size);
    this.setSeg('seg-aspect', 'aspect', p.aspect);
    const ts = this.timing();
    this.setSeg('seg-timing', 'timing', ts.timing);
    this.setSeg('seg-quality', 'q', p.quality);
    const d = this.srcDims();
    if (d) {
      const k = 15 / Math.max(d[0], d[1]);
      const g = $('ar-source');
      g.style.setProperty('--gw', `${(d[0] * k).toFixed(1)}px`);
      g.style.setProperty('--gh', `${(d[1] * k).toFixed(1)}px`);
    }
    const geo = this.outGeo();
    $('out-dims').textContent = geo ? `${geo.outW} × ${geo.outH}` : '';
    $('row-custom-w').hidden = p.size !== 'custom';
    $('custom-h').textContent = this.fieldHint.w ? `${CUSTOM_W[0]}–${CUSTOM_W[1]} px` : geo && p.size === 'custom' ? `× ${geo.outH}` : '';
    $('custom-h').classList.toggle('is-hint', this.fieldHint.w);
    const note = $('note-size');
    note.hidden = !geo?.upscale;
    if (geo?.upscale) note.textContent = `Larger than the footage resolves at ${this.aspectText()} (${Math.round(((geo.scale ?? 1) - 1) * 100)}% upscale) — expect a softer picture.`;
    const asp = $('aspect-state');
    const busy = this.replanning() && !!c && c.planKey !== undefined;
    asp.textContent = busy ? 'Re-planning…' : p.aspect === 'source' && d ? aspectLabel(d[0], d[1]) : '';
    asp.classList.toggle('is-busy', busy);

    // frame rate + timing
    const sel = $('sel-fps') as HTMLSelectElement;
    sel.value = p.fps;
    const src = this.srcFps();
    (sel.options[0] as HTMLOptionElement).textContent = src ? `Source · ${fmtFps(src)}` : 'Source';
    $('wrap-custom-fps').hidden = p.fps !== 'custom';
    const out = this.outFps();
    let fpsNote = '';
    if (p.fps === 'custom' && out) fpsNote = `${fmtFps(out)} fps`;
    if (src && out > src * (1 + SAME_RATE_TOL)) fpsNote = 'above the source rate: frames repeat';
    if (p.fps === 'custom' && this.fieldHint.fps) fpsNote = `${CUSTOM_FPS[0]}–${CUSTOM_FPS[1]} fps`;
    $('fps-note').textContent = fpsNote;
    $('timing-rt').textContent = c?.audio ? 'keeps sound' : 'same length';
    // slow motion = every source frame at a LOWER rate: not offered at / above the source rate (it would only drop the
    // sound, or play faster)
    const smBtn = document.querySelector<HTMLButtonElement>('#seg-timing button[data-timing="slowmo"]')!;
    smBtn.disabled = !ts.slowmoOk || this.locked();
    smBtn.title = ts.slowmoOk ? '' : `Slow motion plays every frame at a frame rate below the source’s${src ? ` (${fmtFps(src)} fps)` : ''} — pick a lower rate`;
    $('timing-sm').textContent = slowmoLabel(ts, fmtFps);
    const blur = $('in-blur') as HTMLInputElement;
    const why = this.blurBlocker();
    blur.checked = this.blurActive();
    blur.disabled = !!why || this.locked();
    $('row-blur').classList.toggle('is-disabled', !!why);
    $('blur-sub').textContent = why ?? '180° shutter, traced along the gyro path';

    // quality
    const pr = this.presets(geo?.outW ?? 3840, geo?.outH ?? 2160, out || 59.94);
    $('q-small').textContent = `${Math.round(pr.small / 1e6)} Mb/s`;
    $('q-high').textContent = `${Math.round(pr.high / 1e6)} Mb/s`;
    $('q-max').textContent = `${Math.round(pr.max / 1e6)} Mb/s`;

    // codecs: offer only what this browser can encode at this size / rate (all until the first probe answers)
    const opts = c?.encoder?.options;
    const segC = $('seg-codec');
    let shown = 0;
    for (const b of Array.from(segC.querySelectorAll<HTMLButtonElement>('button'))) {
      const o = opts?.find(x => x.codec === b.dataset.c);
      const vis = o ? o.supported : b.dataset.c !== 'av1';
      b.hidden = !vis;
      if (vis) shown++;
      b.title = o ? `${CODEC_LABEL[o.codec]} · ${o.hardware ? 'hardware encoder' : 'software encoder (slower)'}` : '';
    }
    segC.classList.toggle('seg-2', shown === 2);
    segC.classList.toggle('seg-1', shown === 1);
    this.setSeg('seg-codec', 'c', opts && !opts.find(o => o.codec === p.codec)?.supported ? this.effectiveCodec() : p.codec);
    const po = opts?.find(o => o.codec === p.codec);
    $('codec-note').textContent = po && po.supported && !po.hardware ? 'software · slower' : '';

    $('out-summary').textContent = geo && out ? `${geo.outW}×${geo.outH} · ${fmtFps(out)} fps` : '';
    this.renderExportFacts();
    this.updateExportButton();
  }

  private renderExportFacts() {
    const c = this.clip; if (!c) return;
    const rows: Array<[string, string]> = [];
    const geo = this.outGeo(), out = this.outFps(), sp = this.speed();
    if (geo) {
      const how = this.fpsChoice() === 'source' ? '' : this.timing().timing === 'slowmo'
        ? (sp === 1 ? '' : ` · ${sp < 1 ? 'slow motion' : 'sped up'}`)
        : this.blurActive() ? ' · motion blur' : '';
      rows.push(['Output', `${geo.outW}×${geo.outH} · ${out ? fmtFps(out) : '…'} fps${how}`]);
    }
    const e = c.encoder;
    const got = e?.codec ? this.effectiveCodec() : null;
    const fallback = got && got !== this.prefs.codec ? ` · ${CODEC_LABEL[this.prefs.codec]} unavailable at this size` : '';
    rows.push(['Codec', e ? (e.codec ? `${e.label}${e.hardware ? ' · hardware' : ' · software (slow)'}${fallback}` : 'No encoder available') : '…']);
    const whole = c.inP === 0 && c.outP === c.frames - 1;
    const secs = this.rangeSeconds();
    rows.push(['Range', c.frames ? (whole ? `Whole clip · ${fmtDuration(secs)}` : `${fmtTime(c.pts![c.inP] - c.pts![0])} – ${fmtTime(c.pts![c.outP] - c.pts![0])} · ${fmtDuration(secs)}`) : '…']);
    const len = this.outLength();
    if (c.frames && Math.abs(len.seconds - secs) > 0.05) rows.push(['Plays for', fmtDuration(len.seconds)]);
    rows.push(['Audio', !c.audio ? 'None' : this.audioKept() ? 'Original, copied' : 'Dropped (speed changes)']);
    if (this.lut && this.lutOn) rows.push(['Colour', `LUT ${this.lut.title} · Rec.709`]);
    const audioBits = this.audioKept() ? 256e3 : 0;
    rows.push(['Est. size', c.frames && out ? `≈ ${fmtBytes(((this.bitrate() + audioBits) * len.seconds) / 8)}` : '…']);
    $('export-facts').innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd title="${esc(v)}">${esc(v)}</dd>`).join('');
    this.debug.exportPlan = { width: geo?.outW, height: geo?.outH, fps: out, frames: len.frames, seconds: len.seconds, bitrate: this.bitrate(), audio: this.audioKept(), blur: this.blurActive() };
    const sink = this.sinkKind();
    $('export-note').textContent = sink === 'fsa'
      ? 'You’ll pick where to save. The file streams straight to disk, so clip length doesn’t matter.'
      : sink === 'opfs' ? 'The finished MP4 downloads when it’s done. It’s written to this browser’s private storage first.'
        : 'The finished MP4 downloads when it’s done. Long clips need a lot of memory in this browser.';
  }

  private updateExportButton() {
    const c = this.clip;
    const vBusy = !!c && this.visionBusy();
    const ok = this.exportReady() && !this.batch?.running;
    ($('btn-export') as HTMLButtonElement).disabled = !ok;
    $('btn-export-label').textContent = vBusy ? 'Analysing for max smoothness…' : this.replanning() ? 'Re-planning…' : this.sinkKind() === 'fsa' ? 'Stabilize & save…' : 'Stabilize';
  }

  /** settings can't change: an export or a batch is running */
  private locked(): boolean { return this.exporting || !!this.batch?.running; }

  private lockControls(lock: boolean) {
    // a running batch keeps its settings for every clip: the controls stay locked until it ends
    lock = lock || !!this.batch?.running;
    for (const id of ['in-smooth', 'in-fov', 'in-horizon', 'in-hstrength', 'in-hlimit', 'in-repair', 'in-fill', 'in-vision', 'btn-play', 'sel-fps', 'in-custom-w', 'in-custom-fps', 'in-blur',
      'btn-lut', 'btn-lut-clear', 'in-lut-on', 'in-lut-preview']) ($(id) as HTMLInputElement).disabled = lock;
    if (!lock && (this.clip?.decodeError || !this.clip?.frames)) ($('btn-play') as HTMLButtonElement).disabled = true;
    for (const b of Array.from(document.querySelectorAll<HTMLButtonElement>('#card-export .seg button'))) b.disabled = lock;
    if (!lock) this.renderExportOptions();
  }

  private renderTimeline() {
    const c = this.clip; if (!c || c.frames < 2) return;
    const f = (p: number) => `${(p / (c.frames - 1)) * 100}%`;
    const range = $('tl-range');
    range.style.left = f(c.inP);
    range.style.right = `${100 - (c.outP / (c.frames - 1)) * 100}%`;
    $('tl-in').style.left = f(c.inP);
    $('tl-out').style.left = f(c.outP);
    this.renderPlayhead();
  }

  private renderPlayhead() {
    const c = this.clip; if (!c || c.frames < 2) return;
    $('tl-head').style.left = `${(c.pres / (c.frames - 1)) * 100}%`;
    const t = c.pts ? c.pts[c.pres] - c.pts[0] : c.pres / (c.fps || 30);
    $('time').innerHTML = `${fmtTime(t)} <span>/ ${fmtTime(c.duration, c.duration < 60)}</span>`;
  }

  // ───────────────────────── batch queue ─────────────────────────

  private setBatch(files: File[] | null) {
    this.batch = files && files.length > 1
      ? { items: files.map(file => newItem(file)), running: false, cancel: false, dir: null, names: new Set(), policy: SEQUENTIAL, lane: null, vision: false, t0: 0, baseF: 0 }
      : null;
    this.renderBatch();
  }

  /** Remove one clip from the batch before it starts (one left: back to a single clip). */
  private removeFromBatch(i: number) {
    const b = this.batch;
    if (!b || b.running || this.exporting || !b.items[i]) return;
    const [gone] = b.items.splice(i, 1);
    this.log(`batch remove ${gone.file.name}`);
    if (b.items.length < 2) {
      const last = b.items[0];
      this.setBatch(null);
      if (last && last.file !== this.clip?.file) this.openFile(last.file);
      return;
    }
    if (gone.file === this.clip?.file) this.openFile(b.items[Math.min(i, b.items.length - 1)].file);
    this.renderBatch();
  }

  /** Can the current clip be exported right now (what the Stabilize button checks)? */
  private exportReady(): boolean {
    const c = this.clip;
    return !!c && !this.exporting && !!c.plan && c.appliedPlanId === c.planId && !!c.encoder?.codec && !c.tel?.eisBaked && !c.telError
      && !c.decodeError && !!c.decoder && !!this.outGeo() && this.outFps() > 0 && !this.visionBusy();
  }

  /** The open clip has finished its analysis: gyro, plan, timing check and (when on) the vision pass. */
  private analysisSettled(): boolean {
    const c = this.clip;
    if (!c) return false;
    if (c.timecalAsked && !c.timecal) return false;
    // Max smoothness wanted: the pass must have run (or failed) before the export
    if (this.params.vision && this.batch?.vision && (c.vision.state === 'idle' || this.visionBusy())) return false;
    return true;
  }

  /** Why the current clip can't be stabilized at all (null = it can, or it is not known yet). */
  private clipBlocker(): string | null {
    const c = this.clip;
    if (!c) return 'not open';
    if (c.decodeError) return 'can’t be decoded on this computer';
    if (c.telError) return 'no gyro data';
    if (c.tel?.eisBaked) return 'in-camera EIS was on';
    if (this.debug.error && this.debug.exportState !== 'running') return this.debug.error;
    return null;
  }

  /** Wait until `pred` holds (true), or the batch is stopped / the time runs out (false). */
  private async until(pred: () => boolean, timeoutMs: number, ignoreCancel = false): Promise<boolean> {
    const t0 = performance.now();
    while (!pred()) {
      if ((!ignoreCancel && this.batch?.cancel) || performance.now() - t0 > timeoutMs) return false;
      await new Promise(r => setTimeout(r, 200));
    }
    return true;
  }

  private batchT(): number { return this.batch ? (performance.now() - this.batch.t0) / 1000 : 0; }

  /** Analysis progress of the clip the page itself is analysing for the batch (sequential mode). */
  private batchMainProgress(fa: number) {
    const b = this.batch;
    if (!b?.running) return;
    const it = b.items.find(i => i.state === 'analysing' && i.lane === 'main' && i.file === this.clip?.file);
    if (it) { it.fa = Math.max(it.fa, fa); this.renderBatchSoon(); }
  }

  /** The batch falls back to one clip after another (and drops its look-ahead lane once nothing depends on it). */
  private batchSequential(why: string) {
    const b = this.batch;
    if (!b || b.policy.ahead === 0) return;
    b.policy = { ...SEQUENTIAL, reason: `sequential after a problem in the look-ahead lane (${why})` };
    this.log(`batch policy -> ${b.policy.reason}`);
    // (clips the lane analysed already keep their own analysis worker: they still export)
    if (!b.items.some(i => i.lane === 'prep' && i.state === 'analysing')) this.dropLane();
  }

  private dropLane() {
    const b = this.batch;
    if (!b?.lane) return;
    b.lane.dispose();
    b.lane = null;
  }

  /**
   * Stabilize every clip of the batch with the current settings (whole clips). Pipelined: while one clip exports in
   * the page's engine, the next is analysed (gyro, plan, timing, Max smoothness) in a look-ahead lane — see
   * batchsched.ts for the policy and the order. Any problem in that lane: the rest runs one clip after another.
   */
  async runBatch() {
    const b = this.batch;
    if (!b || b.running || this.exporting) return;
    // one folder for every output when the browser streams to disk (else each finished file downloads)
    b.dir = null;
    if (this.sinkKind() === 'fsa' && this.forcedSink !== 'fsa-test') {
      try { b.dir = await (window as any).showDirectoryPicker({ id: 'stillpoint-batch', mode: 'readwrite' }); }
      catch (e) { if ((e as DOMException).name === 'AbortError') return; this.toast('Couldn’t open the folder picker — the files will download instead.'); }
    }
    const q = new URLSearchParams(location.search);
    b.running = true; b.cancel = false; b.names.clear(); b.t0 = performance.now(); b.seconds = undefined;
    for (const it of b.items) if (it.state !== 'done' && it.state !== 'skipped') Object.assign(it, newItem(it.file));
    b.vision = !!this.params.vision && q.get('sp_vision') !== 'off';
    this.pause();
    this.lockControls(true);
    // the open clip is analysed already: its export can start at once
    const cur = b.items.find(i => i.file === this.clip?.file && i.state === 'waiting');
    let finishCur = false;
    if (cur && this.exportReady() && this.analysisSettled()) { cur.state = 'ready'; cur.lane = 'main'; cur.fa = 1; cur.t = { a0: 0, a1: 0 }; }
    else if (cur && !this.clipBlocker() && !this.exporting) finishCur = true; // still analysing (e.g. Max smoothness): let it finish
    b.baseF = this.batchFraction().f;
    const nav = navigator as Navigator & { deviceMemory?: number };
    b.policy = choosePolicy({ cores: nav.hardwareConcurrency, memoryGB: nav.deviceMemory, webgpu: !!this.debug.gpu?.webgpu,
      softwareDecode: !!this.clip?.decoder?.software, vision: b.vision, force: q.get('sp_batch') });
    b.lane = null;
    if (b.policy.ahead > 0 && b.items.filter(i => i.state === 'waiting').length > 0) {
      const lane = new PrepLane(newAnalysisWorker, () => ++this.planSeq, s => this.log(s));
      const debug: EngineDebug = {};
      if (q.get('sp_fault')) debug.fault = q.get('sp_fault')!;
      if (q.get('sp_stall')) debug.stallMs = Math.max(500, +q.get('sp_stall')! || 0);
      if (await lane.init(debug)) b.lane = lane;
      else { lane.dispose(); b.policy = { ...SEQUENTIAL, reason: 'sequential: the look-ahead lane has no WebGPU' }; }
    }
    this.log(`batch start ${b.items.length} clips · ${b.policy.reason}${b.vision ? ' · max smoothness' : ''}`);
    try { this.wakeLock = await (navigator as any).wakeLock?.request('screen') ?? null; } catch { this.wakeLock = null; }
    this.renderBatch();
    const tasks = new Set<Promise<void>>();
    const run = (p: Promise<void>) => { const t = p.catch(e => { console.error(e); this.log(`batch task error ${(e as Error).message}`); }).finally(() => tasks.delete(t)); tasks.add(t); };
    if (finishCur && cur) run(this.batchAnalyseHere(cur, false));
    for (;;) {
      if (b.cancel) break;
      const d = decide(b.items, b.policy);
      // (the export starts first: it adopts the lane's analysed clip before the lane takes the next one)
      if (d.export !== null) run(this.batchExport(b.items[d.export]));
      if (d.analyse !== null) {
        const it = b.items[d.analyse];
        run(b.lane && b.policy.ahead > 0 ? this.batchPrep(it, b.lane) : this.batchAnalyseHere(it));
      }
      if (d.export === null && d.analyse === null && !tasks.size) break;
      await Promise.race([...tasks, new Promise(r => setTimeout(r, 300))]);
    }
    if (b.cancel) {
      b.lane?.cancel();
      if (this.exporting) this.postEngine({ type: 'cancel' });
      if (this.clip?.vision.state === 'running') this.postEngine({ type: 'vision-cancel' });
    }
    await Promise.race([Promise.all([...tasks]), new Promise(r => setTimeout(r, 90e3))]);
    for (const it of b.items) {
      if (!isFinished(it.state)) it.state = 'cancelled';
      if (it.prep) { it.prep.worker.terminate(); it.prep = undefined; } // analysed, never exported
    }
    this.dropLane();
    b.running = false;
    b.seconds = this.batchT();
    document.title = 'Stillpoint — stabilize DJI footage in your browser';
    this.releaseWakeLock();
    this.lockControls(false);
    this.updateExportButton();
    const done = b.items.filter(i => i.state === 'done').length;
    this.log(`batch end ${done}/${b.items.length} done in ${b.seconds.toFixed(1)} s`);
    this.toast(b.cancel ? `Batch stopped — ${done} of ${b.items.length} exported.` : `Batch finished — ${done} of ${b.items.length} exported in ${fmtDuration(b.seconds)}.`);
    this.renderBatch();
  }

  /** Analyse a clip in the look-ahead lane (while the page exports another). */
  private async batchPrep(it: BatchItem, lane: PrepLane) {
    const b = this.batch!;
    it.state = 'analysing'; it.lane = 'prep'; it.fa = 0; it.t.a0 = this.batchT();
    this.renderBatch();
    const q = new URLSearchParams(location.search);
    let visionRange: [number, number] | undefined;
    const rng = q.get('sp_vision_range');
    if (rng) { const [a, z] = rng.split(':').map(Number); if (Number.isFinite(a) && Number.isFinite(z)) visionRange = [a, z]; }
    let fold: Record<string, number> | undefined;
    try { const f = q.get('sp_vision_fold'); if (f) fold = JSON.parse(f); } catch { /* ignore */ }
    const r = await lane.prepare({
      file: it.file, gen: ++this.genSeq, params: { ...this.params }, output: (w, h) => this.planOutput([w, h]),
      vision: b.vision, timecal: q.get('sp_timecal') !== 'off', visionRange, fold,
    }, fa => { it.fa = fa; this.renderBatchSoon(); });
    it.t.a1 = this.batchT();
    this.log(`batch lane ${it.file.name}: ${r.ok ? `analysed in ${r.seconds.toFixed(1)} s (vision ${r.vision.state})` : `${r.kind}: ${r.reason}`}`);
    if (b.cancel) { it.state = 'cancelled'; this.renderBatch(); return; }
    if (r.ok) {
      it.prep = r; it.state = 'ready'; it.fa = 1;
      if (lane.degraded) this.batchSequential('its video decoder fell back to software');
    } else if (r.kind === 'skip' || r.kind === 'fail') {
      it.state = r.kind === 'skip' ? 'skipped' : 'failed'; it.note = r.reason;
    } else {
      // the lane's own problem: this clip is analysed again by the page, and the rest goes one after another
      it.state = 'waiting'; it.lane = undefined; it.fa = 0; it.t = {};
      this.batchSequential(lane.fatal ?? r.reason);
    }
    if (b.policy.ahead === 0) this.dropLane();
    this.renderBatch();
  }

  /** Analyse a clip in the page itself (sequential mode): open it and wait for gyro, plan, timing and vision. */
  private async batchAnalyseHere(it: BatchItem, open = true) {
    it.state = 'analysing'; it.lane = 'main'; it.fa = 0; it.t.a0 = this.batchT();
    this.renderBatch();
    if (open) {
      this.showCard('export');
      this.debug.error = undefined;
      this.openFile(it.file);
    }
    const ok = await this.until(() => (this.exportReady() && this.analysisSettled()) || !!this.clipBlocker(), 3 * 3600e3);
    it.t.a1 = this.batchT();
    if (this.batch?.cancel) { it.state = 'cancelled'; this.renderBatch(); return; }
    const why = this.clipBlocker();
    if (!ok || why) {
      it.state = why && isSkipReason(why) ? 'skipped' : 'failed';
      it.note = why ?? 'timed out preparing';
      this.debug.error = undefined;
      this.log(`batch ${it.file.name} ${it.state}: ${it.note}`);
    } else { it.state = 'ready'; it.fa = 1; }
    this.renderBatch();
  }

  /** Take over a clip analysed by the look-ahead lane: its analysis worker (telemetry + vision correction) becomes
   *  the page's, and the page's engine opens the clip and gets the final plan. */
  private adopt(it: BatchItem) {
    const b = this.batch!, p = it.prep!;
    const mine = this.analysis;
    this.bindAnalysis(p.worker);
    if (b.lane) b.lane.giveSpare(mine); else mine.terminate();
    this.showCard('export');
    this.resetClip(it.file);
    this.gen = p.gen;
    const c = this.clip!;
    c.info = p.info;
    c.video = p.info.tracks.find(t => t.kind === 'video' && !!t.codecString && (t.width ?? 0) >= 320) ?? p.info.tracks.find(t => t.kind === 'video');
    c.audio = p.info.tracks.find(t => t.kind === 'audio' && t.sampleCount > 0);
    c.tel = p.tel;
    // (no calibration in the lane = none wanted for this clip: the page won't ask for one either)
    c.timecalAsked = !!p.timecal;
    c.timecal = p.timecal;
    c.vision = { state: p.vision.state, id: ++this.visionSeq, message: p.vision.message, stats: p.vision.stats, diag: p.vision.diag, seconds: p.vision.seconds };
    this.debug.clip = { ...this.debug.clip!, telemetry: p.tel, timecal: p.timecal };
    if (c.video?.width && c.video.height) this.setAspect(c.video.width / c.video.height);
    this.log(`batch adopt ${it.file.name} gen ${p.gen}`);
    this.postEngine({ type: 'open', file: it.file, info: p.info });
    this.renderBadge();
    this.renderFacts();
    this.renderVision();
    this.renderExportOptions();
    this.requestPlan(true);
    it.prep = undefined;
  }

  /** Export one clip in the page's engine (adopting it from the lane first when it was analysed there). */
  private async batchExport(it: BatchItem) {
    const b = this.batch!;
    it.state = 'exporting'; it.fe = 0; it.t.e0 = this.batchT();
    if (it.lane === 'prep' && it.prep) this.adopt(it);
    else if (this.clip?.file !== it.file) { it.state = 'waiting'; it.lane = undefined; return; } // (can't happen: re-analyse)
    this.renderBatch();
    // the engine opens the clip and applies the final plan; the encoder is probed
    const ok = await this.until(() => (this.exportReady() && this.analysisSettled()) || !!this.clipBlocker(), 600e3);
    if (b.cancel) { it.state = 'cancelled'; this.renderBatch(); return; }
    const why = this.clipBlocker();
    if (!ok || why) {
      it.state = why && isSkipReason(why) ? 'skipped' : 'failed';
      it.note = why ?? 'timed out opening the clip for export';
      this.debug.error = undefined;
      it.t.e1 = this.batchT();
      this.log(`batch ${it.file.name} ${it.state}: ${it.note}`);
      this.renderBatch();
      return;
    }
    const lanesBusy = () => !!b.lane && b.items.some(i => i.state === 'analysing' && i.lane === 'prep');
    let overlapped = lanesBusy();
    const started = await this.startExport(b.dir);
    if (!started) { it.state = 'failed'; it.note = this.debug.error ?? 'export did not start'; this.debug.error = undefined; it.t.e1 = this.batchT(); this.renderBatch(); return; }
    await this.until(() => { overlapped ||= lanesBusy(); return this.debug.exportState !== 'running'; }, 24 * 3600e3);
    if (b.cancel && this.exporting) { this.postEngine({ type: 'cancel' }); await this.until(() => !this.exporting, 60e3, true); }
    const st = this.debug.exportState;
    it.t.e1 = this.batchT();
    if (st === 'done') { it.state = 'done'; it.fe = 1; it.out = this.debug.result?.name; it.note = this.debug.result ? fmtBytes(this.debug.result.bytes) : undefined; }
    else if (b.cancel || st === 'idle') { it.state = 'cancelled'; }
    else if (!it.retried && overlapped && !this.debug.fileUnavailable) {
      // it failed while the look-ahead lane was decoding too: try once more on its own, and go sequential
      this.log(`batch ${it.file.name} export failed next to the lane (${this.debug.error}) — retrying on its own`);
      it.retried = true;
      this.batchSequential('an export failed while it ran');
      this.debug.error = undefined; this.debug.exportState = 'idle';
      this.showCard('export');
      it.state = 'ready'; it.lane = 'main'; it.fe = 0;
    }
    else { it.state = 'failed'; it.note = this.debug.error; this.debug.error = undefined; }
    this.log(`batch ${it.file.name} ${it.state}${it.out ? ' -> ' + it.out : ''}`);
    this.renderBatch();
  }

  private cancelBatch() {
    const b = this.batch;
    if (!b?.running) return;
    b.cancel = true;
    b.lane?.cancel();
    if (this.exporting) this.postEngine({ type: 'cancel' });
    this.renderBatch();
  }

  private batchFraction(): { f: number; etaS: number } {
    const b = this.batch;
    if (!b) return { f: 0, etaS: NaN };
    return batchProgress(b.items.map(i => ({ state: i.state, weight: i.file.size, fa: i.fa, fe: i.fe })), b.vision, this.batchT(), b.baseF);
  }

  /** renderBatch, at most ~4 times a second (progress messages come much faster) */
  private renderBatchSoon() {
    if (this.batchRenderTimer) return;
    this.batchRenderTimer = window.setTimeout(() => { this.batchRenderTimer = 0; this.renderBatch(); }, 250);
  }

  private renderBatch() {
    const b = this.batch;
    const card = $('card-batch');
    card.hidden = !b;
    if (!b) { this.debug.batch = null; return; }
    const prog = b.running || b.seconds !== undefined ? this.batchFraction() : undefined;
    const itemF = (i: BatchItem) => batchProgress([{ state: i.state, weight: 1, fa: i.fa, fe: i.fe }], b.vision, 0).f;
    this.debug.batch = {
      running: b.running, policy: b.policy, progress: prog, seconds: b.seconds,
      items: b.items.map(i => ({ name: i.file.name, state: i.state, note: i.note, out: i.out, f: itemF(i), lane: i.lane, t: { ...i.t } })),
    };
    const label: Record<BatchState, string> = { waiting: 'Waiting', analysing: 'Analysing', ready: 'Analysed · up next', exporting: 'Exporting',
      done: 'Done', failed: 'Failed', skipped: 'Skipped', cancelled: 'Cancelled' };
    const idle = !b.running && !this.exporting;
    $('batch-list').innerHTML = b.items.map((it, i) => {
      const cur = it.file === this.clip?.file;
      const pct = it.state === 'analysing' ? Math.round(it.fa * 100) : it.state === 'exporting' ? Math.round(it.fe * 100) : -1;
      const text = label[it.state] + (pct >= 0 ? ` ${pct}%` : '') + (it.note ? ` · ${it.note}` : '');
      const bar = it.state === 'analysing' || it.state === 'exporting' ? `<span class="batch-bar"><b style="width:${Math.max(0, pct)}%"></b></span>` : '';
      const rm = idle ? `<button type="button" class="batch-remove" aria-label="Remove ${esc(it.file.name)} from the batch" title="Remove from the batch">×</button>` : '';
      return `<li data-i="${i}" data-state="${it.state}" class="${cur ? 'is-current' : ''}" title="${esc(it.file.name)}${b.running ? '' : ' — click to open'}">`
        + `<i></i><span class="batch-name">${esc(it.file.name)}</span><span class="batch-state" title="${esc(text)}">${esc(text)}</span>${rm}${bar}</li>`;
    }).join('');
    const done = b.items.filter(i => i.state === 'done').length;
    const size = b.items.reduce((s, i) => s + i.file.size, 0);
    $('batch-summary').textContent = b.running ? `${done} of ${b.items.length} done` : `${b.items.length} clips · ${fmtBytes(size)}`;
    const ov = $('batch-overall');
    ov.hidden = !prog;
    if (prog) {
      const pct = Math.floor(prog.f * 100);
      ($('batch-overall-bar') as HTMLElement).style.width = `${(prog.f * 100).toFixed(1)}%`;
      $('batch-overall-track').setAttribute('aria-valuenow', String(pct));
      $('batch-overall-text').textContent = b.running
        ? `${pct}% · ${Number.isFinite(prog.etaS) ? fmtEta(prog.etaS) : 'estimating time left…'}`
        : `Finished in ${fmtDuration(b.seconds ?? 0)} · ${done} of ${b.items.length} exported`;
    }
    const run = $('btn-batch-run') as HTMLButtonElement;
    run.hidden = b.running;
    const left = b.items.filter(i => i.state !== 'done' && i.state !== 'skipped').length;
    run.disabled = this.exporting || !left;
    run.textContent = left === b.items.length ? `Stabilize all ${b.items.length} clips` : left ? `Stabilize the other ${left}` : 'All exported';
    $('btn-batch-cancel').hidden = !b.running;
    $('btn-batch-clear').hidden = b.running;
    const how = b.policy.ahead > 0 ? ' The next clip is analysed while one exports.' : '';
    $('batch-note').textContent = b.running
      ? (b.dir ? `Saving into “${b.dir.name}”.` : 'Each finished clip downloads.') + how + ' Keep this tab open.'
      : 'Set up the stabilization and export on this clip — every clip is exported whole with the same settings. × removes a clip.';
    if (b.running) document.title = `${prog ? Math.floor(prog.f * 100) : 0}% · batch · Stillpoint`;
  }

  // ───────────────────────── colour LUT ─────────────────────────

  private bindLut() {
    const input = $('in-lut') as HTMLInputElement;
    $('btn-lut').addEventListener('click', () => { if (!this.locked()) input.click(); });
    input.addEventListener('change', () => { const f = input.files?.[0]; input.value = ''; if (f) void this.loadLutFile(f); });
    $('btn-lut-clear').addEventListener('click', () => {
      if (this.locked()) return;
      this.lut = null; this.lutError = null;
      void lutStore(null);
      this.applyLut();
    });
    const on = $('in-lut-on') as HTMLInputElement, pv = $('in-lut-preview') as HTMLInputElement;
    on.addEventListener('change', () => { this.lutOn = on.checked; this.saveLutPrefs(); this.applyLut(); });
    pv.addEventListener('change', () => { this.lutPreview = pv.checked; this.saveLutPrefs(); this.applyLut(); });
    try {
      const q = JSON.parse(localStorage.getItem(LUT_PREFS_KEY) ?? '{}') as { on?: boolean; preview?: boolean };
      if (typeof q.on === 'boolean') this.lutOn = q.on;
      if (typeof q.preview === 'boolean') this.lutPreview = q.preview;
    } catch { /* storage blocked */ }
    // the last LUT loaded (kept in this browser's private storage), so a D-Log M LUT is loaded once
    void lutStore().then(saved => {
      if (!saved || this.lut) return;
      try { this.lut = parseCube(saved.text, saved.name); this.applyLut(); } catch { void lutStore(null); }
    });
    this.renderLut();
  }

  private saveLutPrefs() {
    try { localStorage.setItem(LUT_PREFS_KEY, JSON.stringify({ on: this.lutOn, preview: this.lutPreview })); } catch { /* not remembered */ }
  }

  /** Load a .cube LUT picked by the user (turns it on: picking a LUT is the opt-in). */
  async loadLutFile(f: File) {
    let text: string;
    try { text = await f.text(); } catch (e) { this.lutError = `Couldn’t read ${f.name}: ${(e as Error).message}`; this.renderLut(); return; }
    try {
      this.lut = parseCube(text, f.name);
      this.lutError = null;
      this.lutOn = true;
      this.saveLutPrefs();
      void lutStore({ name: f.name, text });
      this.log(`lut ${f.name} ${this.lut.size}^3`);
    } catch (e) {
      this.lutError = e instanceof LutError ? e.message : `Couldn’t read ${f.name}: ${(e as Error).message}`;
      this.log(`lut error ${this.lutError}`);
    }
    this.applyLut();
  }

  /** Send the LUT state to the engine and refresh the panel. */
  private applyLut() {
    const l = this.lut;
    this.postEngine({ type: 'lut', lut: l && this.lutOn ? l : null, preview: this.lutPreview });
    this.debug.lut = l ? { name: l.name, title: l.title, size: l.size, on: this.lutOn, preview: this.lutPreview } : null;
    this.renderLut();
    this.renderExportFacts();
  }

  private renderLut() {
    const l = this.lut;
    const name = $('lut-name');
    name.textContent = l ? `${l.title}${l.title !== l.name ? ` · ${l.name}` : ''} · ${l.size}³` : 'No LUT · drop a .cube here, e.g. D-Log M → Rec.709';
    name.title = l ? l.name : '';
    name.classList.toggle('is-set', !!l);
    $('btn-lut').textContent = l ? 'Change…' : 'Load .cube…';
    $('btn-lut-clear').hidden = !l;
    $('row-lut-on').hidden = !l;
    $('row-lut-preview').hidden = !l || !this.lutOn;
    ($('in-lut-on') as HTMLInputElement).checked = this.lutOn;
    ($('in-lut-preview') as HTMLInputElement).checked = this.lutPreview;
    $('lut-note').textContent = l && this.lutOn ? 'LUT · Rec.709' : 'Camera colour';
    const err = $('lut-error');
    err.hidden = !this.lutError;
    err.textContent = this.lutError ?? '';
  }

  // ───────────────────────── scrub / play ─────────────────────────

  private seek(p: number) {
    const c = this.clip; if (!c || !c.frames) return;
    p = Math.max(0, Math.min(c.frames - 1, Math.round(p)));
    c.pres = p;
    this.renderPlayhead();
    if (this.exporting) return;
    if (this.seekBusy) { this.seekPending = p; return; }
    this.seekBusy = true;
    this.postEngine({ type: 'seek', pres: p });
    clearTimeout(this.seekTimer);
    this.seekTimer = window.setTimeout(() => this.seekDone(), this.clip?.decoder?.software ? 6000 : 2500);
  }

  private seekDone() {
    clearTimeout(this.seekTimer);
    this.seekBusy = false;
    if (this.seekPending !== null) { const p = this.seekPending; this.seekPending = null; this.seek(p); }
  }

  private togglePlay() {
    const c = this.clip; if (!c || !c.frames || this.exporting) return;
    if (this.playing) { this.pause(); return; }
    const from = c.pres >= c.outP ? c.inP : c.pres;
    this.postEngine({ type: 'play', from, to: c.outP, loop: false });
  }

  private pause() { if (this.playing) this.postEngine({ type: 'pause' }); }

  // ───────────────────────── export ─────────────────────────

  private sinkKind(): SinkKind {
    if (this.forcedSink === 'fsa-test') return 'fsa';
    if (this.forcedSink === 'fsa' || this.forcedSink === 'opfs' || this.forcedSink === 'memory') return this.forcedSink;
    if (this.caps?.saveToDisk) return 'fsa';
    if (this.caps?.opfs) return 'opfs';
    return 'memory';
  }

  private outName(): string {
    const g = this.outGeo(), ts = this.timing();
    return exportFileName(this.clip!.file.name, {
      resized: this.prefs.size !== 'source' || this.prefs.aspect !== 'source', width: g?.outW, height: g?.outH,
      outFps: this.fpsChoice() === 'source' ? undefined : this.outFps(), srcFps: this.srcFps(), slowmo: ts.timing === 'slowmo',
      lut: !!this.lut && this.lutOn,
    });
  }

  /** Start the export of the current clip. `into`: a folder to write to without asking (batch). Returns whether it started. */
  private async startExport(into?: FileSystemDirectoryHandle | null): Promise<boolean> {
    const c = this.clip;
    if (!c || this.exporting || !c.plan) return false;
    this.pause();
    const kind = this.sinkKind();
    let handle: FileSystemFileHandle | undefined;
    let name = this.outName();
    if (this.batch?.running) { name = uniqueName(name, this.batch.names); this.batch.names.add(name); }
    if (into) {
      try {
        // never overwrite a file already in the folder: "x 2.mp4", …
        const have: string[] = [];
        // @ts-expect-error async iterator on FileSystemDirectoryHandle
        for await (const [n] of into.entries()) have.push(n);
        name = uniqueName(name, have);
        handle = await into.getFileHandle(name, { create: true });
      } catch (e) {
        this.fail(`Couldn’t create ${name} in the chosen folder: ${(e as Error).message}`);
        return false;
      }
    } else if (this.forcedSink === 'fsa-test') {
      handle = await (await navigator.storage.getDirectory()).getFileHandle(name, { create: true });
    } else if (kind === 'fsa') {
      try {
        handle = await (window as any).showSaveFilePicker({ suggestedName: name, types: [{ description: 'MP4 video', accept: { 'video/mp4': ['.mp4'] } }] });
      } catch (e) {
        if ((e as DOMException).name === 'AbortError') return false; // user closed the dialog
        this.toast('Couldn’t open the save dialog — the file will download instead.');
      }
    }
    const est = (this.bitrate() * this.outLength().seconds) / 8;
    const sink = handle ? { kind: 'fsa' as const, name: handle.name, handle } : { kind: (kind === 'fsa' ? (this.caps?.opfs ? 'opfs' : 'memory') : kind) as SinkKind, name };
    if (sink.kind === 'memory' && est > 2e9 && !this.batch?.running && !confirm(`This export will be about ${fmtBytes(est)}, which has to fit in memory in this browser. Continue?`)) return false;
    if (sink.kind === 'opfs') {
      // the file is written to browser storage first, then copied to Downloads: check there is room for it
      try {
        const { quota = Infinity, usage = 0 } = await navigator.storage.estimate();
        if (quota - usage < est * 1.1) {
          this.fail(`Not enough free space for this export: it needs about ${fmtBytes(est * 1.1)} of browser storage and ${fmtBytes(quota - usage)} is available. Free up disk space, choose a lower quality, or export a shorter range.`);
          return false;
        }
      } catch { /* estimate unavailable: go ahead */ }
    }
    const prevOut = this.batch?.running ? this.debug.result?.name : undefined;
    this.exporting = true;
    this.debug.exportState = 'running';
    this.debug.result = undefined; this.debug.error = undefined;
    this.log(`export start sink=${sink.kind}`);
    if (this.downloadUrl) { URL.revokeObjectURL(this.downloadUrl); this.downloadUrl = null; }
    this.lockControls(true);
    this.updateExportButton();
    this.showCard('progress');
    try { this.wakeLock = await (navigator as any).wakeLock?.request('screen') ?? null; } catch { this.wakeLock = null; }
    this.renderProgress({ phase: 'starting', done: 0, total: this.outLength().frames, fps: 0, etaS: NaN, elapsedS: 0, bytes: 0 });
    $('viewer').classList.remove('no-split');
    const settings: import('../io/protocol').ExportSettings = {
      // a batch keeps the previous clip's file in browser storage: its download may still be reading it
      keepOpfs: prevOut,
      bitrate: this.bitrate(), prefer: this.prefs.codec, first: c.inP, last: c.outP, includeAudio: true, sink,
      output: { size: this.sizeChoice(), aspect: this.prefs.aspect, fps: this.fpsChoice(), timing: this.timing().timing, motionBlur: this.blurActive() },
    };
    this.debug.exportSettings = { ...settings, sink: { kind: sink.kind, name: sink.name } };
    this.log(`export settings ${JSON.stringify(settings.output)} ${Math.round(settings.bitrate / 1e6)} Mb/s ${settings.prefer}`);
    this.postEngine({ type: 'export', settings });
    return true;
  }

  private renderProgress(p: RenderProgress) {
    const f = p.total ? p.done / p.total : 0;
    $('prog-label').textContent = p.phase === 'finalizing' ? 'Finishing the file' : p.phase === 'starting' ? 'Starting' : 'Stabilizing';
    $('prog-pct').textContent = `${Math.floor(f * 100)}%`;
    ($('prog-bar') as HTMLElement).style.width = `${(f * 100).toFixed(2)}%`;
    $('prog-fps').textContent = p.fps > 0 ? `${p.fps.toFixed(p.fps < 10 ? 1 : 0)} fps` : '— fps';
    $('prog-eta').textContent = p.phase === 'finalizing' ? 'writing…' : fmtEta(p.etaS);
    $('prog-bytes').textContent = fmtBytes(p.bytes);
    document.title = p.phase === 'done' ? 'Stillpoint' : `${Math.floor(f * 100)}% · Stillpoint`;
  }

  private releaseWakeLock() { void this.wakeLock?.release().catch(() => {}); this.wakeLock = null; }

  private async exportDone(r: RenderResult) {
    this.exporting = false;
    this.releaseWakeLock();
    this.debug.exportState = 'done';
    this.debug.result = { ...r, blob: null };
    document.title = 'Stillpoint — stabilize DJI footage in your browser';
    this.lockControls(false);
    this.updateExportButton();
    $('done-title').textContent = r.name;
    const sound = doneAudioNote(r);
    $('done-sub').textContent = `${r.width}×${r.height} · ${fmtFps(r.outFps)} fps · ${fmtDuration(r.durationS)} of video in ${fmtDuration(r.seconds)} · ${fmtBytes(r.bytes)}${sound ? ' · ' + sound : ''}`;
    const dl = $('btn-download') as HTMLAnchorElement;
    dl.hidden = true;
    try {
      let blob: Blob | null = null;
      if (r.sinkKind === 'opfs') blob = await getOpfsExport(r.name);
      else if (this.forcedSink === 'fsa-test') blob = await (await (await navigator.storage.getDirectory()).getFileHandle(r.name)).getFile();
      else if (r.sinkKind === 'memory') blob = r.blob;
      if (blob) {
        this.downloadUrl = URL.createObjectURL(blob);
        this.debug.downloadUrl = this.downloadUrl;
        dl.href = this.downloadUrl;
        dl.download = r.name;
        dl.hidden = false;
        dl.textContent = `Download · ${fmtBytes(blob.size)}`;
        if (new URLSearchParams(location.search).get('autodownload') !== '0') dl.click();
      } else {
        $('done-title').textContent = `Saved ${r.name}`;
      }
    } catch (e) {
      this.fail('The export finished but the file could not be opened for download: ' + (e as Error).message);
      return;
    }
    this.showCard('done');
  }
}

const LUT_PREFS_KEY = 'stillpoint.lut.v1';

/** The last LUT loaded, in this browser's private storage (OPFS): read (no argument), save, or forget (null). */
async function lutStore(v?: { name: string; text: string } | null): Promise<{ name: string; text: string } | null> {
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle('stillpoint-settings', { create: true });
    if (v === undefined) {
      const fh = await dir.getFileHandle('lut.json');
      const o = JSON.parse(await (await fh.getFile()).text()) as { name: string; text: string };
      return typeof o?.text === 'string' && typeof o.name === 'string' ? o : null;
    }
    if (v === null) { await dir.removeEntry('lut.json').catch(() => {}); return null; }
    const w = await (await dir.getFileHandle('lut.json', { create: true })).createWritable();
    await w.write(JSON.stringify(v));
    await w.close();
    return v;
  } catch { return null; }
}

function newAnalysisWorker(): Worker {
  return new Worker(new URL('../io/analysis.worker.ts', import.meta.url), { type: 'module', name: 'stillpoint-analysis' });
}

function newItem(file: File): BatchItem {
  return { file, state: 'waiting', fa: 0, fe: 0, t: {} };
}

function esc(s: string): string {
  return s.replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch]!);
}
