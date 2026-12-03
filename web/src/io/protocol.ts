/** Messages between the UI (main thread) and the two workers. */
import type { AspectChoice, Mp4Info, Plan, SizeChoice } from '../types';
import type { StabParams } from '../ui/contracts';
import type { RenderProgress, RenderResult } from './pipeline';
import type { SinkRequest } from './mux';
import type { CodecOption, OutCodec } from './encode';
import type { DecodeReport, RapKind, StreamFacts } from './decode';

/** What the UI needs to know about the telemetry (the full arrays stay in the analysis worker). */
export interface TelemetrySummary {
  camera: string;
  width: number;
  height: number;
  fps: number;
  frames: number;
  imuRate: number;
  hasHighrate: boolean;
  eisBaked: boolean;
  readoutS: number;
  lensModel: string;
  warnings: string[];
  medianExposureS: number;
  /** a gravity-referenced attitude is present (horizon lock possible) */
  gravity?: boolean;
  /** gyro health check (O4 Pro / O4 false bursts; gyrohealth.ts) */
  gyroHealth?: import('../gyrohealth').GyroHealthReport;
}

export interface PlanSummary {
  outW: number;
  outH: number;
  srcW: number;
  srcH: number;
  frames: number;
  /** median output focal length, px */
  outFx: number;
  /** approximate horizontal field of view of the output, degrees */
  hfovDeg: number;
  /** horizon lock v2: where it was available, how much of the needed leveling the crop allowed, median |roll| (deg) */
  horizon?: { fracAvailable: number; fracFullLevel: number | null; finalAbsRollP50: number | null; stage1AbsRollP50: number | null };
}

// ── analysis worker ──
export type AnalysisIn =
  | { type: 'analyze'; gen: number; file: File }
  | { type: 'plan'; gen: number; id: number; params: StabParams }
  /** run the timing self-calibration once for the current clip (src/timecal.ts; plans built after a confident
   *  result use the calibrated offset) */
  | { type: 'timecal'; gen: number }
  /** the same clip picked again after it became unreadable: check it matches (sample table) and read from it from now on */
  | { type: 'refile'; gen: number; file: File }
  /** test hook: the next `failures` reads of the current clip fail with NotFoundError (Infinity = the file is gone) */
  | { type: 'read-fault'; failures: number }
  /** vision second pass: per-record measurements from the engine (vision/measure.ts) -> fold -> corrected camera path
   *  for plans requested with params.vision (null = forget the correction) */
  | { type: 'vision'; gen: number; meas: Float64Array | null; stats?: import('../vision/analyze').VisionRunStats;
      /** test / A-B overrides of the fold parameters (?sp_vision_fold={json}) */
      fold?: Partial<import('../vision/fold').FoldParams> };

/** every analysis message carries `gen`: the clip it belongs to (messages for an older clip are dropped) */
export type AnalysisOut = ({ gen: number }) & (
  | { type: 'info'; info: Mp4Info }
  | { type: 'progress'; stage: 'telemetry' | 'plan' | 'timecal'; f: number; id?: number }
  | { type: 'timecal'; result: import('../timecal').TimecalResult }
  /** the vision fold is ready (plans with params.vision use it) or failed (ok false: gyro only) */
  | { type: 'vision'; ok: boolean; message?: string; diag?: import('../vision/fold').FoldDiagnostics; ms?: number }
  | { type: 'telemetry'; summary: TelemetrySummary }
  | { type: 'plan'; id: number; plan: Plan; summary: PlanSummary; ms: number }
  /** answer to 'refile': ok = same clip (same video samples / duration), now read from the new File */
  | { type: 'refiled'; ok: boolean; info?: Mp4Info; message?: string; unavailable?: boolean }
  /** unavailable: the file could not be READ (moved / card removed / iCloud evicted it), not a parse problem */
  | { type: 'error'; stage: 'open' | 'telemetry' | 'plan'; message: string; id?: number; unavailable?: boolean });

// ── engine worker ──
/** Output picture + timing of an export (see plan.ts outputGeometry and retime.ts buildSchedule). */
export interface OutputChoice {
  /** output size preset or {width} */
  size: SizeChoice;
  /** output aspect; the engine's plan must have been built for it (the UI re-plans when it changes) */
  aspect: AspectChoice;
  /** output frame rate ('source' = every source frame at its own time) */
  fps: number | 'source';
  /** 'realtime' = same duration, audio kept; 'slowmo' = every source frame at `fps`, audio dropped */
  timing: 'realtime' | 'slowmo';
  /** realtime only: synthetic 180° shutter from blended stabilized frames */
  motionBlur: boolean;
}

export interface ExportSettings {
  bitrate: number;
  prefer?: OutCodec;
  first: number;
  last: number;
  includeAudio: boolean;
  sink: SinkRequest;
  /** browser-storage (OPFS) export to keep when clearing the old ones (a batch's previous clip, maybe still downloading) */
  keepOpfs?: string;
  /** default: the plan's size at the source frame rate (the pre-options export) */
  output?: OutputChoice;
}

/** test / support switches, from the page URL (?sp_fault=hw-first&sp_stall=3000) */
export interface EngineDebug {
  /** simulate decoder failures (see decode.ts parseFault) */
  fault?: string;
  /** decoder stall watchdog, ms */
  stallMs?: number;
  /** motion blur renderer: 'shutter' (default: gyro sub-frame synthetic shutter) or 'frames' (plain frame blend) */
  blur?: 'shutter' | 'frames';
}

export type EngineIn =
  | { type: 'init'; before?: OffscreenCanvas; after?: OffscreenCanvas; debug?: EngineDebug }
  | { type: 'resize'; w: number; h: number }
  | { type: 'open'; file: File; info: Mp4Info }
  /** forget the open clip: stop its work, free its decoder, held frames and GPU plan (the batch's analysis lane) */
  | { type: 'close' }
  | { type: 'plan'; plan: Plan; id: number }
  | { type: 'seek'; pres: number }
  | { type: 'play'; from: number; to: number; loop: boolean }
  | { type: 'pause' }
  | { type: 'probe-encoder'; id: number; bitrate: number; prefer?: OutCodec; width: number; height: number; fps: number }
  | { type: 'export'; settings: ExportSettings }
  | { type: 'cancel' }
  /** vision second pass over presentation frames [first, last] (default: the whole clip) with the current plan */
  | { type: 'vision'; id: number; first?: number; last?: number }
  | { type: 'vision-cancel' }
  /** the same clip picked again after it became unreadable (checked by the UI + analysis worker): read from this File */
  | { type: 'refile'; file: File; info: Mp4Info }
  /** colour LUT (.cube) for exports (null = none); preview: the viewer's stabilized side shows it too */
  | { type: 'lut'; lut: import('../lut').CubeLut | null; preview: boolean }
  /** test hook: the next `failures` reads of the open clip fail with NotFoundError (Infinity = the file is gone) */
  | { type: 'read-fault'; failures: number };

export interface EngineCaps {
  webgpu: boolean;
  adapter: string;
  error?: string;
  /** GPUAdapterInfo fields, for diagnostics */
  adapterInfo?: { vendor?: string; architecture?: string; device?: string; description?: string };
  /** worker navigator.platform / hardwareConcurrency, for diagnostics */
  platform?: string;
  cores?: number;
}

/** Which video decoder the engine uses for the open clip (and why). */
export interface DecoderInfo {
  codec: string;
  /** decode variant id: 'hw', 'hw-nocolor', 'auto', 'sw', … */
  variant: string;
  /** 'hardware' | 'software' | 'automatic' | … */
  label: string;
  /** decoding (most likely) in software: slower */
  software: boolean;
  /** not the first choice: a pre-flight test or a runtime error made us fall back */
  fallback: boolean;
  /** the friendly one-line note to show when software decoding is in use because hardware failed */
  note?: string;
  facts: StreamFacts;
  /** what the clip's sync samples are (e.g. { idr: 102 }) */
  rap: Partial<Record<RapKind, number>>;
  preflight?: { ms: number; frames: number; tried: Array<{ variant: string; ok: boolean; ms: number; error?: string }> };
  hwSupported: boolean;
}

/** Diagnostics attached to a decode failure (the UI adds browser/GPU facts and offers "Copy details"). */
export type ErrorDetails = Partial<DecodeReport> & Record<string, unknown>;

export type EngineOut =
  | { type: 'ready'; caps: EngineCaps }
  | { type: 'opened'; frames: number; fps: number; duration: number; decoder: DecoderInfo; notes: string[] }
  | { type: 'open-error'; message: string; details?: ErrorDetails }
  | { type: 'decoder'; decoder: DecoderInfo }
  | { type: 'frame'; pres: number; t: number; hasWarp: boolean; ms: number }
  | { type: 'playing'; playing: boolean; stats?: { drawn: number; dropped: number; seconds: number } }
  | { type: 'plan-applied'; id: number }
  | { type: 'encoder'; id: number; codec: string | null; label: string; hardware: boolean; width: number; height: number; fps: number;
      /** every codec the picker offers, and whether this browser can encode it at this size / rate */
      options: CodecOption[] }
  | { type: 'export-progress'; p: RenderProgress }
  | { type: 'export-done'; result: RenderResult }
  | { type: 'export-error'; message: string; cancelled: boolean; details?: ErrorDetails }
  | { type: 'refiled'; ok: boolean }
  | { type: 'vision-progress'; id: number; done: number; total: number; fps: number }
  | { type: 'vision-done'; id: number; meas: Float64Array; stats: import('../vision/analyze').VisionRunStats }
  /** cancelled: stopped on request; unavailable: the file could not be read */
  | { type: 'vision-error'; id: number; message: string; cancelled: boolean; unavailable?: boolean }
  | { type: 'error'; message: string; details?: ErrorDetails };
