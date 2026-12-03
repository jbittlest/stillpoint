/**
 * Batch scheduling (pure: no DOM, no workers — unit-tested in test/batchsched.test.ts).
 *
 * A batch runs clips through two stages: ANALYSE (gyro parse, plan, timing calibration, the "Max smoothness" vision
 * pass) and EXPORT (decode + warp + encode). The page has one export lane (the engine worker that owns the preview)
 * and, when the computer can take it, one look-ahead analysis lane (a second, headless pair of workers): while clip N
 * exports, clip N+1 is analysed. `decide` says what to start next; `choosePolicy` picks how much runs at once;
 * `batchProgress` turns per-clip stage fractions into an overall fraction and an ETA.
 */

export type ItemState = 'waiting' | 'analysing' | 'ready' | 'exporting' | 'done' | 'skipped' | 'failed' | 'cancelled';

export interface Policy {
  /** exports at once (the page has one export lane: 1) */
  exports: number;
  /** clips the look-ahead lane may hold analysed or be analysing at once, besides the one exporting (0 = sequential:
   *  analyse a clip only when nothing else is in flight). The lane analyses one clip at a time. */
  ahead: number;
  /** why this policy (shown in the batch facts / diagnostics) */
  reason: string;
}

export const SEQUENTIAL: Policy = { exports: 1, ahead: 0, reason: 'sequential' };

const FINISHED: ReadonlySet<ItemState> = new Set(['done', 'skipped', 'failed', 'cancelled']);
export const isFinished = (s: ItemState) => FINISHED.has(s);

export interface SchedItem {
  state: ItemState;
  /** where it is / was analysed: the page itself ('main') or the look-ahead lane ('prep') */
  lane?: 'main' | 'prep';
}

export interface Decision {
  /** item to start exporting (it is 'ready'), or null */
  export: number | null;
  /** item to start analysing (it is 'waiting'), or null — in the lane when policy.ahead > 0, else in the page */
  analyse: number | null;
}

/**
 * What to start now, in queue order. At most `policy.exports` exports run at once. With a look-ahead lane
 * (ahead > 0) the lane analyses one clip at a time and keeps going while fewer than `ahead` clips are analysed-and-
 * waiting or being analysed — so the export never waits for an analysis that could have run earlier, and only a
 * bounded number of clips is ever held prepared (each holds its gyro data, not its video). With ahead = 0 a clip is
 * analysed only when nothing else is in flight: strictly one clip after another.
 */
export function decide(items: readonly SchedItem[], policy: Policy): Decision {
  const states = items.map(i => i.state);
  const n = (s: ItemState) => states.filter(x => x === s).length;
  const exporting = n('exporting');
  let exp: number | null = null;
  if (exporting < Math.max(1, policy.exports)) {
    const i = states.indexOf('ready');
    if (i >= 0) exp = i;
  }
  // (the item just picked for export moves ready -> exporting)
  const held = n('analysing') + n('ready') - (exp !== null ? 1 : 0);
  let an: number | null = null;
  const next = states.indexOf('waiting');
  if (next >= 0) {
    if (policy.ahead <= 0) {
      if (held === 0 && exporting === 0 && exp === null) an = next;
    } else {
      const laneBusy = items.some(i => i.state === 'analysing' && i.lane === 'prep');
      if (!laneBusy && held < policy.ahead) an = next;
    }
  }
  return { export: exp, analyse: an };
}

/** Nothing left to start and nothing running. */
export function batchIdle(states: readonly ItemState[]): boolean {
  return states.every(s => isFinished(s));
}

export interface Env {
  /** navigator.hardwareConcurrency */
  cores?: number;
  /** navigator.deviceMemory (GB, Chrome / Edge only; capped at 8 by the browser) */
  memoryGB?: number;
  /** WebGPU device in the render worker */
  webgpu: boolean;
  /** the open clip decodes in software (CPU-heavy: a second decoder would fight the export for the CPU) */
  softwareDecode?: boolean;
  /** the vision pass runs on every clip (analysis then takes about as long as the export) */
  vision?: boolean;
  /** ?sp_batch=seq|ahead (tests / support) */
  force?: string | null;
}

/**
 * How much runs at once. One export at a time always (two exports at once measured 1.04x on an M4 Pro — one media
 * engine — and weaker GPUs / Windows hardware decoders have small frame pools; exports to browser storage also share
 * one folder). A look-ahead lane analyses the next clips when the computer has the cores, memory and GPU for a second
 * decoder + tracker next to the export. Anything else, or any error in the lane while the batch runs, is sequential.
 */
export function choosePolicy(e: Env): Policy {
  if (e.force === 'seq') return { ...SEQUENTIAL, reason: 'sequential (forced)' };
  if (e.force === 'ahead') return { exports: 1, ahead: 2, reason: 'analyse ahead (forced)' };
  if (!e.webgpu) return { ...SEQUENTIAL, reason: 'sequential: no WebGPU in the render worker' };
  const cores = e.cores ?? 0;
  if (cores < 4) return { ...SEQUENTIAL, reason: `sequential: ${cores || 'unknown'} CPU threads` };
  if (e.memoryGB !== undefined && e.memoryGB < 4) return { ...SEQUENTIAL, reason: `sequential: ${e.memoryGB} GB memory` };
  if (e.softwareDecode && cores < 8) return { ...SEQUENTIAL, reason: 'sequential: software video decoding on a small CPU' };
  // without the vision pass a clip's analysis (gyro, plan, timing check) is much shorter than its export: one clip
  // ahead keeps the export busy, and a second would only compete with it for the decoder and the CPU
  if (cores < 8 || (e.memoryGB !== undefined && e.memoryGB < 8) || e.vision === false) return { exports: 1, ahead: 1, reason: 'one export + one clip analysed ahead' };
  return { exports: 1, ahead: 2, reason: 'one export + up to two clips analysed ahead' };
}

export interface ProgressItem {
  state: ItemState;
  /** relative size of the clip's work (e.g. its file size; durations are only known once a clip is opened) */
  weight: number;
  /** analysis fraction 0..1 */
  fa: number;
  /** export fraction 0..1 */
  fe: number;
}

/** share of a clip's work that is analysis (with / without the vision pass, which decodes the whole clip once) */
export const analysisShare = (vision: boolean) => (vision ? 0.4 : 0.1);

/** One clip's fraction done. */
export function itemFraction(it: ProgressItem, vision: boolean): number {
  if (isFinished(it.state)) return 1;
  const a = analysisShare(vision);
  const fa = it.state === 'ready' || it.state === 'exporting' ? 1 : clamp01(it.fa);
  const fe = it.state === 'exporting' ? clamp01(it.fe) : 0;
  return a * fa + (1 - a) * fe;
}

/**
 * Overall fraction (weighted by clip size) and ETA (s; NaN until there is enough to go on). A clip that was skipped
 * or failed counts as done: its work is gone, not waiting. The ETA extrapolates the rate so far over what is left;
 * `baseF` is the fraction already done when the batch started (the first clip is analysed before the start).
 */
export function batchProgress(items: readonly ProgressItem[], vision: boolean, elapsedS: number, baseF = 0): { f: number; etaS: number } {
  const tot = items.reduce((s, i) => s + Math.max(0, i.weight), 0);
  if (!tot) return { f: items.length ? 1 : 0, etaS: NaN };
  const f = items.reduce((s, i) => s + Math.max(0, i.weight) * itemFraction(i, vision), 0) / tot;
  const run = f - baseF;
  const etaS = elapsedS > 3 && run > 0.02 && f < 1 ? (elapsedS * (1 - f)) / run : f >= 1 ? 0 : NaN;
  return { f, etaS };
}

const clamp01 = (x: number) => (Number.isFinite(x) ? Math.max(0, Math.min(1, x)) : 0);

/** A clip-level reason a batch item is skipped (it can't be stabilized at all) rather than failed. */
export function isSkipReason(why: string): boolean {
  return /gyro|EIS|decoded on this computer/i.test(why);
}
