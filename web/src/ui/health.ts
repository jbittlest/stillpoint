/**
 * Plain-language gyro-health notes and per-camera defaults for the clip panel (APP). The telemetry parser's warnings
 * are engine diagnostics (kept verbatim in the collapsible clip details); the ones a user can act on, or should know
 * before trusting the result, are translated here.
 */

/** Full-frame fill default per camera, as the desktop engine (app_bridge.CAMERA_OPTION_DEFAULTS, gate v6): on for the
 *  DJI O3 only (OA4 / O4 Pro: the fill did not pass the scoreboard). */
export function fillDefaultFor(camera: string | null | undefined): boolean {
  return /^DJI O3\b/.test(camera ?? '');
}

/** "Max smoothness" (vision second pass) default per camera: on for the DJI O3 only. On the O4 Pro / Osmo Action 4
 *  (1 kHz attitude) web v9's reliability gate keeps the pass harmless but it does not help there (work/gate/web_v9). */
export function visionDefaultFor(camera: string | null | undefined): boolean {
  return /^DJI O3\b/.test(camera ?? '');
}

export interface GyroNote { level: 'info' | 'warn'; text: string }

const RULES: Array<[RegExp, (m: RegExpMatchArray) => GyroNote]> = [
  [/IMU blocks do not tile a uniform grid/, () => ({ level: 'warn',
    text: 'Some gyro samples are missing or out of step in this clip (a damaged or interrupted recording?). Expect a glitch around those moments.' })],
  [/(\d+)% of attitude samples repeat \(held stream\)/, m => ({ level: 'warn',
    text: `This camera wrote its gyro at a lower rate than it reports (${m[1]}% of the samples are repeats). Stillpoint corrected the timing, but that correction is not verified for this camera.` })],
  [/djmd samples (\d+) != video frames (\d+)/, m => ({ level: 'warn',
    text: `The gyro track has ${m[1]} entries for ${m[2]} video frames, so the two were matched from the start. If the end of the clip wobbles, the copy may be incomplete.` })],
  [/frame clock jumps/, () => ({ level: 'info',
    text: 'This file joins several recordings. Each part is stabilized on its own.' })],
  [/exposures between 4\.6 ms and 1\/61 s/, () => ({ level: 'info',
    text: 'Many frames use a shutter between about 1/220 and 1/61 s, where this camera’s picture timing is interpolated rather than measured. Fast moves may keep a little wobble.' })],
  [/OA4 clip with varying exposure/, () => ({ level: 'info',
    text: 'The shutter speed changes during this clip (auto exposure). The timing follows every frame’s own exposure.' })],
  [/lens differs from the known/, () => ({ level: 'info',
    text: 'The lens calibration in this file differs from the usual one for this camera (another mode or firmware). The file’s own values are used.' })],
  [/unknown DJI product/, () => ({ level: 'warn',
    text: 'Unrecognised DJI camera: a generic timing model is used, so the result may be less steady than on a supported camera.' })],
  [/per-frame camera attitude present but invalid/, () => ({ level: 'info',
    text: 'The per-frame attitude in this file is empty; the high-rate gyro is used on its own.' })],
];

/** User-facing notes for the parser warnings that matter (deduplicated, in rule order). */
export function gyroHealthNotes(warnings: readonly string[]): GyroNote[] {
  const out: GyroNote[] = [];
  const seen = new Set<string>();
  for (const [re, mk] of RULES) {
    for (const w of warnings) {
      const m = w.match(re);
      if (!m) continue;
      const n = mk(m);
      if (!seen.has(n.text)) { seen.add(n.text); out.push(n); }
      break;
    }
  }
  return out;
}

/** The clip panel's 'Timing' fact for the timing self-calibration (src/timecal.ts); null = nothing to show. */
export function timingFact(r: { status: string; applied: boolean; offsetMs?: number; sigmaMs?: number } | undefined,
                           asked: boolean): string | null {
  if (!r) return asked ? 'Checking against the picture…' : null;
  const ms = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)} ms`;
  if (r.applied && r.offsetMs !== undefined) return `Corrected by ${ms(r.offsetMs)} (measured on the picture)`;
  if (r.status === 'ok' && r.offsetMs !== undefined) {
    return Math.abs(r.offsetMs) < 0.1 ? 'Camera timing confirmed by the picture' : `Camera timing kept (picture suggests ${ms(r.offsetMs)}, not certain)`;
  }
  if (/no window with enough rotation/.test(r.status)) return 'Camera timing (too little motion to check)';
  return 'Camera timing (not checked)';
}
