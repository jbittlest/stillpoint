/// <reference lib="webworker" />
/**
 * Timing self-calibration worker (src/timecal.ts), spawned by the analysis worker once per clip: decodes the chosen
 * windows (WebCodecs, its own decoder), scales every frame to a 640-px grey image (OffscreenCanvas), tracks it (KLT)
 * and fits the picture <-> gyro offset. Never blocks the analysis worker's re-plans; any failure = metadata kept.
 */
import type { Mp4Info, Telemetry } from '../types';
import { mainVideoTrack, readSamples, videoDecoderConfig } from '../mp4';
import { isReadFailure } from '../fileread';
import { OrientationSeries } from '../so3';
import { chooseWindows, defaultTimecalParams, fitOffset, gyroPredictor, KltTracker, scaleLens, type TimecalResult,
         type TimecalWindow, TIMECAL_WEB_VERSION, windowFrames, windowOfObs } from '../timecal';

export type TimecalIn = { file: Blob; info: Mp4Info; tel: Telemetry };
export type TimecalOut = { type: 'progress'; f: number } | { type: 'result'; result: TimecalResult };

const post = (m: TimecalOut) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m);
const skip = (status: string): TimecalResult => ({ version: TIMECAL_WEB_VERSION, status, applied: false, offsetS: 0, reasons: [status] });

/** Decode presentation frames [start, start+n) of the main video track; calls onGray(k, grey) in order. */
async function decodeWindow(file: Blob, info: Mp4Info, w: TimecalWindow, W: number, H: number,
                            onGray: (k: number, g: Uint8Array) => void, hw: HardwareAcceleration): Promise<void> {
  const vt = mainVideoTrack(info);
  const n = vt.sampleCount;
  // presentation index -> sample (decode order)
  const ord = Array.from({ length: n }, (_, i) => i).sort((a, b) => vt.cts[a] - vt.cts[b]);
  const want = ord.slice(w.start, w.start + w.n);
  const lo = Math.min(...want), hi = Math.max(...want);
  let i0 = lo;
  while (i0 > 0 && !vt.sync[i0]) i0--;
  const i1 = Math.min(n - 1, hi + 8);
  const ptsOf = new Map<number, number>();
  for (let k = w.start; k < w.start + w.n; k++) ptsOf.set(Math.round(vt.cts[ord[k]] * 1e6), k);
  const cv = new OffscreenCanvas(W, H);
  const ctx = cv.getContext('2d', { willReadFrequently: true })!;
  let err: unknown = null;
  const got = new Map<number, Uint8Array>();
  let next = w.start;
  const dec = new VideoDecoder({
    output: f => {
      try {
        const k = ptsOf.get(f.timestamp);
        if (k !== undefined) {
          ctx.drawImage(f, 0, 0, W, H);
          const px = ctx.getImageData(0, 0, W, H).data;
          const g = new Uint8Array(W * H);
          for (let i = 0; i < W * H; i++) g[i] = (77 * px[4 * i] + 150 * px[4 * i + 1] + 29 * px[4 * i + 2]) >> 8;
          got.set(k, g);
          while (got.has(next)) { onGray(next, got.get(next)!); got.delete(next); next++; }
        }
      } catch (e) { err ??= e; } finally { f.close(); }
    },
    error: e => { err ??= e; },
  });
  dec.configure({ ...videoDecoderConfig(vt), hardwareAcceleration: hw });
  try {
    for (let a = i0; a <= i1 && !err; a += 32) {
      const cnt = Math.min(32, i1 + 1 - a);
      const data = await readSamples(file, vt, a, cnt);
      for (let j = 0; j < cnt; j++) {
        const s = a + j;
        dec.decode(new EncodedVideoChunk({ type: vt.sync[s] ? 'key' : 'delta', timestamp: Math.round(vt.cts[s] * 1e6), data: data[j] }));
      }
      while (dec.decodeQueueSize > 16 && !err) await new Promise(r => setTimeout(r, 2));
    }
    if (!err) await dec.flush();
  } finally {
    if (dec.state !== 'closed') dec.close();
  }
  if (err) throw err;
  while (got.has(next)) { onGray(next, got.get(next)!); got.delete(next); next++; }
}

/** Decode + track + fit (the worker's job; exported for the headless harness). */
export async function runTimecal(file: Blob, info: Mp4Info, tel: Telemetry,
                                 onProgress?: (f: number) => void): Promise<TimecalResult> {
  if (tel.eisBaked) return skip('skipped: in-camera EIS baked into the picture');
  if (!tel.hasHighrate || !(tel.readoutS > 0)) return skip('skipped: needs the high-rate gyro and a readout time');
  const p = defaultTimecalParams();
  const t0 = performance.now();
  const ser = new OrientationSeries(tel.imuT, tel.imuQ);
  const windows = chooseWindows(tel, ser, p.nWindows, windowFrames(tel, p), p.width);
  if (!windows.length) return skip('no window with enough rotation');
  const W = p.width, H = Math.round(tel.height * W / tel.width);
  const lensA = scaleLens(tel.lens, W / tel.width);
  const tracker = new KltTracker(W, H, gyroPredictor(tel, ser, lensA), p.maxPoints);
  const total = windows.reduce((a, w) => a + w.n, 0);
  let done = 0;
  for (const w of windows) {
    const onGray = (k: number, g: Uint8Array) => { tracker.push(k, g); if (++done % 30 === 0) onProgress?.(done / total); };
    try { await decodeWindow(file, info, w, W, H, onGray, 'no-preference'); }
    catch (e0) {
      // the file can't be read (moved / gone): not a decoder problem, don't try another decoder
      if (isReadFailure(e0)) return skip(`skipped: the video file could not be read (${(e0 as Error)?.message ?? e0})`);
      // a GPU decoder that fails on this stream: software (H.264; Chrome has no software HEVC)
      try { await decodeWindow(file, info, w, W, H, onGray, 'prefer-software'); }
      catch (e) { return skip(`skipped: could not decode the calibration frames (${(e as Error)?.message ?? e})`); }
    }
  }
  const obs = tracker.result();
  const res = fitOffset(tel, obs, windowOfObs(obs, windows), windows, p);
  res.seconds = (performance.now() - t0) / 1000;
  return res;
}

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) (self as unknown as Worker).onmessage = (ev: MessageEvent<TimecalIn>) => {
  runTimecal(ev.data.file, ev.data.info, ev.data.tel, f => post({ type: 'progress', f })).then(result => post({ type: 'result', result }),
    e => post({ type: 'result', result: skip(`failed: ${(e as Error)?.message ?? e}`) }));
};
