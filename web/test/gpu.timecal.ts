// Timing self-calibration on real footage in headless Chrome (the deliverable path: WebCodecs decode of the windows,
// 640-px grey via OffscreenCanvas, KLT, fit — src/io/timecal.worker.ts runTimecal). Driven by test/gpu.harness.ts:
//   timecal [clip,...] [+inject]   per clip: the result on the camera's own timing (expected: not applied), and with
//                                  +inject the frame times shifted by +1 ms (expected: found ~ -1 ms; applied when confident).
import { openMp4 } from '../src/mp4';
import { loadTelemetry } from '../src/telemetry';
import { shiftTelemetry } from '../src/timecal';
import { runTimecal } from '../src/io/timecal.worker';
import type { HarnessCtx } from './gpu.scaled';

async function rangeBlob(url: string): Promise<Blob> {
  const r = await fetch(url, { headers: { Range: 'bytes=0-0' } });
  const m = /\/(\d+)$/.exec(r.headers.get('Content-Range') || '');
  if (r.status !== 206 || !m) throw new Error(`range probe ${url}: HTTP ${r.status}`);
  const size = +m[1];
  const mk = (s: number, e: number): any => ({
    size: e - s,
    slice: (a = 0, b = e - s) => mk(s + a, s + Math.min(b, e - s)),
    arrayBuffer: async () => {
      if (e <= s) return new ArrayBuffer(0);
      const q = await fetch(url, { headers: { Range: `bytes=${s}-${e - 1}` } });
      if (q.status !== 206) throw new Error(`range ${s}-${e}: HTTP ${q.status}`);
      return q.arrayBuffer();
    },
  });
  return mk(0, size) as Blob;
}

export async function runTimecalMode(ctx: HarnessCtx): Promise<Record<string, unknown>> {
  const clips = ctx.args.length ? ctx.args : ['DJI_0034.MP4'];
  const res: Record<string, any> = {};
  const fail: string[] = [];
  for (const clip of clips) {
    const blob = await rangeBlob(`/__clips/${encodeURIComponent(clip)}`);
    const info = await openMp4(blob);
    const tel = await loadTelemetry(blob, info);
    const pick = (r: any) => ({ status: r.status, applied: r.applied, offsetMs: r.offsetMs, sigmaMs: r.sigmaMs, coarseMs: r.coarseMs,
      perWindowMs: r.perWindowMs, gainIn: r.gainIn, heldout: r.heldout, hf: r.hf, reasons: r.reasons, nDeltas: r.nDeltas,
      windows: r.windows?.map((w: any) => [w.start, w.n]), seconds: r.seconds });
    const a = pick(await runTimecal(blob, info, tel));
    res[clip] = { own: a };
    ctx.log(clip, 'own timing', JSON.stringify(a));
    if (ctx.flags.has('inject')) {
      const b = pick(await runTimecal(blob, info, shiftTelemetry(tel, 0.001)));
      res[clip].inject1ms = b;
      ctx.log(clip, '+1 ms injected', JSON.stringify(b));
      // the estimate must re-find it; applying it also needs the confidence checks (on O3 low fast flight the windows
      // can disagree by more than the 0.1 ms sigma limit -> found but held back, like the desktop's jackknife)
      if (!(Math.abs(b.offsetMs + 1) < 0.15)) fail.push(`${clip}: injected +1 ms not re-found (${b.offsetMs?.toFixed(3)} ms)`);
      if (a.applied) fail.push(`${clip}: applied a correction to the camera's own timing (${a.offsetMs?.toFixed(3)} ms)`);
      res[clip].injectApplied = b.applied;
    }
  }
  res.pass = fail.length === 0;
  if (fail.length) res.error = fail.join('; ');
  return res;
}
