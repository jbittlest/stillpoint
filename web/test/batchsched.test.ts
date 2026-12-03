// Batch scheduler (src/ui/batchsched.ts): what starts when, the concurrency policy, overall progress + ETA.
import { describe, expect, it } from 'vitest';
import { batchIdle, batchProgress, choosePolicy, decide, isSkipReason, itemFraction, SEQUENTIAL, type ItemState, type Policy } from '../src/ui/batchsched';

const AHEAD1: Policy = { exports: 1, ahead: 1, reason: 'test' };
const AHEAD: Policy = { exports: 1, ahead: 2, reason: 'test' };
type It = { state: ItemState; lane?: 'main' | 'prep' };
const W = (n: number): It[] => Array.from({ length: n }, () => ({ state: 'waiting' }));
const S = (...xs: Array<ItemState | [ItemState, 'main' | 'prep']>): It[] => xs.map(x => (Array.isArray(x) ? { state: x[0], lane: x[1] } : { state: x, lane: 'prep' }));

/**
 * Run a whole batch through `decide`. Stage durations (time units) per kind; events are recorded in time order.
 * Checks the invariants after every decision.
 */
function simulate(n: number, policy: Policy, o: { analyse?: number; export?: number; outcome?: (i: number) => 'ok' | 'skip'; first?: 'ready' } = {}) {
  const items = W(n);
  if (o.first) items[0] = { state: 'ready', lane: 'main' };
  const log: string[] = [];
  const running: Array<{ i: number; kind: 'a' | 'e'; end: number }> = [];
  let t = 0;
  const ends: Record<string, number> = {};
  for (let guard = 0; guard < 1000; guard++) {
    for (;;) {
      const d = decide(items, policy);
      if (d.export === null && d.analyse === null) break;
      if (d.export !== null) { items[d.export].state = 'exporting'; running.push({ i: d.export, kind: 'e', end: t + (o.export ?? 3) }); log.push(`e${d.export}@${t}`); }
      if (d.analyse !== null) { items[d.analyse] = { state: 'analysing', lane: policy.ahead > 0 ? 'prep' : 'main' }; running.push({ i: d.analyse, kind: 'a', end: t + (o.analyse ?? 2) }); log.push(`a${d.analyse}@${t}`); }
      const count = (s: ItemState) => items.filter(x => x.state === s).length;
      expect(count('exporting')).toBeLessThanOrEqual(Math.max(1, policy.exports));
      expect(items.filter(x => x.state === 'analysing' && x.lane === 'prep').length).toBeLessThanOrEqual(1);
      if (policy.ahead > 0) expect(count('analysing') + count('ready')).toBeLessThanOrEqual(policy.ahead + 1);
      else expect(count('exporting') + count('analysing') + count('ready')).toBeLessThanOrEqual(1);
    }
    if (!running.length) break;
    running.sort((a, b) => a.end - b.end || (a.kind === 'e' ? -1 : 1));
    const r = running.shift()!;
    t = r.end;
    ends[`${r.kind}${r.i}`] = t;
    if (r.kind === 'a') items[r.i].state = o.outcome?.(r.i) === 'skip' ? 'skipped' : 'ready';
    else items[r.i].state = 'done';
  }
  return { st: items.map(i => i.state), log, t, ends };
}

describe('decide', () => {
  it('sequential: analyse, export, then the next clip', () => {
    const { st, log, t } = simulate(3, SEQUENTIAL);
    expect(log).toEqual(['a0@0', 'e0@2', 'a1@5', 'e1@7', 'a2@10', 'e2@12']);
    expect(st).toEqual(['done', 'done', 'done']);
    expect(t).toBe(15);
  });

  it('look-ahead: the next clip is analysed while the previous one exports', () => {
    const { st, log, ends, t } = simulate(4, AHEAD);
    expect(log.slice(0, 3)).toEqual(['a0@0', 'e0@2', 'a1@2']);
    // every analysis after the first overlaps the export before it
    expect(ends.a1).toBeLessThan(ends.e0);
    expect(st.every(s => s === 'done')).toBe(true);
    // export-bound: 2 (first analysis) + 4 x 3 (exports)
    expect(t).toBe(14);
  });

  it('analysis-bound batches keep the lane busy (up to `ahead` clips held)', () => {
    // analysis 4, export 1: the lane never waits for the exports
    const { t, log } = simulate(4, AHEAD, { analyse: 4, export: 1 });
    expect(log.filter(x => x[0] === 'a')).toEqual(['a0@0', 'a1@4', 'a2@8', 'a3@12']);
    expect(t).toBe(17);
    // export-bound with one ahead: the lane waits for a slot (bounded memory)
    const r1 = simulate(4, AHEAD1, { analyse: 1, export: 4 });
    expect(r1.t).toBe(17);
  });

  it('exports in queue order and never more than one at a time', () => {
    const { log } = simulate(5, AHEAD);
    expect(log.filter(x => x[0] === 'e').map(x => x.split('@')[0])).toEqual(['e0', 'e1', 'e2', 'e3', 'e4']);
  });

  it('a skipped clip does not stop the rest', () => {
    const { st } = simulate(4, AHEAD, { outcome: i => (i === 1 ? 'skip' : 'ok') });
    expect(st).toEqual(['done', 'skipped', 'done', 'done']);
    expect(simulate(4, SEQUENTIAL, { outcome: i => (i === 0 ? 'skip' : 'ok') }).st).toEqual(['skipped', 'done', 'done', 'done']);
  });

  it('the open clip analysed before the start exports at once while the lane starts on the next', () => {
    expect(decide(S(['ready', 'main'], 'waiting', 'waiting'), AHEAD)).toEqual({ export: 0, analyse: 1 });
    expect(decide(S(['ready', 'main'], 'waiting', 'waiting'), SEQUENTIAL)).toEqual({ export: 0, analyse: null });
    // still analysing in the page (e.g. its Max smoothness pass): the lane starts anyway
    expect(decide(S(['analysing', 'main'], 'waiting', 'waiting'), AHEAD)).toEqual({ export: null, analyse: 1 });
    expect(decide(S(['analysing', 'main'], 'waiting'), SEQUENTIAL)).toEqual({ export: null, analyse: null });
    const { log } = simulate(3, AHEAD, { first: 'ready' });
    expect(log.slice(0, 2)).toEqual(['e0@0', 'a1@0']);
  });

  it('bounds what is held prepared', () => {
    expect(decide(S('exporting', 'ready', 'ready', 'waiting'), AHEAD)).toEqual({ export: null, analyse: null });
    expect(decide(S('exporting', 'ready', 'waiting'), AHEAD)).toEqual({ export: null, analyse: 2 });
    expect(decide(S('exporting', 'ready', 'waiting'), AHEAD1)).toEqual({ export: null, analyse: null });
    expect(decide(S('exporting', 'analysing', 'waiting'), AHEAD)).toEqual({ export: null, analyse: null }); // one at a time
    expect(decide(S('done', 'ready', 'ready', 'waiting'), AHEAD)).toEqual({ export: 1, analyse: 3 });
  });

  it('sequential waits for the export before analysing', () => {
    expect(decide(S('exporting', 'waiting'), SEQUENTIAL)).toEqual({ export: null, analyse: null });
    expect(decide(S('done', 'waiting'), SEQUENTIAL)).toEqual({ export: null, analyse: 1 });
  });

  it('switching to sequential mid-batch (a lane problem) exports what is analysed, then one after another', () => {
    // a clip handed back to the page ('waiting') while another exports: nothing new until that export ends
    expect(decide(S('exporting', 'waiting', 'waiting'), SEQUENTIAL)).toEqual({ export: null, analyse: null });
    // an analysed clip still exports first
    expect(decide(S('done', 'ready', 'waiting'), SEQUENTIAL)).toEqual({ export: 1, analyse: null });
    expect(decide(S('done', 'done', 'waiting'), SEQUENTIAL)).toEqual({ export: null, analyse: 2 });
  });

  it('idle when every clip is finished', () => {
    expect(batchIdle(['done', 'skipped', 'failed', 'cancelled'])).toBe(true);
    expect(batchIdle(['done', 'ready'])).toBe(false);
    expect(decide(S('done', 'failed'), AHEAD)).toEqual({ export: null, analyse: null });
  });
});

describe('choosePolicy', () => {
  it('analyses ahead on a capable computer, never two exports', () => {
    const p = choosePolicy({ cores: 14, memoryGB: 8, webgpu: true });
    expect(p.exports).toBe(1);
    expect(p.ahead).toBe(2);
    expect(choosePolicy({ cores: 6, memoryGB: 8, webgpu: true }).ahead).toBe(1);
    expect(choosePolicy({ cores: 12, memoryGB: 4, webgpu: true }).ahead).toBe(1);
    // without the vision pass the analysis is short: one ahead is enough
    expect(choosePolicy({ cores: 14, memoryGB: 8, webgpu: true, vision: false }).ahead).toBe(1);
    expect(choosePolicy({ cores: 14, memoryGB: 8, webgpu: true, vision: true }).ahead).toBe(2);
  });
  it('sequential without WebGPU, on small CPUs, little memory, or software decoding on a small CPU', () => {
    expect(choosePolicy({ cores: 14, webgpu: false }).ahead).toBe(0);
    expect(choosePolicy({ cores: 2, webgpu: true }).ahead).toBe(0);
    expect(choosePolicy({ cores: undefined, webgpu: true }).ahead).toBe(0);
    expect(choosePolicy({ cores: 8, memoryGB: 2, webgpu: true }).ahead).toBe(0);
    expect(choosePolicy({ cores: 4, webgpu: true, softwareDecode: true }).ahead).toBe(0);
    expect(choosePolicy({ cores: 12, webgpu: true, softwareDecode: true }).ahead).toBe(2);
    // Safari / Firefox have no deviceMemory: not a reason to go sequential
    expect(choosePolicy({ cores: 8, webgpu: true }).ahead).toBe(2);
  });
  it('can be forced (tests / support)', () => {
    expect(choosePolicy({ cores: 14, webgpu: true, force: 'seq' }).ahead).toBe(0);
    expect(choosePolicy({ cores: 2, webgpu: false, force: 'ahead' }).ahead).toBe(2);
  });
});

describe('progress', () => {
  it('per clip: analysis then export, finished = 1', () => {
    expect(itemFraction({ state: 'waiting', weight: 1, fa: 0, fe: 0 }, true)).toBe(0);
    expect(itemFraction({ state: 'analysing', weight: 1, fa: 0.5, fe: 0 }, true)).toBeCloseTo(0.2);
    expect(itemFraction({ state: 'ready', weight: 1, fa: 0.3, fe: 0 }, true)).toBeCloseTo(0.4);
    expect(itemFraction({ state: 'exporting', weight: 1, fa: 0, fe: 0.5 }, true)).toBeCloseTo(0.7);
    expect(itemFraction({ state: 'exporting', weight: 1, fa: 0, fe: 0.5 }, false)).toBeCloseTo(0.55);
    expect(itemFraction({ state: 'skipped', weight: 1, fa: 0, fe: 0 }, true)).toBe(1);
    expect(itemFraction({ state: 'analysing', weight: 1, fa: NaN, fe: 0 }, true)).toBe(0);
  });
  it('overall: weighted by size; ETA from the rate so far', () => {
    const items = [
      { state: 'done' as const, weight: 3, fa: 1, fe: 1 },
      { state: 'waiting' as const, weight: 1, fa: 0, fe: 0 },
    ];
    const p = batchProgress(items, true, 30);
    expect(p.f).toBeCloseTo(0.75);
    expect(p.etaS).toBeCloseTo(10);      // 75 % in 30 s -> 25 % in 10 s
    expect(batchProgress(items, true, 1).etaS).toBeNaN();   // too early to tell
    expect(batchProgress([{ state: 'done', weight: 1, fa: 1, fe: 1 }], true, 10)).toEqual({ f: 1, etaS: 0 });
    expect(batchProgress([], true, 10).f).toBe(0);
  });
  it('the part done before the start does not inflate the rate', () => {
    const items = [{ state: 'exporting' as const, weight: 1, fa: 1, fe: 0.5 }, { state: 'waiting' as const, weight: 1, fa: 0, fe: 0 }];
    // f = (0.4 + 0.6*0.5)/2 = 0.35; 0.2 of it (clip 1's analysis) was done at the start
    const p = batchProgress(items, true, 20, 0.2);
    expect(p.f).toBeCloseTo(0.35);
    expect(p.etaS).toBeCloseTo(20 * 0.65 / 0.15);
  });
  it('skip reasons', () => {
    expect(isSkipReason('no gyro data')).toBe(true);
    expect(isSkipReason('in-camera EIS was on')).toBe(true);
    expect(isSkipReason('can’t be decoded on this computer')).toBe(true);
    expect(isSkipReason('the file is incomplete')).toBe(false);
  });
});
