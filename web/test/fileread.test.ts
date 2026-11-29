// Read-failure classification + retry (src/fileread.ts) and readBytes / readRanges over a Blob whose file disappears.
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { FileReadError, READ_RETRY_DELAYS, injectReadFault, isRawReadError, isReadFailure, withReadRetry } from '../src/fileread';
import { readBytes, readRanges } from '../src/mp4';

const notFound = () => new DOMException('A requested file or directory could not be found at the time an operation was processed.', 'NotFoundError');

/** in-memory Blob-like whose arrayBuffer() fails `fails` times with `err` */
function flaky(bytes: Uint8Array, fails: number, err: () => unknown = notFound) {
  const st = { calls: 0, left: fails };
  const mk = (a: number, b: number): any => ({
    size: b - a,
    async arrayBuffer() { st.calls++; if (st.left > 0) { st.left--; throw err(); } return bytes.slice(a, b).buffer; },
    slice(x = 0, y = b - a) { return mk(a + x, Math.min(b, a + y)); },
  });
  return { blob: mk(0, bytes.length) as Blob, st };
}

describe('classification', () => {
  it('file-unavailable errors from Blob reads', () => {
    for (const n of ['NotFoundError', 'NotReadableError', 'SecurityError', 'AbortError', 'InvalidStateError']) expect(isRawReadError(new DOMException('x', n))).toBe(true);
    expect(isRawReadError(Object.assign(new Error('ENOENT: no such file'), { code: 'ENOENT' }))).toBe(true);
    expect(isRawReadError(new Error('The requested file could not be read, typically due to permission problems that have occurred after a reference to a file was acquired.'))).toBe(true);
  });
  it('decoder / parser errors are not read errors', () => {
    for (const n of ['EncodingError', 'OperationError', 'NotSupportedError', 'DataError']) {
      expect(isRawReadError(new DOMException('Decoding error.', n))).toBe(false);
      expect(isReadFailure(new DOMException('Decoding error.', n))).toBe(false);
    }
    expect(isRawReadError(new RangeError('sample 5 out of range'))).toBe(false);
    expect(isReadFailure(new Error('no moov box'))).toBe(false);
  });
  it('isReadFailure: FileReadError, its serialized name, file-unavailable reports; AbortError only raw', () => {
    expect(isReadFailure(new FileReadError(notFound(), 4))).toBe(true);
    expect(isReadFailure({ name: 'FileReadError', message: 'x' })).toBe(true);
    expect(isReadFailure({ report: { kind: 'file-unavailable' } })).toBe(true);
    expect(isReadFailure({ kind: 'file-unavailable' })).toBe(true);
    expect(isReadFailure(notFound())).toBe(true);
    expect(isReadFailure(new DOMException('Aborted', 'AbortError'))).toBe(false); // that's a cancel elsewhere
    expect(isReadFailure(new DOMException('Aborted', 'AbortError'), true)).toBe(true);
  });
  it('FileReadError keeps the browser\'s words and is not an AbortError', () => {
    const e = new FileReadError(notFound(), 4, 100, 200);
    expect(e.name).toBe('FileReadError');
    expect(e.causeName).toBe('NotFoundError');
    expect(e.message).toMatch(/could not be read \(bytes 100–200\) after 4 attempts: NotFoundError: A requested file/);
  });
});

describe('retry', () => {
  const saved = READ_RETRY_DELAYS.slice();
  beforeEach(() => { READ_RETRY_DELAYS.splice(0, READ_RETRY_DELAYS.length, 1, 2, 4); });
  afterEach(() => { READ_RETRY_DELAYS.splice(0, READ_RETRY_DELAYS.length, ...saved); injectReadFault(null, 0); });

  it('defaults: 4 attempts over about 2 s', () => {
    expect(saved.length).toBe(3);
    const total = saved.reduce((a, b) => a + b, 0);
    expect(total).toBeGreaterThan(1500);
    expect(total).toBeLessThan(2600);
  });
  it('recovers from transient failures', async () => {
    let n = 0;
    const v = await withReadRetry(async () => { if (n++ < 3) throw notFound(); return 7; });
    expect(v).toBe(7);
    expect(n).toBe(4);
  });
  it('gives up with a FileReadError after the last attempt', async () => {
    let n = 0;
    await expect(withReadRetry(async () => { n++; throw notFound(); })).rejects.toBeInstanceOf(FileReadError);
    expect(n).toBe(4);
  });
  it('does not retry other errors', async () => {
    let n = 0;
    await expect(withReadRetry(async () => { n++; throw new TypeError('bad'); })).rejects.toBeInstanceOf(TypeError);
    expect(n).toBe(1);
  });
  it('waits with backoff between attempts', async () => {
    const t0 = performance.now();
    await expect(withReadRetry(async () => { throw notFound(); }, [30, 60])).rejects.toBeInstanceOf(FileReadError);
    expect(performance.now() - t0).toBeGreaterThanOrEqual(85);
  });
  it('readBytes retries a flaky file and returns the bytes', async () => {
    const bytes = Uint8Array.from({ length: 64 }, (_, i) => i);
    const { blob, st } = flaky(bytes, 2);
    expect(Array.from(await readBytes(blob, 10, 14))).toEqual([10, 11, 12, 13]);
    expect(st.calls).toBe(3);
  });
  it('readRanges on a file that is gone throws FileReadError (NotReadableError: changed after it was picked)', async () => {
    const { blob } = flaky(new Uint8Array(4096), Infinity, () => new DOMException('The requested file could not be read', 'NotReadableError'));
    const err = await readRanges(blob, [0, 2000], [100, 100]).catch(e => e);
    expect(err).toBeInstanceOf(FileReadError);
    expect((err as FileReadError).causeName).toBe('NotReadableError');
  });
  it('the test hook fails reads of one Blob only (a re-picked file reads fine)', async () => {
    const a = flaky(new Uint8Array(32), 0).blob, b = flaky(new Uint8Array(32), 0).blob;
    injectReadFault(a, Infinity);
    await expect(readBytes(a, 0, 8)).rejects.toBeInstanceOf(FileReadError);
    expect((await readBytes(b, 0, 8)).length).toBe(8);
    injectReadFault(a, 2); // transient: 2 failed attempts, then fine
    expect((await readBytes(a, 0, 8)).length).toBe(8);
  });
});
