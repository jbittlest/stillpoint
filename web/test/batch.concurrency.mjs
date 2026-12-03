// Measure: are two exports at once faster than one after another on this computer? (informs batchsched.choosePolicy)
// Two pages of the real app, each with one whole clip at 1080p (vision + timecal off): first each exported alone, then
// both at once. Prints the times. Exports go to OPFS and are discarded (?autodownload=0).
//   node test/batch.concurrency.mjs [--a PATH] [--b PATH]
import { createServer } from 'vite';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { launch } from './chrome.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const O3 = process.env.STILLPOINT_O3_DIR ?? join(homedir(), 'Desktop/untitled folder 4');
const A = opt('a', join(O3, 'DJI_0025.MP4')), B = opt('b', join(O3, 'DJI_0034.MP4'));
for (const p of [A, B]) if (/dataless/.test(execFileSync('ls', ['-lO', p]).toString())) throw new Error(`${p} is iCloud-only`);
const root = fileURLToPath(new URL('..', import.meta.url));
const server = await createServer({ configFile: join(root, 'vite.config.ts'), root, server: { port: 0, host: '127.0.0.1', hmr: false, watch: { ignored: ['**/*'] } }, logLevel: 'error' });
await server.listen();
const base = server.resolvedUrls.local[0];
const browser = await launch();
const log = (...a) => console.log(`[conc ${(performance.now() / 1000).toFixed(1)}s]`, ...a);

async function ready(path) {
  const page = await browser.newPage();
  await page.goto(`${base}?sink=memory&sp_vision=off&sp_timecal=off&autodownload=0`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__stillpoint?.view === 'landing' && window.__stillpoint?.gpu, { timeout: 60000 });
  page.on('pageerror', e => log('[pageerror]', e.message));
  await (await page.$('#file-input')).uploadFile(path);
  log('opened', path);
  await page.waitForFunction(() => window.__stillpoint.planReady && window.__stillpoint.clip?.encoder?.codec, { timeout: 300000, polling: 300 });
  await page.evaluate(() => document.querySelector('#seg-size button[data-size="1080p"]').click());
  await page.waitForFunction(() => !document.getElementById('btn-export').disabled, { timeout: 120000, polling: 300 });
  log('ready', path);
  return page;
}
async function run(page) {
  const t0 = performance.now();
  await page.evaluate(() => document.getElementById('btn-export').click());
  await page.waitForFunction(() => window.__stillpoint.exportState === 'done' || window.__stillpoint.exportState === 'error', { timeout: 1800000, polling: 300 });
  const r = await page.evaluate(() => ({ s: window.__stillpoint.exportState, e: window.__stillpoint.error, frames: window.__stillpoint.result?.frames }));
  if (r.s !== 'done') throw new Error(r.e);
  await page.evaluate(() => document.getElementById('btn-again').click());
  await page.waitForFunction(() => !document.getElementById('btn-export').disabled, { timeout: 120000, polling: 300 });
  return { s: (performance.now() - t0) / 1000, frames: r.frames };
}
try {
  const pa = await ready(A), pb = await ready(B);
  const a1 = await run(pa); log('A alone', a1);
  const b1 = await run(pb); log('B alone', b1);
  const t0 = performance.now();
  const [a2, b2] = await Promise.all([run(pa), run(pb)]);
  const both = (performance.now() - t0) / 1000;
  log('A+B at once', a2, b2, `wall ${both.toFixed(1)} s`);
  console.log(JSON.stringify({ sequential: +(a1.s + b1.s).toFixed(1), concurrent: +both.toFixed(1), speedup: +((a1.s + b1.s) / both).toFixed(2) }));
} finally {
  await browser.close().catch(() => {});
  await server.close();
}
