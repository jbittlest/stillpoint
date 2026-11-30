/**
 * GPU KLT for the vision second pass (klt.wgsl): per decoded frame, a grey pyramid in a ring of 3 slots (frames
 * k-1, k, k+1), one Shi-Tomasi corner per 24x24 cell, and pyramidal Lucas-Kanade (15x15, 4 levels) of the middle
 * frame's corners into its two neighbours from caller-supplied initial guesses (the gyro prediction), each with a
 * forward-backward check. One submit + one small readback per frame (cells of the new frame + tracks of the middle).
 *
 *   const klt = await GpuKlt.create(device, srcW, srcH);
 *   const r = await klt.step(frame, slot, { tasks, middle, next, prev });   // frame may be closed after step() returns
 */
import WGSL from './klt.wgsl?raw';

export interface KltOptions {
  /** analysis width (px), default 960 */
  width?: number;
  levels?: number;
  /** corner cell (px at the analysis width), default 24 */
  cell?: number;
  /** no corners within this many px of the border, default 16 */
  border?: number;
}

/** A tracking task: point (xa, ya) of the middle frame, initial guess (gx, gy) in the target frame, dir 0 = next, 1 = previous. */
export interface KltTasks { n: number; data: ArrayBuffer }

export interface KltStepResult {
  /** per cell (cellsX * cellsY): score (min eigenvalue), x, y, 0 — of the frame just submitted */
  cells: Float32Array | null;
  /** per task: [x, y, xBack, yBack, ok (1/0), mineig, 0, 0] */
  tracks: Float32Array | null;
}

const PARAM_SIZE = 48;

export class GpuKlt {
  readonly W: number; readonly H: number; readonly levels: number; readonly cell: number;
  readonly cellsX: number; readonly cellsY: number;
  private readonly atlases: GPUTexture[];
  private readonly scratch: GPUTexture[];
  private readonly params: GPUBuffer[];
  private readonly sampler: GPUSampler;
  private readonly cellBuf: GPUBuffer;
  private taskBuf: GPUBuffer;
  private resBuf: GPUBuffer;
  private taskCap = 0;
  private readonly readBufs: GPUBuffer[] = [];
  private destroyed = false;

  private constructor(readonly device: GPUDevice, readonly srcW: number, readonly srcH: number, o: Required<KltOptions>,
                      private readonly pipes: Record<'prep' | 'down' | 'grad' | 'detect' | 'lk', GPUComputePipeline>) {
    this.W = o.width; this.H = Math.round(srcH * o.width / srcW / 2) * 2;
    this.levels = o.levels; this.cell = o.cell;
    this.cellsX = Math.floor(this.W / o.cell); this.cellsY = Math.floor(this.H / o.cell);
    const aw = this.W + (this.W >> 1), ah = this.H;
    this.atlases = [0, 1, 2].map(i => device.createTexture({ label: `sp.klt.atlas${i}`, size: [aw, ah], format: 'rgba32float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }));
    this.scratch = Array.from({ length: this.levels }, (_, l) => device.createTexture({ label: `sp.klt.I${l}`,
      size: [Math.max(1, this.W >> l), Math.max(1, this.H >> l)], format: 'r32float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }));
    const taps = Math.max(1, Math.round(srcW / this.W / 2));
    this.params = Array.from({ length: this.levels }, (_, l) => {
      const b = device.createBuffer({ size: PARAM_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const u = new Uint32Array(12), f = new Float32Array(u.buffer);
      u[0] = this.W; u[1] = this.H; u[2] = this.levels; u[3] = this.cell;
      f[4] = srcW; f[5] = srcH; u[6] = taps; u[7] = o.border;
      u[8] = this.cellsX; u[9] = this.cellsY; u[10] = l;
      device.queue.writeBuffer(b, 0, u);
      return b;
    });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.cellBuf = device.createBuffer({ size: 16 * this.cellsX * this.cellsY, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.taskBuf = this.resBuf = null as unknown as GPUBuffer;
    this.ensureTasks(2 * this.cellsX * this.cellsY);
  }

  static async create(device: GPUDevice, srcW: number, srcH: number, opts: KltOptions = {}): Promise<GpuKlt> {
    const o: Required<KltOptions> = { width: opts.width ?? Math.min(960, srcW), levels: opts.levels ?? 4, cell: opts.cell ?? 24, border: opts.border ?? 16 };
    const module = device.createShaderModule({ label: 'sp.klt', code: WGSL });
    const info = await module.getCompilationInfo();
    const errs = info.messages.filter(m => m.type === 'error');
    if (errs.length) throw new Error('klt.wgsl: ' + errs.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join('; '));
    const mk = (entryPoint: string) => device.createComputePipelineAsync({ label: 'sp.klt.' + entryPoint, layout: 'auto', compute: { module, entryPoint } });
    const [prep, down, grad, detect, lk] = await Promise.all(['prep', 'down', 'grad', 'detect', 'lk'].map(mk));
    return new GpuKlt(device, srcW, srcH, o, { prep, down, grad, detect, lk });
  }

  private ensureTasks(n: number) {
    if (n <= this.taskCap) return;
    this.taskBuf?.destroy(); this.resBuf?.destroy();
    this.taskCap = Math.max(n, 64);
    this.taskBuf = this.device.createBuffer({ size: 32 * this.taskCap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.resBuf = this.device.createBuffer({ size: 32 * this.taskCap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  private readBuf(size: number): GPUBuffer {
    const i = this.readBufs.findIndex(b => b.size >= size && b.mapState === 'unmapped');
    if (i >= 0) return this.readBufs.splice(i, 1)[0];
    return this.device.createBuffer({ size: Math.max(size, 4096), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  private bg(pipe: GPUComputePipeline, group: number, entries: GPUBindGroupEntry[]) {
    return this.device.createBindGroup({ layout: pipe.getBindGroupLayout(group), entries });
  }

  /**
   * Build frame `frame`'s pyramid in ring slot `slot` (and detect its corners when `detect`), and track `tasks` of
   * the middle slot into the next / previous slots. Resolves when the GPU is done (the frame may be closed then).
   */
  async step(frame: VideoFrame | null, slot: number, o: { detect?: boolean; tasks?: KltTasks; middle?: number; next?: number; prev?: number } = {}): Promise<KltStepResult> {
    if (this.destroyed) throw new Error('GpuKlt destroyed');
    const dev = this.device, enc = dev.createCommandEncoder({ label: 'sp.klt' });
    const p0 = { binding: 0, resource: { buffer: this.params[0] } };
    const pass = enc.beginComputePass();
    const nT = o.tasks?.n ?? 0;
    if (frame) {
      const W = this.W, H = this.H, wg = (n: number) => Math.ceil(n / 8);
      const ext = dev.importExternalTexture({ source: frame, colorSpace: 'srgb' });
      let pl = this.pipes.prep;
      pass.setPipeline(pl);
      pass.setBindGroup(0, this.bg(pl, 0, [p0]));
      pass.setBindGroup(1, this.bg(pl, 1, [{ binding: 0, resource: ext }, { binding: 1, resource: this.sampler }, { binding: 2, resource: this.scratch[0].createView() }]));
      pass.dispatchWorkgroups(wg(W), wg(H));
      pl = this.pipes.down;
      pass.setPipeline(pl);
      for (let l = 0; l + 1 < this.levels; l++) {
        pass.setBindGroup(0, this.bg(pl, 0, [{ binding: 0, resource: { buffer: this.params[l] } }]));
        pass.setBindGroup(1, this.bg(pl, 1, [{ binding: 0, resource: this.scratch[l].createView() }, { binding: 1, resource: this.scratch[l + 1].createView() }]));
        pass.dispatchWorkgroups(wg(W >> (l + 1)), wg(H >> (l + 1)));
      }
      pl = this.pipes.grad;
      pass.setPipeline(pl);
      for (let l = 0; l < this.levels; l++) {
        pass.setBindGroup(0, this.bg(pl, 0, [{ binding: 0, resource: { buffer: this.params[l] } }]));
        pass.setBindGroup(1, this.bg(pl, 1, [{ binding: 0, resource: this.scratch[l].createView() }, { binding: 1, resource: this.atlases[slot].createView() }]));
        pass.dispatchWorkgroups(wg(W >> l), wg(H >> l));
      }
      if (o.detect) {
        pl = this.pipes.detect;
        pass.setPipeline(pl);
        pass.setBindGroup(0, this.bg(pl, 0, [p0]));
        pass.setBindGroup(1, this.bg(pl, 1, [{ binding: 0, resource: this.atlases[slot].createView() }, { binding: 1, resource: { buffer: this.cellBuf } }]));
        pass.dispatchWorkgroups(this.cellsX, this.cellsY);
      }
    }
    // tracking after the new pyramid (the middle's NEXT frame is usually the one just built)
    if (nT > 0 && o.middle !== undefined && o.next !== undefined && o.prev !== undefined) {
      this.ensureTasks(nT);
      dev.queue.writeBuffer(this.taskBuf, 0, o.tasks!.data, 0, 32 * nT);
      const pl = this.pipes.lk;
      pass.setPipeline(pl);
      pass.setBindGroup(0, this.bg(pl, 0, [p0]));
      pass.setBindGroup(1, this.bg(pl, 1, [
        { binding: 0, resource: { buffer: this.taskBuf, size: 32 * nT } },
        { binding: 1, resource: { buffer: this.resBuf, size: 32 * nT } },
        { binding: 2, resource: this.atlases[o.middle].createView() },
        { binding: 3, resource: this.atlases[o.next].createView() },
        { binding: 4, resource: this.atlases[o.prev].createView() },
      ]));
      pass.dispatchWorkgroups(nT);
    }
    pass.end();
    const nc = frame && o.detect ? 16 * this.cellsX * this.cellsY : 0;
    const nr = 32 * nT;
    const rb = nc + nr > 0 ? this.readBuf(nc + nr) : null;
    if (rb) {
      if (nc) enc.copyBufferToBuffer(this.cellBuf, 0, rb, 0, nc);
      if (nr) enc.copyBufferToBuffer(this.resBuf, 0, rb, nc, nr);
    }
    dev.queue.submit([enc.finish()]);
    if (!rb) { await dev.queue.onSubmittedWorkDone(); return { cells: null, tracks: null }; }
    await rb.mapAsync(GPUMapMode.READ, 0, nc + nr);
    const all = new Float32Array(rb.getMappedRange(0, nc + nr).slice(0));
    rb.unmap();
    this.readBufs.push(rb);
    return { cells: nc ? all.subarray(0, nc / 4) : null, tracks: nr ? all.subarray(nc / 4) : null };
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const t of [...this.atlases, ...this.scratch]) t.destroy();
    for (const b of [...this.params, this.cellBuf, this.taskBuf, this.resBuf, ...this.readBufs]) b.destroy();
  }
}

/** Pack tracking tasks: (xa, ya, gx, gy, dir) per task. */
export function packTasks(xa: ArrayLike<number>, ya: ArrayLike<number>, gx: ArrayLike<number>, gy: ArrayLike<number>,
                          dir: ArrayLike<number>, n: number): KltTasks {
  const buf = new ArrayBuffer(32 * Math.max(n, 1));
  const f = new Float32Array(buf), u = new Uint32Array(buf);
  for (let i = 0; i < n; i++) { f[8 * i] = xa[i]; f[8 * i + 1] = ya[i]; f[8 * i + 2] = gx[i]; f[8 * i + 3] = gy[i]; u[8 * i + 4] = dir[i]; }
  return { n, data: buf };
}
