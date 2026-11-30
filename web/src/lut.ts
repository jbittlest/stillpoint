/**
 * 3D colour LUTs (.cube, Adobe / Resolve format), e.g. DJI's D-Log M -> Rec.709 conversion LUT.
 *
 * Same rules as the Mac renderer (app/renderer/ExportShared.swift CubeLUT, post.metal pp_lut): LUT_3D_SIZE N
 * (2..MAX_LUT_SIZE), optional DOMAIN_MIN / DOMAIN_MAX (or LUT_3D_INPUT_RANGE), N³ "r g b" lines with red changing
 * fastest; 1D LUTs are refused; unknown keywords are skipped. Applied to the camera's own R'G'B' (the decoded picture
 * through its Y'CbCr matrix, before any resampling) with manual trilinear interpolation, so the GPU (warp.wgsl
 * apply_lut) and lutApply() below agree to float precision.
 */

export const MAX_LUT_SIZE = 129;
/** floats before the table in the GPU buffer: [N, dminR, dminG, dminB, dmaxR, dmaxG, dmaxB, 0] */
export const LUT_HEADER = 8;

export interface CubeLut {
  /** TITLE, else the file name */
  title: string;
  /** the file it came from (for the UI) */
  name: string;
  size: number;
  domainMin: [number, number, number];
  domainMax: [number, number, number];
  /** size³ RGB triples, red fastest */
  rgb: Float32Array;
}

export class LutError extends Error {}

/** Parse a .cube file. Throws LutError with a message fit for the UI. */
export function parseCube(text: string, name = 'LUT'): CubeLut {
  let title = '';
  let size = 0;
  let dmin: number[] = [0, 0, 0], dmax: number[] = [1, 1, 1];
  const vals: number[] = [];
  for (const raw of text.split(/\r\n|\r|\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const f = line.split(/\s+/);
    const key = f[0].toUpperCase();
    switch (key) {
      case 'TITLE': title = line.slice(5).trim().replace(/^"|"$/g, ''); break;
      case 'LUT_3D_SIZE': size = Number.parseInt(f[1] ?? '', 10) || 0; break;
      case 'LUT_1D_SIZE': throw new LutError(`${name} is a 1D LUT; Stillpoint applies 3D .cube LUTs only`);
      case 'DOMAIN_MIN': dmin = f.slice(1).map(Number); break;
      case 'DOMAIN_MAX': dmax = f.slice(1).map(Number); break;
      case 'LUT_3D_INPUT_RANGE': {
        const a = Number(f[1]), b = Number(f[2]);
        if (Number.isFinite(a) && Number.isFinite(b)) { dmin = [a, a, a]; dmax = [b, b, b]; }
        break;
      }
      default: {
        if (f.length === 3) {
          const r = Number(f[0]), g = Number(f[1]), b = Number(f[2]);
          if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) { vals.push(r, g, b); break; }
        }
        if (!Number.isFinite(Number(f[0]))) break;          // unknown keyword (LUT_IN_VIDEO_RANGE etc.)
        throw new LutError(`${name}: bad data line “${line.slice(0, 60)}”`);
      }
    }
  }
  if (!(size >= 2 && size <= MAX_LUT_SIZE)) {
    throw new LutError(size > MAX_LUT_SIZE ? `${name}: LUT_3D_SIZE ${size} is larger than ${MAX_LUT_SIZE}`
      : `${name}: no LUT_3D_SIZE — is this a 3D .cube LUT?`);
  }
  const n3 = size * size * size;
  if (vals.length !== 3 * n3) throw new LutError(`${name}: ${vals.length / 3} entries, LUT_3D_SIZE ${size} needs ${n3}`);
  if (dmin.length !== 3 || dmax.length !== 3 || !dmin.every((v, i) => Number.isFinite(v) && v < dmax[i])) {
    throw new LutError(`${name}: bad DOMAIN_MIN / DOMAIN_MAX`);
  }
  return { title: title || name, name, size, domainMin: dmin as [number, number, number], domainMax: dmax as [number, number, number],
    rgb: Float32Array.from(vals) };
}

/** The GPU buffer layout (warp.wgsl binding 40): header (LUT_HEADER floats) + the table. null -> "no LUT" (N = 0). */
export function packLut(lut: CubeLut | null): Float32Array<ArrayBuffer> {
  if (!lut) return new Float32Array(LUT_HEADER);
  const out = new Float32Array(LUT_HEADER + lut.rgb.length);
  out[0] = lut.size;
  out.set(lut.domainMin, 1);
  out.set(lut.domainMax, 4);
  out.set(lut.rgb, LUT_HEADER);
  return out;
}

/** CPU reference of warp.wgsl apply_lut (trilinear, input clamped to the domain). */
export function lutApply(lut: CubeLut, r: number, g: number, b: number): [number, number, number] {
  const n = lut.size, t = lut.rgb;
  const x = [r, g, b];
  const i0 = [0, 0, 0], fr = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const u = Math.min(Math.max((x[c] - lut.domainMin[c]) / Math.max(lut.domainMax[c] - lut.domainMin[c], 1e-6), 0), 1) * (n - 1);
    i0[c] = Math.min(Math.floor(u), n - 2);
    fr[c] = u - i0[c];
  }
  const out: [number, number, number] = [0, 0, 0];
  for (let k = 0; k < 8; k++) {
    const ox = k & 1, oy = (k >> 1) & 1, oz = (k >> 2) & 1;
    const w = (ox ? fr[0] : 1 - fr[0]) * (oy ? fr[1] : 1 - fr[1]) * (oz ? fr[2] : 1 - fr[2]);
    const o = 3 * ((i0[0] + ox) + n * ((i0[1] + oy) + n * (i0[2] + oz)));
    out[0] += w * t[o]; out[1] += w * t[o + 1]; out[2] += w * t[o + 2];
  }
  return out;
}

/** An identity LUT of size n (tests, and a sanity check that the pipeline is colour-neutral). */
export function identityLut(n = 17, map: (r: number, g: number, b: number) => [number, number, number] = (r, g, b) => [r, g, b]): CubeLut {
  const rgb = new Float32Array(3 * n * n * n);
  let o = 0;
  for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const v = map(x / (n - 1), y / (n - 1), z / (n - 1));
    rgb[o++] = v[0]; rgb[o++] = v[1]; rgb[o++] = v[2];
  }
  return { title: 'identity', name: 'identity.cube', size: n, domainMin: [0, 0, 0], domainMax: [1, 1, 1], rgb };
}

/** Serialise to .cube text (tests / tools). */
export function formatCube(lut: CubeLut): string {
  const lines = [`TITLE "${lut.title}"`, `LUT_3D_SIZE ${lut.size}`,
    `DOMAIN_MIN ${lut.domainMin.join(' ')}`, `DOMAIN_MAX ${lut.domainMax.join(' ')}`];
  for (let i = 0; i < lut.rgb.length; i += 3) lines.push(`${lut.rgb[i].toFixed(6)} ${lut.rgb[i + 1].toFixed(6)} ${lut.rgb[i + 2].toFixed(6)}`);
  return lines.join('\n') + '\n';
}
