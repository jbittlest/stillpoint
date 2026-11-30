import { describe, expect, it } from 'vitest';
import { formatCube, identityLut, LUT_HEADER, LutError, lutApply, packLut, parseCube } from '../src/lut';

describe('parseCube', () => {
  it('reads a Resolve-style 3D LUT (title, size, domain, red fastest, comments, CRLF)', () => {
    const txt = ['# a comment', 'TITLE "Tiny"', 'LUT_3D_SIZE 2', 'DOMAIN_MIN 0 0 0', 'DOMAIN_MAX 1 1 1', 'LUT_IN_VIDEO_RANGE',
      '0 0 0', '1 0 0', '0 1 0', '1 1 0', '0 0 1', '1 0 1', '0 1 1', '1 1 1'].join('\r\n');
    const l = parseCube(txt, 'tiny.cube');
    expect(l.title).toBe('Tiny');
    expect(l.name).toBe('tiny.cube');
    expect(l.size).toBe(2);
    expect(Array.from(l.rgb.slice(3, 6))).toEqual([1, 0, 0]);   // index 1 = (r=1, g=0, b=0): red fastest
    expect(lutApply(l, 0.25, 0.5, 0.75).map(v => +v.toFixed(6))).toEqual([0.25, 0.5, 0.75]);
  });

  it('uses the file name when there is no TITLE, and LUT_3D_INPUT_RANGE as the domain', () => {
    const id = identityLut(3);
    const txt = formatCube(id).replace(/^TITLE.*\n/, '').replace(/DOMAIN_MIN.*\nDOMAIN_MAX.*\n/, 'LUT_3D_INPUT_RANGE 0 2\n');
    const l = parseCube(txt, 'x.cube');
    expect(l.title).toBe('x.cube');
    expect(l.domainMax).toEqual([2, 2, 2]);
    // input 1.0 sits at the middle of a [0, 2] domain -> the middle entry (0.5)
    expect(lutApply(l, 1, 1, 1).map(v => +v.toFixed(6))).toEqual([0.5, 0.5, 0.5]);
  });

  it('refuses 1D LUTs, missing sizes, short tables, bad domains and junk lines with a readable message', () => {
    expect(() => parseCube('LUT_1D_SIZE 1024\n0 0 0\n', 'curve.cube')).toThrow(/1D LUT/);
    expect(() => parseCube('0 0 0\n1 1 1\n', 'a.cube')).toThrow(/no LUT_3D_SIZE/);
    expect(() => parseCube('LUT_3D_SIZE 2\n0 0 0\n', 'a.cube')).toThrow(/1 entries, LUT_3D_SIZE 2 needs 8/);
    expect(() => parseCube('LUT_3D_SIZE 300\n', 'a.cube')).toThrow(/larger than/);
    const id = formatCube(identityLut(2));
    expect(() => parseCube(id.replace('DOMAIN_MAX 1 1 1', 'DOMAIN_MAX 0 1 1'), 'a.cube')).toThrow(/DOMAIN/);
    expect(() => parseCube(id.replace('LUT_3D_SIZE 2', 'LUT_3D_SIZE 2\n1 2 3 4'), 'a.cube')).toThrow(LutError);
  });

  it('round-trips through formatCube', () => {
    const a = identityLut(5, (r, g, b) => [b, r * 0.5, g * g]);
    const b = parseCube(formatCube(a), 'rt.cube');
    expect(b.size).toBe(5);
    for (let i = 0; i < a.rgb.length; i++) expect(b.rgb[i]).toBeCloseTo(a.rgb[i], 5);
  });
});

describe('lutApply (CPU reference of warp.wgsl apply_lut)', () => {
  it('reproduces an affine colour map exactly (trilinear interpolation is exact on affine maps)', () => {
    const f = (r: number, g: number, b: number): [number, number, number] => [0.1 + 0.8 * r, 0.2 * r + 0.7 * g, 1 - b];
    const l = identityLut(9, f);
    for (const x of [[0, 0, 0], [1, 1, 1], [0.13, 0.77, 0.5], [0.999, 0.001, 0.33]]) {
      const got = lutApply(l, x[0], x[1], x[2]);
      const want = f(x[0], x[1], x[2]);
      for (let c = 0; c < 3; c++) expect(got[c]).toBeCloseTo(want[c], 5);
    }
  });

  it('clamps inputs outside the domain to its edge', () => {
    const l = identityLut(4);
    expect(lutApply(l, -0.5, 2, 0.5).map(v => +v.toFixed(6))).toEqual([0, 1, 0.5]);
  });
});

describe('packLut', () => {
  it('lays out the GPU buffer: header [N, domain min, domain max, 0] then the table', () => {
    const l = identityLut(3);
    const p = packLut(l);
    expect(p.length).toBe(LUT_HEADER + 81);
    expect(Array.from(p.slice(0, LUT_HEADER))).toEqual([3, 0, 0, 0, 1, 1, 1, 0]);
    expect(Array.from(p.slice(LUT_HEADER, LUT_HEADER + 6))).toEqual([0, 0, 0, 0.5, 0, 0]);
  });
  it('is header-only (N = 0: off) without a LUT', () => {
    const p = packLut(null);
    expect(p.length).toBe(LUT_HEADER);
    expect(p[0]).toBe(0);
  });
});
