// Stillpoint web — the warp kernel, WGSL port of shaders/warp.metal (ENGINE_SPEC.md §1, §3).  Owner: GPU agent.
//
// GEOMETRY (identical to warp.metal::sp_source_coord and engine/stillpoint/render_ref.py::_source_coord, fp32):
//   r_v = ((X - out_cx)/out_fx, (Y - out_cy)/out_fx, 1)          X,Y = full-res output pixel (centres at integers)
//   3 evaluations of { M(y) = lerp of the plan's row matrices at source row y; r_c = M(y) r_v; (u,v) = lens(r_c) }:
//   y0 = (src_h-1)/2, y1 = v0 (fixed point), y2 = secant step on g(y) = v(y) - y through (y0,g0),(y1,g1)
//   (fallback y2 = v1 when the implied slope is outside [-2, -0.1]). Row matrix j sits at source row
//   y_j = j*(src_h-1)/(n_rows-1); rows outside [0, src_h-1] clamp. Valid iff r_c.z > 0 and
//   -0.5 <= u <= src_w-0.5, -0.5 <= v <= src_h-0.5; invalid -> black.
//   atan2 / sin / cos are evaluated with our own polynomials (< 2e-7 abs error): WGSL only guarantees
//   4096 ULP for atan2 and 2^-11 absolute for sin/cos, which would be ~0.5 px at the image edge.
//
// COLOUR. Input is a GPUExternalTexture of a WebCodecs VideoFrame. textureLoad on it returns
//   E = T_dst(T_src^-1(R'G'B')) where R'G'B' = the source Y'CbCr through its matrix/range, T_dst = sRGB and T_src is
//   whatever transfer Chrome assigns the frame (macOS VideoToolbox frames: pure gamma 1.961, others: sRGB = no-op).
//   The convert pass undoes that (x = T_src(T_dst^-1(E)), sign-symmetric; measured exact to 4e-7) and splits x into
//   Y'CbCr with the source matrix, so all resampling happens on the camera's own gamma-encoded values like the Metal
//   kernel; the warp writes R'G'B' to an 8-bit canvas that VideoEncoder turns back into Y'CbCr with the BT.709 matrix
//   (measured) -> no double gamma. Two blind tests on a sparse grid of aligned 2x2 blocks (calib passes):
//     V-test: frames imported as 4:2:0 planes (decoder frames) come with nearest-neighbour chroma, so under the right
//             T_src Cb,Cr are constant inside every aligned 2x2 block (variance ~1e-16 vs >= 1e-9 otherwise);
//     Q-test: frames Chrome converts to RGBA8 before import (10-bit P010 on macOS, CPU-memory frames) are exact
//             multiples of 1/255 under the right T_src.
//   T_src = winner of the tests accumulated over the frames of one COLOUR CLASS (pixel format + transfer tag: the
//   browser's conversion follows each frame's own tag; warp.ts keeps one ColorState per class, default = what the tag
//   implies, else the platform guess). Chroma MODE is decided per frame:
//     planar (this frame's V-test is decisive): chroma plane = one CbCr per 2x2 block (exact source chroma), sampled
//       at left-sited positions (chroma (i,j) at luma (2i, 2j+0.5), DJI/MPEG) exactly like warp.metal sp_warp_chroma;
//     rgb (otherwise): the browser already upsampled chroma; CbCr is sampled per pixel position from a full-res plane.
//   Output chroma is evaluated once per 2x2 output block at its chroma site (2i, 2j+0.5) and shared by its 4 pixels,
//   so the encoder's 4:2:0 subsampling returns exactly it; luma is evaluated per pixel.
// SAMPLING: Lanczos-3 (6x6, per-axis normalised; default), Catmull-Rom (a=-0.5) or bilinear — override TAPS = 6/4/2 —
//   manual taps clamped to the edge, fetched 2x2 at a time with textureGather from float intermediates (the external
//   texture itself is read once per source pixel, by the convert pass).
// DOWNSCALED OUTPUTS (output sparser than the source, e.g. 4K -> 1080p/720p). A single interpolation tap per output
//   pixel would alias (moire that crawls = shimmer as the path moves), so warp.ts then renders in two stages:
//   warp_ss  warps onto a SUPERSAMPLED grid of the output (iW x iH = ceil(outW*s) x ceil(outH*s), per-axis scales
//            sx = iW/outW, sy = iH/outH ~ s = source px per output px at the densest point, i.e. the intermediate is
//            at least as dense as the source everywhere): intermediate pixel q is full-res output position
//            X = (q + 0.5)/sx - 0.5 (render_ref's out_scale convention); Y' per pixel, CbCr per 2x2 block at its
//            chroma site (2a, 2b+0.5), exactly like the direct warp;
//   down_h / down_v  separable Lanczos-3 DOWNSCALE (kernel stretched by sx / sy, i.e. an ideal low-pass at the output
//            Nyquist, 6*s+1 taps per axis, per-output-pixel normalised, clamp-to-edge) of those camera-domain float
//            planes to the output grid, luma per output pixel and chroma once per 2x2 output block at its chroma site
//            (the chroma plane is filtered with the same kernel in chroma-texel units). down_v composes R'G'B' into the
//            canvas as the direct warp does (or float luma for tests).
//   = the reference "warp at full resolution, then Lanczos-downscale" computed without a full-resolution output.

struct Params {
  outFx: f32, outCx: f32, outCy: f32, lensModel: u32,     // lensModel: 0 pinhole, 1 kb4
  fx: f32, fy: f32, cx: f32, cy: f32,
  k1: f32, k2: f32, k3: f32, k4: f32,
  srcW: f32, srcH: f32, nRows: u32, iters: u32,
  outSx: f32, outSy: f32, dstW: u32, dstH: u32,          // warp grid size + its scale (coord map / supersampling)
  kr: f32, kb: f32, defTransfer: u32, forceTransfer: i32,  // source matrix; transfer default; >= 0 forces a transfer
  calibX: u32, calibY: u32, forceMode: u32, dbg: u32,     // calib grid (8x8 workgroups); 0 auto/1 planar/2 rgb; debug
  finW: u32, finH: u32, nTaps: u32, pad1: u32,            // final output size, downscale taps per table entry
};

// Transfers T_src: 0 = sRGB (no-op), 1 = gamma 1.961 (Apple BT.709), 2 = BT.709 OETF, 3 = gamma 2.2, 4 = gamma 2.4,
// 5 = linear. Keep NT in sync with warp.ts TRANSFERS.
const NT: u32 = 6u;

struct ColorState {
  accV: array<f32, 8>,
  accQ: array<f32, 8>,
  frames: u32,
  transfer: u32,
  how: u32,          // 0 default, 1 V-test, 2 Q-test, 3 forced
  planar: u32,       // chroma mode of the current frame: 1 planar, 0 rgb
};

override TAPS: i32 = 6;
override GATHER: bool = true;     // float intermediates: textureGather quads (else textureLoad taps)

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var ext: texture_external;
@group(0) @binding(2) var<storage, read_write> cstate: ColorState;
@group(0) @binding(3) var<storage, read_write> partials: array<f32>;
@group(0) @binding(4) var outY: texture_storage_2d<r32float, write>;     // Y' full res
@group(0) @binding(5) var outCH: texture_storage_2d<rg32float, write>;   // CbCr per 2x2 block (planar chroma plane)
@group(0) @binding(6) var outCF: texture_storage_2d<r32uint, write>;     // CbCr per pixel, pack2x16float
@group(0) @binding(7) var<storage, read> M: array<f32>;
@group(0) @binding(8) var texY: texture_2d<f32>;
@group(0) @binding(9) var texCH: texture_2d<f32>;
@group(0) @binding(10) var texCF: texture_2d<u32>;
@group(0) @binding(11) var<storage, read_write> coordOut: array<f32>;
@group(0) @binding(12) var<storage, read> cstateR: ColorState;
@group(0) @binding(13) var outTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(14) var smp: sampler;   // non-filtering, clamp-to-edge (gathers only)
// supersampled path (warp_ss -> down_h -> down_v)
@group(0) @binding(15) var ssY: texture_2d<f32>;                        // intermediate Y' (iW x iH)
@group(0) @binding(16) var ssC: texture_2d<f32>;                        // intermediate CbCr per 2x2 block
@group(0) @binding(17) var hYw: texture_storage_2d<r32float, write>;    // after down_h: finW x iH
@group(0) @binding(18) var hCw: texture_storage_2d<rg32float, write>;   // ceil(finW/2) x ceil(iH/2)
@group(0) @binding(19) var hY: texture_2d<f32>;
@group(0) @binding(20) var hC: texture_2d<f32>;
@group(0) @binding(21) var ssYw: texture_storage_2d<r32float, write>;
@group(0) @binding(22) var ssCw: texture_storage_2d<rg32float, write>;
// 3D colour LUT (src/lut.ts packLut): [N, domain min RGB, domain max RGB, 0, N³ RGB triples red fastest]; N < 2 = off.
// Applied in convert to the camera R'G'B' of every source pixel, so warp / fill / downscale / blend all see graded
// pixels (like post.metal pp_lut: manual trilinear, identical to lut.ts lutApply).
@group(0) @binding(40) var<storage, read> LUT: array<f32>;

const PI: f32 = 3.14159265358979;
const HALF_PI: f32 = 1.57079632679490;

// ------------------------------------------------------------------------------------------ accurate math
// sin(pi*t), cos(pi*t) for |t| <= 0.5 (Taylor to x^11 / x^12: abs error < 6e-8)
fn sinpi_h(t: f32) -> f32 {
  let x = PI * t; let x2 = x * x;
  return x * (1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 + x2 * (1.0 / 362880.0 + x2 * (-1.0 / 39916800.0))))));
}
fn cospi_h(t: f32) -> f32 {
  let x = PI * t; let x2 = x * x;
  return 1.0 + x2 * (-0.5 + x2 * (1.0 / 24.0 + x2 * (-1.0 / 720.0 + x2 * (1.0 / 40320.0 + x2 * (-1.0 / 3628800.0 + x2 * (1.0 / 479001600.0))))));
}
// sin(pi*f) for f in [0,1]
fn sinpi01(f: f32) -> f32 { return sinpi_h(select(f, 1.0 - f, f > 0.5)); }

// atan(a) for a in [0, 1]: reduce to |t| <= tan(pi/8) via atan(a) = pi/4 + atan((a-1)/(a+1)); series to t^19.
fn atan01(a: f32) -> f32 {
  var base = 0.0;
  var t = a;
  if (a > 0.41421356) { t = (a - 1.0) / (a + 1.0); base = 0.78539816339745; }
  let t2 = t * t;
  let p = 1.0 + t2 * (-1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (-1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (-1.0 / 11.0 +
          t2 * (1.0 / 13.0 + t2 * (-1.0 / 15.0 + t2 * (1.0 / 17.0 + t2 * (-1.0 / 19.0)))))))));
  return base + t * p;
}
// atan2(y, x) for y >= 0 -> [0, pi]
fn atan2_pos(y: f32, x: f32) -> f32 {
  let ax = abs(x);
  let mx = max(y, ax);
  if (mx <= 0.0) { return 0.0; }
  var r = atan01(min(y, ax) / mx);
  if (y > ax) { r = HALF_PI - r; }
  if (x < 0.0) { r = PI - r; }
  return r;
}

// ------------------------------------------------------------------------------------------ geometry
fn rows_apply(y: f32, rv: vec3f) -> vec3f {
  let nr = f32(P.nRows);
  let g = clamp(y * (nr - 1.0) / (P.srcH - 1.0), 0.0, nr - 1.0);
  let j0 = min(i32(g), i32(P.nRows) - 2);
  let f = g - f32(j0);
  let a = u32(j0) * 9u;
  let b = a + 9u;
  let ra = vec3f(M[a] * rv.x + M[a + 1u] * rv.y + M[a + 2u] * rv.z,
                 M[a + 3u] * rv.x + M[a + 4u] * rv.y + M[a + 5u] * rv.z,
                 M[a + 6u] * rv.x + M[a + 7u] * rv.y + M[a + 8u] * rv.z);
  let rb = vec3f(M[b] * rv.x + M[b + 1u] * rv.y + M[b + 2u] * rv.z,
                 M[b + 3u] * rv.x + M[b + 4u] * rv.y + M[b + 5u] * rv.z,
                 M[b + 6u] * rv.x + M[b + 7u] * rv.y + M[b + 8u] * rv.z);
  return ra + (rb - ra) * f;
}

fn project(r: vec3f) -> vec2f {
  if (P.lensModel == 0u) {
    let z = select(min(r.z, -1e-12), max(r.z, 1e-12), r.z > 0.0);
    return vec2f(P.fx * r.x / z + P.cx, P.fy * r.y / z + P.cy);
  }
  let rxy = sqrt(r.x * r.x + r.y * r.y);
  let th = atan2_pos(rxy, r.z);
  let t2 = th * th;
  let thd = th * (1.0 + t2 * (P.k1 + t2 * (P.k2 + t2 * (P.k3 + t2 * P.k4))));
  var s: f32;
  if (rxy < 1e-12) { s = 1.0 / max(r.z, 1e-12); } else { s = thd / rxy; }
  return vec2f(P.fx * r.x * s + P.cx, P.fy * r.y * s + P.cy);
}

// full-res output pixel -> (full-res source luma pixel u, v, valid 1/0)
fn source_coord(X: vec2f) -> vec3f {
  let rv = vec3f((X.x - P.outCx) / P.outFx, (X.y - P.outCy) / P.outFx, 1.0);
  let iters = max(i32(P.iters), 1);
  var y = 0.5 * (P.srcH - 1.0);
  var ya = 0.0;
  var ga = 0.0;
  var uv = vec2f(0.0);
  var z = 1.0;
  for (var e = 0; e < iters; e++) {
    let rc = rows_apply(y, rv);
    uv = project(rc);
    z = rc.z;
    let g = uv.y - y;
    var yn = uv.y;
    if (e >= 1) {
      let dy = y - ya;
      if (dy != 0.0) {
        let s = (g - ga) / dy;               // slope of g = c - 1
        if (s <= -0.1 && s >= -2.0) { yn = y - g / s; }
      }
    }
    ya = y; ga = g; y = yn;
  }
  let ok = (z > 0.0) && (uv.x >= -0.5) && (uv.y >= -0.5) && (uv.x <= P.srcW - 0.5) && (uv.y <= P.srcH - 0.5);
  return vec3f(uv, select(0.0, 1.0, ok));
}

// ------------------------------------------------------------------------------------------ resampling
// Lanczos-3 weights of taps i = -2..3 (x = f - i), normalised, from sin(pi f), sin(pi f/3), cos(pi f/3) using
// sin(pi x) = (-1)^i sin(pi f) and sin(pi x/3) = sin(pi f/3)cos(pi i/3) - cos(pi f/3)sin(pi i/3) — as warp.metal,
// written out per tap (no dynamic indexing, so the arrays stay in registers).
fn lz(x: f32, a: f32, b: f32) -> f32 {
  return select(3.0 * a * b / (PI * PI * x * x), 1.0, abs(x) < 1e-4);
}
fn weights(f: f32) -> array<f32, 6> {
  if (TAPS == 6) {
    let s1 = sinpi01(f);
    let s3 = sinpi_h(f / 3.0);
    let c3 = cospi_h(f / 3.0);
    let h = 0.86602540378444 * c3;
    let w0 = lz(f + 2.0, s1, h - 0.5 * s3);
    let w1 = lz(f + 1.0, -s1, h + 0.5 * s3);
    let w2 = lz(f, s1, s3);
    let w3 = lz(f - 1.0, -s1, 0.5 * s3 - h);
    let w4 = lz(f - 2.0, s1, -0.5 * s3 - h);
    let w5 = lz(f - 3.0, -s1, -s3);
    let n = 1.0 / (w0 + w1 + w2 + w3 + w4 + w5);
    return array<f32, 6>(w0 * n, w1 * n, w2 * n, w3 * n, w4 * n, w5 * n);
  } else if (TAPS == 4) {
    let t2 = f * f; let t3 = t2 * f;
    return array<f32, 6>(-0.5 * t3 + t2 - 0.5 * f, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * f,
                         0.5 * t3 - 0.5 * t2, 0.0, 0.0);
  }
  return array<f32, 6>(1.0 - f, f, 0.0, 0.0, 0.0, 0.0);
}

fn tap_offset() -> f32 { return select(select(0.0, -1.0, TAPS == 4), -2.0, TAPS == 6); }

// Separable N-tap resampling at float texel coords s (pixel centres at integers), clamp-to-edge taps. With GATHER one
// textureGather fetches the 2x2 quad (x0..x0+1, y0..y0+1) when sampled at the shared corner (x0+1, y0+1)/dims —
// exact integer texel selection, clamp-to-edge addressing = clamped taps; a 6x6 Lanczos window is 9 gathers per
// channel instead of 36 loads. Gather order: .w (x0,y0) .z (x0+1,y0) .x (x0,y0+1) .y (x0+1,y0+1).
struct TapSet { c0: vec2f, inv: vec2f, wx: array<f32, 6>, wy: array<f32, 6> };
fn taps(t: texture_2d<f32>, s: vec2f) -> TapSet {
  let fl = floor(s);
  let f = s - fl;
  return TapSet(fl + tap_offset() + 1.0, 1.0 / vec2f(textureDimensions(t)), weights(f.x), weights(f.y));
}
fn quad(g: vec4f, T: TapSet, qx: i32, qy: i32) -> f32 {
  return T.wy[2 * qy] * (T.wx[2 * qx] * g.w + T.wx[2 * qx + 1] * g.z) +
         T.wy[2 * qy + 1] * (T.wx[2 * qx] * g.x + T.wx[2 * qx + 1] * g.y);
}
fn sample_loads(t: texture_2d<f32>, s: vec2f) -> vec4f {
  let mx = vec2i(textureDimensions(t)) - 1;
  let fl = floor(s);
  let f = s - fl;
  let b = vec2i(fl) + i32(tap_offset());
  let wx = weights(f.x);
  let wy = weights(f.y);
  var acc = vec4f(0.0);
  for (var j = 0; j < TAPS; j++) {
    let yy = clamp(b.y + j, 0, mx.y);
    var row = vec4f(0.0);
    for (var i = 0; i < TAPS; i++) {
      row += wx[i] * textureLoad(t, vec2i(clamp(b.x + i, 0, mx.x), yy), 0);
    }
    acc += wy[j] * row;
  }
  return acc;
}
fn sample1(t: texture_2d<f32>, s: vec2f) -> f32 {
  if (!GATHER) { return sample_loads(t, s).x; }
  let T = taps(t, s);
  var acc = 0.0;
  for (var qy = 0; qy < TAPS / 2; qy++) {
    for (var qx = 0; qx < TAPS / 2; qx++) {
      let c = (T.c0 + vec2f(f32(2 * qx), f32(2 * qy))) * T.inv;
      acc += quad(textureGather(0, t, smp, c), T, qx, qy);
    }
  }
  return acc;
}
fn sample2(t: texture_2d<f32>, s: vec2f) -> vec2f {
  if (!GATHER) { return sample_loads(t, s).xy; }
  let T = taps(t, s);
  var acc = vec2f(0.0);
  for (var qy = 0; qy < TAPS / 2; qy++) {
    for (var qx = 0; qx < TAPS / 2; qx++) {
      let c = (T.c0 + vec2f(f32(2 * qx), f32(2 * qy))) * T.inv;
      acc += vec2f(quad(textureGather(0, t, smp, c), T, qx, qy), quad(textureGather(1, t, smp, c), T, qx, qy));
    }
  }
  return acc;
}
// full-res packed CbCr (rgb mode), plain loads + unpack
fn sample_cf(s: vec2f) -> vec2f {
  let mx = vec2i(textureDimensions(texCF)) - 1;
  let fl = floor(s);
  let f = s - fl;
  let b = vec2i(fl) + i32(tap_offset());
  let wx = weights(f.x);
  let wy = weights(f.y);
  var acc = vec2f(0.0);
  for (var j = 0; j < TAPS; j++) {
    let yy = clamp(b.y + j, 0, mx.y);
    var row = vec2f(0.0);
    for (var i = 0; i < TAPS; i++) {
      row += wx[i] * unpack2x16float(textureLoad(texCF, vec2i(clamp(b.x + i, 0, mx.x), yy), 0).x);
    }
    acc += wy[j] * row;
  }
  return acc;
}

// ------------------------------------------------------------------------------------------ colour
fn srgb_dec(e: f32) -> f32 {
  let a = abs(e);
  let l = select(pow((a + 0.055) / 1.055, 2.4), a / 12.92, a <= 0.04045);
  return select(l, -l, e < 0.0);
}
fn spow(a: f32, g: f32) -> f32 { return select(pow(a, g), 0.0, a <= 0.0); }   // a >= 0
fn t_enc(l: f32, tr: u32) -> f32 {     // linear -> T_src-encoded (sign-symmetric)
  let a = abs(l);
  var r: f32;
  switch tr {
    case 1u: { r = spow(a, 1.0 / 1.961); }
    case 2u: { r = select(1.099 * spow(a, 0.45) - 0.099, 4.5 * a, a < 0.018); }
    case 3u: { r = spow(a, 1.0 / 2.2); }
    case 4u: { r = spow(a, 1.0 / 2.4); }
    default: { r = a; }
  }
  return select(r, -r, l < 0.0);
}
fn inv_transfer(e: vec3f, tr: u32) -> vec3f {
  if (tr == 0u) { return e; }
  return vec3f(t_enc(srgb_dec(e.x), tr), t_enc(srgb_dec(e.y), tr), t_enc(srgb_dec(e.z), tr));
}
fn lut_at(i: vec3i, n: i32) -> vec3f {
  let o = 8 + 3 * (i.x + n * (i.y + n * i.z));
  return vec3f(LUT[o], LUT[o + 1], LUT[o + 2]);
}
fn apply_lut(x: vec3f) -> vec3f {
  let n = i32(LUT[0]);
  if (n < 2) { return x; }
  let dmin = vec3f(LUT[1], LUT[2], LUT[3]);
  let dmax = vec3f(LUT[4], LUT[5], LUT[6]);
  let u = clamp((x - dmin) / max(dmax - dmin, vec3f(1e-6)), vec3f(0.0), vec3f(1.0)) * f32(n - 1);
  let i0 = min(vec3i(floor(u)), vec3i(n - 2));
  let t = u - vec3f(i0);
  var acc = vec3f(0.0);
  for (var k = 0; k < 8; k++) {
    let o = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let w = select(1.0 - t.x, t.x, o.x == 1) * select(1.0 - t.y, t.y, o.y == 1) * select(1.0 - t.z, t.z, o.z == 1);
    acc += w * lut_at(i0 + o, n);
  }
  return acc;
}
fn to_ycc(x: vec3f) -> vec3f {
  let kg = 1.0 - P.kr - P.kb;
  let y = P.kr * x.x + kg * x.y + P.kb * x.z;
  return vec3f(y, (x.z - y) / (2.0 * (1.0 - P.kb)), (x.x - y) / (2.0 * (1.0 - P.kr)));
}
fn to_rgb(c: vec3f) -> vec3f {
  let kg = 1.0 - P.kr - P.kb;
  let r = c.x + 2.0 * (1.0 - P.kr) * c.z;
  let b = c.x + 2.0 * (1.0 - P.kb) * c.y;
  return vec3f(r, (c.x - P.kr * r - P.kb * b) / kg, b);
}

// ---- calibration: per-frame blind tests on a sparse grid of aligned 2x2 blocks (partials), reduced by calib_reduce
var<workgroup> red: array<array<f32, 12>, 64>;

@compute @workgroup_size(8, 8)
fn calib_blocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u,
                @builtin(local_invocation_index) li: u32) {
  let dims = textureDimensions(ext);
  let nbx = P.calibX * 8u;
  let nby = P.calibY * 8u;
  let gx = wid.x * 8u + lid.x;
  let gy = wid.y * 8u + lid.y;
  let hb = max(dims / 2u, vec2u(1u));                      // complete 2x2 blocks
  let bx = min(u32((f32(gx) + 0.5) * f32(hb.x) / f32(nbx)), hb.x - 1u);
  let by = min(u32((f32(gy) + 0.5) * f32(hb.y) / f32(nby)), hb.y - 1u);
  var e: array<vec3f, 4>;
  e[0] = textureLoad(ext, vec2u(2u * bx, 2u * by)).rgb;
  e[1] = textureLoad(ext, vec2u(2u * bx + 1u, 2u * by)).rgb;
  e[2] = textureLoad(ext, vec2u(2u * bx, 2u * by + 1u)).rgb;
  e[3] = textureLoad(ext, vec2u(2u * bx + 1u, 2u * by + 1u)).rgb;
  for (var c = 0u; c < NT; c++) {
    var cb: array<f32, 4>;
    var cr: array<f32, 4>;
    var q = 0.0;
    var mb = 0.0;
    var mr = 0.0;
    for (var i = 0; i < 4; i++) {
      let x = inv_transfer(e[i], c);
      let ycc = to_ycc(x);
      cb[i] = ycc.y; cr[i] = ycc.z;
      mb += ycc.y; mr += ycc.z;
      let d = x * 255.0 - round(x * 255.0);
      q += dot(d, d);
    }
    mb *= 0.25; mr *= 0.25;
    var v = 0.0;
    for (var i = 0; i < 4; i++) { v += (cb[i] - mb) * (cb[i] - mb) + (cr[i] - mr) * (cr[i] - mr); }
    red[li][c] = v;
    red[li][6u + c] = q;
  }
  workgroupBarrier();
  if (li == 0u) {
    var s: array<f32, 12>;
    for (var i = 0u; i < 64u; i++) { for (var c = 0u; c < 12u; c++) { s[c] += red[i][c]; } }
    let base = (wid.y * P.calibX + wid.x) * 12u;
    for (var c = 0u; c < 12u; c++) { partials[base + c] = s[c]; }
  }
}

// two smallest values of v[0..NT) -> (argmin, min, second min)
fn two_min(v: array<f32, 8>) -> vec3f {
  var c1 = 0u; var v1 = 3.4e38; var v2 = 3.4e38;
  for (var c = 0u; c < NT; c++) {
    if (v[c] < v1) { v2 = v1; v1 = v[c]; c1 = c; } else if (v[c] < v2) { v2 = v[c]; }
  }
  return vec3f(f32(c1), v1, v2);
}

@compute @workgroup_size(1)
fn calib_reduce() {
  let nwg = P.calibX * P.calibY;
  var fV: array<f32, 8>;
  var fQ: array<f32, 8>;
  for (var c = 0u; c < 12u; c++) {
    var s = 0.0;
    for (var w = 0u; w < nwg; w++) { s += partials[w * 12u + c]; }
    if (c < 6u) { fV[c] = s; cstate.accV[c] += s; } else { fQ[c - 6u] = s; cstate.accQ[c - 6u] += s; }
  }
  cstate.frames += 1u;
  // chroma mode of THIS frame: planar iff its own V-test is decisive (3 orders of magnitude)
  let fv = two_min(fV);
  var planar = fv.z > 1e-9 && fv.y < 1e-3 * fv.z;
  if (P.forceMode == 1u) { planar = true; } else if (P.forceMode == 2u) { planar = false; }
  cstate.planar = select(0u, 1u, planar);
  // transfer: accumulated evidence
  if (P.forceTransfer >= 0) { cstate.transfer = u32(P.forceTransfer); cstate.how = 3u; return; }
  var accV: array<f32, 8>;
  var accQ: array<f32, 8>;
  for (var c = 0u; c < NT; c++) { accV[c] = cstate.accV[c]; accQ[c] = cstate.accQ[c]; }
  let av = two_min(accV);
  let aq = two_min(accQ);
  if (av.z > 1e-9 && av.y < 1e-3 * av.z) { cstate.transfer = u32(av.x); cstate.how = 1u; }
  else if (aq.z > 1.0 && aq.y < 0.02 * aq.z) { cstate.transfer = u32(aq.x); cstate.how = 2u; }
  else { cstate.transfer = P.defTransfer; cstate.how = 0u; }
}

// ---- convert: external texture -> camera-domain Y' (full), CbCr per block (planar), CbCr per pixel (rgb)
@compute @workgroup_size(8, 8)
fn convert(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(ext);
  let hd = (dims + 1u) / 2u;
  if (gid.x >= hd.x || gid.y >= hd.y) { return; }
  let tr = cstate.transfer;
  var cs = vec2f(0.0);
  var n = 0.0;
  for (var dy = 0u; dy < 2u; dy++) {
    for (var dx = 0u; dx < 2u; dx++) {
      let p = vec2u(2u * gid.x + dx, 2u * gid.y + dy);
      if (p.x < dims.x && p.y < dims.y) {
        let ycc = to_ycc(apply_lut(inv_transfer(textureLoad(ext, p).rgb, tr)));
        textureStore(outY, p, vec4f(ycc.x, 0.0, 0.0, 1.0));
        textureStore(outCF, p, vec4u(pack2x16float(ycc.yz), 0u, 0u, 0u));
        cs += ycc.yz;
        n += 1.0;
      }
    }
  }
  textureStore(outCH, gid.xy, vec4f(cs / n, 0.0, 1.0));
}

// ---- warp: one thread per 2x2 output block. Output: camera-domain R'G'B' into outTex (rgba8unorm or, via warp.ts,
//      bgra8unorm: the canvas or an intermediate copied into it), or with P.dbg == 1 the float luma Y' into
//      coordOut[y*W + x] (tests). Invalid (outside the source) -> black.
fn emit(p: vec2u, rgb: vec3f, y: f32) {
  if (P.dbg == 1u) { coordOut[p.y * P.dstW + p.x] = y; }
  else { textureStore(outTex, p, vec4f(rgb, 1.0)); }
}

@compute @workgroup_size(8, 8)
fn warp(@builtin(global_invocation_id) gid: vec3u) {
  let p0 = 2u * gid.xy;
  if (p0.x >= P.dstW || p0.y >= P.dstH) { return; }
  let scc = source_coord(vec2f(f32(p0.x), f32(p0.y) + 0.5));      // the block's chroma site
  var cc = vec2f(0.0);
  if (scc.z > 0.5) {
    if (cstateR.planar == 1u) { cc = sample2(texCH, vec2f(scc.x * 0.5, (scc.y - 0.5) * 0.5)); }
    else { cc = sample_cf(scc.xy); }
  }
  for (var dy = 0u; dy < 2u; dy++) {
    for (var dx = 0u; dx < 2u; dx++) {
      let p = p0 + vec2u(dx, dy);
      if (p.x < P.dstW && p.y < P.dstH) {
        let sc = source_coord(vec2f(p));
        if (sc.z > 0.5) {
          let y = sample1(texY, sc.xy);
          emit(p, to_rgb(vec3f(y, cc)), y);
        } else {
          emit(p, vec3f(0.0), 0.0);
        }
      }
    }
  }
}

// ---- supersampled path. Intermediate pixel q -> full-res output position (pixel-centre convention).
fn out_pos(q: vec2f) -> vec2f { return (q + 0.5) / vec2f(P.outSx, P.outSy) - 0.5; }

@compute @workgroup_size(8, 8)
fn warp_ss(@builtin(global_invocation_id) gid: vec3u) {
  let p0 = 2u * gid.xy;
  if (p0.x >= P.dstW || p0.y >= P.dstH) { return; }
  let scc = source_coord(out_pos(vec2f(f32(p0.x), f32(p0.y) + 0.5)));     // the block's chroma site
  var cc = vec2f(0.0);
  if (scc.z > 0.5) {
    if (cstateR.planar == 1u) { cc = sample2(texCH, vec2f(scc.x * 0.5, (scc.y - 0.5) * 0.5)); }
    else { cc = sample_cf(scc.xy); }
  }
  textureStore(ssCw, gid.xy, vec4f(cc, 0.0, 1.0));
  for (var dy = 0u; dy < 2u; dy++) {
    for (var dx = 0u; dx < 2u; dx++) {
      let p = p0 + vec2u(dx, dy);
      if (p.x < P.dstW && p.y < P.dstH) {
        let sc = source_coord(out_pos(vec2f(p)));
        var y = 0.0;
        if (sc.z > 0.5) { y = sample1(texY, sc.xy); }
        textureStore(ssYw, p, vec4f(y, 0.0, 0.0, 1.0));
      }
    }
  }
}

// Downscale taps: precomputed on the CPU (warp.ts downscaleTable, float64 Lanczos-3 normalised per output sample, the
// kernel stretched by sx / sy) — they depend only on the output column / row, never on the frame. Table DT: entries
// of (1 + NT) f32 = first input texel i0, then NT weights for texels i0 .. i0+NT-1 (clamped to the edge; unused
// weights 0). Entry order: luma columns [finW], chroma columns [ceil(finW/2)], luma rows [finH], chroma rows
// [ceil(finH/2)]. Luma texel units = intermediate pixels; chroma = intermediate chroma texels (texel a at luma 2a).
@group(0) @binding(23) var<storage, read> DT: array<f32>;
fn dt_base(e: u32) -> u32 { return e * (P.nTaps + 1u); }

// horizontal pass: luma (finW x iH) and chroma (ceil(finW/2) x ceil(iH/2): output chroma columns x intermediate rows)
@compute @workgroup_size(8, 8)
fn down_h(@builtin(global_invocation_id) gid: vec3u) {
  let dY = vec2i(textureDimensions(ssY));
  let dC = vec2i(textureDimensions(ssC));
  let nt = P.nTaps;
  if (gid.x < P.finW && i32(gid.y) < dY.y) {
    let b = dt_base(gid.x);
    let i0 = i32(DT[b]);
    var acc = 0.0;
    for (var t = 0u; t < nt; t++) {
      acc += DT[b + 1u + t] * textureLoad(ssY, vec2i(clamp(i0 + i32(t), 0, dY.x - 1), i32(gid.y)), 0).x;
    }
    textureStore(hYw, gid.xy, vec4f(acc, 0.0, 0.0, 1.0));
  }
  let cw = (P.finW + 1u) / 2u;
  if (gid.x < cw && i32(gid.y) < dC.y) {
    let b = dt_base(P.finW + gid.x);
    let i0 = i32(DT[b]);
    var acc = vec2f(0.0);
    for (var t = 0u; t < nt; t++) {
      acc += DT[b + 1u + t] * textureLoad(ssC, vec2i(clamp(i0 + i32(t), 0, dC.x - 1), i32(gid.y)), 0).xy;
    }
    textureStore(hCw, gid.xy, vec4f(acc, 0.0, 1.0));
  }
}

fn emit_fin(p: vec2u, rgb: vec3f, y: f32) {
  if (P.dbg == 1u) { coordOut[p.y * P.finW + p.x] = y; }
  else { textureStore(outTex, p, vec4f(rgb, 1.0)); }
}

// vertical pass + compose: one thread per 2x2 output block (chroma once at its site (2i, 2j+0.5), luma per pixel)
@compute @workgroup_size(8, 8)
fn down_v(@builtin(global_invocation_id) gid: vec3u) {
  let p0 = 2u * gid.xy;
  if (p0.x >= P.finW || p0.y >= P.finH) { return; }
  let dY = vec2i(textureDimensions(hY));
  let dC = vec2i(textureDimensions(hC));
  let nt = P.nTaps;
  let cw = (P.finW + 1u) / 2u;
  let rowL = P.finW + cw;              // first luma-row entry
  let rowC = rowL + P.finH;            // first chroma-row entry
  let bc = dt_base(rowC + gid.y);
  let j0c = i32(DT[bc]);
  let cx = min(i32(gid.x), dC.x - 1);
  var cc = vec2f(0.0);
  for (var t = 0u; t < nt; t++) {
    cc += DT[bc + 1u + t] * textureLoad(hC, vec2i(cx, clamp(j0c + i32(t), 0, dC.y - 1)), 0).xy;
  }
  let x1 = min(i32(p0.x) + 1, dY.x - 1);
  for (var dy = 0u; dy < 2u; dy++) {
    let py = p0.y + dy;
    if (py >= P.finH) { continue; }
    let b = dt_base(rowL + py);
    let j0 = i32(DT[b]);
    var a0 = 0.0;
    var a1 = 0.0;
    for (var t = 0u; t < nt; t++) {
      let wt = DT[b + 1u + t];
      let jj = clamp(j0 + i32(t), 0, dY.y - 1);
      a0 += wt * textureLoad(hY, vec2i(i32(p0.x), jj), 0).x;
      a1 += wt * textureLoad(hY, vec2i(x1, jj), 0).x;
    }
    emit_fin(vec2u(p0.x, py), to_rgb(vec3f(a0, cc)), a0);
    if (p0.x + 1u < P.finW) { emit_fin(vec2u(p0.x + 1u, py), to_rgb(vec3f(a1, cc)), a1); }
  }
}

// ---- debug: source-coordinate map, out[(y*W+x)*3 + {0,1,2}] = (S.x, S.y, valid) for dispatch-grid pixel (x,y);
//      full-res output X = (p + 0.5)/outS - 0.5 (pixel-centre convention, same as warp.metal::sp_coord_map)
@compute @workgroup_size(8, 8)
fn coord_map(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= P.dstW || gid.y >= P.dstH) { return; }
  let X = (vec2f(gid.xy) + 0.5) / vec2f(P.outSx, P.outSy) - 0.5;
  let sc = source_coord(X);
  let o = 3u * (gid.y * P.dstW + gid.x);
  coordOut[o] = sc.x; coordOut[o + 1u] = sc.y; coordOut[o + 2u] = sc.z;
}

// ------------------------------------------------------------------------------------------ full-frame fill
// Border synthesis from neighbouring source frames (src/fill.ts; WGSL twin of warp.metal sp_warp_luma_fill /
// sp_warp_chroma_fill without the parallax mesh / gain of the desktop align pass). Frames come from a ring of
// converted SLOTS (warp.ts: the convert pass's Y' / CbCr-per-block packed to r16float / rg16float by pack_y / pack_c):
// slot 0 = the record's own frame, slots 1..4 = its fill sources. Per full-res output position X:
//   main: S0 = source_coord(X) (rows M), d0 = signed distance inside the source (source px, < 0 outside);
//   d0 >= FEATHER_MAIN, or no sources and d0 >= 0: the plain sample; no sources and d0 < 0: soft edge extension;
//   else per source i (composite rows FM_i = M_j G_kj): S_i, w_i = smoothstep(0, FEATHER_NB, d_i) WEIGHT_i (0 outside),
//   reference = the max-w candidate, w_i *= exp(-|v_i - v_ref|^2 / SIGMA^2) (per-pixel consistency),
//   fill = (sum w_i v_i + FB_W v_fb) / (sum w_i + FB_W), v_fb = main sample if d0 >= 0 else the soft edge extension
//   (source edge, 3x3 bilinear blur of radius 1 + FB_BLUR overshoot), out = mix(fill, main, smoothstep(0, FM, d0)).
// Luma per output pixel, chroma once per 2x2 block at its chroma site (as the plain warp). Never black.
struct FillP {
  nSrc: u32, featherMain: f32, featherNb: f32, sigma: f32,
  fbW: f32, fbBlur: f32, pad0: f32, pad1: f32,
  weight: vec4f,
};
@group(0) @binding(24) var<uniform> FPu: FillP;
@group(0) @binding(25) var fY0: texture_2d<f32>;
@group(0) @binding(26) var fY1: texture_2d<f32>;
@group(0) @binding(27) var fY2: texture_2d<f32>;
@group(0) @binding(28) var fY3: texture_2d<f32>;
@group(0) @binding(29) var fY4: texture_2d<f32>;
@group(0) @binding(30) var fC0: texture_2d<f32>;
@group(0) @binding(31) var fC1: texture_2d<f32>;
@group(0) @binding(32) var fC2: texture_2d<f32>;
@group(0) @binding(33) var fC3: texture_2d<f32>;
@group(0) @binding(34) var fC4: texture_2d<f32>;
@group(0) @binding(35) var<storage, read> FM: array<f32>;      // nSrc x nRows x 9 composite rows

fn rows_apply_fm(y: f32, rv: vec3f, base: u32) -> vec3f {
  let nr = f32(P.nRows);
  let g = clamp(y * (nr - 1.0) / (P.srcH - 1.0), 0.0, nr - 1.0);
  let j0 = min(i32(g), i32(P.nRows) - 2);
  let f = g - f32(j0);
  let a = base + u32(j0) * 9u;
  let b = a + 9u;
  let ra = vec3f(FM[a] * rv.x + FM[a + 1u] * rv.y + FM[a + 2u] * rv.z,
                 FM[a + 3u] * rv.x + FM[a + 4u] * rv.y + FM[a + 5u] * rv.z,
                 FM[a + 6u] * rv.x + FM[a + 7u] * rv.y + FM[a + 8u] * rv.z);
  let rb = vec3f(FM[b] * rv.x + FM[b + 1u] * rv.y + FM[b + 2u] * rv.z,
                 FM[b + 3u] * rv.x + FM[b + 4u] * rv.y + FM[b + 5u] * rv.z,
                 FM[b + 6u] * rv.x + FM[b + 7u] * rv.y + FM[b + 8u] * rv.z);
  return ra + (rb - ra) * f;
}

// the same 3-evaluation mapping as source_coord, for row stack `src` (-1 = M, else FM source src) -> (u, v, d)
// with d = signed distance inside the source (source px; -1e30 behind the camera)
fn src_coord_d(X: vec2f, src: i32) -> vec3f {
  let rv = vec3f((X.x - P.outCx) / P.outFx, (X.y - P.outCy) / P.outFx, 1.0);
  let iters = max(i32(P.iters), 1);
  let base = u32(max(src, 0)) * P.nRows * 9u;
  var y = 0.5 * (P.srcH - 1.0);
  var ya = 0.0;
  var ga = 0.0;
  var uv = vec2f(0.0);
  var z = 1.0;
  for (var e = 0; e < iters; e++) {
    var rc: vec3f;
    if (src < 0) { rc = rows_apply(y, rv); } else { rc = rows_apply_fm(y, rv, base); }
    uv = project(rc);
    z = rc.z;
    let g = uv.y - y;
    var yn = uv.y;
    if (e >= 1) {
      let dy = y - ya;
      if (dy != 0.0) {
        let s = (g - ga) / dy;
        if (s <= -0.1 && s >= -2.0) { yn = y - g / s; }
      }
    }
    ya = y; ga = g; y = yn;
  }
  var d = -1e30;
  if (z > 0.0) { d = min(min(uv.x + 0.5, P.srcW - 0.5 - uv.x), min(uv.y + 0.5, P.srcH - 0.5 - uv.y)); }
  return vec3f(uv, d);
}

fn smooth01(e1: f32, x: f32) -> f32 {
  let t = clamp(x / max(e1, 1e-6), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

// bilinear (clamped taps) for the soft edge extension
fn bilin(t: texture_2d<f32>, s: vec2f) -> vec2f {
  let mx = vec2i(textureDimensions(t)) - 1;
  let fl = floor(s);
  let f = s - fl;
  let b = vec2i(fl);
  let a00 = textureLoad(t, clamp(b, vec2i(0), mx), 0).xy;
  let a10 = textureLoad(t, clamp(b + vec2i(1, 0), vec2i(0), mx), 0).xy;
  let a01 = textureLoad(t, clamp(b + vec2i(0, 1), vec2i(0), mx), 0).xy;
  let a11 = textureLoad(t, clamp(b + vec2i(1, 1), vec2i(0), mx), 0).xy;
  return mix(mix(a00, a10, f.x), mix(a01, a11, f.x), f.y);
}
// soft edge extension: the texture's edge nearest to s, 3x3 bilinear blur of radius 1 + blur * overshoot
fn edge_ext(t: texture_2d<f32>, s: vec2f) -> vec2f {
  let mx = vec2f(textureDimensions(t)) - 1.0;
  let c = clamp(s, vec2f(0.0), mx);
  let r = 1.0 + FPu.fbBlur * length(s - c);
  var acc = vec2f(0.0);
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) { acc += bilin(t, c + r * vec2f(f32(i), f32(j))); }
  }
  return acc * (1.0 / 9.0);
}

fn nb_y(i: i32, s: vec2f) -> f32 {
  switch i {
    case 0: { return sample1(fY1, s); }
    case 1: { return sample1(fY2, s); }
    case 2: { return sample1(fY3, s); }
    default: { return sample1(fY4, s); }
  }
}
fn nb_c(i: i32, s: vec2f) -> vec2f {
  switch i {
    case 0: { return sample2(fC1, s); }
    case 1: { return sample2(fC2, s); }
    case 2: { return sample2(fC3, s); }
    default: { return sample2(fC4, s); }
  }
}

// candidate combination (luma: .x, chroma: .xy), sp_fill_combine
fn fill_combine(v: array<vec2f, 4>, w: array<f32, 4>, n: i32, vfb: vec2f) -> vec2f {
  var best = -1;
  var bw = 0.0;
  for (var i = 0; i < n; i++) { if (w[i] > bw) { bw = w[i]; best = i; } }
  let sig = FPu.sigma;
  let fbw = max(FPu.fbW, 1e-6);
  var acc = vfb * fbw;
  var ws = fbw;
  for (var i = 0; i < n; i++) {
    var wi = w[i];
    if (wi <= 0.0) { continue; }
    if (sig > 0.0 && best >= 0 && i != best) {
      let d = v[i] - v[best];
      wi *= exp(-dot(d, d) / (sig * sig));
    }
    acc += wi * v[i];
    ws += wi;
  }
  return acc / ws;
}

// filled luma at full-res output position X
fn fill_y(X: vec2f) -> f32 {
  let s0 = src_coord_d(X, -1);
  let d0 = s0.z;
  let fm = FPu.featherMain;
  let n = i32(min(FPu.nSrc, 4u));
  var vm = 0.0;
  if (d0 >= 0.0) { vm = sample1(fY0, s0.xy); }
  if (d0 >= fm || (n <= 0 && d0 >= 0.0)) { return vm; }
  if (n <= 0) { return edge_ext(fY0, s0.xy).x; }
  var cv: array<vec2f, 4>;
  var cw: array<f32, 4>;
  for (var i = 0; i < n; i++) {
    let si = src_coord_d(X, i);
    cw[i] = 0.0;
    cv[i] = vec2f(0.0);
    if (si.z > 0.0) {
      cw[i] = smooth01(FPu.featherNb, si.z) * FPu.weight[i];
      cv[i] = vec2f(nb_y(i, si.xy), 0.0);
    }
  }
  var vfb = vec2f(vm, 0.0);
  if (d0 < 0.0) { vfb = vec2f(edge_ext(fY0, s0.xy).x, 0.0); }
  let f = fill_combine(cv, cw, n, vfb).x;
  var a = 0.0;
  if (d0 >= 0.0) { a = smooth01(fm, d0); }
  return f + (vm - f) * a;
}

// filled CbCr at the full-res output position Xc of a chroma site
fn fill_c(Xc: vec2f) -> vec2f {
  let s0 = src_coord_d(Xc, -1);
  let d0 = s0.z;
  let c0 = vec2f(s0.x * 0.5, (s0.y - 0.5) * 0.5);
  let fm = FPu.featherMain;
  let n = i32(min(FPu.nSrc, 4u));
  var vm = vec2f(0.0);
  if (d0 >= 0.0) { vm = sample2(fC0, c0); }
  if (d0 >= fm || (n <= 0 && d0 >= 0.0)) { return vm; }
  if (n <= 0) { return edge_ext(fC0, c0); }
  var cv: array<vec2f, 4>;
  var cw: array<f32, 4>;
  for (var i = 0; i < n; i++) {
    let si = src_coord_d(Xc, i);
    cw[i] = 0.0;
    cv[i] = vec2f(0.0);
    if (si.z > 0.0) {
      cw[i] = smooth01(FPu.featherNb, si.z) * FPu.weight[i];
      cv[i] = nb_c(i, vec2f(si.x * 0.5, (si.y - 0.5) * 0.5));
    }
  }
  var vfb = vm;
  if (d0 < 0.0) { vfb = edge_ext(fC0, c0); }
  let f = fill_combine(cv, cw, n, vfb);
  var a = 0.0;
  if (d0 >= 0.0) { a = smooth01(fm, d0); }
  return f + (vm - f) * a;
}

@compute @workgroup_size(8, 8)
fn warp_fill(@builtin(global_invocation_id) gid: vec3u) {
  let p0 = 2u * gid.xy;
  if (p0.x >= P.dstW || p0.y >= P.dstH) { return; }
  let cc = fill_c(vec2f(f32(p0.x), f32(p0.y) + 0.5));
  for (var dy = 0u; dy < 2u; dy++) {
    for (var dx = 0u; dx < 2u; dx++) {
      let p = p0 + vec2u(dx, dy);
      if (p.x < P.dstW && p.y < P.dstH) {
        let y = fill_y(vec2f(p));
        emit(p, to_rgb(vec3f(y, cc)), y);
      }
    }
  }
}

@compute @workgroup_size(8, 8)
fn warp_ss_fill(@builtin(global_invocation_id) gid: vec3u) {
  let p0 = 2u * gid.xy;
  if (p0.x >= P.dstW || p0.y >= P.dstH) { return; }
  textureStore(ssCw, gid.xy, vec4f(fill_c(out_pos(vec2f(f32(p0.x), f32(p0.y) + 0.5))), 0.0, 1.0));
  for (var dy = 0u; dy < 2u; dy++) {
    for (var dx = 0u; dx < 2u; dx++) {
      let p = p0 + vec2u(dx, dy);
      if (p.x < P.dstW && p.y < P.dstH) {
        textureStore(ssYw, p, vec4f(fill_y(out_pos(vec2f(p))), 0.0, 0.0, 1.0));
      }
    }
  }
}

// ---- slot packing (render passes): the convert pass's float intermediates -> f16 ring slots
@vertex
fn pack_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(i & 2u) * 2.0 - 1.0;
  return vec4f(x, y, 0.0, 1.0);
}
@fragment
fn pack_y(@builtin(position) p: vec4f) -> @location(0) vec4f {
  return vec4f(textureLoad(texY, vec2i(p.xy), 0).x, 0.0, 0.0, 1.0);
}
@fragment
fn pack_c(@builtin(position) p: vec4f) -> @location(0) vec4f {
  return vec4f(textureLoad(texCH, vec2i(p.xy), 0).xy, 0.0, 1.0);
}
