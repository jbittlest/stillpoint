// Stillpoint web — GPU KLT for the vision second pass (gpu/klt.ts drives it).
//
// One grey pyramid per frame, packed in an atlas IG (rgba32float: I, d/dx, d/dy): level 0 (W x H) at (0, 0), level
// l >= 1 at x = W, y = sum of the heights of levels 1 .. l-1 (W/2 x H/2, W/4 x H/4, W/8 x H/8). The grey levels are
// built in shared scratch textures (r32float, one per level). Pixel centres at integers.
//   prep   external VideoFrame -> grey level 0 (box filter via bilinear taps; luma 0..255)
//   down   level l -> level l+1 (2x2 mean)
//   grad   central differences on every level (clamped inside the level)
//   detect one corner per CELL x CELL cell of level 0: the max of the min-eigenvalue of the 7x7 structure tensor
//          over stride-2 candidates (border excluded)
//   lk     one workgroup per task: pyramidal Lucas-Kanade (15x15 window) of a level-0 point of frame A into frame
//          B (next or previous) from an initial guess, then back from the result into A (forward-backward check)

struct Params {
  w: u32, h: u32, levels: u32, cell: u32,
  srcW: f32, srcH: f32, taps: u32, border: u32,
  cellsX: u32, cellsY: u32, level: u32, pad: u32,
};
@group(0) @binding(0) var<uniform> P: Params;

fn lvlW(l: u32) -> u32 { return P.w >> l; }
fn lvlH(l: u32) -> u32 { return P.h >> l; }
fn lvlOrigin(l: u32) -> vec2u {
  if (l == 0u) { return vec2u(0u, 0u); }
  var y = 0u;
  for (var i = 1u; i < l; i++) { y += P.h >> i; }
  return vec2u(P.w, y);
}

// ---------------------------------------------------------------- prep
@group(1) @binding(0) var srcTex: texture_external;
@group(1) @binding(1) var srcSamp: sampler;
@group(1) @binding(2) var outI: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn prep(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= P.w || id.y >= P.h) { return; }
  let s = vec2f(P.srcW / f32(P.w), P.srcH / f32(P.h));
  let c = (vec2f(id.xy) + 0.5) * s;
  let n = P.taps;
  var acc = 0.0;
  for (var j = 0u; j < n; j++) {
    for (var i = 0u; i < n; i++) {
      let o = (vec2f(f32(i), f32(j)) + 0.5) * (s / f32(n)) - 0.5 * s;
      let uv = (c + o) / vec2f(P.srcW, P.srcH);
      let rgb = textureSampleBaseClampToEdge(srcTex, srcSamp, uv).rgb;
      acc += dot(rgb, vec3f(0.299, 0.587, 0.114));
    }
  }
  textureStore(outI, vec2i(id.xy), vec4f(255.0 * acc / f32(n * n), 0.0, 0.0, 1.0));
}

// ---------------------------------------------------------------- down (level P.level -> P.level + 1; separate textures)
@group(1) @binding(0) var inI: texture_2d<f32>;
@group(1) @binding(1) var downI: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) id: vec3u) {
  let l = P.level;
  if (id.x >= lvlW(l + 1u) || id.y >= lvlH(l + 1u)) { return; }
  let p = 2 * vec2i(id.xy);
  let v = textureLoad(inI, p, 0).x + textureLoad(inI, p + vec2i(1, 0), 0).x + textureLoad(inI, p + vec2i(0, 1), 0).x
        + textureLoad(inI, p + vec2i(1, 1), 0).x;
  textureStore(downI, vec2i(id.xy), vec4f(0.25 * v, 0.0, 0.0, 1.0));
}

// ---------------------------------------------------------------- grad (level P.level texture -> its atlas region)
@group(1) @binding(0) var gI: texture_2d<f32>;
@group(1) @binding(1) var outIG: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn grad(@builtin(global_invocation_id) id: vec3u) {
  let l = P.level;
  let w = i32(lvlW(l)); let h = i32(lvlH(l));
  let x = i32(id.x); let y = i32(id.y);
  if (x >= w || y >= h) { return; }
  let xm = max(x - 1, 0); let xp = min(x + 1, w - 1);
  let ym = max(y - 1, 0); let yp = min(y + 1, h - 1);
  let I = textureLoad(gI, vec2i(x, y), 0).x;
  let gx = 0.5 * (textureLoad(gI, vec2i(xp, y), 0).x - textureLoad(gI, vec2i(xm, y), 0).x);
  let gy = 0.5 * (textureLoad(gI, vec2i(x, yp), 0).x - textureLoad(gI, vec2i(x, ym), 0).x);
  textureStore(outIG, vec2i(lvlOrigin(l)) + vec2i(x, y), vec4f(I, gx, gy, 0.0));
}

// ---------------------------------------------------------------- detect
@group(1) @binding(0) var dIG: texture_2d<f32>;
@group(1) @binding(1) var<storage, read_write> cells: array<vec4f>;

var<workgroup> dBest: array<vec4f, 64>;

@compute @workgroup_size(64)
fn detect(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let cx = wg.x; let cy = wg.y;
  let C = P.cell;
  let x0 = cx * C; let y0 = cy * C;
  let nc = C / 2u;
  var best = vec4f(-1.0, 0.0, 0.0, 0.0);
  let bd = i32(P.border);
  for (var q = li; q < nc * nc; q += 64u) {
    let x = i32(x0 + 2u * (q % nc)); let y = i32(y0 + 2u * (q / nc));
    if (x < bd || y < bd || x >= i32(P.w) - bd || y >= i32(P.h) - bd) { continue; }
    var a = 0.0; var b = 0.0; var c = 0.0;
    for (var j = -3; j <= 3; j++) {
      for (var i = -3; i <= 3; i++) {
        let g = textureLoad(dIG, vec2i(x + i, y + j), 0);
        a += g.y * g.y; b += g.y * g.z; c += g.z * g.z;
      }
    }
    let r = 0.5 * (a + c - sqrt((a - c) * (a - c) + 4.0 * b * b));
    if (r > best.x) { best = vec4f(r, f32(x), f32(y), 0.0); }
  }
  dBest[li] = best;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (li < s) { if (dBest[li + s].x > dBest[li].x) { dBest[li] = dBest[li + s]; } }
    workgroupBarrier();
  }
  if (li == 0u) { cells[cy * P.cellsX + cx] = dBest[0]; }
}

// ---------------------------------------------------------------- lk
struct Task { xa: f32, ya: f32, gx: f32, gy: f32, dir: u32, p0: u32, p1: u32, p2: u32 };
@group(1) @binding(0) var<storage, read> tasks: array<Task>;
@group(1) @binding(1) var<storage, read_write> results: array<vec4f>;
@group(1) @binding(2) var tA: texture_2d<f32>;
@group(1) @binding(3) var tN: texture_2d<f32>;
@group(1) @binding(4) var tP: texture_2d<f32>;

const R: i32 = 7;
const NW: u32 = 225u;     // (2R+1)^2
var<workgroup> red: array<vec4f, 64>;
var<workgroup> redOut: vec4f;

fn bilAt(which: u32, l: u32, x: f32, y: f32) -> vec3f {
  let o = vec2f(lvlOrigin(l));
  let w = f32(lvlW(l)); let h = f32(lvlH(l));
  let xc = clamp(x, 0.0, w - 1.001); let yc = clamp(y, 0.0, h - 1.001);
  let x0 = floor(xc); let y0 = floor(yc);
  let fx = xc - x0; let fy = yc - y0;
  let p = vec2i(o + vec2f(x0, y0));
  var a: vec4f; var b: vec4f; var c: vec4f; var d: vec4f;
  if (which == 0u) {
    a = textureLoad(tA, p, 0); b = textureLoad(tA, p + vec2i(1, 0), 0); c = textureLoad(tA, p + vec2i(0, 1), 0); d = textureLoad(tA, p + vec2i(1, 1), 0);
  } else if (which == 1u) {
    a = textureLoad(tN, p, 0); b = textureLoad(tN, p + vec2i(1, 0), 0); c = textureLoad(tN, p + vec2i(0, 1), 0); d = textureLoad(tN, p + vec2i(1, 1), 0);
  } else {
    a = textureLoad(tP, p, 0); b = textureLoad(tP, p + vec2i(1, 0), 0); c = textureLoad(tP, p + vec2i(0, 1), 0); d = textureLoad(tP, p + vec2i(1, 1), 0);
  }
  return ((a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy).xyz;
}

/** workgroup sum of v (all invocations get the uniform result) */
fn wsum(li: u32, v: vec4f) -> vec4f {
  red[li] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (li < s) { red[li] += red[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) { redOut = red[0]; }
  return workgroupUniformLoad(&redOut);
}

/** pyramidal LK of point p of frame `a` into frame `b` from guess g; returns (x, y, ok, mineig) */
fn track(li: u32, a: u32, b: u32, p: vec2f, g: vec2f) -> vec4f {
  let L = P.levels;
  var d = (g - p) / f32(1u << (L - 1u));
  var ok = 1.0;
  var me = 0.0;
  for (var lr = 0u; lr < L; lr++) {
    let l = L - 1u - lr;
    let s = f32(1u << l);
    let x0 = (p.x + 0.5) / s - 0.5; let y0 = (p.y + 0.5) / s - 0.5;
    var tI: array<f32, 4>; var tX: array<f32, 4>; var tY: array<f32, 4>; var ox: array<f32, 4>; var oy: array<f32, 4>;
    var G = vec4f(0.0);
    for (var m = 0u; m < 4u; m++) {
      let q = li + 64u * m;
      if (q < NW) {
        let i = f32(i32(q % 15u) - R); let j = f32(i32(q / 15u) - R);
        ox[m] = i; oy[m] = j;
        let v = bilAt(a, l, x0 + i, y0 + j);
        tI[m] = v.x; tX[m] = v.y; tY[m] = v.z;
        G += vec4f(v.y * v.y, v.y * v.z, v.z * v.z, 0.0);
      }
    }
    let Gs = wsum(li, G);
    let det = Gs.x * Gs.z - Gs.y * Gs.y;
    let tr = Gs.x + Gs.z;
    let mineig = 0.5 * (tr - sqrt(max(tr * tr - 4.0 * det, 0.0))) / f32(NW);
    if (l == 0u) { me = mineig; }
    if (!(mineig > 1e-2) || !(abs(det) > 1e-9)) { ok = 0.0; break; }
    for (var it = 0u; it < 20u; it++) {
      var bv = vec4f(0.0);
      for (var m = 0u; m < 4u; m++) {
        let q = li + 64u * m;
        if (q < NW) {
          let e = tI[m] - bilAt(b, l, x0 + ox[m] + d.x, y0 + oy[m] + d.y).x;
          bv += vec4f(e * tX[m], e * tY[m], 0.0, 0.0);
        }
      }
      let bs = wsum(li, bv);
      let u = vec2f(Gs.z * bs.x - Gs.y * bs.y, Gs.x * bs.y - Gs.y * bs.x) / det;
      d += u;
      if (dot(u, u) < 1e-4) { break; }
    }
    if (l > 0u) { d *= 2.0; }
  }
  let r = p + d;
  if (!(abs(r.x) < 1e6) || !(abs(r.y) < 1e6)) { ok = 0.0; }
  return vec4f(r, ok, me);
}

@compute @workgroup_size(64)
fn lk(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = tasks[wg.x];
  let b = select(1u, 2u, t.dir == 1u);
  let p = vec2f(t.xa, t.ya);
  let f = track(li, 0u, b, p, vec2f(t.gx, t.gy));
  var back = vec4f(0.0);
  if (f.z > 0.5) { back = track(li, b, 0u, f.xy, p); }
  if (li == 0u) {
    results[2u * wg.x] = vec4f(f.xy, back.xy);
    results[2u * wg.x + 1u] = vec4f(f.z * back.z, f.w, 0.0, 0.0);
  }
}
