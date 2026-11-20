// Stillpoint post-processing kernels, after the warp (shaders/warp.metal). Compiled at runtime by sprender (export)
// and by Stillpoint.app (preview), so a LUT'd preview frame is the exported frame bit for bit.
//
// Planes are the warp's output: luma r16Unorm, chroma rg16Unorm (4:2:0, 10-bit codes MSB-aligned, chroma left-sited
// horizontally and centred vertically, like warp.metal's sp_warp_chroma). Every kernel writes 10-bit-quantised values
// (pp_q10 == warp.metal's sp_q10).
//
// 1. Resize / crop (output size and aspect): separable, two passes per plane.
//      src = A * dst_index + B (plane pixels, per axis; the CPU folds the crop offset, the scale and the chroma siting
//      into A, B). Filter: Lanczos-3 stretched by max(A, 1), so a downscale is properly low-passed (support 3·A source
//      pixels), an upscale is plain Lanczos-3. Weights are normalised; source taps are clamped to the plane.
//      pp_resize_h: unorm plane -> float intermediate (all source rows, dst columns)
//      pp_resize_v: float intermediate -> unorm plane (dst rows)
// 2. 3D LUT (.cube): pp_lut, one thread per chroma sample: the 2x2 luma pixels and their chroma sample -> R'G'B'
//      (source matrix / range) -> LUT (manual trilinear: exact and identical in both binaries) -> Y'CbCr (output
//      matrix): 4 luma values, chroma = the mean of the 4. 1D LUTs are not supported.

#include <metal_stdlib>
using namespace metal;

static inline float4 pp_q10(float4 v) {
    return clamp(round(v * (65535.0f / 64.0f)), 0.0f, 1023.0f) * (64.0f / 65535.0f);
}

static inline float pp_lanczos3(float x) {
    x = fabs(x);
    if (x < 1e-6f) return 1.0f;
    if (x >= 3.0f) return 0.0f;
    float px = M_PI_F * x;
    return 3.0f * sin(px) * sin(px / 3.0f) / (px * px);
}

// R[0] = A, R[1] = B, R[2] = filter scale max(A, 1), R[3] = source extent along the axis (plane pixels)
kernel void pp_resize_h(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant float* R [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    float c = R[0] * float(gid.x) + R[1];
    float f = R[2];
    int n = int(R[3]) - 1;
    int i0 = int(floor(c - 3.0f * f)) + 1, i1 = int(floor(c + 3.0f * f));
    float4 acc = 0.0f;
    float ws = 0.0f;
    for (int i = i0; i <= i1; i++) {
        float w = pp_lanczos3((float(i) - c) / f);
        if (w == 0.0f) continue;
        int q = clamp(i, 0, n);
        acc += w * src.read(uint2(q, gid.y));
        ws += w;
    }
    dst.write(ws != 0.0f ? acc / ws : float4(0.0f), gid);
}

kernel void pp_resize_v(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant float* R [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    float c = R[0] * float(gid.y) + R[1];
    float f = R[2];
    int n = int(R[3]) - 1;
    int i0 = int(floor(c - 3.0f * f)) + 1, i1 = int(floor(c + 3.0f * f));
    float4 acc = 0.0f;
    float ws = 0.0f;
    for (int i = i0; i <= i1; i++) {
        float w = pp_lanczos3((float(i) - c) / f);
        if (w == 0.0f) continue;
        int q = clamp(i, 0, n);
        acc += w * src.read(uint2(gid.x, q));
        ws += w;
    }
    dst.write(pp_q10(ws != 0.0f ? acc / ws : float4(0.0f)), gid);
}

// L[0] LUT size N, L[1] full range (1) / video range (0), L[2..3] source Kr, Kb, L[4..5] output Kr, Kb,
// L[6..8] DOMAIN_MIN, L[9..11] DOMAIN_MAX
static inline float3 pp_to_rgb(float y16, float2 c16, constant float* L) {
    float yc = y16 * (65535.0f / 64.0f), cb = c16.x * (65535.0f / 64.0f), cr = c16.y * (65535.0f / 64.0f);
    float Y, U, V;
    if (L[1] > 0.5f) { Y = yc / 1023.0f; U = (cb - 512.0f) / 1023.0f; V = (cr - 512.0f) / 1023.0f; }
    else { Y = (yc - 64.0f) / 876.0f; U = (cb - 512.0f) / 896.0f; V = (cr - 512.0f) / 896.0f; }
    float kr = L[2], kb = L[3], kg = 1.0f - kr - kb;
    float r = Y + 2.0f * (1.0f - kr) * V;
    float b = Y + 2.0f * (1.0f - kb) * U;
    float g = (Y - kr * r - kb * b) / kg;
    return float3(r, g, b);
}

static inline float3 pp_lut_sample(texture3d<float, access::read> lut, float3 rgb, constant float* L) {
    int N = int(L[0]);
    float3 dmin = float3(L[6], L[7], L[8]), dmax = float3(L[9], L[10], L[11]);
    float3 u = clamp((rgb - dmin) / max(dmax - dmin, float3(1e-6f)), 0.0f, 1.0f) * float(N - 1);
    int3 i0 = min(int3(floor(u)), int3(N - 2));
    float3 t = u - float3(i0);
    float3 acc = 0.0f;
    for (int k = 0; k < 8; k++) {
        int3 o = int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        float w = (o.x ? t.x : 1.0f - t.x) * (o.y ? t.y : 1.0f - t.y) * (o.z ? t.z : 1.0f - t.z);
        acc += w * lut.read(uint3(i0 + o)).rgb;
    }
    return acc;
}

kernel void pp_lut(texture2d<float, access::read> srcY [[texture(0)]],
                   texture2d<float, access::read> srcC [[texture(1)]],
                   texture2d<float, access::write> dstY [[texture(2)]],
                   texture2d<float, access::write> dstC [[texture(3)]],
                   texture3d<float, access::read> lut [[texture(4)]],
                   constant float* L [[buffer(0)]],
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dstC.get_width() || gid.y >= dstC.get_height()) return;
    float2 c = srcC.read(gid).rg;
    float kr = L[4], kb = L[5], kg = 1.0f - kr - kb;
    bool full = L[1] > 0.5f;
    float2 uvSum = 0.0f;
    for (int k = 0; k < 4; k++) {
        uint2 p = uint2(2 * gid.x + (k & 1), 2 * gid.y + (k >> 1));
        float3 rgb = pp_lut_sample(lut, pp_to_rgb(srcY.read(p).r, c, L), L);
        float Y = kr * rgb.r + kg * rgb.g + kb * rgb.b;
        uvSum += float2((rgb.b - Y) / (2.0f * (1.0f - kb)), (rgb.r - Y) / (2.0f * (1.0f - kr)));
        float yc = full ? Y * 1023.0f : 64.0f + 876.0f * Y;
        dstY.write(pp_q10(float4(yc * (64.0f / 65535.0f))), p);
    }
    float2 uv = 0.25f * uvSum;
    float2 cc = full ? 512.0f + 1023.0f * uv : 512.0f + 896.0f * uv;
    dstC.write(pp_q10(float4(cc.x, cc.y, 0.0f, 0.0f) * (64.0f / 65535.0f)), gid);
}
