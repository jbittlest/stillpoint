// Bench (engine v7, 2026-11-19): VTMotionEstimationSession (macOS 26) block motion vectors on raw gray frames.
// Build: clang -O2 -o vtme scripts/vtme_bench.c -framework VideoToolbox -framework CoreVideo -framework CoreFoundation -framework CoreMedia
// usage: vtme IN.raw W H N OUT.raw [block=4|16] [multipass 0|1]   (OUT: N-1 frames of 2 x float16 per block)
// Result on OA4 0012 (960x720): 16x16 0.9-1.6 ms/pair, 4x4 8-12 ms/pair; vectors are -0.64..-0.84 x the KLT flow with
// 1.4-4.9 px median disagreement and 0.4-1.5 px in a fitted affine translation: too coarse for the mesh (0.1 px).
#include <VideoToolbox/VideoToolbox.h>
#include <CoreVideo/CoreVideo.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>
#include <dispatch/dispatch.h>

static CVPixelBufferRef mk(const uint8_t *g, int W, int H) {
    CVPixelBufferRef pb = NULL;
    CFDictionaryRef empty = CFDictionaryCreate(NULL, NULL, NULL, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    const void *k[] = {kCVPixelBufferIOSurfacePropertiesKey}; const void *v[] = {empty};
    CFDictionaryRef at = CFDictionaryCreate(NULL, k, v, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    if (CVPixelBufferCreate(NULL, W, H, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, at, &pb) != kCVReturnSuccess) return NULL;
    CFRelease(at); CFRelease(empty);
    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t *y = CVPixelBufferGetBaseAddressOfPlane(pb, 0); size_t ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
    for (int r = 0; r < H; r++) memcpy(y + r * ys, g + (size_t)r * W, W);
    uint8_t *c = CVPixelBufferGetBaseAddressOfPlane(pb, 1); size_t cs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
    for (int r = 0; r < H / 2; r++) memset(c + r * cs, 128, W);
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage\n"); return 2; }
    int W = atoi(argv[2]), H = atoi(argv[3]), N = atoi(argv[4]);
    int blk = argc > 6 ? atoi(argv[6]) : 4; int mp = argc > 7 ? atoi(argv[7]) : 0;
    FILE *f = fopen(argv[1], "rb"); size_t fsz = (size_t)W * H;
    uint8_t *buf = malloc(fsz * N); if (fread(buf, 1, fsz * N, f) != fsz * N) { fprintf(stderr, "short read\n"); return 1; } fclose(f);
    CFNumberRef bn = CFNumberCreate(NULL, kCFNumberIntType, &blk);
    const void *k[] = {kVTMotionEstimationSessionCreationOption_MotionVectorSize, kVTMotionEstimationSessionCreationOption_UseMultiPassSearch};
    const void *v[] = {bn, mp ? kCFBooleanTrue : kCFBooleanFalse};
    CFDictionaryRef opt = CFDictionaryCreate(NULL, k, v, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    VTMotionEstimationSessionRef s = NULL;
    OSStatus st = VTMotionEstimationSessionCreate(NULL, opt, W, H, &s);
    if (st) { fprintf(stderr, "create failed %d\n", (int)st); return 1; }
    CFDictionaryRef attrs = NULL; VTMotionEstimationSessionCopySourcePixelBufferAttributes(s, &attrs);
    if (attrs) { CFShow(attrs); CFRelease(attrs); }
    CVPixelBufferRef *pbs = calloc(N, sizeof(*pbs));
    for (int i = 0; i < N; i++) pbs[i] = mk(buf + fsz * i, W, H);
    FILE *out = fopen(argv[5], "wb");
    __block int mvw = 0, mvh = 0; __block OSType fmt = 0; __block size_t bpr = 0;
    mach_timebase_info_data_t tb; mach_timebase_info(&tb);
    uint64_t t0 = mach_absolute_time();
    for (int i = 0; i + 1 < N; i++) {
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        st = VTMotionEstimationSessionEstimateMotionVectors(s, pbs[i], pbs[i + 1], i + 2 < N ? kVTMotionEstimationFrameFlags_CurrentBufferWillBeNextReferenceBuffer : 0, NULL,
            ^(OSStatus status, VTMotionEstimationInfoFlags fl, CFDictionaryRef info, CVPixelBufferRef mv) {
                if (status || !mv) { fprintf(stderr, "frame err %d\n", (int)status); dispatch_semaphore_signal(sem); return; }
                CVPixelBufferLockBaseAddress(mv, kCVPixelBufferLock_ReadOnly);
                mvw = (int)CVPixelBufferGetWidth(mv); mvh = (int)CVPixelBufferGetHeight(mv); fmt = CVPixelBufferGetPixelFormatType(mv);
                bpr = CVPixelBufferGetBytesPerRow(mv); uint8_t *p = CVPixelBufferGetBaseAddress(mv);
                size_t row = CVPixelBufferGetWidth(mv) * (CVPixelBufferGetBytesPerRow(mv) / CVPixelBufferGetWidth(mv));
                for (int r = 0; r < mvh; r++) fwrite(p + r * bpr, 1, row, out);
                CVPixelBufferUnlockBaseAddress(mv, kCVPixelBufferLock_ReadOnly);
                dispatch_semaphore_signal(sem);
            });
        if (st) { fprintf(stderr, "estimate failed %d\n", (int)st); return 1; }
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    }
    double ms = (double)(mach_absolute_time() - t0) * tb.numer / tb.denom / 1e6;
    fclose(out);
    printf("pairs %d  %.2f ms/pair  mv %dx%d fmt %c%c%c%c (0x%x) bpr %zu\n", N - 1, ms / (N - 1), mvw, mvh,
           (fmt >> 24) & 255, (fmt >> 16) & 255, (fmt >> 8) & 255, fmt & 255, fmt, bpr);
    VTMotionEstimationSessionInvalidate(s);
    return 0;
}
