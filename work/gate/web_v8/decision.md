# Web v8: vision second pass ("Max smoothness") in the browser (2026-11-29)

Judge eval 2.0 (`eval.gate window`, unchanged). Web exports from the real app in headless Chrome
(`web/test/vision.judge.mjs`): source size and rate, **Max** quality HEVC (hardware encoder), the same output focal for
both runs of a window (`--outfx`), so the crop footprint is identical (column "crop footprint"). The vision pass ran
over the window +- 3 s (as the v8 window analyses did). HEVC exports are not bit-exact run to run: differences under
~10 % are ties. Per-window tables: `gate_<window>.md` (rows `webgyro` = Max smoothness off, `webvision` = on;
`band05` on DJI_0028 = an A/B with the band knots pulled halfway to the centre knot, rejected: jello 1.24 vs 0.90).

## What it does (web/src/vision/, gpu/klt.*)

Measurement on the ORIGINAL frames against the gyro plan's own camera rows (no preview render, so one decode):
960-px grey pyramid per frame on the GPU (3-frame ring), one Shi-Tomasi corner per 24 px cell, 15x15 pyramidal LK of
the middle frame's corners into both neighbours from the gyro prediction, forward-backward checked (0.3 px). Per
middle frame the three-frame delta (forward + backward residual: constant-velocity parallax cancels) and the single
forward pair, both fitted row-quadratic (IRLS-Cauchy, ridge) at 3 row knots and rotated to the world frame. Fold =
port of `pipeline.delta_dense` + `closedloop.fold_residuals` per knot (xover 4 Hz, delta-support trust 0.4/0.7,
Hampel outliers with gyro-refute, anchored weighted integration, 1 Hz order-4 high-pass, support weight, 0.5 deg clamp,
step limiter, jump guard), the 3 knot series merged at their rolling-shutter times, applied as
q' = Exp(d(t)) q to the telemetry; the plan is then re-smoothed by the usual optimizer. 2 folds, LINEAR (the
measurement minus what the first fold applied; tracks do not depend on the plan). The TS fold matches the Python
`weighted_integrate` / `_highpass` / `support_weight` to 1e-11.

Sanity: the web measurement agrees with the engine's own open-loop measurement on DJI_0034 (measured HF 0.54-0.58 px
web vs 0.576 px engine loop 0; after the fold 0.05-0.06 web (linear) vs 0.068 engine loop 1).

## Results (1080p-eq px; lower is better)

| window | run | HF | calm | 2-8 Hz | 8-30 Hz | roll deg | 8-30 roll | jello | SP-only jumps >1 px | footprint |
|---|---|---|---|---|---|---|---|---|---|---|
| DJI_0034 1-15 | web gyro only | 0.825 | 0.766 | 0.756 | 0.338 | 0.0712 | 0.0288 | 0.319 | 2 | 0.6239 |
| | **web Max smoothness** | **0.152** | **0.155** | **0.121** | **0.092** | **0.0094** | **0.0062** | 0.318 | **0** | 0.6239 |
| | Mac engine v8 (ProRes) | 0.099 | 0.098 | 0.084 | 0.052 | 0.0043 | - | 0.291 | 0 | 0.6236 |
| DJI_0028 8-33 | web gyro only | 1.024 | 0.888 | 0.967 | 0.370 | 0.0695 | 0.0281 | 1.285 | 3 | 0.6318 |
| | **web Max smoothness** | **0.628** | **0.112** | **0.617** | **0.161** | **0.0289** | **0.0103** | **0.896** | **16 (worse)** | 0.6318 |
| | Mac engine v8 (ProRes) | 0.509 | 0.144 | 0.488 | 0.172 | 0.0184 | - | 1.298 | 6 | 0.6329 |
| DJI_0025 1-15 | web gyro only | 0.624 | 0.517 | 0.582 | 0.239 | 0.0399 | 0.0173 | 0.883 | 5 | 0.6276 |
| | **web Max smoothness** | **0.364** | **0.104** | **0.365** | **0.075** | **0.0100** | **0.0040** | 0.860 | 2 | 0.6276 |
| | Mac engine v8 (ProRes) | 0.359 | 0.120 | 0.363 | 0.077 | 0.0092 | - | 0.894 | 0 | 0.6291 |

Max smoothness vs gyro only: HF -82 / -39 / -42 %, calm-cruise -80 / -87 / -80 %, 8-30 Hz -73 / -56 / -69 %,
roll -87 / -58 / -75 %: far beyond the ~10 % HEVC noise on every window. Jello ties (DJI_0028: better). It is
close to the Mac engine v8 (ties on DJI_0025 and on calm / 8-30 Hz of DJI_0028; ~50 % behind on DJI_0034 HF, where the
engine re-measures on its own renders through 3 folds). Regression: on the fast low flight DJI_0028 8-33 it adds
Stillpoint-only jumps > 1 px (16, max 3.05 px; gyro only 3, engine v8 6, Gyroflow's render has 15 self spikes); the
corrections there follow large gyro one-frame events the step limiter allows (1.5 x the gyro event), and stricter
limiter settings did not change the correction steps offline. Fixed in v8.1 below (that diagnosis was only part of it).

Analysis time (whole clips, headless Chrome on this M-series Mac, hardware decode): DJI_0034 3029 frames in 9.7 s
(312 frames/s), DJI_0028 3833 frames in 14.2 s (270 frames/s): **11.5-13.3 s per minute of 4K60**, plus 0.3-0.4 s fold
and one re-plan. Memory: 3 pyramids on the GPU (~33 MB) + 22 floats per frame.

**Decision:** ship it, default ON for the DJI O3 only (OA4 / O4 Pro: the desktop's v8 loop made those worse, see
`../v8_optical/decision.md`, `../v8_optical/o4.md`; not measured in the browser).

## v8.1: the DJI_0028 8-33 jumps (2026-11-30)

**Diagnosis.** The judge's jump events of the v8 render, matched against the gyro-only render (`jump_dev` at the same
pair) and against the fold run offline on the pass's own measurement dump (correction per frame at lag 480 explains
96 % of the vision - gyro render difference; an offline proxy, gyro-only `jump_dev` + that difference, predicted 14 of
the 16 jumps), fall in two classes:

1. **5 jumps the correction made** (pairs 600, 609, 871, 882, 1400; the 3.05 px one at 871). Not the summed clamp
   (max correction 0.36 deg) and not the fold-boundary fades: at each, fold 2 re-ran the Hampel outlier test on the
   *linear* remainder (measurement minus fold 1), whose scale is several times smaller, flagged a pair fold 1 had
   followed and bridged it, which put a one-frame step back (fold 1 step 0.79 px, fold 2 +1.86 px at 871).
2. **11 jumps the gyro-only render already has** (604, 1006, 1096-1242, 1319: mostly roll spikes of 1.1-1.7 px at the
   same pair and size in the gyro-only render) that the vision pass **unmasked**: it calms the frames around them
   (local level 0.6-0.85 -> 0.1-0.3 px), so they now stand out 3x and count. They sit where the gyro has large
   one-frame events (the gyro-only render keeps ~0.5 x the gyro's roll event: corr 0.71) and where the single-pair
   inlier fraction is ~0.22 (fast, low flight), so the pair weights are sparse and the edge fade (any two untrusted
   pairs) zeroed the correction there. The image does see them: the single-pair residual's one-frame deviation
   correlates -0.93 (roll) / 0.92 (pitch) with the gyro render's jumps.

**Fix (web/src/vision/fold.ts).** (a) Folds 2+ reuse fold 1's outlier decisions (`refitOutliers: false`). (b) The edge
fade starts only at runs of >= 0.1 s of untrusted pairs (`edgeGapS`). (c) One-frame spike repair after the folds
(`repairSpikes`, the role of the desktop's jump guard re-measure, jumpguard.py): the remaining single-pair residual's
deviation from its +-3 median, accepted when >= 0.4 px, >= 2 x the local level, confirmed by the three-frame deltas
(the impulse they imply agrees within cos 0.85 and 0.5-2 x in size) and explained by a gyro one-frame event (the
residual it would leave points the same way, cos >= 0.5, spike <= 3 x event + 0.5 px; as jumpguard.py: without a gyro
event the step limiter's choice stands; ungated, it undid the limiter on the synthetic 6/13/21 Hz fold test, 0.18 -> 0.31 px). The accepted step is
applied frame-rigid outside the knot spline (ramped in within the readout gap, faded out over 0.6 s with a raised
cosine): put into the knots, the natural spline's ringing bent the neighbouring frames' rows (DJI_0034 jello
0.298 -> 0.354). Ideas that did not help offline: tighter step limiter, a limiter / clamp on the summed correction
(the 5 correction-made jumps are fold-2 bridging, the 11 others are corrections that are missing, not too big).

**Re-judged** (same tooling and settings as above; `--only vision`, the same --outfx; renders are deterministic: the
v8 settings re-run through `?sp_vision_fold` reproduced the v8 rows to the last digit):

| window | run | HF | calm | 8-30 Hz | jello | SP-only jumps >1 px | max jump px |
|---|---|---|---|---|---|---|---|
| DJI_0034 1-15 | web gyro only | 0.825 | 0.766 | 0.338 | 0.319 | 2 | 1.45 |
| | web v8 | 0.152 | 0.155 | 0.092 | 0.318 | 0 | 0.91 (>0.5) |
| | **web v8.1** | **0.136** | **0.138** | **0.088** | **0.293** | **0** | 0.59 (>0.5) |
| DJI_0028 8-33 | web gyro only | 1.024 | 0.888 | 0.370 | 1.285 | 3 | 1.94 |
| | web v8 | 0.628 | 0.112 | 0.161 | 0.896 | 16 | 3.05 |
| | (a)+(b) only, no repair | 0.602 | 0.124 | 0.148 | 0.883 | 9 | 1.79 |
| | **web v8.1** | **0.597** | 0.124 | **0.126** | 1.344 | **6** | **1.69** |
| | web v8.1, fade 0.61 s (noise probe) | 0.583 | 0.114 | 0.120 | 1.224 | 4 | 1.28 |
| | Mac engine v8 (ProRes) | 0.509 | 0.144 | 0.172 | 1.298 | 6 | - |
| DJI_0025 1-15 | web gyro only | 0.624 | 0.517 | 0.239 | 0.883 | 5 | 1.66 |
| | web v8 | 0.364 | 0.104 | 0.075 | 0.860 | 2 | 1.02 |
| | **web v8.1** | **0.326** | 0.104 | 0.076 | 0.819 | **1** | 1.21 |

DJI_0028 8-33 jumps 16 -> 6 (gyro-only level 3, engine v8 6), max 3.05 -> 1.69 px; HF and 8-30 Hz better on all
three windows, calm equal (DJI_0028 0.112 -> 0.124 in one run, 0.114 in the noise probe). The noise probe (fade
0.60 -> 0.61 s, i.e. no real change) moved DJI_0028 by jumps 6 -> 4, jello 1.34 -> 1.22, calm 0.124 -> 0.114: that
window's judge is far noisier than 10 %. Of the 6 remaining, 4 are at 9.9-10.3 s, a stretch where every render
(gyro only, v8, every variant) has events dominated by the judge's scale term (log-scale 1-2 px; the gyro-only one
there is in the original too), and its HF scale term swings 0.29-0.55 px between variants; the other 2 (18.67 s,
20.54 s) are ~1.0 px. **Jello on DJI_0028 is the open item**: 0.88-1.34 across variants that differ by a handful of
frames (v8 0.90, band05 1.24 above, v8.1 1.22-1.34, under the gate's 1.05 x Gyroflow = 1.35 limit); it is the row
wobble term in the 16-19 s stretch, and it moved the other way on DJI_0034 (0.318 -> 0.293) and DJI_0025
(0.860 -> 0.819). Corner wobble on DJI_0025 flips between ~1.0 and ~2.1 px rms across variants (v8 1.74, v8.1 2.06),
the same kind of swing.

**Decision:** keep v8.1 as the default (Max smoothness on for the DJI O3).
