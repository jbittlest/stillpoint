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
limiter settings did not change the correction steps offline. Known limit, not fixed.

Analysis time (whole clips, headless Chrome on this M-series Mac, hardware decode): DJI_0034 3029 frames in 9.7 s
(312 frames/s), DJI_0028 3833 frames in 14.2 s (270 frames/s): **11.5-13.3 s per minute of 4K60**, plus 0.3-0.4 s fold
and one re-plan. Memory: 3 pyramids on the GPU (~33 MB) + 22 floats per frame.

**Decision:** ship it, default ON for the DJI O3 only (OA4 / O4 Pro: the desktop's v8 loop made those worse, see
`../v8_optical/decision.md`, `../v8_optical/o4.md`; not measured in the browser).
