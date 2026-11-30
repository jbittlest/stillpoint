# Web v9: vision pass ("Max smoothness") — measurement fixes + split-half reliability weighting (2026-11-30)

Judge eval 2.0 (unchanged). Web exports from the real app in headless Chrome (`web/test/vision.judge.mjs`, one
`vite build` snapshot per sweep via the new `--build-dir`), source size/rate, **Max** quality HEVC, the same output
focal per clip for every run (`--outfx`: DJI_0025 1542.4, DJI_0028 1537.7, DJI_0034 1548.8 as web v8; DJI_0027 1586.0,
DJI_0032 1613.6 = 2 x Gyroflow's focal), so the crop footprint is matched (SP 0.6167 vs GF 0.6166). The pass runs over the
window +- 3 s. Gyroflow 1.7.0 config c (Optimal path + optical correction 50 %, KLT) = the judged renders of
`work/gate/v7_gf17` (the cached judge measurements of those renders, same judge version: no re-render was needed).
Statistics: the v6 rule (geo-mean ratio, 4000-sample bootstrap 95 % CI, real only when the CI excludes 1 and
|log| > 2.5 sigma/sqrt(n), sigma from `v6/noise_prores.json`). Web exports are HEVC, so the ProRes sigma is optimistic;
renders are deterministic (v9 re-run on 5 windows reproduced every number to the last digit), but small changes of the
correction move single windows by 10-40 % through the planner (DJI_0028 38-58 ranged HF 1.49-1.91 across variants the
offline proxy predicts as identical). Read single-window HF moves with that in mind. All renders were deleted after scoring.
Scratch (all under $HOME/Library/Application Support/Stillpoint/scratch/webvision2): `run.sh` / `run_nogf.sh` (sweeps),
`py/` (proxy, statistics), `off/run.ts` (offline measure + fold on dumped tracks), `gate/`, `gate_nogf/`, `logs/`.

## How it was found: an offline judge proxy

`test/gpu.vision.ts` can now dump every measured frame's tracks and the plan's camera rows (`clip@start:frames`,
`+points`), so `measureFrame` + `foldVision` re-run offline in Node (2 s per window, bit-equal to the browser run).
The judged path of a corrected render is, to first order, the judged gyro-only path plus M x (correction in the camera
frame); with the physical M (tx = 1080 c_y, ty = -850 c_x, rot = 640 c_z, 1080p-eq px; the judge's affine centre sees
yaw 1.4x and pitch 1.1x the centre pixel's f) this predicts the judged v8.1 renders within ~5 % on 8 of 10 O3 windows
(HF and 8-30 Hz) and on the O4 / OA4 windows. Every idea below was screened on that proxy over all 10 O3 windows (and the
9 O4 / OA4 windows), and only the survivors were rendered.

## Goal A: DJI O3 vs Gyroflow 1.7.0 config c

**Diagnosis.** In the judge's terms the v8.1 residual at 8-30 Hz was (a) **roll the correction added**: uncorrelated with
the gyro's own roll error (corr 0.05), i.e. the image fit's error; (b) **yaw (tx) under-measured**: the raw three-frame delta
recovers only 0.5-0.65 of the yaw error the judge sees (pitch 0.9, roll 1.0), at every frequency, not a timing error (no
lag or sub-frame shift explains it: fitted dt 0-2 ms, residual unchanged). Point noise is not the limit: a random half split
of the tracks shows 5-8x less error than the error vs the judge, so denser corners / full-resolution refinement could not
help (not built). A split into the two diagonal quadrant pairs does show most of it (0.5-1x): the error is
**region-dependent** (parallax, lens, rolling-shutter model).

**What changed (web/src/vision):**
1. `measure.ts` row-slope ridge 0.05 -> 0.005. 0.05 shrank the row-linear terms ~40 % (and the curvature ~90 %); roll and
   the row-slope of yaw share the dx ~ y pattern, so the yaw skew leaked into roll. Proxy: 8-30 Hz -12 %, 8-30 Hz roll -20 %.
2. `fold.ts` delta-support trust: a pair is admitted by the three-frame delta's own support from 0.1 (was 0.4-0.7): the
   fast low-flight pairs the v8 trust ramp faded out are corrected. Proxy: 8-30 Hz a further -16 %.
3. Split-half reliability weighting (`reliabilityGains`, Goal B below); on the O3 its gate stays at 1 and it costs ~nothing.

Screened and dropped (proxy, 10 windows; none helped or all traded HF for 8-30 Hz): separate curvature ridge, Huber
weights, robustness scale, a centre-crop mask (0.6-0.9), an image-space (similarity + skew) delta fit mapped back to
rotations (better yaw correlation 0.81 vs 0.76 but worse roll/pitch and LF), expansion nuisance columns (forward
acceleration parallax), a parallax prior weight (1/(1+(par/p0)^2)), 3 folds, xover 2 / 8 Hz, high-pass 0.5 Hz, clamp 1 deg,
lam, anchor, edge fade, step-limiter gain, no jump guard (worse), a hybrid (image-space fit above 8 Hz only).

### Results, 10 O3 windows (SP/GF geo-mean [95 % CI], < 1 = Stillpoint lower)

| metric | web v8.1 vs GF-c | **web v9 vs GF-c** | web v9 vs web v8.1 | engine v8 vs GF-c (ProRes, for reference) |
|---|---|---|---|---|
| HF > 2 Hz | 1.19 [1.06, 1.32] GF | **1.12 [1.07, 1.17] tie** | 0.94 [0.84, 1.06] tie | 1.09 tie |
| calm-cruise HF | 1.87 [1.54, 2.28] GF | **1.47 [1.22, 1.81] GF** | **0.79 [0.73, 0.86] better** | 1.44 GF |
| 2-8 Hz | 1.11 tie | 1.10 [1.05, 1.14] tie | 0.99 tie | 1.06 tie |
| 8-30 Hz | 2.12 [1.73, 2.62] GF | **1.52 [1.30, 1.82] GF** | **0.72 [0.63, 0.81] better** | 1.94 GF |
| roll | 1.53 [1.22, 1.90] GF | **1.15 [0.97, 1.35] tie** | **0.75 [0.66, 0.87] better** | 1.35 GF |
| 8-30 Hz roll | 3.30 [2.62, 4.16] GF | **1.97 [1.70, 2.35] GF** | **0.60 [0.50, 0.71] better** | 3.22 GF |
| jello / row wobble | 1.03 / 1.02 tie | 1.00 / 0.98 tie | 0.97 / 0.97 tie | ties |
| corner wobble (paired) | 1.26 GF | 1.20 [1.06, 1.39] tie | - | tie |
| paired 1-s HF win-rate (SP lower) | 9 % | 14 % | - | 14 % |
| SP-only jumps > 1 px (vs GF-c) | 22 | 15 | - | 21 |

**Verdict: web v9 does NOT beat Gyroflow 1.7.0 config c on the O3.** HF and roll are now ties (1.12x, 1.15x; the web pass
is ahead of the desktop engine v8 everywhere except HF), but Gyroflow still wins calm-cruise by **1.47x**, 8-30 Hz by
**1.52x** and 8-30 Hz roll by **1.97x**, on 7-10 of 10 windows each. Against Gyroflow without optical correction (b) web v9
wins every motion band (HF 0.54x, calm 0.27x, 8-30 Hz 0.30x, roll 0.28x). What is left is the estimator: the yaw gain
(0.5-0.65 of what the judge sees) and the region-dependent error; a judge-like image-space fit did not close it, so the
next step is a structurally different measurement (a time-continuous joint fit of all rows / frames, or a
row-band (more than 3 knots) model as Gyroflow's per-band correction), not parameter tuning.

Per window (v8.1 / **v9** / GF-c; DJI_0025 15-40's v9 row is the repeat run, the first export failed to launch Chrome):

| window | HF v8.1 / v9 / GF-c | calm v8.1 / v9 / GF-c | 8-30 Hz v8.1 / v9 / GF-c | roll deg v8.1 / v9 / GF-c | 8-30 roll deg v8.1 / v9 / GF-c | jello v8.1 / v9 / GF-c | SP-only jumps >1 px v8.1 / v9 |
|---|---|---|---|---|---|---|---|
| DJI_0025_1-15 | 0.326 / **0.378** / 0.322 | 0.104 / **0.113** / 0.079 | 0.076 / **0.063** / 0.045 | 0.0089 / **0.0089** / 0.0060 | 0.0036 / **0.0032** / 0.0017 | 0.819 / **0.928** / 0.810 | 0 / 0 |
| DJI_0025_15-40 | 0.287 / **0.257** / 0.232 | 0.290 / **0.243** / 0.229 | 0.072 / **0.066** / 0.043 | 0.0095 / **0.0087** / 0.0082 | 0.0032 / **0.0025** / 0.0017 | 0.719 / **0.549** / 0.604 | 0 / 0 |
| DJI_0027_100-120 | 0.579 / **0.460** / 0.434 | 0.158 / **0.129** / 0.048 | 0.146 / **0.066** / 0.041 | 0.0258 / **0.0203** / 0.0131 | 0.0092 / **0.0031** / 0.0015 | 1.485 / **1.541** / 1.511 | 2 / 2 |
| DJI_0027_5-30 | 0.756 / **0.703** / 0.724 | 0.357 / **0.273** / 0.138 | 0.105 / **0.081** / 0.070 | 0.0314 / **0.0205** / 0.0177 | 0.0048 / **0.0033** / 0.0022 | 1.037 / **0.825** / 1.157 | 2 / 3 |
| DJI_0028_38-58 | 1.492 / **1.905** / 1.767 | 0.435 / **0.275** / 0.268 | 0.143 / **0.101** / 0.101 | 0.0319 / **0.0213** / 0.0143 | 0.0075 / **0.0038** / 0.0025 | 0.841 / **0.918** / 0.853 | 6 / 3 |
| DJI_0028_8-33 | 0.597 / **0.641** / 0.519 | 0.124 / **0.099** / 0.100 | 0.126 / **0.103** / 0.061 | 0.0261 / **0.0153** / 0.0097 | 0.0071 / **0.0036** / 0.0016 | 1.344 / **1.619** / 1.531 | 6 / 2 |
| DJI_0032_120-140 | 0.180 / **0.144** / 0.130 | 0.150 / **0.107** / 0.074 | 0.100 / **0.059** / 0.038 | 0.0082 / **0.0048** / 0.0045 | 0.0055 / **0.0029** / 0.0014 | 0.231 / **0.200** / 0.168 | 0 / 0 |
| DJI_0032_22-47 | 0.575 / **0.463** / 0.425 | 0.124 / **0.103** / 0.052 | 0.121 / **0.104** / 0.037 | 0.0236 / **0.0204** / 0.0206 | 0.0064 / **0.0056** / 0.0015 | 0.551 / **0.518** / 0.516 | 4 / 4 |
| DJI_0034_1-15 | 0.136 / **0.099** / 0.084 | 0.138 / **0.101** / 0.085 | 0.088 / **0.053** / 0.028 | 0.0075 / **0.0045** / 0.0061 | 0.0058 / **0.0028** / 0.0013 | 0.293 / **0.282** / 0.241 | 0 / 0 |
| DJI_0034_15-40 | 0.496 / **0.565** / 0.458 | 0.167 / **0.126** / 0.072 | 0.096 / **0.073** / 0.062 | 0.0140 / **0.0152** / 0.0196 | 0.0059 / **0.0038** / 0.0023 | 0.451 / **0.444** / 0.529 | 2 / 1 |

Regressions to know: DJI_0025 1-15 HF 0.326 -> 0.378 (8-30 Hz better), DJI_0028 38-58 HF 1.49 -> 1.70 (render repeat
1.70, first run 1.91 with a single 60 px export artefact at 0.23 s), DJI_0034 15-40 HF 0.50 -> 0.57, DJI_0028 8-33 HF
0.60 -> 0.64 (3 jumps at 10.0-10.3 s, the stretch v8.1 already flagged). The proxy predicts all four unchanged or better,
so they are the planner / judge sensitivity, not the correction; they keep HF a tie, not a win.

## Goal B: DJI O4 Pro and Osmo Action 4 (the 1 kHz-attitude cameras)

Clips (fully local): O4 Pro `DJI_20260925151512_0004_D.MP4` (4 scoreboard windows, outFx 1611.07), OA4
`DJI_20260927091931_0012_D.MP4` (5 scoreboard windows, outFx 1596.85; the 20260926 OA4 clips are not on this Mac). Pass
forced on (default off) vs off, same build, judged vs the original (`scoreboard.evaluate_nogf`). Timing self-calibration
was not applied on any window (offsets -0.01 / -0.002 ms), so the measurement ran on the same rows as the renders.

**Why it hurt (web v8.1: O4 HF 1.73x, 2-8 Hz 1.82x, 8-30 Hz 1.30x, roll 1.54x worse; OA4 calm 1.14x, 8-30 Hz roll 1.12x
worse).** Not timing: the measured deltas line up with the judge's at lag 0 (no frame or sub-frame offset), and the OA4
shutter offset / O4 de-dup did not show up. It is signal vs noise:
- the 1 kHz gyros leave 2-4x less 2-8 Hz error than the O3 (judge, second-difference domain: 0.02-0.09 vs 0.08-0.18);
- the image measurement's own error is the same size on every camera, and on O4 / OA4 the quadrant halves disagree as
  much as the measurement itself (halves noise 0.03-0.10 vs measured 0.03-0.09 at 2-8 Hz; on the O3 0.02-0.035 vs 0.06-0.18);
- the 8-30 Hz error these gyros do leave (large O4 / OA4 jello 0.3-2.9 px) is only partly visible to a 3-knot per-frame
  model (corr 0.2-0.7 with the judge), so folding it adds about as much as it removes.
So the fold added its own error, mostly at 1-8 Hz (the HF regressions are 2-8 Hz).

**Fix: reliability weighting, per band and over time (`fold.ts` `reliabilityGains`).** `measureFrame` also fits the
two diagonal quadrant pairs of the image on their own (an independent robust fit each, so the region-dependent error
shows; shared weights hid it). The fold folds each half like the full measurement (same pair weights and outlier
decisions); n = (A - B)/2 estimates the full correction's error. Per band (< 2, 2-4, 4-8, 8-16, > 16 Hz) the Wiener gain
1 - |n|^2/|c|^2 is computed over max(2 s, 4 cycles); an overall trust gate (the mean gain of the bands from 4 Hz up, over
4 s, smoothstep 0.5 -> 0.8) fades the whole correction out where the image mostly measures its own error, and 30 % of the
per-band suppression is applied (100 % cost the O3 roll 20 %, 0 % a little LF). Mean gate per window: O3 0.98-1.00,
O4 0.00-0.04, OA4 0.00-0.04. Unit tests: an agreed correction keeps band gains > 0.8; a disputed one is cut below 0.3.

| | web v8.1 pass on / off | **web v9 pass on / off** |
|---|---|---|
| O4 Pro HF | 1.73 [1.23, 2.42] WORSE | **0.97 [0.92, 1.01] tie** |
| O4 Pro 2-8 Hz | 1.82 WORSE | 0.95 tie |
| O4 Pro 8-30 Hz | 1.30 [1.10, 1.71] WORSE | 1.03 [1.00, 1.09] tie |
| O4 Pro roll / 8-30 Hz roll | 1.54 WORSE / 1.14 tie | 1.05 / 0.99 tie |
| O4 Pro calm (2) / jello | 1.55 WORSE / 1.01 | 1.03 / 0.92 tie |
| OA4 HF | 1.15 [0.99, 1.38] tie | **0.92 [0.85, 1.00] tie** |
| OA4 8-30 Hz | 1.16 tie | 0.98 tie |
| OA4 roll / 8-30 Hz roll | 1.02 / 1.12 WORSE | 0.82 [0.72, 0.95] / 1.00 |
| OA4 calm (2) / jello | 1.14 WORSE / 1.04 | 1.02 / 0.95 tie |

Per-window numbers: `o4_oa4.md`. The pass is now harmless on both cameras ("never worse beyond noise"), but it is not a
net win: with the gate at ~0 the correction is ~0, so the OA4 roll 0.82x and the 5-10 % HF moves are render / planner
noise, not vision. **Defaults unchanged: Max smoothness stays OFF for the O4 Pro and the OA4** (`ui/health.ts`). Gyroflow
1.7.0 config c is 1.24-1.41x better than Stillpoint on O4 (`v8_optical/o4.md`), so the image does carry usable
information there; reaching it needs the same better estimator as Goal A (the halves show the current one cannot).

## Defaults

- `defaultMeasureParams`: ridge 0.005 (was 0.05); split halves fitted (MEAS_STRIDE 22 -> 34).
- `defaultFoldParams`: supportLo/Hi 0.1/0.3 (was 0.4/0.7); relK 1, relBands [2, 4, 8, 16] Hz, relWinS 2,
  relGateLo/Hi 0.5/0.8, relGateS 4, relBandK 0.3 (new).
- Max smoothness: ON for the DJI O3 (unchanged), OFF for the O4 Pro / OA4 (unchanged).

## Analysis speed

Headless Chrome on this Mac, hardware decode, O3 4K60, the same 5 windows run alone (`logs/run_*.json` stats):
web v8.1 250 frames/s = **14.4 s per minute of 4K60**; web v9 225 frames/s = **16.0 s per minute** (+11 %: four extra
half fits per frame on the CPU). Fold incl. the halves' folds and the band split: ~0.3 s for a 4-minute clip.
Memory: +12 floats per frame.

## Tests

vitest 161 passed / 8 skipped (incl. 2 new reliability tests), typecheck clean, docs/app rebuilt. e2e with local clips (the
set web v8 ran): app.e2e on DJI_0034 0:299, dev and --prod: pass; fileread.e2e (skip repick-other, oa4-play-gone): all
passed; decode.e2e (skip the OA4 / iPhone cases): all passed, VideoToolbox decoder count 7 before / 7 after.
