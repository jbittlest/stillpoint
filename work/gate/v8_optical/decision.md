# Engine v8 "optical" closed loop vs Gyroflow 1.7.0 optical correction (2026-11-29)

Judge eval 2.0 (unchanged), ProRes 422 HQ renders (deterministic), same windows, same crop footprint (out_fx fixed to
the v6 value per clip, footprint SP 0.6156 vs GF 0.6166 on O3), no temporal blending. Gyroflow = the already-scored
config c (Optimal path + optical correction 50 %, KLT) and b from `work/gate/v7_gf17`; Gyroflow was not re-rendered.

**Caveat on the Stillpoint side:** these are WINDOW analyses (the window +-3 s analysed on its own, scratch harness
`beat17/exp.py`), not the whole-clip scoreboard analyses. The v7 default re-run the same way (`v0`) reproduces the v6
scoreboard on DJI_0034 1-15 to 0.2 % and is within judge noise on the other windows (geo-mean vs GF-c 1.29 vs v6's
1.26). Both Stillpoint rows below come from the same harness. O4 Pro: not run (0003 is iCloud-only, see v7_gf17).

## What changed (engine v8, `AnalyzeParams.optical`, `pipeline.OPTICAL_PRESET`)

Diagnosis (DJI_0034 1-15, plan_iter0 rendered and judged): the closed loop's own final residual was tiny
(8-30 Hz 0.01-0.02 px per axis) while the judge saw 0.04-0.06 px, uncorrelated with it; the judge's final residual
correlated 0.82-0.94 with (judge open-loop error - loop open-loop measurement). So the loop folded its own
measurement error into the picture. Three causes, each fixed:

1. **Parallax / point-set switching in the single-pair fit** -> `residual.delta_flow`: the three-frame DELTA of the
   residual rotation from the forward (k->k+1) and backward (k->k-1) DIS flows of the middle frame (constant-velocity
   parallax cancels in the sum), integrated per row knot; < 4 Hz still comes from the single-pair fit
   (`pipeline.delta_dense`, `delta_xover_hz`). Offline vs the judge at 8-30 Hz: 0.046/0.040/0.046 -> 0.029/0.029/0.033 px.
2. **Row-dependent (rolling-shutter-time) error**: top vs bottom half fits differ by 0.04/0.035/0.10 px at 8-30 Hz,
   so one rotation per frame cannot remove it. The delta fit is row-quadratic and folded at 3 row knots, each placed
   at its source-row TIME (`pipeline._fold_bands`, `BandCorrection`, `measurement_time_offsets`; per-row-band like
   Gyroflow's optical correction).
3. **Trust**: on fast low flight only 47-58 % of pairs passed the single-pair confidence (parallax-sensitive), so half
   of each window was never corrected; the delta fit's own support now also admits a pair (`delta_support_lo`).
   Plus up to 3 folds without the convergence floors.

Tried and dropped: time alignment alone (-8 % 8-30 Hz), IMU low-pass at 40 Hz (small), smoothness 0.7 / 1.5 (no
effect: the path is not the problem), single-pair per-band ESM fits (sky band noise, jello +45 %), a photometric
delta (`delta_method='direct'`, unbiased but 2.5x slower, not better), a KLT-corner delta (`'klt'`, matches the judge
best offline but noisier inside the loop: more jumps).

## Results

### v8 vs v7 default (same harness), geo-mean ratio [95 % CI], v6 noise rule

| metric | DJI O3 (10 windows) | OA4 0012 (5 windows, loop turned on) |
|---|---|---|
| HF > 2 Hz | 0.84 [0.75, 0.94] better | 1.19 [1.04, 1.37] tie |
| calm-cruise HF | 0.86 [0.77, 0.97] better | 2.07 WORSE (2 windows) |
| 2-8 Hz | 0.88 [0.80, 0.97] tie | 1.19 tie |
| 8-30 Hz | 0.71 [0.62, 0.81] better | 1.27 WORSE |
| roll | 0.77 [0.61, 0.97] better | 1.49 WORSE |
| 8-30 Hz roll | 0.67 [0.56, 0.80] better | 1.64 WORSE |
| jello / row wobble / corner | 1.00 / 1.01 / 0.97 tie | 0.84 / 0.78 / 0.94 tie |
| SP-only jumps > 1 px (vs GF-c) | 27 -> 21 | 0 -> 3 |

### v8 vs Gyroflow 1.7.0 config c (SP/GF, < 1 = Stillpoint better)

| metric | O3 v7 default | **O3 v8 (new default)** | OA4 v7 default (unchanged) |
|---|---|---|---|
| HF > 2 Hz | 1.29 GF wins | **1.09 [0.99, 1.19] tie** | 0.99 tie |
| calm-cruise HF | 1.68 GF wins | 1.44 [1.20, 1.79] GF wins | 1.33 GF wins (2 windows) |
| 2-8 Hz | 1.20 GF wins | **1.06 tie** | 1.00 tie |
| 8-30 Hz | 2.73 GF wins | 1.94 [1.57, 2.48] GF wins | 0.86 SP wins |
| roll | 1.74 GF wins | 1.35 [1.07, 1.71] GF wins | 0.99 tie |
| 8-30 Hz roll | 4.79 GF wins | 3.22 [2.32, 4.58] GF wins | 0.76 SP wins |
| jello / row / corner | ties | ties | ties |
| paired 1-s HF win-rate | 7 % | 14 % | 45 % |

**Verdict: Stillpoint does NOT beat Gyroflow 1.7.0 config c on the O3 yet.** v8 closes the HF / 2-8 Hz gap (now
ties) and about a third of the 8-30 Hz / roll gap, but Gyroflow still wins calm-cruise (1.44x), 8-30 Hz (1.94x) and
8-30 Hz roll (3.2x). The remaining gap is again an estimator gap: on DJI_0028 8-33 the loop's own final 8-30 Hz
residual is 0.01-0.03 px per axis while the judge measures 0.05-0.13 px; a KLT-track delta sees most of it offline.
On OA4 the loop still hurts (it stays off there: no default change).

Costs: ~2.5x O3 analysis time (window analyses 113-159 s -> 259-407 s under 3-way load). Files: `h2h_v8.{md,json}`,
`h2h_v0.{md,json}` (same statistics as v7_gf17/h2h.md), `v8_vs_v0.json`.
