# Stillpoint v6 vs Gyroflow 1.7.0 head-to-head

Generated 2026-11-19 by `scratch/h2h/h2h.py` (driver: `scratch/h2h/driver.py`, render: `scratch/h2h/gf17.py`, all under ~/Library/Application Support/Stillpoint/).  Judge eval 2.0 / edeb667e8e42d39d (the v6 judge, unchanged).  Stillpoint = the v6 scoreboard ProRes renders (engine 03300f2, content 4c025de1e723; O3 fill default, OA4 engine default).

## Setup

- Gyroflow 1.7.0 notarized DMG, CLI.  Every option is set by a preset, so Jimmy's GUI defaults in settings.json do not leak in:
  - smoothing: Optimal path, smoothness 0.5 (default), crop constraint on, solved over the whole clip (trim_range_only off);
  - zoom: manual static zoom, set per clip so Gyroflow's output focal equals Stillpoint's (measured focal within 0.1 %, source footprint within 0.0015);
  - lens correction 100 %, horizon lock off;
  - output: source size (3840x2160 O3, 3840x2880 OA4), ProRes 422 HQ 10-bit (P210LE), Lanczos4, no audio;
  - window trims frame-exact (judge pairing lag 0 on every window).
- Configs: (b) Optimal path; (c) (b) + `--optical-correction 50` (KLT, per row band); (e) (b) + `--optical-correction 100` (KLT) on 3 O3 windows, to find Gyroflow's best.
- Verdicts use the v6 rule: a geo-mean SP/GF ratio is real only when its 95 % bootstrap CI excludes 1 AND |log ratio| > 2.5 sigma/sqrt(n), with sigma = max(camera, pooled) from `v6/noise_prores.json`.  SP/GF < 1 = Stillpoint lower (better).
- **Not done:** O4 Pro, including config (d), optical 100 % with GMFlow.  The O4 clip is an iCloud placeholder (3.3 GB download) and the disk is too full.

## Verdict

- **DJI O3: Stillpoint loses to Gyroflow 1.7.0 with optical correction.**
  - Against Optimal path alone (b), Stillpoint still wins clearly: HF 0.61x, calm 0.32x, 8-30 Hz 0.53x, roll 0.44x; jello and corner tie.  Optimal path alone scores about the same as Jimmy's 1.6.3 renders.
  - Against (c), optical correction 50 %, Gyroflow wins every motion band:
    - HF: SP 1.26x higher;
    - calm-cruise: 1.74x, worse on 10/10 windows;
    - 2-8 Hz: 1.17x;
    - 8-30 Hz: 2.74x, 10/10 windows;
    - roll: 1.78x;
    - 8-30 Hz roll: 4.8x.
  - Against (c), jello, row wobble and corner wobble are ties.
  - Paired 1-s HF: Stillpoint is lower in only 9 % of seconds.
  - Jumps > 1 px: 24 only in Stillpoint, 4 only in Gyroflow.
  - Stillpoint has lower whole-window HF than (c) only on DJI_0027:5-30 (0.625 vs 0.724) and DJI_0034:15-40 (0.365 vs 0.458).
  - Worst Stillpoint loss: DJI_0027:100-120, HF 0.791 vs 0.434 and 8-30 Hz 0.259 vs 0.041.
  - Optical 100 % (e) is no better than 50 % on HF: on the 3 windows it ties Stillpoint on HF/2-8/roll and still wins calm (1.53x) and 8-30 Hz (1.72x).  Stillpoint wins jello (0.76x) and row wobble (0.74x) there.  So 50 % is Gyroflow's best overall.
- **Osmo Action 4: about level.**
  - Against (b): HF, 2-8 Hz and calm tie.  Stillpoint wins 8-30 Hz (0.76x), roll (0.81x), 8-30 Hz roll (0.60x), jello (0.79x) and row wobble (0.79x).
  - Against (c): almost everything ties.  Gyroflow wins calm-cruise, 1.41x [1.04, 1.92], on only 2 windows with calm frames.  Stillpoint wins 8-30 Hz roll (0.80x).
  - Paired 1-s HF: Stillpoint lower in 56 % of seconds.
  - The Stillpoint OA4 default runs no vision loop.  That is why optical correction gains Gyroflow less here than on O3, where it closes the same gap Stillpoint's closed loop had closed.
- **O4 Pro: unknown** (not run).
- **Caveat:** the judge measures residual image motion from tracked features.  Optical correction feeds back on the same image motion, so part of its O3 margin may be the judge rewarding its own objective.  But jello and corner wobble did not get worse, and the jumps went down, so the gain looks real.  It needs an eyeball check of the (c) renders before anyone quotes it.

## DJI O3 (5 clips, 10 windows)

### SP v6 vs gf17b: Gyroflow 1.7.0 Optimal path (smoothness 0.5), manual static zoom at SP focal

| metric | SP mean | GF 1.7.0 mean | SP/GF geo-mean [95 % CI] | windows SP better / GF better (>2.5 sigma) | verdict |
|---|---|---|---|---|---|
| HF >2 Hz | 0.605 | 0.829 | 0.61 [0.42, 0.83] | 5 / 0 of 10 | **SP wins** |
| calm-cruise HF | 0.185 | 0.567 | 0.32 [0.24, 0.43] | 10 / 0 of 10 | **SP wins** |
| 2-8 Hz | 0.590 | 0.792 | 0.61 [0.40, 0.86] | 3 / 0 of 10 | **SP wins** |
| 8-30 Hz | 0.149 | 0.263 | 0.53 [0.41, 0.68] | 10 / 0 of 10 | **SP wins** |
| roll | 0.0234 | 0.0464 | 0.44 [0.27, 0.68] | 7 / 0 of 10 | **SP wins** |
| 8-30 Hz roll | 0.0098 | 0.0195 | 0.46 [0.32, 0.66] | 8 / 0 of 10 | **SP wins** |
| jello | 0.779 | 0.703 | 1.06 [0.96, 1.18] | 0 / 0 of 10 | tie (within noise) |
| row wobble | 0.733 | 0.652 | 1.07 [0.95, 1.20] | 0 / 1 of 10 | tie (within noise) |
| corner wobble (paired) | 0.706 | 0.753 | 0.94 [0.87, 1.00] | 0 / 0 of 10 | tie (within noise) |

Paired 1-s HF win-rate, SP lower than GF: mean 87 % (10/10 windows >= 50 %).  Jumps > 1 px present only in SP: 9, only in GF: 54 (> 0.5 px: 40 vs 94).  Crop footprint (paired frames): SP 0.6156, GF 0.6166.  GF render passes the full SP gate (as a candidate): 0/10 windows.

<details><summary>per window</summary>

| window | HF SP / GF | calm SP / GF | 2-8 SP / GF | 8-30 SP / GF | roll deg SP / GF | jello SP / GF | corner SP / GF | SP 1-s win | only-jumps >1 SP / GF | footprint SP / GF | GF focal(1920) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DJI_0025_1-15 | 0.395 / 0.653 | 0.144 / 0.518 | 0.398 / 0.619 | 0.091 / 0.239 | 0.0107 / 0.0403 | 1.018 / 0.726 | 0.507 / 0.501 | 100% | 0 / 11 | 0.6292 / 0.6295 | 769.5 |
| DJI_0025_15-40 | 0.303 / 0.511 | 0.314 / 0.537 | 0.283 / 0.468 | 0.121 / 0.218 | 0.0154 / 0.0335 | 0.744 / 0.589 | 0.683 / 0.754 | 96% | 0 / 5 | 0.6293 / 0.6300 | 769.2 |
| DJI_0027_100-120 | 0.791 / 0.772 | 0.130 / 0.493 | 0.768 / 0.724 | 0.259 / 0.283 | 0.0517 / 0.0568 | 1.686 / 1.348 | 0.725 / 0.715 | 50% | 1 / 0 | 0.6031 / 0.6040 | 793.1 |
| DJI_0027_5-30 | 0.625 / 0.693 | 0.179 / 0.301 | 0.615 / 0.683 | 0.122 / 0.156 | 0.0199 / 0.0219 | 0.798 / 0.906 | 0.772 / 0.859 | 78% | 0 / 2 | 0.6037 / 0.6058 | 793.0 |
| DJI_0028_38-58 | 1.902 / 2.046 | 0.405 / 0.732 | 1.893 / 2.097 | 0.201 / 0.298 | 0.0314 / 0.0575 | 0.885 / 0.861 | 1.218 / 1.060 | 100% | 4 / 6 | 0.6333 / 0.6349 | 767.7 |
| DJI_0028_8-33 | 0.830 / 1.004 | 0.139 / 0.892 | 0.784 / 0.942 | 0.295 / 0.370 | 0.0504 / 0.0707 | 1.227 / 1.049 | 0.922 / 1.255 | 70% | 3 / 11 | 0.6327 / 0.6336 | 767.7 |
| DJI_0032_120-140 | 0.194 / 0.628 | 0.146 / 0.636 | 0.166 / 0.542 | 0.098 / 0.321 | 0.0074 / 0.0492 | 0.247 / 0.247 | 0.451 / 0.510 | 100% | 0 / 4 | 0.5875 / 0.5881 | 806.9 |
| DJI_0032_22-47 | 0.510 / 0.530 | 0.122 / 0.255 | 0.523 / 0.507 | 0.116 / 0.166 | 0.0226 / 0.0218 | 0.508 / 0.530 | 0.589 / 0.601 | 83% | 0 / 1 | 0.5889 / 0.5904 | 806.8 |
| DJI_0034_1-15 | 0.138 / 0.824 | 0.139 / 0.768 | 0.100 / 0.757 | 0.091 / 0.338 | 0.0074 / 0.0711 | 0.294 / 0.301 | 0.643 / 0.658 | 100% | 0 / 9 | 0.6235 / 0.6238 | 774.4 |
| DJI_0034_15-40 | 0.365 / 0.624 | 0.133 / 0.537 | 0.371 / 0.584 | 0.093 / 0.238 | 0.0171 / 0.0415 | 0.380 / 0.469 | 0.549 / 0.617 | 96% | 1 / 5 | 0.6250 / 0.6260 | 773.9 |

</details>

### SP v6 vs gf17c: (b) + optical correction 50 % (KLT, per row band)

| metric | SP mean | GF 1.7.0 mean | SP/GF geo-mean [95 % CI] | windows SP better / GF better (>2.5 sigma) | verdict |
|---|---|---|---|---|---|
| HF >2 Hz | 0.605 | 0.509 | 1.26 [1.07, 1.47] | 0 / 4 of 10 | **GF wins** |
| calm-cruise HF | 0.185 | 0.114 | 1.74 [1.52, 2.02] | 0 / 10 of 10 | **GF wins** |
| 2-8 Hz | 0.590 | 0.519 | 1.17 [1.02, 1.35] | 0 / 1 of 10 | **GF wins** |
| 8-30 Hz | 0.149 | 0.053 | 2.74 [2.14, 3.59] | 0 / 10 of 10 | **GF wins** |
| roll | 0.0234 | 0.0120 | 1.78 [1.31, 2.55] | 0 / 6 of 10 | **GF wins** |
| 8-30 Hz roll | 0.0098 | 0.0017 | 4.81 [3.49, 6.99] | 0 / 10 of 10 | **GF wins** |
| jello | 0.779 | 0.792 | 1.02 [0.88, 1.19] | 1 / 1 of 10 | tie (within noise) |
| row wobble | 0.733 | 0.755 | 1.00 [0.86, 1.16] | 1 / 0 of 10 | tie (within noise) |
| corner wobble (paired) | 0.726 | 0.609 | 1.18 [1.07, 1.29] | 0 / 0 of 10 | tie (within noise) |

Paired 1-s HF win-rate, SP lower than GF: mean 9 % (0/10 windows >= 50 %).  Jumps > 1 px present only in SP: 24, only in GF: 4 (> 0.5 px: 60 vs 15).  Crop footprint (paired frames): SP 0.6156, GF 0.6166.  GF render passes the full SP gate (as a candidate): 3/10 windows.

<details><summary>per window</summary>

| window | HF SP / GF | calm SP / GF | 2-8 SP / GF | 8-30 SP / GF | roll deg SP / GF | jello SP / GF | corner SP / GF | SP 1-s win | only-jumps >1 SP / GF | footprint SP / GF | GF focal(1920) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DJI_0025_1-15 | 0.395 / 0.322 | 0.144 / 0.079 | 0.398 / 0.328 | 0.091 / 0.045 | 0.0107 / 0.0060 | 1.018 / 0.810 | 0.507 / 0.561 | 0% | 1 / 1 | 0.6292 / 0.6295 | 769.4 |
| DJI_0025_15-40 | 0.303 / 0.232 | 0.314 / 0.229 | 0.283 / 0.230 | 0.121 / 0.043 | 0.0154 / 0.0082 | 0.744 / 0.604 | 0.689 / 0.634 | 4% | 0 / 0 | 0.6293 / 0.6300 | 769.3 |
| DJI_0027_100-120 | 0.791 / 0.434 | 0.130 / 0.048 | 0.768 / 0.436 | 0.259 / 0.041 | 0.0517 / 0.0131 | 1.686 / 1.511 | 0.777 / 0.741 | 0% | 5 / 0 | 0.6031 / 0.6039 | 793.1 |
| DJI_0027_5-30 | 0.625 / 0.724 | 0.179 / 0.138 | 0.615 / 0.738 | 0.122 / 0.070 | 0.0199 / 0.0177 | 0.798 / 1.157 | 0.822 / 0.528 | 22% | 0 / 0 | 0.6037 / 0.6059 | 792.9 |
| DJI_0028_38-58 | 1.902 / 1.767 | 0.405 / 0.268 | 1.893 / 1.791 | 0.201 / 0.101 | 0.0314 / 0.0143 | 0.885 / 0.853 | 1.295 / 1.019 | 22% | 6 / 2 | 0.6333 / 0.6348 | 767.7 |
| DJI_0028_8-33 | 0.830 / 0.519 | 0.139 / 0.100 | 0.784 / 0.534 | 0.295 / 0.061 | 0.0504 / 0.0097 | 1.227 / 1.531 | 0.925 / 0.682 | 13% | 8 / 1 | 0.6327 / 0.6335 | 767.8 |
| DJI_0032_120-140 | 0.194 / 0.130 | 0.146 / 0.074 | 0.166 / 0.131 | 0.098 / 0.038 | 0.0074 / 0.0045 | 0.247 / 0.168 | 0.451 / 0.372 | 0% | 0 / 0 | 0.5875 / 0.5881 | 807.0 |
| DJI_0032_22-47 | 0.510 / 0.425 | 0.122 / 0.052 | 0.523 / 0.439 | 0.116 / 0.037 | 0.0226 / 0.0206 | 0.508 / 0.516 | 0.589 / 0.458 | 13% | 3 / 0 | 0.5889 / 0.5903 | 806.8 |
| DJI_0034_1-15 | 0.138 / 0.084 | 0.139 / 0.085 | 0.100 / 0.082 | 0.091 / 0.028 | 0.0074 / 0.0061 | 0.294 / 0.241 | 0.653 / 0.551 | 0% | 0 / 0 | 0.6235 / 0.6238 | 774.4 |
| DJI_0034_15-40 | 0.365 / 0.458 | 0.133 / 0.072 | 0.371 / 0.478 | 0.093 / 0.062 | 0.0171 / 0.0196 | 0.380 / 0.529 | 0.549 / 0.540 | 17% | 1 / 0 | 0.6250 / 0.6259 | 774.0 |

</details>

### SP v6 vs gf17e: (b) + optical correction 100 % (KLT), 3 O3 windows

| metric | SP mean | GF 1.7.0 mean | SP/GF geo-mean [95 % CI] | windows SP better / GF better (>2.5 sigma) | verdict |
|---|---|---|---|---|---|
| HF >2 Hz | 0.964 | 0.973 | 0.92 [0.74, 1.06] | 0 / 0 of 3 | tie (within noise) |
| calm-cruise HF | 0.239 | 0.160 | 1.53 [1.30, 1.86] | 0 / 3 of 3 | **GF wins** |
| 2-8 Hz | 0.960 | 0.997 | 0.90 [0.73, 1.03] | 0 / 0 of 3 | tie (within noise) |
| 8-30 Hz | 0.139 | 0.080 | 1.72 [1.55, 1.82] | 0 / 3 of 3 | **GF wins** |
| roll | 0.0228 | 0.0198 | 1.12 [0.96, 1.29] | 0 / 0 of 3 | tie (within noise) |
| 8-30 Hz roll | 0.0091 | 0.0025 | 3.44 [2.63, 4.67] | 0 / 3 of 3 | **GF wins** |
| jello | 0.688 | 0.891 | 0.76 [0.72, 0.84] | 0 / 0 of 3 | **SP wins** |
| row wobble | 0.631 | 0.847 | 0.74 [0.70, 0.81] | 1 / 0 of 3 | **SP wins** |
| corner wobble (paired) | 0.905 | 0.678 | 1.27 [1.02, 1.58] | 0 / 0 of 3 | tie (within noise) |

Paired 1-s HF win-rate, SP lower than GF: mean 22 % (0/3 windows >= 50 %).  Jumps > 1 px present only in SP: 7, only in GF: 4 (> 0.5 px: 30 vs 10).  Crop footprint (paired frames): SP 0.6207, GF 0.6222.  GF render passes the full SP gate (as a candidate): 0/3 windows.

<details><summary>per window</summary>

| window | HF SP / GF | calm SP / GF | 2-8 SP / GF | 8-30 SP / GF | roll deg SP / GF | jello SP / GF | corner SP / GF | SP 1-s win | only-jumps >1 SP / GF | footprint SP / GF | GF focal(1920) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DJI_0027_5-30 | 0.625 / 0.634 | 0.179 / 0.138 | 0.615 / 0.641 | 0.122 / 0.068 | 0.0199 / 0.0174 | 0.798 / 1.092 | 0.859 / 0.666 | 22% | 0 / 2 | 0.6037 / 0.6058 | 792.8 |
| DJI_0028_38-58 | 1.902 / 1.793 | 0.405 / 0.271 | 1.893 / 1.844 | 0.201 / 0.111 | 0.0314 / 0.0243 | 0.885 / 1.054 | 1.306 / 0.828 | 22% | 6 / 1 | 0.6333 / 0.6348 | 767.7 |
| DJI_0034_15-40 | 0.365 / 0.491 | 0.133 / 0.072 | 0.371 / 0.507 | 0.093 / 0.060 | 0.0171 / 0.0178 | 0.380 / 0.528 | 0.549 / 0.541 | 22% | 1 / 1 | 0.6250 / 0.6259 | 774.2 |

</details>

## Osmo Action 4 0012 (5 windows)

### SP v6 vs gf17b: Gyroflow 1.7.0 Optimal path (smoothness 0.5), manual static zoom at SP focal

| metric | SP mean | GF 1.7.0 mean | SP/GF geo-mean [95 % CI] | windows SP better / GF better (>2.5 sigma) | verdict |
|---|---|---|---|---|---|
| HF >2 Hz | 0.827 | 0.818 | 0.96 [0.82, 1.06] | 0 / 0 of 5 | tie (within noise) |
| calm-cruise HF | 0.099 | 0.092 | 1.07 [0.97, 1.17] | 0 / 0 of 2 | tie (within noise) |
| 2-8 Hz | 0.852 | 0.837 | 0.96 [0.81, 1.08] | 0 / 0 of 5 | tie (within noise) |
| 8-30 Hz | 0.079 | 0.100 | 0.76 [0.64, 0.90] | 4 / 0 of 5 | **SP wins** |
| roll | 0.0255 | 0.0299 | 0.81 [0.70, 0.89] | 1 / 0 of 5 | **SP wins** |
| 8-30 Hz roll | 0.0025 | 0.0040 | 0.60 [0.51, 0.71] | 4 / 0 of 5 | **SP wins** |
| jello | 1.346 | 1.633 | 0.79 [0.72, 0.88] | 0 / 0 of 5 | **SP wins** |
| row wobble | 1.113 | 1.338 | 0.79 [0.66, 0.94] | 1 / 0 of 5 | **SP wins** |
| corner wobble (paired) | 0.825 | 1.211 | 0.68 [0.62, 0.74] | 0 / 0 of 5 | tie (within noise) |

Paired 1-s HF win-rate, SP lower than GF: mean 62 % (4/5 windows >= 50 %).  Jumps > 1 px present only in SP: 3, only in GF: 1 (> 0.5 px: 14 vs 10).  Crop footprint (paired frames): SP 0.5941, GF 0.5948.  GF render passes the full SP gate (as a candidate): 3/5 windows.

<details><summary>per window</summary>

| window | HF SP / GF | calm SP / GF | 2-8 SP / GF | 8-30 SP / GF | roll deg SP / GF | jello SP / GF | corner SP / GF | SP 1-s win | only-jumps >1 SP / GF | footprint SP / GF | GF focal(1920) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OA4_0012_146-158 | 0.180 / 0.255 | 0.104 / 0.089 | 0.180 / 0.257 | 0.039 / 0.059 | 0.0069 / 0.0114 | 0.753 / 1.074 | 0.536 / 0.919 | 82% | 0 / 0 | 0.5937 / 0.5938 | 798.2 |
| OA4_0012_176-188 | 1.117 / 1.061 | - / - | 1.151 / 1.097 | 0.109 / 0.111 | 0.0280 / 0.0302 | 2.224 / 2.473 | 0.587 / 0.797 | 73% | 2 / 1 | 0.5946 / 0.5955 | 798.3 |
| OA4_0012_196-208 | 1.380 / 1.385 | - / - | 1.441 / 1.443 | 0.059 / 0.104 | 0.0552 / 0.0635 | 1.554 / 1.742 | 1.872 / 2.684 | 64% | 1 / 0 | 0.5942 / 0.5946 | 798.1 |
| OA4_0012_300-312 | 0.615 / 0.622 | - / - | 0.606 / 0.608 | 0.093 / 0.107 | 0.0188 / 0.0224 | 1.399 / 1.724 | 0.605 / 0.969 | 55% | 0 / 0 | 0.5939 / 0.5945 | 797.9 |
| OA4_0012_330-342 | 0.844 / 0.766 | 0.093 / 0.096 | 0.881 / 0.782 | 0.095 / 0.121 | 0.0185 / 0.0220 | 0.802 / 1.153 | 0.526 / 0.688 | 36% | 0 / 0 | 0.5941 / 0.5954 | 798.3 |

</details>

### SP v6 vs gf17c: (b) + optical correction 50 % (KLT, per row band)

| metric | SP mean | GF 1.7.0 mean | SP/GF geo-mean [95 % CI] | windows SP better / GF better (>2.5 sigma) | verdict |
|---|---|---|---|---|---|
| HF >2 Hz | 0.827 | 0.805 | 0.99 [0.87, 1.12] | 0 / 0 of 5 | tie (within noise) |
| calm-cruise HF | 0.099 | 0.072 | 1.41 [1.04, 1.92] | 0 / 1 of 2 | **GF wins** |
| 2-8 Hz | 0.852 | 0.831 | 0.98 [0.85, 1.13] | 0 / 0 of 5 | tie (within noise) |
| 8-30 Hz | 0.079 | 0.086 | 0.91 [0.78, 1.01] | 1 / 0 of 5 | tie (within noise) |
| roll | 0.0255 | 0.0257 | 0.98 [0.92, 1.04] | 0 / 0 of 5 | tie (within noise) |
| 8-30 Hz roll | 0.0025 | 0.0031 | 0.80 [0.65, 0.94] | 1 / 0 of 5 | **SP wins** |
| jello | 1.346 | 1.332 | 0.99 [0.85, 1.16] | 0 / 0 of 5 | tie (within noise) |
| row wobble | 1.113 | 1.067 | 1.02 [0.85, 1.26] | 0 / 1 of 5 | tie (within noise) |
| corner wobble (paired) | 0.874 | 0.886 | 0.92 [0.77, 1.10] | 0 / 0 of 5 | tie (within noise) |

Paired 1-s HF win-rate, SP lower than GF: mean 56 % (4/5 windows >= 50 %).  Jumps > 1 px present only in SP: 2, only in GF: 4 (> 0.5 px: 11 vs 20).  Crop footprint (paired frames): SP 0.5941, GF 0.5946.  GF render passes the full SP gate (as a candidate): 3/5 windows.

<details><summary>per window</summary>

| window | HF SP / GF | calm SP / GF | 2-8 SP / GF | 8-30 SP / GF | roll deg SP / GF | jello SP / GF | corner SP / GF | SP 1-s win | only-jumps >1 SP / GF | footprint SP / GF | GF focal(1920) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OA4_0012_146-158 | 0.180 / 0.228 | 0.104 / 0.054 | 0.180 / 0.234 | 0.039 / 0.042 | 0.0069 / 0.0065 | 0.753 / 0.883 | 0.536 / 0.488 | 55% | 0 / 0 | 0.5937 / 0.5938 | 798.3 |
| OA4_0012_176-188 | 1.117 / 1.125 | - / - | 1.151 / 1.163 | 0.109 / 0.116 | 0.0280 / 0.0300 | 2.224 / 1.664 | 0.584 / 0.736 | 73% | 1 / 3 | 0.5946 / 0.5954 | 798.2 |
| OA4_0012_196-208 | 1.380 / 1.340 | - / - | 1.441 / 1.413 | 0.059 / 0.087 | 0.0552 / 0.0511 | 1.554 / 1.974 | 2.111 / 1.752 | 64% | 1 / 1 | 0.5942 / 0.5943 | 797.6 |
| OA4_0012_300-312 | 0.615 / 0.635 | - / - | 0.606 / 0.628 | 0.093 / 0.095 | 0.0188 / 0.0201 | 1.399 / 1.340 | 0.605 / 0.870 | 64% | 0 / 0 | 0.5939 / 0.5944 | 798.1 |
| OA4_0012_330-342 | 0.844 / 0.695 | 0.093 / 0.090 | 0.881 / 0.718 | 0.095 / 0.091 | 0.0185 / 0.0208 | 0.802 / 0.798 | 0.533 / 0.582 | 27% | 0 / 0 | 0.5941 / 0.5952 | 798.3 |

</details>

