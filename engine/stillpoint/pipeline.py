"""Stillpoint pipeline (WP-F / ENGINE v3): analyze -> plan -> closed loop -> quality -> render -> eval.
ENGINE_SPEC.md §2, §4, §5.

analyze(video, out_dir, params, progress=None, cancel=None):
    load_telemetry -> [self_calibrate] -> q_cam_fn -> output focal (crop: whole-clip exact source footprint >=
    Gyroflow's, or a Gyroflow-like default) -> optimize_path -> build_plan
    -> CLOSED LOOP: render 960-wide rectilinear previews of the current plan -> measure_residuals against the
       intended virtual relative rotations -> closedloop.fold_residuals (robust: outlier rejection, anchored
       weighted integration, smooth support, jump guard) -> q_cam * correction -> re-optimize -> rebuild plan.
       Every increment is verified by the next measurement and kept only in the 1-s windows where it lowered
       the measured HF residual and introduced no new jump (local acceptance, 0.25 s crossfades). Passes after
       the first only re-measure windows whose plan changed; the 2nd+ fold is limited to the windows with the
       largest increments (refine_max_frac).
    -> final composite jump guard -> INDEPENDENT quality report (eval's KLT estimator on the rectified original
       vs the final plan, sampled windows; report.json['quality']) -> plan.spplan + report.json (+ analysis.npz)
render(video, plan_path, out_path, ...): app/renderer/.build/sprender

Resources (ENGINE v3): no whole-clip frame cache any more. Every pass streams exactly the frames it needs through
a bounded FrameStream (persistent VideoToolbox decoder processes, a bounded reorder buffer, no disk); previews are
rendered on the GPU with the shared Metal kernel; residuals are measured in a process pool whose workers exit when
this process dies. Temporary files (only the quality pass's bounded window files) live in a job dir under
$STILLPOINT_WORK_DIR (default ~/Library/Application Support/Stillpoint/work), removed on exit / error / cancel /
SIGTERM (stale ones from hard kills are swept by the next job).

Memory (MEMORY role, 2026-09-28): the whole process group (this process + decoders + measurement workers + the
path-solver child) is sized to AnalyzeParams.mem_budget_gb (4.5 GB; also capped by the RAM the system has
available) by plan_resources(): 2 decoder lanes, a ~250-frame reorder buffer, a 16-deep preview prefetch, and a
worker count from a measured per-process model (MEM_MODEL) for the clip's source/analysis resolution and length
(measurement pools <= max_workers_measure = 6: the passes saturate there). Workers run with macOS malloc's
large-block cache off (worker_malloc_env). Decoder processes use one FFmpeg thread (framestream.py). Long clips
(>= path_proc_frames) solve the camera path in a short-lived child process (the solver's whole-clip arrays and
Clarabel's KKT factors are freed with it: in-process, macOS malloc kept ~1.3 GB of freed pages resident after one
30k-frame solve), with bounded QP windows (smooth_window). report.json['resources'] has the plan and the measured
process-group RSS (1-s samples, peak stage). Before: 6.1 GB (O3 DJI_0034, 6 workers), 7.4 GB (OA4 0013 8.4 min).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .closedloop import (R_ROLL_1920, ResidualCorrection, accept_windows, compose_corrections, fold_residuals,
                         jump_guard, pair_weights, step_series, window_hf, window_mask)
from .geom import qconj, qlog, qmul
from .plan_build import build_plan, camera_orientation_fn, effective_lens
from .plan_io import write_plan
from .types import Plan, Telemetry, TimeModel

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
SPRENDER = os.path.join(ROOT, 'app', 'renderer', '.build', 'sprender')

__all__ = ['AnalyzeParams', 'AnalysisCancelled', 'analyze', 'render', 'residual_stats', 'measure_plan',
           'measure_crop_area', 'first_frame_at', 'gyroflow_crop_area', 'plan_footprint', 'gyroflow_footprint',
           'LumaCache', 'window_hf']      # LumaCache: kept for scripts only (analyze() streams frames)

ProgressFn = Callable[[str, float, str], None]
CancelFn = Callable[[], bool]


class AnalysisCancelled(Exception):
    """Raised by analyze() when its cancel() callback returns True."""


# ============================================================================================ parameters


# engine v8 'optical' closed loop (AnalyzeParams.optical): the fields it sets. Gate evidence: work/gate/v8_optical/.
OPTICAL_PRESET = dict(fold_delta=True, fold_bands=3, delta_xover_hz=4.0, delta_support_lo=0.4, delta_support_hi=0.7,
                      closed_loop_iters=3, floor_px=0.0, refine_floor_px=0.0, refine_max_frac=1.0, inc_min_px=0.0,
                      inc_rel_min=0.0, min_improve=0.0, loop_iters_oa4=-1, measure_open_loop_oa4=True)


def apply_optical(prm: 'AnalyzeParams') -> 'AnalyzeParams':
    """prm with OPTICAL_PRESET applied when prm.optical (closed_loop_iters only raised, never lowered)."""
    if not getattr(prm, 'optical', False):
        return prm
    d = dict(OPTICAL_PRESET)
    d['closed_loop_iters'] = max(int(prm.closed_loop_iters), int(d['closed_loop_iters']))
    return replace(prm, **d)


@dataclass
class AnalyzeParams:
    smoothness: float = 1.0
    out_w: int = 0                       # 0 -> source width
    out_h: int = 0                       # 0 -> source height
    out_fx: float = 0.0                  # widest output focal (output px); 0 -> crop search (below)
    crop_area: float = 0.0               # >0: analytic crop area (M1) when no fov_match / target is given
    fov_match: Optional[str] = None      # a Gyroflow render: pick out_fx so Stillpoint's whole-clip mean SOURCE
                                         # FOOTPRINT >= Gyroflow's (eval's cached whole-clip measurement when present)
    crop_mode: str = 'footprint'         # 'footprint' (exact source area, whole clip) | 'eval' (M1: eval's
                                         # homography area over a window)
    footprint_margin: float = 0.003      # aim this much above the target footprint
    target_footprint: float = 0.0        # >0: use this whole-clip mean footprint target instead of measuring
    auto_gf_footprint: bool = True       # no fov_match: use eval's cached whole-clip Gyroflow footprint of this clip
                                         # (work/baseline/<clip>_wholeclip_gf_footprint.json, length-checked) if any
    default_footprint: float = 0.60      # no out_fx / crop_area / fov_match / target: Gyroflow-like footprint
                                         # (Gyroflow's whole-clip footprint on the 5 O3 clips: 0.59-0.63)
    match_start: float = 0.0             # crop_mode 'eval': window (s) over which crop areas are compared
    match_dur: float = 0.0               # 0 -> whole clip
    match_step: int = 6                  # frames between crop measurements (eval --ref-step)
    match_margin: float = 0.012          # crop_mode 'eval': aim this much above the Gyroflow area
    target_area: float = 0.0             # crop_mode 'eval': >0 use this eval-style area instead of measuring
    allow_zoom: bool = True
    max_zoom: float = 1.5                # max_out_fx / min_out_fx
    horizon_lock: float = 0.0            # horizon lock strength 0..1 (smooth.py 'horizon lock v2'): the fraction of the
                                         # bank (beyond roll_limit_deg) removed, relative to gravity; fades out when the
                                         # camera is steep / inverted / mid-flip; never beyond what the crop allows.
                                         # 0 = off (the path is bit-identical to the unlocked optimizer)
    roll_limit_deg: float = 0.0          # > 0: bank up to this is left alone (natural FPV feel); only the excess is
                                         # leveled
    calibrate: bool = False              # LEGACY calib.self_calibrate (M1 A/B on DJI_0025: its +11.8% readout raised
                                         # eval jello 0.555 -> 0.958). Superseded by `timecal`; wins over it when True.
    calib_keep: tuple = ('offset_s', 'readout_s', 'focal_scale', 'extrinsic_rotvec', 'skew')
    timecal: bool = True                 # per-clip timing self-calibration (timecal.py, engine v5): delta-residual fit
                                         # of offset / readout / exposure slope / exposure-box width on 3 automatically
                                         # chosen windows (~3 % of the clip); applied only when confident, worth it
                                         # (cost gain, held-out windows) and, for the offset, confirmed by the gyro's
                                         # HF part; else the metadata timing is kept (all 2026-09 test clips: kept)
    timecal_overrides: dict = field(default_factory=dict)   # extra TimecalParams fields
    closed_loop_iters: int = 2           # folds; the loop measures closed_loop_iters + 1 plans at most
    loop_iters_oa4: int = 0              # Osmo Action 4 clips with the in-camera 1 kHz attitude: at most this many
                                         # folds (-1: closed_loop_iters). With the corrected OA4 timing the vision
                                         # fold only chased near-ground parallax on DJI_20260927091931_0012 (3 windows,
                                         # loop off vs on: HF 0.25/0.52/1.20 vs 0.28/0.65/1.19 px, 8-30 Hz 0.049/0.101/
                                         # 0.081 vs 0.048/0.101/0.106, calm 0.109 vs 0.165, jello 0.83 vs 1.25 @146 s)
    measure_open_loop_oa4: bool = False  # ... and skip the (report-only) open-loop measurement pass there (~2x faster)
    loop_off_cameras: tuple = ('Osmo Action 4', 'O4 Pro')   # high-rate cameras loop_iters_oa4 /
                                         # measure_open_loop_oa4 apply to (substring of Telemetry.camera). O4 Pro
                                         # added in gate v4 (2026-09-28): with its corrected 1 kHz timing (parser v9) the
                                         # loop lost to loop-off on DJI_20260925151512_0004 -- quality report (13 sampled
                                         # windows) HF 0.628 vs 0.584 px, calm 8-30 Hz 0.100 vs 0.068, new jumps > 1 px 5
                                         # vs 1, better in 12/13 windows; 508 s vs 342 s (with the open-loop pass)
    min_improve: float = 0.03           # stop when the composite HF residual improves less than this fraction
    refine_max_frac: float = 0.15        # 2nd+ folds re-measure at most this fraction of the 1-s windows (largest
                                         # increments first); M2: a 2nd fold gained <= 1-5 % for up to 35 % of a pass
    preview_width: int = 960
    imu_hf_hz: float = 0.0               # > 0: attitude content above this is scaled by imu_hf_gain (plan_build.
    imu_hf_gain: float = 1.0             # attenuate_imu_hf; 0 = zero-phase low-pass). Engine v8 diagnostics
    optical: bool = False                # engine v8 'optical' closed loop: OPTICAL_PRESET below (three-frame delta
                                         # measurement, per-row-band fold, up to 3 folds without convergence floors,
                                         # delta-support trust); individual fields given explicitly still apply when
                                         # optical is False. Per-camera default in app_bridge.CAMERA_OPTION_DEFAULTS
    fold_bands: int = 0                  # > 0: per-row-band fold with this many bands (ResidualParams.n_bands; implies
                                         # time alignment); engine v8
    fold_delta: bool = False             # engine v8: fold the three-frame delta measurement (residual.delta_flow,
                                         # parallax-cancelling, row-quadratic) instead of the single-pair errors; with
                                         # fold_bands > 0 its row knots are folded per band
    delta_support_lo: float = 0.0        # > 0: a pair's weight also ramps up with the delta fit's own support
    delta_support_hi: float = 0.7        # (from lo to hi), see delta_dense
    delta_xover_hz: float = 1.0          # below this the fold uses the single-pair errors, above it the delta ones
    band_strength: float = 1.0           # band knots = frame fold + band_strength x (band fold - frame fold)
    fold_time_align: bool = False        # place each measured error at the source-row TIME of the fit's textured rows
                                         # (measurement_time_offsets) instead of the centre-row time; engine v8
    hp_hz: float = 1.0                   # fold high-pass
    hp_order: int = 4                    # fold high-pass order (the integrated error has degrees of LF drift)
    clamp_deg: float = 0.5
    conf_min: float = 0.6                # pair weight ramps from 0 at conf_lo to 1 at conf_min (squared)
    conf_lo: float = 0.3
    wi_lambda: float = 0.01              # C1 prior of the weighted integration
    anchor_s: float = 0.3                # re-anchoring time of the LF/HF split across untrusted gaps
    support_min: float = 0.25            # mean pair weight over 0.25 s at which the correction is half on
    outlier_k: float = 5.0               # Hampel threshold (x local robust scale); 0 disables
    outlier_floor_px: float = 0.15       # ... never below this (1080p-eq px)
    pred_gain: float = 0.35              # a vision spike is kept if the gyro shows a one-frame event >= 1/0.35 its size
                                         # (and rejected if > 0.5x a gyro jolt: see closedloop.reject_outliers)
    jump_px: float = 0.5                 # jump guard / acceptance veto threshold (1080p-eq px); 0 disables
    jump_support: float = 0.25           # the jump guard reverts steps only where the 5-pair mean weight is below
                                         # this (0.5 notched well-measured legit corrections on DJI_0034)
    window_s: float = 1.0                # local acceptance windows
    accept_tol: float = 0.05             # accept an increment in a window if HF <= best*(1+tol) + abs
    accept_abs_px: float = 0.005
    xfade_s: float = 0.25
    floor_px: float = 0.07               # windows whose measured HF is at/below this are converged: no more folds
    refine_floor_px: float = 0.12        # ... the same for the 2nd+ fold (M2 runs on 0025/0032: a 2nd fold below
                                         # this was accepted in only 30-45 % of windows and moved HF by < 5 %)
    inc_min_px: float = 0.02             # windows whose increment is below this (RMS, 1080p px) ...
    inc_rel_min: float = 0.5             # ... or below this fraction of the window's measured HF are not re-measured
                                         # (the increment is dropped there instead of being kept unverified)
    parallax_gate: float = 0.0           # >0: drop pairs whose parallax_px exceeds this x the clip median
    agree_gate_px: float = 0.0           # >0: drop pairs whose flow-vs-direct disagreement exceeds this (preview px)
    n_rows: int = 32
    workers: Optional[int] = None        # thread workers (only when processes == 0)
    processes: Optional[int] = None      # measurement process pool; None -> residual.default_processes(); 0 -> threads
    residual_overrides: dict = field(default_factory=dict)   # extra ResidualParams fields
    # ---- resources (ENGINE v3): frames are streamed with a bounded buffer; nothing big is written to disk
    decode_lanes: int = 0                # parallel decoder processes; 0 -> auto (2: one single-threaded VideoToolbox
                                         # lane decodes 4K H.264 at ~95 fps and 4K 4:3 HEVC 10-bit at ~105 fps, the
                                         # measurement consumes 20-60 frames/s; each lane costs 0.18-0.37 GB)
    decode_block: int = 150              # frames per decode block
    frame_buffer_frames: int = 0         # reorder-buffer capacity (frames); 0 -> auto (block + 96: ~130-170 MB)
    prefetch_depth: int = 16             # rendered previews queued ahead of the measurement (was 48)
    mem_budget_gb: float = 4.5           # peak RSS budget of the whole process group; sizes the worker pool (with
                                         # processes as an upper bound) from MEM_MODEL and the RAM available; 0 = off
    smooth_window: int = 1500            # path QP window core (frames): Clarabel memory ~ concurrent windows x window,
                                         # bounded for any clip length (smooth.py's auto = F/workers: 3.8k-frame
                                         # windows on a 30k clip; same path to 0.02 px on DJI_..._0013); -1 = auto
    path_proc_frames: int = 6000         # clips with >= this many frames solve the path in a short-lived child
                                         # process (memory returned on exit); 0 = always, -1 = never
    mem_watch: bool = True               # sample the process group's RSS every 1 s -> report['resources']['rss']
    worker_malloc_env: dict = field(default_factory=lambda: {'MallocLargeCache': '0'})
                                         # environment of the measurement workers (set only while the pool spawns).
                                         # macOS malloc's large-block cache let a worker grow to 0.6-0.94 GB of
                                         # FREED blocks (5 workers: 4.3 GB) before memory pressure trimmed it; off:
                                         # 0.21-0.34 GB, ~10 % slower measurement pairs (quality pass unchanged).
                                         # {} = the system default
    max_workers_measure: int = 6         # measurement pool cap: the passes saturate at 5-6 workers (the single
                                         # feeding process is the bottleneck: 33-37 / 36-39 / 34-40 pairs/s with
                                         # 4 / 5 / 6 workers on DJI_0034); quality-only pools may use more
    work_dir: Optional[str] = None       # overrides $STILLPOINT_WORK_DIR for the job's temporary files
    max_temp_bytes: int = 2 * 1024 ** 3  # pre-flight: free space needed on the work volume (+2 GB reserve)
    telemetry_cache: Optional[str] = None   # telemetry cache dir (default <work root>/cache)
    quality: bool = True                 # independent quality report (eval estimator) in report.json['quality']
    quality_frac: float = 0.2            # ... fraction of the clip it samples (<= ~3000 frames; >= 600)
    quality_window_s: float = 3.0
    # ---- deprecated (M2 whole-clip luma cache; ignored: it grew with the clip and froze the app)
    luma_cache: bool = False
    cache_dir: Optional[str] = None
    keep_cache: bool = False
    decode_segments: int = 4
    smooth_overrides: dict = field(default_factory=dict)   # extra SmoothParams fields
    readout_scale: float = 1.0           # multiply the metadata readout (diagnostics / A-B tests)
    measure_open_loop: bool = True       # with closed_loop_iters == 0: still measure the open-loop residual
    save_iter_plans: bool = True         # also write plan_iter<i>.spplan for every measured loop iteration
    max_frames: int = 0                  # >0: analyse only max_frames frames (diagnostics / resource tests)
    start_frame: int = 0                 # >0: the analysed window starts at this source frame (with max_frames: a
                                         # window of the clip; plan records carry the source PTS, so `render` with
                                         # --start-frame renders it)
    exposure_avg: bool = True            # row orientations averaged over each row's exposure (plan_build)
    # ---- full-frame border fill (engine/stillpoint/fill.py; workstream C 2026-09-29)
    fill: bool = False                   # compute the fill table of the final plan (plan.spplan FILL section): the
                                         # renderer synthesises output pixels outside the current source frame from
                                         # up to 4 neighbouring frames (+-20); older renderers ignore the section
                                         # (and would show black where the overscan leaves the source).
                                         # Recommended (scoreboard 2026-09-29): fill=True + fill_overscan=0.06 at the
                                         # usual FOV -- O3 HF -3/-20/-51 % on 3 gate windows vs v4, OA4 neutral
    fill_overscan: float = 0.0           # path optimizer: the output border may leave the source by up to this
                                         # fraction of min(src_w, src_h) (source px; fill supplies it). 0 = the crop
                                         # constraint as is
    fill_overscan_mode: str = 'coverage'  # 'coverage': per frame and edge only as far as neighbouring frames (+-20)
                                         # actually saw (fill.coverage_overscan; camera-frame geometry, cheap);
                                         # 'uniform': the full cap everywhere
    fill_align: bool = True              # fill: parallax mesh + per-source consistency check (decodes at 480 px)
    fill_overrides: dict = field(default_factory=dict)   # extra fill.FillParams fields
    # ---- motion-blur harmonization (workstream D; eval/judder.py measures blur judder)
    blur_smooth_w: float = 0.0           # SmoothParams.w_blur: the path follows the camera along long exposure streaks
                                         # (0 = off: on OA4 0012, exposures <= 4.4 ms, w 100 cut the plan-exact
                                         # judder only 2-15% while adding path HF; inactive on O3 (streaks < 2 px))
    synth_blur: str = 'off'              # synthetic shutter along the virtual path: 'off' | 'auto' (mask the measured
                                         # judder) | 'angle' (complete the exposure to synth_blur_angle); writes
                                         # plan.spblur next to plan.spplan (render(..., blur=...) / sprender --blur)
    synth_blur_kappa: float = 1.0        # 'auto': synthetic streak = kappa x the mismatched streak
    synth_blur_angle: float = 180.0      # 'angle': total shutter angle
    mesh_residual: bool = False          # parallax-aware MESH RESIDUAL (mesh.py) on the final plan: the 2-10 Hz
                                         # residual image motion left by the rotation plan (near-field ground bouncing
                                         # against a steady horizon on low flights), measured with persistent tracks as
                                         # a quadratic flow field, baked into the plan as a bounded per-frame mesh
                                         # offset field (.spplan mesh extension; v1 readers ignore it). Costs two
                                         # extra preview+tracking passes over the clip. Off by default: see mesh.py /
                                         # the workstream-A report for the A/B on the scoreboard windows
    mesh_overrides: dict = field(default_factory=dict)   # MeshParams fields
    # ---- engine v7
    gyro_repair: bool = True             # gyro health (gyrohealth.py): detect false single-axis gyro bursts + the
                                         # fusion pull-back (O4 Pro / O4 ICM-40609-D defect) and repair them before
                                         # anything uses the attitude; report.json['gyro_health'] (app card). Only
                                         # cameras in GyroHealthParams.cameras are checked; a healthy clip is unchanged
    gyro_overrides: dict = field(default_factory=dict)   # GyroHealthParams fields
    jump_guard: bool = False             # jump guard (jumpguard.py) on the final plan: measure the plan's own one-frame
                                         # events on previews and rotate back the ones the image refutes
    jump_guard_overrides: dict = field(default_factory=dict)   # JumpGuardParams fields
    verbose: bool = True


def _log(prm, *a):
    if prm.verbose:
        print('[stillpoint]', *a, flush=True)


class _Progress:
    """Maps (stage, local fraction) to a monotonic overall fraction and calls the user's progress callback
    (at most every 0.2 s per stage unless the fraction hits 1); checks cancel() on every call.
    Stage weights ~ measured share of the run time (M2/v3 runs): the measurement passes dominate."""
    WEIGHTS = (('telemetry', 0.02), ('calibration', 0.03), ('decode', 0.0), ('crop', 0.05), ('path', 0.015),
               ('measure0', 0.375), ('fold1', 0.03), ('measure1', 0.33), ('fold2', 0.02), ('measure2', 0.05),
               ('final', 0.03), ('fill', 0.0), ('mesh', 0.0), ('jumpguard', 0.0), ('quality', 0.08), ('write', 0.01))

    def __init__(self, fn: Optional[ProgressFn], cancel: Optional[CancelFn]):
        self.fn, self.cancel = fn, cancel
        self.base = {}
        acc = 0.0
        for k, w in self.WEIGHTS:
            self.base[k] = (acc, w)
            acc += w
        self.total = acc
        self.last = 0.0
        self.t_last = 0.0
        self.last_stage, self.last_msg = 'telemetry', ''
        self.lock = threading.RLock()
        self.cb_cancelled = False          # the callback raised a *Cancel* exception on the heartbeat thread
        self.finished = False

    def cancel_fn(self) -> bool:
        return bool(self.cb_cancelled or (self.cancel is not None and self.cancel()))

    def __call__(self, stage: str, frac: float = 0.0, msg: str = ''):
        self.check()
        if self.fn is None:
            return
        with self.lock:
            b, w = self.base.get(stage, (self.last * self.total, 0.0))
            f = min(1.0, max(self.last, (b + w * min(max(frac, 0.0), 1.0)) / self.total))
            now = time.perf_counter()
            if not (f >= 1.0 or now - self.t_last > 0.2 or frac <= 0.0):
                return
            self.t_last = now
            self.last = f
            self.last_stage, self.last_msg = stage, msg
            try:
                self.fn(stage, f, msg)
            except Exception as e:  # a broken UI callback must not kill the analysis ...
                if 'cancel' in type(e).__name__.lower():      # ... but a callback may cancel by raising
                    raise

    def heartbeat(self, stop: threading.Event, every: float = 1.0):
        """Background thread: re-send the last progress when nothing was reported for `every` s (stages with
        long silent steps: decoder start-up, pool warm-up, QP solves, writing) -> a callback at least every
        ~1 s. A cancelling exception raised by the callback here is turned into cancel_fn() == True."""
        while not stop.wait(0.25):
            if self.fn is None:
                return
            with self.lock:
                if self.finished or time.perf_counter() - self.t_last < every:
                    continue
                self.t_last = time.perf_counter()
                try:
                    self.fn(self.last_stage, self.last, self.last_msg)
                except Exception as e:  # noqa: BLE001
                    if 'cancel' in type(e).__name__.lower():
                        self.cb_cancelled = True

    def done(self, msg: str = 'done'):
        if self.fn is not None:
            with self.lock:
                self.finished = True
                self.last = 1.0
                try:
                    self.fn('done', 1.0, msg)
                except Exception:
                    pass

    def check(self):
        if self.cancel_fn():
            raise AnalysisCancelled('analysis cancelled')


# ============================================================================================ helpers


def first_frame_at(frame_pts: np.ndarray, t: float) -> int:
    """Index of the first frame with PTS >= t (what `ffmpeg -ss t -i` starts at)."""
    return int(np.searchsorted(np.asarray(frame_pts), t - 1e-6, side='left'))


def _hp(x: np.ndarray, fs: float, lo: float, hi: Optional[float] = None, order: int = 4) -> np.ndarray:
    if hi is None or hi >= 0.499 * fs:
        sos = butter(order, lo, btype='highpass', fs=fs, output='sos')
    else:
        sos = butter(order, [lo, hi], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, x, axis=0)


def _lp(x: np.ndarray, fs: float, hz: float, order: int = 4) -> np.ndarray:
    return sosfiltfilt(butter(order, hz, btype='lowpass', fs=fs, output='sos'), x, axis=0)


def _px(theta: np.ndarray, f1920: float, aspect: float = 9 / 16) -> np.ndarray:
    """Per-sample combined displacement^2 of small rotations (…,3) (camera frame, rad) in 1920-eq px,
    matching eval.jitter_metrics: pitch(x)/yaw(y) -> f*theta translation, roll(z) -> theta*sqrt((W²+H²)/12)."""
    r = math.sqrt((1920.0 ** 2 + (1920.0 * aspect) ** 2) / 12.0)
    return (f1920 * theta[..., 0]) ** 2 + (f1920 * theta[..., 1]) ** 2 + (r * theta[..., 2]) ** 2


def camera_lf_speed(tel: Telemetry, frames: np.ndarray, q_cam_fn, fs: float) -> np.ndarray:
    """Low-passed (<1 Hz) camera angular speed per frame in ORIGINAL-image 1920-eq px/s (the eval gate)."""
    q = q_cam_fn(tel.frame_t[frames])
    w = qlog(qmul(qconj(q[:-1]), q[1:])) * fs                       # rad/s, camera frame
    w = np.vstack([w[:1], w])
    f = float(tel.lens.fx) * 1920.0 / tel.width
    wl = _lp(w, fs, 1.0) if len(w) > 30 else w
    return np.sqrt(_px(wl, f, tel.height / tel.width))


def gyro_event_px(q_cam_fn, ft: np.ndarray, axis_px: np.ndarray) -> np.ndarray:
    """Per pair: the gyro's own one-frame event size (velocity minus its 7-tap running median, px) — the
    'gyro-predicted residual magnitude' for the outlier test (a vision spike where the gyro shows a jolt of
    comparable size is plausible, one on a quiet gyro is not)."""
    from scipy.ndimage import median_filter
    q = q_cam_fn(ft)
    w = qlog(qmul(qconj(q[:-1]), q[1:])) * np.asarray(axis_px)[None, :]
    if len(w) < 8:
        return np.zeros(len(w))
    return np.linalg.norm(w - median_filter(w, size=(7, 1), mode='nearest'), axis=1)


def residual_stats(res: dict, n_frames: int, fs: float, f1920: float, lf_speed: Optional[np.ndarray] = None,
                   conf_min: float = 0.3, trim_s: float = 0.5, gate_px_s: float = 150.0, aspect: float = 9 / 16,
                   window_s: float = 1.0) -> dict:
    """High-frequency residual of a measured plan (vision): integrate the per-pair error rotations into a path
    (untrusted pairs contribute 0), high-pass at 2 Hz like the eval metric, report RMS in 1080p-eq px overall,
    in calm frames (camera LF speed < gate), per band and per axis, plus 1-s window stats."""
    P = n_frames - 1
    rel = np.zeros((P, 3))
    cf = np.zeros(P)
    k0, k1 = np.asarray(res['k0']), np.asarray(res['k1'])
    ok = (k1 == k0 + 1) & (k0 >= 0) & (k0 < P)
    rel[k0[ok]] = np.asarray(res['err_rotvec'])[ok]
    cf[k0[ok]] = np.asarray(res['conf'])[ok]
    rel[~np.isfinite(rel).all(1)] = 0.0
    good = cf >= conf_min
    rel[~good] = 0.0
    eps = np.vstack([np.zeros((1, 3)), np.cumsum(rel, axis=0)])
    tr = int(round(trim_s * fs))
    sl = slice(tr, n_frames - tr) if n_frames > 2 * tr + 30 else slice(0, n_frames)
    out = dict(n_pairs=int(P), trusted_frac=float(good.mean()) if P else 0.0,
               conf_median=float(np.median(cf[ok])) if ok.any() else 0.0)
    if n_frames < 60:
        return out
    hp = _hp(eps, fs, 2.0)
    e2 = _px(hp, f1920, aspect)[sl]
    out['hf_px'] = float(np.sqrt(e2.mean()))
    for nm, lo, hi in (('b2_8', 2.0, 8.0), ('b8_30', 8.0, None)):
        b = _hp(eps, fs, lo, hi)[sl]
        out[nm + '_px'] = float(np.sqrt(_px(b, f1920, aspect).mean()))
    r = math.sqrt((1920.0 ** 2 + (1920.0 * aspect) ** 2) / 12.0)
    h = hp[sl]
    out['hf_axis_px'] = dict(pitch=float(f1920 * np.sqrt(np.mean(h[:, 0] ** 2))),
                             yaw=float(f1920 * np.sqrt(np.mean(h[:, 1] ** 2))),
                             roll=float(r * np.sqrt(np.mean(h[:, 2] ** 2))))
    if lf_speed is not None:
        calm = (np.asarray(lf_speed)[:n_frames] < gate_px_s)[sl]
        out['calm_frac'] = float(calm.mean())
        if calm.sum() >= 60:
            out['calm_hf_px'] = float(np.sqrt(e2[calm].mean()))
            b = _hp(eps, fs, 8.0)[sl][calm]
            out['calm_b8_30_px'] = float(np.sqrt(_px(b, f1920, aspect).mean()))
    wl = max(4, int(round(window_s * fs)))
    nw = len(e2) // wl
    if nw:
        win = np.sqrt(e2[:nw * wl].reshape(nw, wl).mean(1))
        out['win_median_px'] = float(np.median(win))
        out['win_p90_px'] = float(np.percentile(win, 90))
    return out


_window_mask = window_mask          # M1 name (tests / scripts)


def _score(st: dict) -> float:
    """Loop objective: calm-cruise HF when there is enough calm flight, else the 1-s window median, blended
    with the overall HF (so a calm win cannot hide a regression elsewhere)."""
    a = st.get('calm_hf_px', st.get('win_median_px', st.get('hf_px', np.inf)))
    return float(0.7 * a + 0.3 * st.get('hf_px', a))


def _dense(res: dict, n_frames: int) -> dict:
    """Measurement dict (pairs in any order / subset) -> dense per-pair arrays over the clip's F-1 pairs
    (err NaN and conf 0 where not measured)."""
    P = n_frames - 1
    k0, k1 = np.asarray(res['k0']), np.asarray(res['k1'])
    ok = (k1 == k0 + 1) & (k0 >= 0) & (k0 < P)
    d = dict(err=np.full((P, 3), np.nan), conf=np.zeros(P), measured=np.zeros(P, bool))
    d['err'][k0[ok]] = np.asarray(res['err_rotvec'])[ok]
    d['conf'][k0[ok]] = np.asarray(res['conf'])[ok]
    d['measured'][k0[ok]] = True
    for key in ('inlier_frac', 'parallax_px', 'agree_px', 'sigma_px', 'support', 'delta_support'):
        if key in res:
            a = np.full(P, np.nan)
            a[k0[ok]] = np.asarray(res[key])[ok]
            d[key] = a
    for key in ('rotvec', 'expected_rotvec', 'y_eff', 'band_err', 'band_y', 'delta_knots'):
        if key in res:
            src = np.asarray(res[key])
            a = np.full((P,) + src.shape[1:], np.nan)
            a[k0[ok]] = src[ok]
            d[key] = a
    d['px_per_rad'] = res.get('px_per_rad')
    return d


def _merge(old: dict, new: dict) -> dict:
    """Dense measurement: new values where the new pass measured, else the old ones."""
    m = new['measured']
    out = {}
    for k, v in old.items():
        if isinstance(v, np.ndarray) and k in new:
            nv = new[k]
            out[k] = np.where(m.reshape((-1,) + (1,) * (v.ndim - 1)), nv, v)
        else:
            out[k] = v
    out['measured'] = old['measured'] | m
    return out


def _as_res(d: dict) -> dict:
    """Dense -> measure_residuals-like dict over all pairs (unmeasured: err 0, conf 0)."""
    P = len(d['conf'])
    err = np.where(np.isfinite(d['err']), d['err'], 0.0)
    return dict(k0=np.arange(P), k1=np.arange(1, P + 1), err_rotvec=err, conf=np.where(d['measured'], d['conf'], 0.0),
                px_per_rad=d.get('px_per_rad'))


# ============================================================================================ luma cache


class LumaCache:
    """Exact 4x4-box (ffmpeg `scale=...:flags=area`, bit-identical to the preview renderer's GPU box filter
    before 8-bit rounding) 8-bit luma of EVERY frame at preview size, decoded once by parallel ffmpeg segments
    (VideoToolbox decode, per-frame PTS verified against probe()), stored in a memmap file.
    get(k) blocks until frame k is decoded."""

    def __init__(self, video: str, width: int, path: str, segments: int = 4):
        from .video import gray_size, probe
        self.video = video
        self.info = probe(video)
        self.n = int(self.info['n_frames'])
        self.w, self.h = gray_size(self.info['width'], self.info['height'], width)
        self.path = path
        self.mm = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(self.n, self.h, self.w))
        self.done = np.zeros(self.n, bool)
        self.n_done = 0
        self.cond = threading.Condition()
        self.err: Optional[BaseException] = None
        self.stop = threading.Event()
        self.segments = max(1, int(segments))
        self.threads: list = []
        self.t0 = None
        self.t_done = None

    def start(self):
        self.t0 = time.perf_counter()
        b = np.linspace(0, self.n, self.segments + 1).astype(int)
        for a, e in zip(b[:-1], b[1:]):
            if e > a:
                th = threading.Thread(target=self._run, args=(int(a), int(e)), daemon=True)
                th.start()
                self.threads.append(th)
        return self

    def _run(self, a: int, e: int):
        from .video import DecodeError, _run_decode
        k = a
        try:
            for mode in ('vt_cpu_scale', 'sw'):
                try:
                    for kk, _, img in _run_decode(self.video, self.info, self.w, self.h, mode, k, e - k, True):
                        if self.stop.is_set():
                            return
                        self.mm[kk] = img
                        with self.cond:
                            self.done[kk] = True
                            self.n_done += 1
                            if self.n_done == self.n:
                                self.t_done = time.perf_counter()
                            self.cond.notify_all()
                        k = kk + 1
                    break
                except DecodeError:
                    if mode == 'sw':
                        raise
                    continue                 # resume from the next undecoded frame in software
        except BaseException as ex:  # noqa: BLE001
            with self.cond:
                self.err = ex
                self.cond.notify_all()

    def get(self, k: int) -> np.ndarray:
        if not self.done[k]:
            with self.cond:
                while not self.done[k]:
                    if self.err is not None:
                        raise RuntimeError(f'luma cache decode failed: {self.err!r}') from self.err
                    self.cond.wait(1.0)
        return self.mm[k]

    def fraction(self) -> float:
        return self.n_done / max(self.n, 1)

    def wait_all(self, poll: Optional[Callable[[float], None]] = None):
        while True:
            with self.cond:
                if self.n_done >= self.n:
                    return
                if self.err is not None:
                    raise RuntimeError(f'luma cache decode failed: {self.err!r}') from self.err
                self.cond.wait(0.5)
            if poll is not None:
                poll(self.fraction())

    def close(self, delete: bool = True):
        self.stop.set()
        for th in self.threads:
            th.join(timeout=10)
        try:
            del self.mm
        except AttributeError:
            pass
        if delete:
            try:
                os.remove(self.path)
            except OSError:
                pass


class _GpuPreview:
    """Preview renderer on the GPU (the shared Metal kernel sp_preview_gray via torch MPS) for source luma
    buffers of size (bw, bh) = the analysis size. Output: uint8 (Ho,Wo) (rounded like the old path) + valid."""

    def __init__(self, plan: Plan, bw: int, bh: int, kernel: str = 'catmullrom', iters: int = 3):
        import torch
        from .render_ref import _metal_lib, output_grid
        self.torch = torch
        self.lib = _metal_lib()
        self.plan = plan
        self.bw, self.bh = bw, bh
        self.out_scale = bw / plan.out_w
        self.Wo, self.Ho, self.osx, self.osy = output_grid(plan.out_w, plan.out_h, self.out_scale)
        self.ssx, self.ssy = bw / plan.src_w, bh / plan.src_h
        self.kernel, self.iters = kernel, iters
        self.dst = torch.empty((self.Ho, self.Wo), dtype=torch.float32, device='mps')
        self.val = torch.empty((self.Ho, self.Wo), dtype=torch.float32, device='mps')

    def upload(self, buf: np.ndarray):
        return self.torch.from_numpy(np.ascontiguousarray(buf)).to('mps').to(self.torch.float32)

    def render(self, src, k: int, plan: Optional[Plan] = None):
        from .render_ref import kernel_params, mesh_buffer
        torch = self.torch
        pl = plan if plan is not None else self.plan
        P = kernel_params(pl, k, dst_w=self.Wo, dst_h=self.Ho, out_sx=self.osx, out_sy=self.osy, src_sx=self.ssx,
                          src_sy=self.ssy, buf_w=self.bw, buf_h=self.bh, kernel=self.kernel, iters=self.iters)
        Pt = torch.from_numpy(P).to('mps')
        Mt = torch.from_numpy(np.ascontiguousarray(pl.row_mats[k], dtype=np.float32).reshape(-1)).to('mps')
        if getattr(pl, 'mesh', None) is not None:          # mesh residual (mesh.py): the *_mesh kernel
            self.lib.sp_preview_gray_mesh(src, self.dst, self.val, Pt, Mt, mesh_buffer(pl, k),
                                          threads=(self.Wo, self.Ho))
        else:
            self.lib.sp_preview_gray(src, self.dst, self.val, Pt, Mt, threads=(self.Wo, self.Ho))
        img = torch.clamp(torch.floor(self.dst + 0.5), 0, 255).to(torch.uint8).cpu().numpy()
        return img, (self.val > 0.5).cpu().numpy()


def _render_stream(plan: Plan, stream, records, cancel: Optional[CancelFn] = None, extra_plans: tuple = (),
                   kernel: str = 'catmullrom', iters: int = 3):
    """Preview frames of `plan` (output width = the stream's analysis width) decoded on demand by a bounded
    FrameStream: yields (k, uint8 (Ho,Wo), valid) — or, with extra_plans, (k, [(u8, valid) for plan and each
    extra plan]) rendered from the same decoded frame. Same pixels as _render_cached()."""
    recs = np.asarray(records, dtype=np.int64).reshape(-1)
    src_idx = np.asarray(plan.meta.get('frames', np.arange(plan.n_frames)))
    src = src_idx[recs]
    if len(src) > 1 and np.any(np.diff(src) <= 0):
        raise ValueError('_render_stream: records must map to increasing source frames')
    rk = dict(zip(src.tolist(), recs.tolist()))
    gp = _GpuPreview(plan, stream.w, stream.h, kernel, iters)
    for sk, buf in stream.frames(src, cancel=cancel):
        k = rk[int(sk)]
        s = gp.upload(buf)
        if extra_plans:
            yield k, [gp.render(s, k, pl) for pl in (plan,) + tuple(extra_plans)]
        else:
            img, val = gp.render(s, k)
            yield k, img, val


def _render_cached(plan: Plan, cache: LumaCache, records, kernel: str = 'catmullrom', iters: int = 3):
    """Preview frames of `plan` (output size = cache size) from the luma cache with the shared Metal kernel:
    yields (k, uint8 (Ho,Wo), valid bool). Same math as render_ref.render_frames(out_scale = cache.w/out_w)."""
    import torch
    from .render_ref import _metal_lib, kernel_params, output_grid
    lib = _metal_lib()
    out_scale = cache.w / plan.out_w
    Wo, Ho, osx, osy = output_grid(plan.out_w, plan.out_h, out_scale)
    bw, bh = cache.w, cache.h
    ssx, ssy = bw / plan.src_w, bh / plan.src_h
    src_idx = np.asarray(plan.meta.get('frames', np.arange(plan.n_frames)))
    dst = torch.empty((Ho, Wo), dtype=torch.float32, device='mps')
    val = torch.empty((Ho, Wo), dtype=torch.float32, device='mps')
    for k in np.asarray(records, dtype=np.int64):
        k = int(k)
        buf = cache.get(int(src_idx[k]))
        src = torch.from_numpy(np.ascontiguousarray(buf)).to('mps').to(torch.float32)
        P = kernel_params(plan, k, dst_w=Wo, dst_h=Ho, out_sx=osx, out_sy=osy, src_sx=ssx, src_sy=ssy,
                          buf_w=bw, buf_h=bh, kernel=kernel, iters=iters)
        Pt = torch.from_numpy(P).to('mps')
        Mt = torch.from_numpy(np.ascontiguousarray(plan.row_mats[k], dtype=np.float32).reshape(-1)).to('mps')
        lib.sp_preview_gray(src, dst, val, Pt, Mt, threads=(Wo, Ho))
        img = dst.cpu().numpy()
        yield k, np.clip(np.floor(img + 0.5), 0, 255).astype(np.uint8), val.cpu().numpy() > 0.5


# ============================================================================================ measuring


def _preview_plan(plan: Plan) -> Plan:
    """Same plan with a constant (widest) focal, so every preview shares one K (zoom only crops)."""
    return replace(plan, out_fx=np.full(plan.n_frames, float(np.min(plan.out_fx))))


def measure_plan(plan: Plan, video: str, preview_width: int = 960, workers: Optional[int] = None,
                 records: Optional[np.ndarray] = None, progress: Optional[Callable] = None, *,
                 cache: Optional[LumaCache] = None, executor=None,
                 cancel: Optional[CancelFn] = None, stream=None, params=None,
                 prefetch: int = 16) -> tuple[dict, np.ndarray]:
    """Render 960-wide rectilinear previews of `plan` and measure the per-pair residual rotation vs the plan's
    intended virtual relative rotation. Returns (measure_residuals dict, preview K). records may contain
    several runs of consecutive frames (pairs across runs are skipped). Frames come from `stream` (a bounded
    FrameStream, the analyze() path), a random-access `cache` (.get(k), .w, .h; scripts) or, with neither, a
    full-resolution PyAV decode (render_ref.render_frames)."""
    from .render_ref import preview_K, render_frames
    from .residual import measure_residuals
    pplan = _preview_plan(plan)
    bw = stream.w if stream is not None else (cache.w if cache is not None else preview_width)
    scale = bw / plan.out_w
    K = preview_K(pplan, 0, scale)
    V = plan.virt_q
    recs = np.arange(plan.n_frames) if records is None else np.asarray(records)

    def expected(k0, k1):
        return qmul(qconj(V[k0]), V[k1])

    if stream is not None:
        gen = _render_stream(pplan, stream, recs, cancel=cancel)
    elif cache is not None:
        gen = _render_cached(pplan, cache, recs)
    else:
        gen = render_frames(pplan, video, recs, out_scale=scale, return_valid=True)
    it = _prefetch(gen, max(2, int(prefetch)))
    try:
        res = measure_residuals(it, K, expected, params=params, workers=workers, progress=progress,
                                executor=executor, consecutive_only=True, cancel=cancel)
    except InterruptedError as e:
        raise AnalysisCancelled(str(e)) from e
    return res, K


def _prefetch(iterable, depth: int = 128):
    """Run a generator in a background thread (preview rendering overlaps the residual measurement)."""
    import queue
    q: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()
    END = object()

    def worker():
        try:
            for item in iterable:
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    break
        except BaseException as e:  # propagate
            q.put(e)
        finally:
            # stop the producer now (a FrameStream generator stops its decoders + ffmpeg on close)
            close = getattr(iterable, 'close', None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass
            q.put(END)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is END:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        while th.is_alive():
            try:
                q.get(timeout=0.1)
            except queue.Empty:
                pass


def measurement_time_offsets(plan: Plan, dense: dict, readout_s: float, preview_width: int,
                             smooth_half: int = 3) -> tuple[np.ndarray, dict]:
    """Per-RECORD time offset (s, (F,)) of the closed-loop measurement w.r.t. the record's centre-row time.

    A preview pair's rotation fit is dominated by its textured rows (sky carries nothing, the ground carries
    everything), and those rows were read out at another time than the centre row. residual._esm reports the
    fit's row centre of mass per axis (`y_eff`, preview px); here it is mapped through the preview plan to its
    SOURCE row, whose rolling-shutter time is readout * ((y_s + 0.5) / H - 0.5) after the centre row. The fold then
    places each measured error at that time instead of the centre-row time (fold_time_align): with the knots at
    the centre time the 8-30 Hz correction was applied 1-4 ms early or late on the O3 (the final residual is
    -delta x d/dt(open-loop error), same delta on all three axes, R^2 0.5-0.9 per 2-s window on DJI_0034).
    Pairs without a y_eff get the running median of their neighbours (0 if none); the per-pair offsets are
    median-smoothed over +-smooth_half pairs and averaged onto the records."""
    from .render_ref import source_points
    F = plan.n_frames
    P = F - 1
    ye = dense.get('y_eff')
    tau = np.full(P, np.nan)
    info = dict(n=0)
    if ye is None or P < 1:
        return np.zeros(F), info
    pplan = _preview_plan(plan)
    scale = float(preview_width) / plan.out_w
    yv = np.nanmean(np.asarray(ye, dtype=np.float64), axis=1) if np.ndim(ye) == 2 else np.asarray(ye)
    ok = np.flatnonzero(np.isfinite(yv) & np.asarray(dense['measured'], bool))
    H = float(plan.src_h)
    xc = (plan.out_w - 1) / 2.0
    for k in ok:
        y_o = (yv[k] + 0.5) / scale - 0.5
        S, v = source_points(pplan, int(k), np.array([[xc, y_o]]))
        if bool(v[0]) and np.isfinite(S[0, 1]):
            tau[k] = readout_s * ((S[0, 1] + 0.5) / H - 0.5)
    good = np.isfinite(tau)
    info['n'] = int(good.sum())
    if not good.any():
        return np.zeros(F), info
    from .closedloop import _running_nanmedian
    tm = _running_nanmedian(tau, max(1, int(smooth_half)))
    tm = np.where(np.isfinite(tm), tm, np.nan)
    if not np.isfinite(tm).all():
        idx = np.arange(P)
        f = np.isfinite(tm)
        tm = np.interp(idx, idx[f], tm[f])
    lim = 0.5 * readout_s
    tm = np.clip(tm, -lim, lim)
    tf = np.r_[tm[:1], 0.5 * (tm[:-1] + tm[1:]), tm[-1:]]
    info.update(mean_ms=float(np.mean(tf) * 1e3), std_ms=float(np.std(tf) * 1e3),
                p5_ms=float(np.percentile(tf, 5) * 1e3), p95_ms=float(np.percentile(tf, 95) * 1e3))
    return tf, info


def delta_dense(dense: dict, fs: float, knots_yn, preview_h: int, conf_lo: float = 0.3, conf_min: float = 0.6,
                xover_hz: float = 1.0, support_lo: Optional[float] = None, support_hi: float = 0.7) -> dict:
    """Dense measurement whose per-pair errors come from the three-frame DELTA measurement (residual.delta_flow):
    per row knot j, rel_j = integral of the deltas (closedloop.weighted_integrate, pair-confidence weights) with its
    < 1 Hz part replaced by the single-pair error (the judge's reconstruct_velocity idea; the fold high-passes at
    1 Hz anyway). Returns a copy with err = the centre knot, band_err / band_y = all knots (for the per-row-band
    fold) and y_eff = the centre knot's row. Pairs without a delta keep the single-pair value."""
    from .closedloop import weighted_integrate, pair_weights
    D = dense.get('delta_knots')
    if D is None:
        return dense
    P, nk, _ = D.shape
    single = np.where(np.isfinite(dense['err']), dense['err'], 0.0)
    ok = np.isfinite(D).all(axis=(1, 2)) & np.asarray(dense['measured'], bool)
    conf = np.asarray(dense['conf'], np.float64)
    if support_lo is not None and dense.get('delta_support') is not None:
        # the delta measurement cancels constant-velocity parallax: trust it by its own fit support, where the
        # single-pair confidence (inlier fraction / flow-vs-direct agreement, both parallax-sensitive) is low
        ramp = np.clip((np.nan_to_num(dense['delta_support']) - support_lo) / max(support_hi - support_lo, 1e-6), 0, 1)
        conf = np.where(ok, np.maximum(conf, conf_lo + (conf_min - conf_lo) * ramp), conf)
    wpair = pair_weights(conf, conf_lo, conf_min)
    # increments D[k] = rel[k] - rel[k-1] (k >= 1)
    wi = np.where(ok[1:] & ok[:-1], np.minimum(wpair[1:], wpair[:-1]), 0.0)
    out = dict(dense)
    lp = butter(4, float(xover_hz), btype='lowpass', fs=fs, output='sos')
    rel = np.empty((P, nk, 3))
    for j in range(nk):
        inc = np.where(ok[1:, None], D[1:, j], 0.0)
        r = weighted_integrate(inc, wi, 0.01, fs=fs, anchor_s=0.3) if P > 8 else single.copy()
        pad = min(P - 1, int(3 * fs))
        corr = sosfiltfilt(lp, single - r, axis=0, padtype='odd', padlen=pad) if P > 16 else single - r
        rel[:, j] = r + corr
    use = ok | np.r_[ok[1:], False]
    rel = np.where(use[:, None, None], rel, single[:, None, :])
    rel = np.where(np.asarray(dense['measured'], bool)[:, None, None], rel, np.nan)
    c = nk // 2
    yk = (np.asarray(knots_yn, np.float64) + 0.5) * preview_h - 0.5
    out['err'] = rel[:, c].copy()
    out['band_err'] = rel
    out['band_y'] = np.broadcast_to(yk, (P, nk)).copy()
    out['y_eff'] = np.broadcast_to(yk[c], (P, 1)).copy()
    out['delta_frac'] = float(ok.mean())
    out['conf'] = conf
    if dense.get('delta_support') is not None:
        sp = np.asarray(dense['delta_support'])[ok]
        out['delta_support_pct'] = [float(x) for x in np.percentile(sp, [10, 50, 90])] if len(sp) else []
    return out


class BandCorrection(ResidualCorrection):
    """Correction with several knots per record (one per row band, at the band's row time); frame_idx maps every
    knot to its record so per-record factors (local acceptance, jump guard) apply to all of a record's knots."""

    def __init__(self, t_knots, rotvec, frame_idx, diagnostics=None):
        super().__init__(t_knots, rotvec, diagnostics)
        self.frame_idx = np.asarray(frame_idx, dtype=np.int64)

    def scaled(self, m):
        m = np.asarray(m, dtype=np.float64)
        return BandCorrection(self.t_knots, self.rotvec_knots * m[self.frame_idx][:, None], self.frame_idx,
                              self.diagnostics)


def _fold_bands(tel, plan, dense: dict, q_cam_fn, frames, fs, prm, f1920: float, weights: np.ndarray,
                pred_px, readout_s: float, log=None):
    """Per-row-band fold (engine v8): the frame fold (time-aligned) plus one fold per band of preview rows, each
    placed at its band's source-row time; knot values = frame correction + band_strength x (band - frame)."""
    t_m, info_m = measurement_time_offsets(plan, dense, readout_s, prm.preview_width)
    corr_m = _fold(tel, plan, dense, q_cam_fn, frames, fs, prm, f1920, weights, pred_px, t_offset=t_m)
    be = dense.get('band_err')
    by = dense.get('band_y')
    if be is None or corr_m.diagnostics.get('identity'):
        return corr_m, dict(frame=info_m, bands=0)
    F = len(frames)
    ft = tel.frame_t[frames]
    nb = be.shape[1]
    T, V, I = [], [], []
    binfo = []
    s_ = float(prm.band_strength)
    for b in range(nb):
        db = dict(dense, err=be[:, b], y_eff=by[:, b:b + 1])
        okb = np.isfinite(be[:, b]).all(1)
        msd = np.asarray(dense['measured'], bool)
        if not msd.any() or okb[msd].mean() < 0.5:
            binfo.append(dict(band=b, skipped=True, frac=float(okb[msd].mean()) if msd.any() else 0.0))
            continue
        wb = np.where(okb, weights, 0.0)
        t_b, ib = measurement_time_offsets(plan, db, readout_s, prm.preview_width)
        cb = _fold(tel, plan, db, q_cam_fn, frames, fs, prm, f1920, wb, pred_px, t_offset=t_b)
        tb = ft + t_b
        vm = corr_m.rotvec(tb)
        vb = vm if cb.diagnostics.get('identity') else cb.rotvec_knots
        T.append(tb)
        V.append(vm + s_ * (vb - vm))
        I.append(np.arange(F))
        binfo.append(dict(band=b, mean_ms=ib.get('mean_ms'), dev_rms_deg=float(np.rad2deg(np.sqrt(np.mean(np.sum((vb - vm) ** 2, 1)))))))
    if not T:
        return corr_m, dict(frame=info_m, bands=binfo)
    T = np.concatenate(T)
    V = np.concatenate(V)
    I = np.concatenate(I)
    o = np.lexsort((T, I))
    T, V, I = T[o], V[o], I[o]
    keep = np.r_[True, np.diff(T) > 2e-4]
    T, V, I = T[keep], V[keep], I[keep]
    if np.any(np.diff(T) <= 0):                      # pathological ordering: fall back to the frame fold
        return corr_m, dict(frame=info_m, bands=binfo, fallback=True)
    return BandCorrection(T, V, I, corr_m.diagnostics), dict(frame=info_m, bands=binfo)


def _fold(tel, plan, dense: dict, q_cam_fn, frames, fs, prm, f1920: float, weights: np.ndarray,
          pred_px: Optional[np.ndarray] = None, t_offset: Optional[np.ndarray] = None):
    """Robust fold of a dense measurement (closedloop.fold_residuals) with explicit pair weights.
    t_offset (F,) s: knot time offsets of the measurement (measurement_time_offsets; None = centre-row time)."""
    F = len(frames)
    rel = np.where(np.isfinite(dense['err']), dense['err'], 0.0)
    w = np.asarray(weights, dtype=np.float64).copy()
    # parallax-dominated pairs bias a rotation-only fit (the fold would inject the bias as real jitter)
    if prm.parallax_gate > 0 and 'parallax_px' in dense:
        par = dense['parallax_px']
        med = np.nanmedian(par)
        w[np.isfinite(par) & (par > prm.parallax_gate * med)] = 0.0
    if prm.agree_gate_px > 0 and 'agree_px' in dense:
        ag = np.nan_to_num(dense['agree_px'])
        w[ag > prm.agree_gate_px] = 0.0
    # never integrate across a shot boundary
    for a, b in (tel.segments or []):
        if 0 < a < F:
            w[a - 1] = 0.0
    ft = tel.frame_t[frames]
    v2c = qmul(qconj(q_cam_fn(ft)), plan.virt_q)
    tk = ft if t_offset is None else ft + np.asarray(t_offset, dtype=np.float64)
    return fold_residuals(tk, rel, dense['conf'], fs=fs, hp_hz=prm.hp_hz, clamp_deg=prm.clamp_deg,
                          virt_to_cam_q=v2c, conf_min=prm.conf_min, conf_lo=prm.conf_lo, hp_order=prm.hp_order,
                          lam=prm.wi_lambda, weights=w, support_lo=max(0.0, prm.support_min - 0.1),
                          support_hi=prm.support_min + 0.1, px_per_rad=f1920,
                          roll_px_per_rad=R_ROLL_1920, outlier_k=prm.outlier_k or None,
                          outlier_floor_px=prm.outlier_floor_px, pred_px=pred_px, pred_gain=prm.pred_gain,
                          jump_px=prm.jump_px or None, jump_support=prm.jump_support, anchor_s=prm.anchor_s)


def _weighted_integrate(rel: np.ndarray, w: np.ndarray, lam: float = 0.01) -> np.ndarray:
    """M1 name, kept for scripts: plain weighted integration (closedloop.weighted_integrate, no anchoring)."""
    from .closedloop import weighted_integrate
    return weighted_integrate(rel, w, lam, anchor_s=None)


def _runs(mask: np.ndarray):
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# ============================================================================================ crop matching


def _orig_gray(video: str, frames: np.ndarray, width: int = 960) -> np.ndarray:
    from .video import read_gray_frames
    return read_gray_frames(video, np.asarray(frames), width=width)


def measure_crop_area(plan: Plan, video: str, records: np.ndarray, orig_frames: np.ndarray,
                      width: int = 960, cache: Optional[LumaCache] = None) -> dict:
    """eval.jitter_metrics-style visible-area fraction (SIFT homography original->stabilised, output rectangle
    back-projected and clipped to the original) of `plan` at the given plan records, from 960 previews."""
    sys.path.insert(0, ROOT) if ROOT not in sys.path else None
    from eval.jitter_metrics import crop_distortion_from_H, match_homography
    from .render_ref import render_frames
    if cache is not None:
        prev = {k: img for k, img, _ in _render_cached(plan, cache, records)}
    else:
        prev = {k: img for k, img in render_frames(plan, video, records, out_scale=width / plan.out_w)}
    areas = []
    for i, k in enumerate(np.asarray(records)):
        o = orig_frames[i]
        s = prev.get(int(k))
        if s is None:
            continue
        Hm, n, err = match_homography(o, s)
        if Hm is None:
            continue
        _, a, _ = crop_distortion_from_H(Hm, o.shape[0] / o.shape[1], s.shape[0] / s.shape[1])
        areas.append(a)
    areas = np.asarray(areas)
    return dict(area_mean=float(areas.mean()) if len(areas) else float('nan'),
                area_min=float(areas.min()) if len(areas) else float('nan'), n=int(len(areas)))


def gyroflow_crop_area(gf_render: str, orig: str, start: float, dur: Optional[float], step: int = 6) -> float:
    """Visible-area fraction of a Gyroflow render measured exactly like eval (--ref original)."""
    sys.path.insert(0, ROOT) if ROOT not in sys.path else None
    from eval import jitter_metrics as jm
    r = jm.reference_metrics(gf_render, orig, start, dur, start, 960, step)
    return float(r['visible_area_frac_mean'])


def _border_points(ow: int, oh: int, n: int = 41) -> np.ndarray:
    t = np.linspace(0, 1, n)
    return np.concatenate([np.c_[t * (ow - 1), 0 * t], np.c_[(ow - 1) + 0 * t, t * (oh - 1)],
                           np.c_[(1 - t) * (ow - 1), (oh - 1) + 0 * t], np.c_[0 * t, (1 - t) * (oh - 1)]])


def _footprint_from_rays(plan: Plan, k: int, rv: np.ndarray) -> float:
    """Fraction of the source image covered by the polygon of VIRTUAL rays rv (N,3) of plan frame k (row-timed
    mapping, fixed-point source row, 3 iterations; rasterised at 1/4 res and clipped to the source) — the
    verifier's exact method (work/verify/metric/fov2.py)."""
    import cv2
    mats = plan.row_mats[k].astype(np.float64)
    nr = mats.shape[0]
    y = np.full(len(rv), (plan.src_h - 1) / 2)
    uv = None
    for _ in range(3):
        g = np.clip(y * (nr - 1) / (plan.src_h - 1), 0, nr - 1)
        j0 = np.minimum(np.floor(g).astype(int), nr - 2)
        a = (g - j0)[:, None, None]
        Mi = mats[j0] * (1 - a) + mats[j0 + 1] * a
        rc = np.einsum('nij,nj->ni', Mi, rv)
        uv = plan.lens.project(rc)
        y = uv[:, 1]
    m = np.zeros((plan.src_h // 4, plan.src_w // 4), np.uint8)
    cv2.fillPoly(m, [np.round(uv.astype(np.float32) / 4).astype(np.int32)], 1)
    return float(m.mean())


def plan_footprint(plan: Plan, records: np.ndarray, n: int = 41) -> np.ndarray:
    """Exact source footprint (fraction of the source area the output uses) of plan records."""
    ow, oh = plan.out_w, plan.out_h
    e = _border_points(ow, oh, n)
    cx, cy = (ow - 1) / 2, (oh - 1) / 2
    out = []
    for k in np.asarray(records, dtype=np.int64):
        fx = float(plan.out_fx[k])
        rv = np.c_[(e[:, 0] - cx) / fx, (e[:, 1] - cy) / fx, np.ones(len(e))]
        out.append(_footprint_from_rays(plan, int(k), rv))
    return np.asarray(out)


def _decompose_gf(Hm: np.ndarray, fs: float, asp: float):
    """H(GF -> SP) in centred width-normalised coords = Ks R Kg^-1: solve the GF focal fg (width-normalised)
    and R given the SP focal fs (fov2.decompose)."""
    from scipy.optimize import least_squares
    T = np.array([[1, 0, -0.5], [0, 1, -asp / 2], [0, 0, 1.0]])
    Hc = T @ Hm @ np.linalg.inv(T)

    def mk(p):
        fg = math.exp(p[0])
        M = np.diag([1 / fs, 1 / fs, 1]) @ Hc @ np.diag([fg, fg, 1])
        return M / np.cbrt(np.linalg.det(M))

    def res(p):
        M = mk(p)
        return (M.T @ M - np.eye(3)).ravel()[[0, 1, 2, 4, 5, 8]]
    best = None
    for g in (0.7, 0.85, 1.0, 1.15, 1.3):
        r = least_squares(res, [math.log(fs * g)])
        if best is None or r.cost < best.cost:
            best = r
    M = mk(best.x)
    U, _, Vt = np.linalg.svd(M)
    return math.exp(best.x[0]), U @ Vt, float(np.sqrt(best.cost * 2 / 6))


def _gf_keyframes(gf_render: str, w: int, h: int):
    """(pts (N,), gray u8 (N,h,w)) of the key frames of a render (fast: -skip_frame nokey)."""
    import re
    cmd = ['ffmpeg', '-hide_banner', '-nostdin', '-loglevel', 'info', '-skip_frame', 'nokey', '-hwaccel',
           'videotoolbox', '-i', gf_render, '-an', '-vf', f'extractplanes=y,scale={w}:{h}:flags=area,showinfo',
           '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1']
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg keyframe decode failed: {p.stderr[-800:]!r}')
    fr = np.frombuffer(p.stdout, np.uint8)
    n = len(fr) // (w * h)
    pts = [float(m.group(1).decode()) for m in re.finditer(rb'pts_time:\s*(\S+)', p.stderr)]
    pts = np.asarray(pts[:n], dtype=np.float64)
    return pts, fr[:n * w * h].reshape(n, h, w)


def gyroflow_footprint(gf_render: str, plan: Plan, cache, frame_pts: np.ndarray,
                       cache_json: Optional[str] = None, cancel: Optional[CancelFn] = None) -> dict:
    """Whole-clip mean source footprint of a Gyroflow render: at every key frame of the render, SIFT-match it
    to a Stillpoint preview of `plan` (same source frame), decompose H = Ks R Kg^-1 (Gyroflow's focal and
    rotation relative to the preview), and map Gyroflow's output border through the plan's row-timed mapping
    to the source (verifier's fov2.py method, whole clip instead of a window). Cached in cache_json."""
    import cv2
    key = dict(path=os.path.abspath(gf_render), size=os.path.getsize(gf_render),
               mtime=os.path.getmtime(gf_render))
    if cache_json and os.path.exists(cache_json):
        try:
            d = json.load(open(cache_json))
            if d.get('key') == key:
                return d
        except Exception:
            pass
    W, H = cache.w, cache.h
    asp = H / W
    pts, gfr = _gf_keyframes(gf_render, W, H)
    ks = np.array([int(np.argmin(np.abs(frame_pts - t))) for t in pts])
    okk = np.abs(frame_pts[ks] - pts) < 0.25 / 59.94 * 2
    sift = cv2.SIFT_create()
    if hasattr(cache, 'frames'):          # a bounded FrameStream (analyze) ...
        prev = {k: img for k, img, _ in _render_stream(plan, cache, np.unique(ks[okk]), cancel=cancel)}
    else:                                 # ... or a random-access cache (.get)
        prev = {k: img for k, img, _ in _render_cached(plan, cache, np.unique(ks[okk]))}
    rows = []
    ow, oh = plan.out_w, plan.out_h
    e = _border_points(ow, oh)
    cx, cy = (ow - 1) / 2, (oh - 1) / 2
    for i in np.flatnonzero(okk):
        k = int(ks[i])
        a, b = prev[k], gfr[i]
        k1, d1 = sift.detectAndCompute(b, None)
        k2, d2 = sift.detectAndCompute(a, None)
        if d1 is None or d2 is None or len(k1) < 30 or len(k2) < 30:
            continue
        good = [m for m, nn in (x for x in cv2.BFMatcher().knnMatch(d1, d2, k=2) if len(x) == 2)
                if m.distance < 0.75 * nn.distance]
        if len(good) < 30:
            continue
        p1 = np.float32([k1[m.queryIdx].pt for m in good]) / W
        p2 = np.float32([k2[m.trainIdx].pt for m in good]) / W
        Hm, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0 / 960, maxIters=5000)
        if Hm is None or inl.sum() < 30:
            continue
        inl = inl.ravel().astype(bool)
        pr = cv2.perspectiveTransform(p1[inl].reshape(-1, 1, 2), Hm).reshape(-1, 2)
        herr = float(np.median(np.linalg.norm(pr - p2[inl], axis=1)) * 960)
        fs_ = float(plan.out_fx[k]) / ow
        fg, R, orth = _decompose_gf(Hm, fs_, asp)
        if herr >= 0.6 or orth >= 0.02:
            continue
        f = fg * ow
        rg = np.c_[(e[:, 0] - cx) / f, (e[:, 1] - cy) / f, np.ones(len(e))]
        rv = rg @ R.T
        rv = rv / rv[:, 2:3]
        rows.append(dict(k=k, t=float(pts[i]), fg=fg, herr=herr, orth=orth,
                         gf=_footprint_from_rays(plan, k, rv)))
    if not rows:
        raise RuntimeError('Gyroflow footprint: no usable key frame matches')
    gf = np.array([r['gf'] for r in rows])
    d = dict(key=key, n=len(rows), n_keyframes=int(len(pts)), mean=float(gf.mean()), median=float(np.median(gf)),
             min=float(gf.min()), max=float(gf.max()),
             fg_1920_median=float(np.median([r['fg'] for r in rows]) * 1920), rows=rows)
    if cache_json:
        os.makedirs(os.path.dirname(cache_json), exist_ok=True)
        with open(cache_json, 'w') as fh:
            json.dump(d, fh, indent=1, default=float)
    return d


# ============================================================================================ resources

# Per-process memory model (peak RSS, bytes), measured on the M4 Pro with DJI_0034 (O3, 4K H.264, 960x540 analysis)
# and DJI_20260927091931_0012 / DJI_20260927104004_0013 (OA4, 3840x2880 HEVC 10-bit, 960x720 analysis), 2026-09-28.
# Most of a worker's (and much of this process's) RSS is macOS malloc's cache of FREED blocks (MALLOC_LARGE/SMALL
# 'empty' regions: ~320 of a worker's ~400 MB footprint; malloc_zone_pressure_relief releases none of it;
# MallocLargeCache=0 halves it but costs 12-20 % measurement speed), so the model uses measured peaks.
# Worker count is cheap to lower: on DJI_0034 (15-s window, 1 fold) the measurement passes ran at 33-37 pairs/s with
# 4 workers, 36-39 with 5 and 34-40 with 6 (the single feeding process -- decode, GPU previews, pickling -- is the
# bottleneck; pool utilisation falls from 0.85 to 0.7), so the budget costs <~5 % speed vs the old 9 workers.
MEM_MODEL = dict(
    main_base=0.80e9,                 # python + numpy/scipy/cv2 + torch MPS + Metal library + telemetry (0.41 GB
                                      # idle) + malloc-retained scratch (measured 0.9-1.3 GB in the passes)
    main_per_frame=4e3,               # whole-clip arrays alive during the passes (plans, dense residuals, ...)
    decoder_base=0.07e9,              # one decoder process (PyAV + VideoToolbox, one FFmpeg thread) ...
    decoder_src_frames=9.0,           # ... + this many decoded source frames (4K H.264: 0.18-0.21 GB, 4:3 HEVC
                                      #     10-bit: 0.30-0.37 GB)
    decoder_src_frames_mt=38.0,       # FFmpeg frame threading (STILLPOINT_DECODER_THREADS=0): 0.54 / 1.32 GB
    worker_base=0.10e9,               # measurement worker: interpreter, cv2, numpy ...
    worker_frames_measure=480.0,      # ... + this many analysis frames while measuring, large-block cache off
                                      #     (worker_malloc_env default): 0.21-0.34 GB at 960x540
    worker_frames_measure_cached=1650.0,  # ... with the system malloc: 0.38-0.94 GB (the freed-block cache grows
                                      #     until memory pressure; measure then quality in the same workers)
    worker_frames_quality=280.0,      # ... while running the quality estimator (3-s window mmap + KLT: <= 0.29 GB)
    inflight_frames=57,               # analysis frames this process holds per in-flight measurement chunk
    quality_main_frames=360,          # quality pass: one open window (2 x 3 s) of memmapped previews in this process
)


def available_memory() -> Optional[int]:
    """Bytes the system could give us now (free + inactive + speculative + purgeable pages; macOS vm_stat).
    None when unknown."""
    try:
        out = subprocess.run(['vm_stat'], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return None
    import re
    m = re.search(r'page size of (\d+) bytes', out)
    if not m:
        return None
    ps = int(m.group(1))
    tot = 0
    for key in ('Pages free', 'Pages inactive', 'Pages speculative', 'Pages purgeable'):
        mm = re.search(key + r':\s+(\d+)', out)
        if mm:
            tot += int(mm.group(1))
    return tot * ps if tot else None


def _decoder_threads() -> int:
    try:
        return int(os.environ.get('STILLPOINT_DECODER_THREADS', '1') or 1)
    except ValueError:
        return 1


def plan_resources(prm: 'AnalyzeParams', src_w: int, src_h: int, bit_depth: int, an_w: int, an_h: int,
                   n_frames: int, stage: str = 'measure', avail_bytes: Optional[int] = None,
                   main_rss: Optional[int] = None, max_workers: Optional[int] = None) -> dict:
    """Decoder lanes, reorder-buffer capacity and measurement-worker count so that the whole process group stays
    within prm.mem_budget_gb (and within what the system has available: avail_bytes + this process's main_rss).
    stage: the heaviest pool user of this analysis ('measure' = closed-loop passes, 'quality' = the quality
    estimator only, e.g. OA4 clips with the loop off, 'none'). processes (if > 0) is an upper bound on the
    worker count; max_workers defaults to residual.default_processes(). Pure; returns a dict (also reported)."""
    M = MEM_MODEL
    fb = float(an_w * an_h)                                           # analysis frame bytes (uint8 luma)
    src_fb = float(src_w * src_h) * 1.5 * (2.0 if bit_depth > 8 else 1.0)
    lanes_auto = not (prm.decode_lanes and prm.decode_lanes > 0)
    lanes = 2 if lanes_auto else int(prm.decode_lanes)
    block = max(8, int(prm.decode_block))
    kdec = M['decoder_src_frames'] if _decoder_threads() == 1 else M['decoder_src_frames_mt']
    if max_workers is None:
        from .residual import default_processes
        max_workers = default_processes()
    if stage == 'measure' and prm.max_workers_measure and prm.max_workers_measure > 0:
        max_workers = min(int(max_workers), int(prm.max_workers_measure))
    want = int(prm.processes) if (prm.processes is not None and prm.processes > 0) else int(max_workers)
    if prm.processes == 0 or stage == 'none':
        want = 0
    budget = float(prm.mem_budget_gb or 0.0) * 1e9
    eff = budget
    if budget > 0 and avail_bytes:
        eff = min(budget, max(2.0e9, 0.9 * float(avail_bytes) + float(main_rss or 0)))
    lc_off = str((prm.worker_malloc_env or {}).get('MallocLargeCache', '')).strip() == '0'
    w_meas = M['worker_base'] + fb * M['worker_frames_measure' if lc_off else 'worker_frames_measure_cached']
    w_qual = M['worker_base'] + fb * M['worker_frames_quality']
    infl = M['inflight_frames'] * fb

    def fit(lanes_):
        """-> capacity, (main, per-worker) of the heaviest stage, decoders, workers that fit. The pool is created
        once and serves the measurement passes (if any) and then the quality pass: both must fit."""
        cap_ = int(prm.frame_buffer_frames) if prm.frame_buffer_frames and prm.frame_buffer_frames > 0 else \
            min(lanes_ * block + 64, block + 96)
        base_ = M['main_base'] + M['main_per_frame'] * n_frames + cap_ * fb
        dec_ = lanes_ * (M['decoder_base'] + kdec * src_fb)
        stages = []
        if stage == 'measure':                  # previews prefetched + in-flight chunks held by this process
            stages.append((base_ + 2 * max(2, prm.prefetch_depth) * fb + infl, w_meas + infl))
        if stage in ('measure', 'quality') and prm.quality:
            stages.append((base_ + M['quality_main_frames'] * fb, w_qual))
        if not stages:
            stages.append((base_, 0.0))
        n_fit = want
        if eff > 0:
            n_fit = min(int(math.floor((eff - m_ - dec_) / w_)) if w_ > 0 else want for m_, w_ in stages)
        return cap_, stages, dec_, n_fit

    cap, stages, dec, n_fit = fit(lanes)
    if lanes_auto and want > 0 and eff > 0 and n_fit < min(want, 4) and lanes > 1:
        lanes = 1                                                     # tight budget: one decoder lane
        cap, stages, dec, n_fit = fit(lanes)
    n = want if (eff <= 0 or want == 0) else max(1, min(want, n_fit))
    main, worker_ = max(stages, key=lambda s: s[0] + dec + n * s[1])
    total = main + dec + n * worker_
    worker, infl = worker_, 0.0
    return dict(stage=stage, budget_gb=budget / 1e9, effective_budget_gb=eff / 1e9,
                available_gb=(avail_bytes / 1e9 if avail_bytes else None), lanes=lanes, block=block, capacity=cap,
                prefetch=max(2, int(prm.prefetch_depth)), processes=int(n), cpu_workers=int(want),
                limited_by_memory=bool(eff > 0 and n < want),
                est_gb=dict(main=main / 1e9, decoders=dec / 1e9, per_worker=(worker + infl) / 1e9,
                            workers=n * (worker + infl) / 1e9, total=total / 1e9),
                frame_mb=fb / 1e6, src_frame_mb=src_fb / 1e6, decoder_threads=_decoder_threads())


class _MemWatch:
    """Samples the RSS of this process and all its descendants every `every` s (ps) -> peak total, the stage at
    the peak and the breakdown (report.json['resources']['rss']): catches spikes in the field."""

    def __init__(self, pg: '_Progress', every: float = 1.0):
        self.pg, self.every = pg, every
        self.stop = threading.Event()
        self.peak = dict(total_gb=0.0)
        self.stage_peak: dict = {}
        self.n = 0
        self.th = threading.Thread(target=self._run, daemon=True, name='stillpoint-memwatch')

    def start(self):
        self.th.start()
        return self

    def sample(self) -> Optional[dict]:
        try:
            out = subprocess.run(['ps', '-Ao', 'pid=,ppid=,rss='], capture_output=True, text=True, timeout=5).stdout
        except Exception:
            return None
        rows = {}
        kids: dict = {}
        for ln in out.splitlines():
            p = ln.split()
            if len(p) == 3:
                try:
                    pid, pp, r = int(p[0]), int(p[1]), int(p[2]) * 1024
                except ValueError:
                    continue
                rows[pid] = r
                kids.setdefault(pp, []).append(pid)
        me = os.getpid()
        tot, st, nproc = 0, [me], 0
        while st:
            q = st.pop()
            if q in rows:
                tot += rows[q]
                nproc += 1
            st.extend(kids.get(q, []))
        return dict(total_gb=tot / 1e9, main_gb=rows.get(me, 0) / 1e9, n_proc=nproc)

    def _run(self):
        while not self.stop.wait(self.every):
            s = self.sample()
            if s is None:
                continue
            self.n += 1
            stage = self.pg.last_stage
            if s['total_gb'] > self.peak['total_gb']:
                self.peak = dict(s, stage=stage)
            sp = self.stage_peak.setdefault(stage, 0.0)
            self.stage_peak[stage] = max(sp, round(s['total_gb'], 3))

    def close(self) -> dict:
        self.stop.set()
        self.th.join(3.0)
        return dict(peak_total_gb=round(self.peak['total_gb'], 3), peak_stage=self.peak.get('stage'),
                    peak_main_gb=round(self.peak.get('main_gb', 0.0), 3), peak_n_proc=self.peak.get('n_proc'),
                    stage_peak_gb=self.stage_peak, samples=self.n, interval_s=self.every)


class _env:
    """Temporarily set environment variables (inherited by processes spawned inside the block)."""

    def __init__(self, env: Optional[dict]):
        self.env = dict(env or {})
        self.old: dict = {}

    def __enter__(self):
        for k, v in self.env.items():
            self.old[k] = os.environ.get(k)
            os.environ[k] = str(v)
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def _trim():
    """Collect garbage between stages (plans / dense arrays referenced from cycles)."""
    import gc
    gc.collect()


def loop_off_camera(tel: Telemetry, prm: 'AnalyzeParams') -> bool:
    """True when this clip's closed loop is capped at prm.loop_iters_oa4 folds: a high-rate in-camera attitude from
    one of prm.loop_off_cameras (Osmo Action 4, O4 Pro), where the vision fold chased parallax / its own noise, and
    the cap actually lowers the requested fold count."""
    cams = tuple(prm.loop_off_cameras or ())
    return bool(tel.has_highrate and any(c and c in str(tel.camera) for c in cams)
                and prm.loop_iters_oa4 >= 0 and prm.closed_loop_iters > prm.loop_iters_oa4)


def _qfn(tel: Telemetry, tm: TimeModel, correction=None):
    """camera_orientation_fn that remembers how it was built (the path-solver child rebuilds it from the recipe)."""
    f = camera_orientation_fn(tel, tm, correction=correction)
    f.recipe = (tm, correction)
    return f


def _path_child(conn, parent_pid):
    """Path-solver process: receive (tel, tm, frames, out_w, out_h), then serve (correction, SmoothParams) requests
    with optimize_path results. (The inputs come over the pipe, not as Process args: multiprocessing writes the
    args into the child's bootstrap pipe while it still holds the read end, so a child that died during start-up
    would block the parent's start() forever on a 40 MB telemetry pickle.)"""
    try:
        from .residual import _parent_watchdog
        _parent_watchdog(parent_pid)
    except Exception:
        pass
    try:
        tel, tm, frames, out_w, out_h = conn.recv()
    except (EOFError, OSError):
        return
    from .smooth import optimize_path
    while True:
        try:
            req = conn.recv()
        except (EOFError, OSError):
            break
        if req is None:
            break
        correction, sp = req
        try:
            q = camera_orientation_fn(tel, tm, correction=correction)
            sp.cancel = None
            sp.tick = lambda f: conn.send(('tick', float(f)))
            v, fx, info = optimize_path(tel, q, frames, out_w, out_h, sp, tm=tm, return_info=True)
            conn.send(('ok', v, fx, info))
        except (BrokenPipeError, EOFError, OSError):
            break
        except BaseException as e:  # noqa: BLE001
            import traceback
            try:
                conn.send(('err', f'{e!r}\n{traceback.format_exc()[-2000:]}'))
            except Exception:
                break


class _SolverDied(RuntimeError):
    pass


class _PathSolver:
    """optimize_path in a short-lived child process. A 30k-frame solve peaks at ~1.5-2.4 GB and macOS malloc keeps
    ~1.3 GB of the freed pages resident in the process that ran it (MALLOC_LARGE/SMALL 'empty' regions,
    malloc_zone_pressure_relief releases none) -- in a child they go back to the system when it exits.
    The child's result is identical (same code, same inputs). cancel: the caller's check() raises; the child is
    killed by close()."""

    def __init__(self, tel: Telemetry, tm: TimeModel, frames: np.ndarray, out_w: int, out_h: int):
        import multiprocessing as mp
        from .residual import _hide_main_file
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe(duplex=True)
        with _hide_main_file():
            self.proc = ctx.Process(target=_path_child, daemon=True, name='stillpoint-path',
                                    args=(child, os.getpid()))
            self.proc.start()
        child.close()
        self.n_solves = 0
        try:                             # the socket's peer is closed if the child died: this raises, never blocks
            self.conn.send((replace(tel, extra={}), tm, np.asarray(frames), int(out_w), int(out_h)))
        except (BrokenPipeError, EOFError, OSError) as e:
            self.close()
            raise _SolverDied(f'path solver did not start: {e!r}') from e

    def solve(self, correction, sp, check: Callable[[], None]):
        import copy
        tick = sp.tick
        sp2 = copy.copy(sp)
        sp2.tick = None
        sp2.cancel = None
        try:
            self.conn.send((correction, sp2))
        except (BrokenPipeError, EOFError, OSError) as e:
            raise _SolverDied(f'path solver pipe closed: {e!r}') from e
        while True:
            check()
            try:
                ready = self.conn.poll(0.2)
            except (EOFError, OSError) as e:
                raise _SolverDied(f'path solver pipe closed: {e!r}') from e
            if not ready:
                if not self.proc.is_alive():
                    raise _SolverDied(f'path solver exited (code {self.proc.exitcode})')
                continue
            try:
                msg = self.conn.recv()
            except (EOFError, OSError) as e:
                raise _SolverDied(f'path solver died: {e!r} (exit code {self.proc.exitcode})') from e
            if msg[0] == 'tick':
                if tick is not None:
                    tick(msg[1])
            elif msg[0] == 'ok':
                self.n_solves += 1
                return msg[1], msg[2], msg[3]
            else:
                raise RuntimeError('path solver: ' + str(msg[1]))

    def pid(self) -> Optional[int]:
        return self.proc.pid

    def close(self):
        try:
            self.conn.send(None)
        except Exception:
            pass
        try:
            self.proc.join(2.0)
        except Exception:
            pass
        if self.proc.is_alive():
            try:
                self.proc.kill()
                self.proc.join(2.0)
            except Exception:
                pass
        try:
            self.conn.close()
        except Exception:
            pass


# ============================================================================================ analyze


def _smooth_params(prm: AnalyzeParams, fx0: float, tm: TimeModel, tel: Telemetry, pg=None, stage: str = 'path',
                   lo: float = 0.0, hi: float = 1.0, crop_extend: Optional[np.ndarray] = None):
    from .smooth import SmoothParams
    sp = SmoothParams(smoothness=prm.smoothness, min_out_fx=fx0, max_out_fx=fx0 * prm.max_zoom,
                      allow_zoom=prm.allow_zoom)
    if prm.horizon_lock:
        sp.horizon_lock = float(prm.horizon_lock)
        sp.roll_limit_deg = float(prm.roll_limit_deg or 0.0)
    if prm.smooth_window is not None and prm.smooth_window >= 0:
        sp.window = int(prm.smooth_window)
    if crop_extend is not None:                           # fill: the border may leave the source (overscan)
        sp.crop_extend = crop_extend
    if prm.blur_smooth_w and prm.blur_smooth_w > 0:
        sp.w_blur = float(prm.blur_smooth_w)
    for k, v in (prm.smooth_overrides or {}).items():
        setattr(sp, k, v)
    if pg is not None:
        sp.cancel = pg.cancel_fn
        sp.tick = lambda f, _s=stage, _lo=lo, _hi=hi: pg(_s, _lo + (_hi - _lo) * f, 'solving the camera path')
    return sp


def _gf_footprint_cached(fov_match: str, n_frames: Optional[int] = None) -> Optional[tuple]:
    """Whole-clip Gyroflow footprint measured by eval (work/baseline/<clip>_wholeclip_gf_footprint.json) for a
    Gyroflow render named <clip>_stabilized.* (or the original <clip>.MP4) -> (mean, path) or None.
    With n_frames (auto lookup by the ORIGINAL's name: DJI numbers repeat across cards) the measurement must
    have sampled exactly this clip length (n == ceil(n_frames / step_frames)), else it is ignored."""
    from .workspace import work_root
    b = os.path.basename(fov_match)
    clip = b.split('_stabilized')[0] if '_stabilized' in b else os.path.splitext(b)[0]
    for d in (os.path.join(ROOT, 'work', 'baseline'), os.path.join(work_root(create=False), 'baseline')):
        p = os.path.join(d, f'{clip}_wholeclip_gf_footprint.json')
        if os.path.exists(p):
            try:
                js = json.load(open(p))
                if n_frames is not None:
                    step = int(js.get('step_frames') or 0)
                    if step <= 0 or int(js.get('n_sampled', js.get('n', -1))) != -(-int(n_frames) // step):
                        continue
                return float(js['mean']), p
            except Exception:
                continue
    return None


def check_params(prm: AnalyzeParams) -> None:
    """Reject option combinations the renderer cannot honour yet (engine v5 merge, 2026-09-29): the full-frame fill,
    the mesh residual and the synthetic shutter each have their own sprender kernels, so at most one of them per plan.
    Path-level options (horizon_lock, blur_smooth_w, timecal) combine with anything."""
    on = [n for n, v in (('fill', bool(prm.fill)), ('mesh_residual', bool(prm.mesh_residual)),
                         ('synth_blur', bool(prm.synth_blur) and prm.synth_blur != 'off')) if v]
    if len(on) > 1:
        raise ValueError(f'AnalyzeParams: {" + ".join(on)} cannot be combined yet (separate renderer kernels); '
                         f'pick one')
    if prm.synth_blur not in ('off', 'auto', 'angle', '', None):
        raise ValueError(f"AnalyzeParams.synth_blur must be 'off', 'auto' or 'angle', not {prm.synth_blur!r}")
    if not 0.0 <= float(prm.horizon_lock or 0.0) <= 1.0:
        raise ValueError(f'AnalyzeParams.horizon_lock is a strength 0..1, not {prm.horizon_lock!r}')


def analyze(video: str, out_dir: str, params: Optional[AnalyzeParams] = None,
            progress: Optional[ProgressFn] = None, cancel: Optional[CancelFn] = None) -> dict:
    """Full analysis of one clip. Writes <out_dir>/plan.spplan, report.json, analysis.npz. Returns the report.

    progress(stage, fraction, message): called at least every ~2 s; fraction is the OVERALL analysis progress
        0..1 (monotonic, roughly proportional to time), stage one of telemetry, calibration, crop, path,
        measure0, fold1, measure1, fold2, measure2, final, quality, write, done.
    cancel(): polled at least every ~0.25 s in the long stages; when it returns True, AnalysisCancelled is raised
        (worker processes and decoders are stopped, temporary files removed, nothing is written).

    Resources (ENGINE v3): frames are streamed (no whole-clip cache: temporary disk <= ~1.3 GB during the quality
    pass, ~0 otherwise; memory bounded independent of clip length); temporary files live in a private job dir
    under $STILLPOINT_WORK_DIR (default ~/Library/Application Support/Stillpoint/work), removed on exit, error,
    cancel and SIGTERM; measurement workers die with this process."""
    from .workspace import JobDir, combine_cancel, preflight, sigterm_cancels, work_root
    prm = params or AnalyzeParams()
    check_params(prm)
    if prm.work_dir:
        os.environ['STILLPOINT_WORK_DIR'] = os.path.abspath(os.path.expanduser(prm.work_dir))
    term = threading.Event()
    pg = _Progress(progress, combine_cancel(cancel, term.is_set))
    root = work_root()
    preflight(root, prm.max_temp_bytes, 'analysis')
    os.makedirs(out_dir, exist_ok=True)
    hb_stop = threading.Event()
    hb = threading.Thread(target=pg.heartbeat, args=(hb_stop,), daemon=True, name='stillpoint-progress')
    hb.start()
    try:
        with sigterm_cancels(term), JobDir('analyze', root=root, video=video) as job:
            try:
                return _analyze(video, out_dir, prm, pg, job)
            except InterruptedError as e:
                raise AnalysisCancelled(str(e)) from e
    finally:
        hb_stop.set()
        hb.join(2.0)


class _OffsetStream:
    """A FrameStream seen through a window: local frame k is source frame k + offset (AnalyzeParams.start_frame)."""

    def __init__(self, stream, offset: int):
        self._s, self._off = stream, int(offset)

    def frames(self, records, cancel=None):
        for sk, buf in self._s.frames(np.asarray(records, dtype=np.int64) + self._off, cancel=cancel):
            yield int(sk) - self._off, buf

    def __getattr__(self, name):
        return getattr(self._s, name)


def _analyze(video, out_dir, prm: AnalyzeParams, pg: _Progress, job) -> dict:
    prm = apply_optical(prm)
    from .calib import self_calibrate
    from .framestream import FrameStream
    from .residual import ResidualParams, make_pool, shutdown_pool
    from .smooth import fx_for_crop_area, optimize_path
    from .telemetry import load_telemetry
    from .workspace import cache_dir

    T = {}
    t_all = time.perf_counter()
    pg('telemetry', 0.0, 'reading telemetry')
    t0 = time.perf_counter()
    tel = load_telemetry(video, cache_dir=prm.telemetry_cache or cache_dir())
    T['telemetry_s'] = time.perf_counter() - t0
    gyro_rep = dict(checked=False, status='not_checked', reason='gyro_repair off')
    if prm.gyro_repair and not tel.eis_baked:
        from .gyrohealth import GyroHealthParams, repair_telemetry
        try:
            tel, gyro_rep = repair_telemetry(tel, GyroHealthParams(**(prm.gyro_overrides or {})))
        except Exception as e:  # noqa: BLE001 - never lose an analysis to the health check: keep the attitude
            gyro_rep = dict(checked=False, status='error', error=repr(e)[:300])
        if gyro_rep.get('checked'):
            _log(prm, f'gyro health: {gyro_rep.get("n_bursts", 0)} false bursts'
                      + (', repaired' if gyro_rep.get('repaired') else ''))
    if prm.imu_hf_hz and prm.imu_hf_hz > 0 and prm.imu_hf_gain != 1.0:
        from .plan_build import attenuate_imu_hf
        tel = attenuate_imu_hf(tel, prm.imu_hf_hz, prm.imu_hf_gain)
        _log(prm, f'imu attitude above {prm.imu_hf_hz:g} Hz x{prm.imu_hf_gain:g}')
    if tel.eis_baked:
        raise NotImplementedError(f'{video}: in-camera EIS is baked into the picture; the gyro no longer '
                                  'describes the pixels. Stillpoint needs EIS-off footage.')
    s_ = max(0, int(prm.start_frame or 0))
    if s_ >= tel.n_frames:
        raise ValueError(f'start_frame {s_} >= {tel.n_frames} frames')
    n_ = tel.n_frames - s_
    if prm.max_frames and int(prm.max_frames) > 0:
        n_ = min(n_, int(prm.max_frames))
    if s_ > 0 or n_ < tel.n_frames:                     # diagnostics / windows: frames [s_, s_ + n_)
        e_ = s_ + n_
        ex_ = np.asarray(tel.exposure_s)
        tel = replace(tel, frame_pts=np.asarray(tel.frame_pts)[s_:e_], frame_t=np.asarray(tel.frame_t)[s_:e_],
                      exposure_s=ex_[s_:e_] if ex_.ndim else ex_,
                      segments=[(max(int(a), s_) - s_, min(int(b), e_ - 1) - s_) for a, b in (tel.segments or [])
                                if int(b) >= s_ and int(a) < e_])
    loop_note = None
    if loop_off_camera(tel, prm):
        loop_note = (f'{tel.camera} 1 kHz attitude: closed loop {prm.closed_loop_iters} -> {prm.loop_iters_oa4} folds '
                     '(AnalyzeParams.loop_iters_oa4 / loop_off_cameras)')
        prm = replace(prm, closed_loop_iters=int(prm.loop_iters_oa4),
                      measure_open_loop=bool(prm.measure_open_loop and prm.measure_open_loop_oa4))
        _log(prm, loop_note)
    out_w = int(prm.out_w or tel.width)
    out_h = int(prm.out_h or tel.height)
    fs = float(tel.fps)
    frames = np.arange(tel.n_frames)
    F = tel.n_frames
    _log(prm, f'{os.path.basename(video)}: {tel.camera}, {F} frames, imu {tel.imu_rate:.0f} Hz, '
              f'segments {tel.segments}')
    pg('telemetry', 1.0, f'{F} frames')

    stream = None
    pool = None
    memw = _MemWatch(pg).start() if prm.mem_watch else None
    solver: dict = dict(s=None, ok=True, n=0, s_total=0.0)
    res_prm = ResidualParams(**(prm.residual_overrides or {}))
    if prm.fold_bands and prm.fold_bands > 0 and not prm.fold_delta:
        res_prm = replace(res_prm, n_bands=int(prm.fold_bands))
    if prm.fold_delta:
        res_prm = replace(res_prm, delta_flow=True)
    will_measure = not (prm.closed_loop_iters == 0 and not prm.measure_open_loop)
    pool_stage = 'measure' if (will_measure or prm.mesh_residual) else \
        ('quality' if (prm.quality and F >= 90) else 'none')
    try:
        from .video import gray_size, probe
        vinfo = probe(video)
        an_w, an_h = gray_size(vinfo['width'], vinfo['height'], prm.preview_width)
        try:
            rss_now = int(subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True,
                                         text=True, timeout=3).stdout.strip() or 0) * 1024
        except Exception:
            rss_now = None
        rplan = plan_resources(prm, int(vinfo['width']), int(vinfo['height']), int(vinfo.get('bit_depth') or 8),
                               an_w, an_h, F, stage=pool_stage, avail_bytes=available_memory(), main_rss=rss_now)
        _log(prm, f'resources: {rplan["processes"]} workers (cpu {rplan["cpu_workers"]}), {rplan["lanes"]} decoder '
                  f'lanes, buffer {rplan["capacity"]} frames, est. peak {rplan["est_gb"]["total"]:.2f} GB '
                  f'(budget {rplan["effective_budget_gb"]:.2f} GB)')
        stream = FrameStream(video, prm.preview_width, lanes=rplan['lanes'], block=rplan['block'],
                             capacity=rplan['capacity'], info=vinfo)
        if s_ > 0:
            stream = _OffsetStream(stream, s_)
        T['frame_buffer_mb'] = stream.max_buffer_bytes() / 1e6
        if pool_stage != 'none' and rplan['processes'] > 0:
            try:
                with _env(prm.worker_malloc_env):
                    pool = make_pool(rplan['processes'])
            except Exception as e:  # pragma: no cover - fall back to threads
                _log(prm, f'process pool unavailable ({e!r}); using threads')
                pool = None
        pg.check()

        # ---- calibration
        pg('calibration', 0.0, 'calibration')
        t0 = time.perf_counter()
        if prm.calibrate and tel.has_highrate:
            tm = self_calibrate(tel, video)
            tm_full = tm
            tm = TimeModel(offset_s=tm.offset_s if 'offset_s' in prm.calib_keep else 0.0,
                           skew=tm.skew if 'skew' in prm.calib_keep else 0.0,
                           readout_s=tm.readout_s if 'readout_s' in prm.calib_keep else None,
                           focal_scale=tm.focal_scale if 'focal_scale' in prm.calib_keep else 1.0,
                           extrinsic_rotvec=(np.asarray(tm.extrinsic_rotvec) if 'extrinsic_rotvec' in prm.calib_keep
                                             else np.zeros(3)), notes=tm_full.notes)
        elif prm.timecal and tel.has_highrate:
            from .timecal import TimecalParams, apply_exposure_slope, calibrate_timing
            try:
                tm = calibrate_timing(tel, stream=stream, params=TimecalParams(**(prm.timecal_overrides or {})),
                                      cancel=pg.cancel_fn,
                                      progress=lambda f, m: pg('calibration', f, m))
            except (AnalysisCancelled, InterruptedError):
                raise
            except Exception as e:  # noqa: BLE001 - a failed calibration keeps the metadata timing
                _log(prm, f'timing calibration failed ({e!r}); keeping the metadata timing')
                tm = TimeModel(notes={'timecal': dict(status=f'failed: {e!r}'[:500])})
            tel = apply_exposure_slope(tel, tm)
            tc = tm.notes.get('timecal', {})
            fit = tc.get('fit', {})
            if fit.get('status') == 'ok':
                est, sig, jnt = fit['estimate'], fit['sigma'], fit['joint']['estimate']
                val = fit.get('validation') or {}
                _log(prm, f'timecal: offset {est["offset_ms"]:+.3f} +- {sig["offset_ms"]:.3f} ms (windows '
                          f'{[round(w["offset_ms"], 3) for w in fit["per_window"]]}; cost gain '
                          f'{val.get("gain_in", float("nan")) * 100:+.2f} %, held-out '
                          f'{[round(h["gain"] * 100, 2) for h in val.get("heldout", [])]} %); joint readout '
                          f'{jnt["readout_pct"]:+.2f} %, focal {jnt["focal_pct"]:+.2f} %, box {jnt["box_pct"]:+.1f} %; '
                          f'applied {tc.get("applied")} ({"; ".join(tc.get("decision", {}).get("reasons", []))[:300]})'
                          f' [{tc.get("runtime_s", {}).get("total", 0):.1f} s]')
            else:
                _log(prm, f'timecal: {tc.get("status")} -> metadata timing')
        else:
            tm = TimeModel()
        if prm.readout_scale != 1.0:
            tm.readout_s = float(tel.readout_s) * prm.readout_scale
        T['calib_s'] = time.perf_counter() - t0
        calib = dict(offset_ms=tm.offset_s * 1e3, skew_ppm=tm.skew * 1e6,
                     readout_ms=(tm.readout_s if tm.readout_s is not None else tel.readout_s) * 1e3,
                     readout_meta_ms=tel.readout_s * 1e3, focal_scale=tm.focal_scale,
                     extrinsic_deg=np.rad2deg(np.asarray(tm.extrinsic_rotvec)).tolist(),
                     status=tm.notes.get('calib', {}).get('status'),
                     final=tm.notes.get('calib', {}).get('final'))
        if 'timecal' in tm.notes:
            tc = tm.notes['timecal']
            fit = tc.get('fit', {})
            calib['timecal'] = dict(
                status=tc.get('status'), applied=tc.get('applied'), decision=tc.get('decision'),
                estimate=fit.get('estimate'), sigma=fit.get('sigma'), per_window=fit.get('per_window'),
                joint={k: (fit.get('joint') or {}).get(k) for k in ('estimate', 'sigma', 'active')},
                nuisance_decision=fit.get('nuisance_decision'), validation=fit.get('validation'),
                offset_checks=fit.get('offset_checks'), nuisance_only=fit.get('nuisance_only'),
                hf_check={k: v for k, v in (fit.get('hf_check') or {}).items() if k != 'curve'},
                coarse=fit.get('coarse'), fine={k: v for k, v in (fit.get('fine') or {}).items() if k != 'cost_curve'},
                cost_gain=fit.get('cost_gain'), n_deltas=fit.get('n_deltas'), windows=tc.get('windows'),
                tracks_per_frame=tc.get('tracks_per_frame'), runtime_s=tc.get('runtime_s'), version=tc.get('version'))
            calib['status'] = tc.get('status')
            calib['exposure_scale'] = float(tm.exposure_scale)
        _log(prm, f'calib ({T["calib_s"]:.0f}s): offset {calib["offset_ms"]:+.2f} ms, readout {calib["readout_ms"]:.3f} ms '
                  f'(meta {calib["readout_meta_ms"]:.3f}), focal x{tm.focal_scale:.4f}, ext {np.round(calib["extrinsic_deg"], 3)}')
        pg('calibration', 1.0, 'calibration done')

        q_fn = _qfn(tel, tm)
        lens = effective_lens(tel, tm)
        lf_speed = camera_lf_speed(tel, frames, q_fn, fs)
        info_holder = {}
        use_proc = prm.path_proc_frames is not None and prm.path_proc_frames >= 0 and F >= prm.path_proc_frames

        def close_solver():
            if solver['s'] is not None:
                solver['s'].close()
                solver['s'] = None
                _trim()

        crop_ext = None                                 # full-frame fill: per-frame overscan of the crop box
        overscan_info = None
        if prm.fill_overscan and prm.fill_overscan > 0:
            from .fill import FillParams, coverage_overscan, overscan_px
            cap = overscan_px(tel.width, tel.height, prm.fill_overscan)
            if prm.fill_overscan_mode == 'coverage':
                seg_id = np.zeros(F, np.int64)
                for i_, (a_, b_) in enumerate(tel.segments or []):
                    seg_id[int(a_):int(b_) + 1] = i_
                crop_ext, overscan_info = coverage_overscan(q_fn, tel.frame_t[frames], lens, tel.width, tel.height, cap,
                                                            segments=seg_id,
                                                            prm=FillParams(**(prm.fill_overrides or {})))
            else:
                crop_ext = np.full((F, 4), cap)
                overscan_info = dict(cap_px=cap, mode='uniform')
            overscan_info['mode'] = prm.fill_overscan_mode
            _log(prm, f'fill overscan ({prm.fill_overscan_mode}, cap {cap:.0f} px): mean [l,t,r,b] '
                      f'{np.round(crop_ext.reshape(F, 4, -1).mean(axis=(0, 2)), 1).tolist()} px')

        def optimize(qf, fx0, stage='path', lo=0.0, hi=1.0):
            sp = _smooth_params(prm, fx0, tm, tel, pg, stage, lo, hi, crop_extend=crop_ext)
            rec = getattr(qf, 'recipe', None)
            res_ = None
            if use_proc and solver['ok'] and rec is not None and rec[0] is tm:
                t_s = time.perf_counter()
                try:
                    if solver['s'] is None:
                        solver['s'] = _PathSolver(tel, tm, frames, out_w, out_h)
                    res_ = solver['s'].solve(rec[1], sp, pg.check)
                    solver['n'] += 1
                    solver['s_total'] += time.perf_counter() - t_s
                except (AnalysisCancelled, InterruptedError):
                    raise
                except Exception as e:  # noqa: BLE001 - never lose an analysis to the isolation: solve here
                    _log(prm, f'path solver process failed ({e!r}); solving in-process')
                    solver['ok'] = False
                    solver['error'] = repr(e)[:500]
                    close_solver()
                    res_ = None
            if res_ is None:
                res_ = optimize_path(tel, qf, frames, out_w, out_h, sp, tm=tm, return_info=True)
            v, fx, info = res_
            info_holder['info'] = info
            return v, fx, info

        def mkplan(qf, v, fx):
            return build_plan(tel, tm, qf, v, fx, out_w, out_h, n_rows=prm.n_rows, frames=frames,
                              exposure_avg=prm.exposure_avg)

        # ---- output focal / crop
        pg('crop', 0.0, 'choosing the output field of view')
        t0 = time.perf_counter()
        crop = dict(mode=None)
        if prm.out_fx and prm.out_fx > 0:
            fx0 = float(prm.out_fx)
            crop['mode'] = 'explicit'
            v, fx, info = optimize(q_fn, fx0, 'crop', 0.1, 0.9)
        elif prm.crop_mode == 'eval' and (prm.fov_match or prm.target_area > 0):
            fx0, v, fx, info = _crop_eval(prm, tel, lens, out_w, out_h, fs, q_fn, optimize, mkplan, None,
                                          video, crop)
        elif prm.crop_area and prm.crop_area > 0 and not (prm.fov_match or prm.target_footprint > 0):
            fx0 = fx_for_crop_area(lens, tel.width, tel.height, out_w, out_h, prm.crop_area)
            crop['mode'] = 'analytic_area'
            crop['analytic_area'] = prm.crop_area
            v, fx, info = optimize(q_fn, fx0, 'crop', 0.1, 0.9)
        else:
            fx0, v, fx, info = _crop_footprint(prm, tel, lens, out_w, out_h, q_fn, optimize, mkplan, stream,
                                               video, crop, pg)
        crop['min_out_fx'] = fx0
        close_solver()                                  # the solver child exits: its memory goes back to the OS
        T['crop_s'] = time.perf_counter() - t0
        pg('crop', 1.0, f'out_fx {fx0:.1f}')
        pg('path', 0.0, 'building the plan')
        plan = mkplan(q_fn, v, fx)
        f1920 = fx0 * 1920.0 / out_w
        ax = np.array([f1920, f1920, R_ROLL_1920])
        ft = tel.frame_t[frames]
        pred = gyro_event_px(q_fn, ft, ax)
        pg('path', 1.0, 'plan ready')

        # ---- closed loop
        t_loop = time.perf_counter()
        wl = int(round(prm.window_s * fs))
        nw = max(1, F // wl)
        widx = np.minimum(np.arange(F) // wl, nw - 1)          # frame -> window
        pidx = widx[:-1]                                        # pair -> window (first frame)
        xf = int(round(prm.xfade_s * fs))
        iters = []
        incs: list[ResidualCorrection] = []
        inc_support: list[np.ndarray] = []
        dense_all = None
        dense0 = None
        h_best = None
        h_open = None
        frozen_w = np.zeros(nw, bool)                          # windows whose last increment was reverted
        records = frames.copy()
        stop_reason = 'iterations'
        n_meas = prm.closed_loop_iters + 1
        if prm.closed_loop_iters == 0 and not prm.measure_open_loop:
            n_meas = 0
            iters.append(dict(iter=0, measured=False))
        measured_w = np.ones(nw, bool)
        veto_pair_mask = np.zeros(max(F - 1, 0), bool)
        for i in range(n_meas):
            ti = time.perf_counter()
            stage = f'measure{min(i, 2)}'
            nrec = len(records)
            pg(stage, 0.0, f'measuring pass {i} ({nrec} frames)')

            def prog(n_done, _s=stage, _n=nrec, _i=i):
                pg(_s, n_done / max(_n - 1, 1), f'measuring pass {_i}: {n_done}/{_n - 1} pairs')
            res, K = measure_plan(plan, video, prm.preview_width, prm.workers, records=records, progress=prog,
                                  stream=stream, executor=pool, cancel=pg.cancel_fn, params=res_prm,
                                  prefetch=rplan['prefetch'])
            tm_meas = time.perf_counter() - ti
            dn = _dense(res, F)
            if prm.fold_delta and dn.get('delta_knots') is not None:
                dn = delta_dense(dn, fs, res_prm.delta_knots_yn, int(round(plan.out_h * prm.preview_width / plan.out_w)),
                                 prm.conf_lo, prm.conf_min, prm.delta_xover_hz,
                                 prm.delta_support_lo if prm.delta_support_lo > 0 else None, prm.delta_support_hi)
                _log(prm, f'delta: {dn.get("delta_frac", 0):.2f} of pairs, support p10/50/90 {dn.get("delta_support_pct")}, '
                          f'trusted {float((pair_weights(dn["conf"], prm.conf_lo, prm.conf_min) > 0).mean()):.2f}')
            rec = dict(iter=i, measure_s=tm_meas, pairs_per_s=res['timing']['pairs_per_s'],
                       timing={k_: v_ for k_, v_ in res['timing'].items() if np.isscalar(v_)},
                       n_pairs_measured=int(dn['measured'].sum()),
                       smooth=dict(runtime_s=info['runtime_s'], frac_binding=info['frac_binding'],
                                   max_violation_px=info['max_violation_px'], max_zoom=info['max_zoom'],
                                   n_frames_violating=info['n_frames_violating'], horizon=info.get('horizon')))
            if prm.save_iter_plans:
                write_plan(os.path.join(out_dir, f'plan_iter{i}.spplan'), plan)
            if i == 0:
                dense_all = dn
                dense0 = dn
                h_best = window_hf(_as_res(dn), F, fs, f1920, wl, conf_min=prm.conf_lo)
                h_open = h_best.copy()
            else:
                merged = _merge(dense_all, dn)
                h_new = window_hf(_as_res(merged), F, fs, f1920, wl, conf_min=prm.conf_lo)
                # the re-measured windows (the merged series supplies HP context at their edges); the increment
                # is removed where it was not re-measured (it was below inc_min there: nothing unverified stays)
                inner = measured_w.copy()
                # new-jump veto: a velocity outlier in the new measurement that the old one did not have, at a
                # pair where this increment changed the correction noticeably
                c_last = incs[-1].diagnostics.get('corr_virt')
                if prm.jump_px and c_last is not None:
                    e_new = np.where(np.isfinite(merged['err']), merged['err'], 0.0)
                    e_old = np.where(np.isfinite(dense_all['err']), dense_all['err'], 0.0)
                    trust = (merged['conf'] >= 0.15) & dn['measured']
                    j_new = _vel_steps(e_new, ax)
                    j_old = _vel_steps(e_old, ax)
                    dc = np.linalg.norm(np.diff(c_last, axis=0) * ax[None, :], axis=1)
                    # (a) a new velocity outlier where the increment changed the plan, or (b) the increment made a
                    # large one-pair change that did NOT remove the measured step it was meant to cancel (then the
                    # old measurement was the outlier and the change is a real jump in the picture)
                    newj = trust & (((j_new > prm.jump_px) & (j_new > j_old + prm.jump_px) & (dc > 0.3 * prm.jump_px))
                                    | ((dc > prm.jump_px) & (j_new > np.maximum(prm.jump_px, 0.8 * j_old))))
                    rec['veto_pairs'] = np.flatnonzero(newj).tolist()
                acc = accept_windows(h_new, h_best, prm.accept_tol, prm.accept_abs_px) & inner
                m = window_mask(acc, F, wl, xf)
                if rec.get('veto_pairs'):          # revert the increment locally (+-0.2 s) around vetoed pairs
                    nt = _notch_frames(F, np.asarray(rec['veto_pairs']) + 0.5, int(round(0.2 * fs)))
                    m = m * nt
                    veto_pair_mask |= (0.5 * (nt[:-1] + nt[1:])) < 0.99      # never folded again
                incs[-1] = incs[-1].scaled(m)
                inc_support[-1] = inc_support[-1] * 0.5 * (m[:-1] + m[1:])
                frozen_w |= ~acc
                h_prev = h_best.copy()
                h_best = np.where(acc & inner, h_new, h_best)
                # the accepted windows' state is now the new measurement; rejected windows keep the old one
                keep_new = (acc & inner)[pidx] & dn['measured']
                dense_all = _merge(dense_all, dict(dn, measured=keep_new))
                rec['accepted_window_frac'] = float(acc[inner].mean()) if inner.any() else 0.0
                rec['measured_window_frac'] = float(inner.mean())
                rec['rejected_windows'] = np.flatnonzero(~acc).tolist()
                rec['composite_hf_px'] = float(np.sqrt(np.mean(h_best ** 2)))
                rec['composite_gain'] = float(1 - np.sqrt(np.mean(h_best ** 2)) / max(np.sqrt(np.mean(h_prev ** 2)), 1e-12))
            st = residual_stats(_as_res(dense_all), F, fs, f1920, lf_speed, conf_min=prm.conf_lo)
            rec['stats'] = st
            _log(prm, f'loop {i}: measured {rec["n_pairs_measured"]} pairs, composite HF {st.get("hf_px", float("nan")):.3f} px, '
                      f'calm {st.get("calm_hf_px", float("nan")):.3f}, 8-30 {st.get("b8_30_px", float("nan")):.3f}, '
                      f'trusted {st["trusted_frac"]:.2f}'
                      + (f'; accepted {rec["accepted_window_frac"]:.0%} of re-measured windows' if i > 0 else '')
                      + f' ({tm_meas:.0f}s, {res["timing"]["pairs_per_s"]:.0f} pairs/s)')
            last = i == n_meas - 1
            if i > 0 and rec['composite_gain'] < prm.min_improve:
                stop_reason = 'converged (composite gain < min_improve)'
                last = True
            if last:
                iters.append(rec)
                break
            # ---- fold the measured residual where it can still help
            pg(f'fold{i + 1}', 0.0, f'fold {i + 1}')
            tf = time.perf_counter()
            conv_w = h_best <= (prm.floor_px if i == 0 else max(prm.floor_px, prm.refine_floor_px))
            wts = pair_weights(dn['conf'], prm.conf_lo, prm.conf_min) * dn['measured']
            wts = wts * ~(frozen_w | conv_w)[pidx] * ~veto_pair_mask
            t_off = None
            rd_ = float(tm.readout_s if tm.readout_s is not None else tel.readout_s)
            if prm.fold_bands and prm.fold_bands > 0 and dn.get('band_err') is not None:
                corr, binfo = _fold_bands(tel, plan, dn, q_fn, frames, fs, prm, f1920, wts, pred, rd_)
                rec['bands'] = binfo
                _log(prm, f'fold {i + 1}: bands {binfo}')
            elif prm.fold_time_align:
                rd = float(tm.readout_s if tm.readout_s is not None else tel.readout_s)
                t_off, tinfo = measurement_time_offsets(plan, dn, rd, prm.preview_width)
                rec['time_align'] = tinfo
                _log(prm, f'fold {i + 1}: measurement time offsets {tinfo}')
            if not (prm.fold_bands and prm.fold_bands > 0 and dn.get('band_err') is not None):
                corr = _fold(tel, plan, dn, q_fn, frames, fs, prm, f1920, wts, pred, t_offset=t_off)
            d = corr.diagnostics
            rec['fold'] = {k: (float(d[k]) if np.isscalar(d.get(k)) else None) for k in
                           ('hf_rms_deg', 'lf_rms_deg', 'corr_rms_deg', 'corr_max_deg', 'clamp_frac', 'bad_frac',
                            'hf_rms_px', 'corr_rms_px', 'n_outliers', 'n_jump_fixed', 'max_step_px',
                            'support_frac') if k in d}
            rec['fold']['converged_windows'] = int(conv_w.sum())
            rec['fold']['frozen_windows'] = int(frozen_w.sum())
            if d.get('identity'):
                iters.append(rec)
                stop_reason = 'nothing to fold'
                break
            cv = d['corr_virt'] * ax[None, :]
            inc_w = np.sqrt(np.bincount(widx, np.sum(cv ** 2, 1), nw) / np.bincount(widx, None, nw))
            need = inc_w > np.maximum(prm.inc_min_px, prm.inc_rel_min * h_best)
            if i >= 1 and prm.refine_max_frac < 1.0:
                # 2nd+ folds: M2 runs accepted them in only 16-38 % of windows for a <= 1-5 % gain, at up to 35 %
                # of a pass -> measure only the windows with the largest increments, within a frame budget
                budget = max(1, int(prm.refine_max_frac * nw))
                if need.sum() > budget:
                    order = np.argsort(-np.where(need, inc_w, -np.inf))
                    keep = np.zeros(nw, bool)
                    keep[order[:budget]] = True
                    rec['refine_budget_dropped'] = int(need.sum() - budget)
                    need &= keep
            if not need.any():
                iters.append(rec)
                stop_reason = 'increment below inc_min_px everywhere'
                break
            measured_w = need
            records = frames[need[widx]]
            rec['next_measure_windows'] = int(need.sum())
            incs.append(corr)
            inc_support.append(np.convolve(d['pair_weight'], np.ones(5) / 5, mode='same'))
            q_fn = _qfn(tel, tm, correction=compose_corrections(*incs))
            v, fx, info = optimize(q_fn, fx0, f'fold{i + 1}', 0.1, 0.9)
            close_solver()
            plan = mkplan(q_fn, v, fx)
            _trim()
            rec['replan_s'] = time.perf_counter() - tf
            rec['next_measure_frac'] = float(len(records) / F)
            iters.append(rec)
            pg(f'fold{i + 1}', 1.0, f'fold {i + 1} done')

        # ---- final composite: jump guard over the sum of the accepted increments, then the final plan
        pg('final', 0.0, 'final plan')
        tf = time.perf_counter()
        guard = dict(n_fixed=0, pairs=[])
        if incs:
            c_tot = np.zeros((F, 3))
            sup = np.zeros(F - 1)
            v2c_now = qmul(qconj(q_fn(ft)), plan.virt_q)
            for c_, s_ in zip(incs, inc_support):
                c_tot += qmul_rot(qconj(v2c_now), c_.rotvec(ft))
                sup = np.maximum(sup, s_)
            if prm.jump_px:
                _, g = jump_guard(c_tot, sup, ax, fs, jump_px=prm.jump_px, support_min=prm.jump_support)
                guard = dict(n_fixed=g['n_fixed'], pairs=g['pairs'])
                if g['n_fixed']:
                    incs = [c_.scaled(g['factor']) for c_ in incs]
            c_steps = step_series(c_tot, ax)
            guard['max_step_px_before'] = float(c_steps.max()) if len(c_steps) else 0.0
        corr_best = compose_corrections(*incs) if incs else None
        if incs and len(iters) > 0:
            q_fn = _qfn(tel, tm, correction=corr_best)
            v, fx, info = optimize(q_fn, fx0, 'final', 0.1, 0.9)
            close_solver()
            plan = mkplan(q_fn, v, fx)
        T['closed_loop_s'] = time.perf_counter() - t_loop
        T['final_replan_s'] = time.perf_counter() - tf
        pg('final', 1.0, 'final plan ready')
        plan.meta.update(dict(video=os.path.abspath(video)))

        # ---- parallax-aware mesh residual (mesh.py): the HF non-rigid residual, baked into the plan
        mesh_rep = None
        if prm.mesh_residual and F >= 30:
            pg('mesh', 0.0, 'mesh residual')
            tmsh = time.perf_counter()
            try:
                from .mesh import MeshParams, build_mesh
                mp = MeshParams(**(prm.mesh_overrides or {}))
                mesh, mesh_rep = build_mesh(plan, stream, frames, _render_stream, fs, mp, executor=pool,
                                            cancel=pg.cancel_fn, progress=lambda f_, m_: pg('mesh', f_, m_),
                                            segments=tel.segments, log=lambda m_: _log(prm, m_))
                mesh_rep.pop('_meas', None)
                if np.any(mesh):
                    plan.mesh = mesh
                    plan.meta['mesh_clamp_px'] = float(mp.clamp_px * plan.out_w / 1920.0)
            except (InterruptedError, AnalysisCancelled):
                raise
            except Exception as e:  # never lose an analysis to the mesh stage: the rotation plan stands
                mesh_rep = dict(error=repr(e))
                _log(prm, f'mesh residual failed: {e!r}')
            T['mesh_s'] = time.perf_counter() - tmsh
            pg('mesh', 1.0, 'mesh residual done')

        # ---- jump guard (jumpguard.py): one-frame events of the final plan that the image refutes
        jg_rep = None
        if prm.jump_guard and F >= 30:
            pg('jumpguard', 0.0, 'jump guard')
            tjg = time.perf_counter()
            try:
                from .jumpguard import JumpGuardParams, jump_guard_plan
                n_m = [0]

                def _jg_measure(pl, recs):
                    n_m[0] += 1
                    r_, _ = measure_plan(pl, video, prm.preview_width, prm.workers, records=recs, stream=stream,
                                         executor=pool, cancel=pg.cancel_fn, params=res_prm,
                                         prefetch=rplan['prefetch'])
                    pg('jumpguard', min(0.5 * n_m[0], 0.95), f'jump guard pass {n_m[0]}')
                    return _dense(r_, F)
                plan, jg_rep = jump_guard_plan(plan, _jg_measure, fs, JumpGuardParams(**(prm.jump_guard_overrides or {})),
                                               segments=tel.segments, log=lambda m_: _log(prm, m_))
            except (InterruptedError, AnalysisCancelled):
                raise
            except Exception as e:  # never lose an analysis to the guard: the unguarded plan stands
                jg_rep = dict(error=repr(e))
                _log(prm, f'jump guard failed: {e!r}')
            T['jumpguard_s'] = time.perf_counter() - tjg
            pg('jumpguard', 1.0, 'jump guard done')

        # ---- independent quality report (eval's estimator on the original vs the final plan)
        quality = None
        _trim()
        if prm.quality and F >= 90:
            pg('quality', 0.0, 'measuring the result independently')
            tq = time.perf_counter()
            try:
                from .quality import quality_report
                quality = quality_report(plan, stream, pool, fs, fx0, job.dir, frac=prm.quality_frac,
                                         window_s=prm.quality_window_s, cancel=pg.cancel_fn,
                                         progress=lambda f, m: pg('quality', f, m), render_fn=_render_stream)
            except (InterruptedError, AnalysisCancelled):
                raise
            except Exception as e:  # never lose an analysis to the report
                quality = dict(error=repr(e))
                _log(prm, f'quality report failed: {e!r}')
            T['quality_s'] = time.perf_counter() - tq
            pg('quality', 1.0, 'quality measured')
        if quality is None:
            quality = dict(error='skipped')
        quality['vision_trusted_frac'] = float(np.mean(dense_all['conf'] >= prm.conf_lo)) if dense_all is not None else None
        try:
            fp = _eval_plan_footprint(plan, np.arange(0, F, max(1, F // 1200)))
            quality['crop_footprint_mean'] = float(fp.mean())
            quality['crop_footprint_min'] = float(fp.min())
        except Exception as e:
            quality['crop_footprint_error'] = repr(e)
        quality['closed_loop_self_estimate_px'] = dict(
            open=float(np.sqrt(np.mean(h_open ** 2))) if h_open is not None else None,
            final=float(np.sqrt(np.mean(h_best ** 2))) if h_best is not None else None,
            note='the closed loop grading itself (optimistic); use stabilized_* for the honest number')

        # ---- full-frame border fill (optional)
        fill_tab = None
        fill_rep = None
        if prm.fill:
            pg('fill', 0.0, 'border fill sources')
            tfl = time.perf_counter()
            try:
                from .fill import FillParams, compute_fill, output_footprint
                fprm = FillParams(align=bool(prm.fill_align), **(prm.fill_overrides or {}))
                fill_tab = compute_fill(plan, video, prm=fprm, progress=lambda f: pg('fill', 0.9 * f, 'fill sources'),
                                        cancel=pg.cancel_fn, stream=stream)     # the analysis' own decoder
                recs_fp = np.arange(0, F, max(1, F // 1200))
                fill_rep = dict(fill_tab.meta.get('stats', {}), select_s=fill_tab.meta.get('select_s'),
                                align_s=fill_tab.meta.get('align_s'), align=fill_tab.meta.get('align'),
                                output_footprint_mean=float(output_footprint(plan, recs_fp).mean()),
                                seconds=round(time.perf_counter() - tfl, 2))
            except (InterruptedError, AnalysisCancelled):
                raise
            except Exception as e:  # never lose an analysis to the fill pass: the plan renders without it
                fill_tab = None
                fill_rep = dict(error=repr(e))
                _log(prm, f'fill pass failed: {e!r}')
            T['fill_s'] = time.perf_counter() - tfl
            pg('fill', 1.0, 'fill ready')
        elif prm.fill_overscan and prm.fill_overscan > 0:
            fill_rep = dict(warning='fill_overscan without fill: the overscan renders black')
        if overscan_info is not None:
            fill_rep = dict(fill_rep or {}, overscan=overscan_info)

        # ---- outputs
        pg('write', 0.0, 'writing')
        plan_path = os.path.join(out_dir, 'plan.spplan')
        write_plan(plan_path, plan, fill=fill_tab)
        synth = _write_synth_blur(prm, tel, q_fn, plan, frames, out_dir)
        corr_rv = np.zeros((F, 3))
        for c in incs:
            corr_rv += c.rotvec(ft)
        corr_virt = qmul_rot(qconj(qmul(qconj(q_fn(ft)), plan.virt_q)), corr_rv) if incs else corr_rv
        final_steps = step_series(corr_virt, ax) if incs else np.zeros(max(F - 1, 0))
        guard['max_step_px_final'] = float(final_steps.max()) if len(final_steps) else 0.0
        guard['n_steps_over_jump_px'] = int((final_steps > (prm.jump_px or 0.5)).sum())
        extra = {}
        if dense0 is not None:
            for k_ in ('err', 'conf', 'inlier_frac', 'parallax_px', 'agree_px', 'rotvec'):
                if k_ in dense0:
                    extra['res0_' + ('err_rotvec' if k_ == 'err' else k_)] = dense0[k_]
            extra['res0_k0'] = np.arange(F - 1)
        if dense_all is not None:
            extra.update(res_err=dense_all['err'], res_conf=dense_all['conf'], res_k0=np.arange(F - 1),
                         res_measured=dense_all['measured'])
        np.savez_compressed(os.path.join(out_dir, 'analysis.npz'), frame_t=ft, frame_pts=tel.frame_pts,
                            virt_q=plan.virt_q, out_fx=plan.out_fx, corr_rotvec=corr_rv, corr_virt=corr_virt,
                            lf_speed=lf_speed, gyro_event_px=pred,
                            window_hf_open=h_open if h_open is not None else np.zeros(0),
                            window_hf_best=h_best if h_best is not None else np.zeros(0), **extra)
        T['total_s'] = time.perf_counter() - t_all
        T['x_realtime'] = T['total_s'] / max(F / fs, 1e-9)
        T['decode'] = dict(stream.stats) if stream is not None else None
        rep_cl = dict(iterations=iters, n_increments=len(incs), stop_reason=stop_reason, jump_guard=guard,
                      note=loop_note)
        if dense0 is not None:
            rep_cl.update(open_loop_window_hf_px=float(np.sqrt(np.mean(h_open ** 2))),
                          composite_window_hf_px=float(np.sqrt(np.mean(h_best ** 2))),
                          window_median_open_px=float(np.median(h_open)),
                          window_median_composite_px=float(np.median(h_best)))
        else:
            rep_cl.update(open_loop_window_hf_px=None, composite_window_hf_px=None)
        report = dict(
            video=os.path.abspath(video), camera=tel.camera, n_frames=int(F), fps=fs,
            out=dict(w=out_w, h=out_h, min_out_fx=fx0, hfov_deg=float(np.rad2deg(2 * np.arctan(out_w / 2 / fx0)))),
            calibration=calib, crop=crop,
            zoom=dict(max=float(plan.out_fx.max() / fx0), mean=float(plan.out_fx.mean() / fx0),
                      frac_zoomed=float((plan.out_fx > fx0 * 1.001).mean())),
            smooth=dict(runtime_s=info['runtime_s'], frac_binding=info['frac_binding'],
                        max_violation_px=info['max_violation_px'], n_frames_violating=info['n_frames_violating'],
                        horizon=info.get('horizon')),
            closed_loop=rep_cl, quality=quality, timings=T, plan=plan_path, fill=fill_rep, synth_blur=synth,
            mesh=mesh_rep, jump_guard=jg_rep, gyro_health=_gyro_health(gyro_rep, jg_rep),
            resources=dict(work_dir=job.dir, frame_buffer_mb=T.get('frame_buffer_mb'),
                           pool_workers=getattr(pool, 'n_workers', 0), plan=rplan,
                           path_solver=dict(process=bool(use_proc and solver['ok']), solves=solver['n'],
                                            seconds=round(solver['s_total'], 2), error=solver.get('error')),
                           rss=memw.close() if memw is not None else None),
            params={k: (v_ if not isinstance(v_, tuple) else list(v_)) for k, v_ in asdict(prm).items()})
        with open(os.path.join(out_dir, 'report.json'), 'w') as fh:
            json.dump(report, fh, indent=1, default=_json_default)
        q_ = quality or {}
        _log(prm, f'done in {T["total_s"]:.0f}s ({T["x_realtime"]:.2f}x realtime); quality (eval estimator, sampled): '
                  f'HF {q_.get("original_hf_px")} -> {q_.get("stabilized_hf_px")} px, calm '
                  f'{q_.get("original_calm_hf_px")} -> {q_.get("stabilized_calm_hf_px")}, new jumps >1px '
                  f'{q_.get("new_jumps_gt_1px")}; self-estimate {rep_cl["open_loop_window_hf_px"]} -> '
                  f'{rep_cl["composite_window_hf_px"]}; jump guard {guard}')
        pg('write', 1.0, 'written')
        pg.done(f'analysis done in {T["total_s"]:.0f}s')
        return report
    finally:
        if solver['s'] is not None:
            solver['s'].close()
        if pool is not None:
            shutdown_pool(pool)
        if stream is not None:
            stream.close()
        if memw is not None:
            memw.close()


def _gyro_health(gyro_rep: dict, jg_rep: Optional[dict] = None) -> dict:
    """report.json['gyro_health']: the app-facing card (gyrohealth.health_summary) + the raw burst list."""
    from .gyrohealth import health_summary
    try:
        vis = None
        if jg_rep and not jg_rep.get('error'):
            vis = dict(jump_guard_candidates=jg_rep.get('n_candidates'), jump_guard_fixed=jg_rep.get('n_fixed'))
        out = health_summary(gyro_rep, vis)
    except Exception as e:  # noqa: BLE001
        out = dict(status='error', error=repr(e)[:300])
    out['bursts'] = (gyro_rep.get('bursts') or [])[:200]
    if gyro_rep.get('error'):
        out['error'] = gyro_rep['error']
    return out


def _write_synth_blur(prm: AnalyzeParams, tel: Telemetry, q_fn, plan: Plan, frames: np.ndarray,
                      out_dir: str) -> Optional[dict]:
    """AnalyzeParams.synth_blur != 'off': synthetic-shutter schedule for the final plan -> <out_dir>/plan.spblur.
    Returns a small summary for report.json (never raises: the plan is the deliverable)."""
    if not prm.synth_blur or prm.synth_blur == 'off':
        return None
    try:
        from .synth_blur import SynthBlurParams, blur_for_plan, write_blur
        sp_ = SynthBlurParams(mode=prm.synth_blur, kappa=prm.synth_blur_kappa, angle_deg=prm.synth_blur_angle)
        t0 = time.perf_counter()
        s = blur_for_plan(tel, q_fn, plan, frames, sp_)
        path = os.path.join(out_dir, 'plan.spblur')
        write_blur(path, plan.frame_pts, s, sp_.kappa, sp_.px_step)
        on = s['n_taps'] > 1
        return dict(path=path, mode=sp_.mode, kappa=sp_.kappa, angle_deg=sp_.angle_deg, frac_frames=float(on.mean()),
                    taps_mean=float(s['n_taps'][on].mean()) if on.any() else 0.0,
                    shutter_ms_mean=float(1e3 * s['shutter_s'][on].mean()) if on.any() else 0.0,
                    streak_px_p95=float(np.percentile(s['streak_px'], 95)), clamped_frac=float(s['clamped'].mean()),
                    judder_px_rms=float(np.sqrt(np.mean(s['judder_len'] ** 2))), seconds=time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001
        _log(prm, f'synthetic blur schedule failed: {e!r}')
        return dict(error=repr(e))


def _eval_plan_footprint(plan: Plan, records: np.ndarray) -> np.ndarray:
    """eval.footprint.plan_footprint (exact polygon clipping; the gate's crop measure)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from eval.footprint import plan_footprint as _pf
    return _pf(plan, records)


def qmul_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (F,3) by quaternions q (F,4)."""
    from .geom import qrotate
    return qrotate(q, v)


def _notch_frames(F: int, centres: np.ndarray, half: int) -> np.ndarray:
    from .closedloop import _notch
    return _notch(F, centres, half)


def _vel_steps(err: np.ndarray, ax: np.ndarray) -> np.ndarray:
    """Velocity-outlier size (px) of a per-pair error series (P,3): |e*ax - median7(e*ax)|."""
    from scipy.ndimage import median_filter
    v = err * ax[None, :]
    if len(v) < 8:
        return np.zeros(len(v))
    return np.linalg.norm(v - median_filter(v, size=(7, 1), mode='nearest'), axis=1)


def _crop_footprint(prm, tel, lens, out_w, out_h, q_fn, optimize, mkplan, stream, video, crop, pg):
    """out_fx such that the whole-clip mean EXACT source footprint (eval.footprint.plan_footprint, the gate's
    crop measure) >= the target (+margin). Target: target_footprint if given; else the Gyroflow render's
    whole-clip footprint (eval's cached work/baseline/<clip>_wholeclip_gf_footprint.json, else measured from the
    render's key frames); else default_footprint (Gyroflow-like ~0.60).
    The focal is searched on the SAME virtual path with a scaled focal (the row matrices do not depend on the
    focal: no rebuild), then the path is re-optimised at that focal and checked (zoom where the crop constraint
    binds lowers the footprint)."""
    F = tel.n_frames
    recs = np.arange(0, F, max(1, min(15, F // 400 or 1)))
    if prm.fill and prm.fill_overscan and prm.fill_overscan > 0:
        # fill-backed overscan: the output may leave the source (fill supplies it), so the footprint that matters
        # is the DISPLAYED field of view = the unclipped footprint (== plan_footprint while inside the source)
        from .fill import output_footprint as _fp
        fp_method = 'fill.output_footprint (unclipped = displayed field of view)'
    else:
        _fp = _eval_plan_footprint
        fp_method = 'eval.footprint.plan_footprint'
    guess = lambda a: 1650.0 * math.sqrt(0.58 / a) * (lens.fx / 1405.13) * (out_w / 3840.0)
    target = float(prm.target_footprint) if prm.target_footprint > 0 else None
    if target is None and prm.fov_match:
        c = _gf_footprint_cached(prm.fov_match)
        if c is not None:
            target = c[0]
            crop.update(gyroflow_render=prm.fov_match, gyroflow_footprint_source=c[1])
    if target is None and not prm.fov_match and prm.auto_gf_footprint:
        c = _gf_footprint_cached(video, n_frames=F)       # Gyroflow's whole-clip footprint, measured by eval
        if c is not None:
            target = c[0]
            crop.update(gyroflow_footprint_source=c[1], gyroflow_auto=True)
    source = 'target' if prm.target_footprint > 0 else ('gyroflow_cached' if target is not None else None)
    fx0 = guess(target + prm.footprint_margin) if target else guess(max(prm.default_footprint, 0.3))
    pg('crop', 0.05, f'path at fx {fx0:.1f}')
    v, fx, info = optimize(q_fn, fx0, 'crop', 0.05, 0.3)
    pl = mkplan(q_fn, v, fx)
    if target is None and prm.fov_match:
        pg('crop', 0.3, 'measuring the Gyroflow render footprint')
        from .workspace import cache_dir
        cj = os.path.join(cache_dir(), 'gf_footprint',
                          os.path.basename(prm.fov_match) + f'.{os.path.getsize(prm.fov_match)}.json')
        gfd = gyroflow_footprint(prm.fov_match, pl, stream, tel.frame_pts, cache_json=cj, cancel=pg.cancel_fn)
        target = gfd['mean']
        source = 'gyroflow_measured'
        crop.update(gyroflow_render=prm.fov_match, gyroflow_n=gfd['n'], gyroflow_footprint_min=gfd['min'],
                    gyroflow_fx_1920_median=gfd['fg_1920_median'])
    if target is None:
        target = float(prm.default_footprint)
        source = 'default'
    crop['target_footprint'] = target
    crop['target_source'] = source
    if source.startswith('gyroflow'):
        crop['gyroflow_footprint'] = target
    goal = target + prm.footprint_margin
    trials = []
    s = 1.0
    for it in range(5):                             # cheap: same path, scaled focal (row matrices unchanged)
        pg.check()
        a = float(_fp(replace(pl, out_fx=fx * s), recs).mean())
        trials.append(dict(kind='scaled', fx0=fx0 * s, footprint=a))
        if abs(a - goal) < 3e-4:
            break
        s *= math.sqrt(a / goal)
    best = None
    fx_try = fx0 * s
    a = float('nan')
    v2 = fx2 = info2 = None
    for it in range(3):                             # re-optimised path at the chosen focal
        pg('crop', 0.4 + 0.18 * it, f'path at fx {fx_try:.1f}')
        v2, fx2, info2 = optimize(q_fn, fx_try, 'crop', 0.4 + 0.18 * it, 0.55 + 0.18 * it)
        a = float(_fp(mkplan(q_fn, v2, fx2), recs).mean())
        trials.append(dict(kind='optimized', fx0=fx_try, footprint=a, max_zoom=info2['max_zoom'],
                           binding=info2['frac_binding']))
        _log(prm, f'crop: fx0 {fx_try:.1f} -> mean footprint {a:.4f} (target {target:.4f} [{source}], goal {goal:.4f})')
        if a >= target and (best is None or a >= goal - 1e-3 or best[1] < goal - 1e-3):
            best = (fx_try, a, v2, fx2, info2)
        if goal - 1e-3 <= a < goal + 0.004:
            break
        if a >= target:
            fx_try *= math.sqrt(a / goal)
        else:
            fx_try *= math.sqrt(a / goal) * 0.998
    if best is None:
        best = (fx_try, a, v2, fx2, info2)
        crop['warning'] = 'target footprint not reached'
    fx0, a, v, fx, info = best
    crop.update(mode='footprint', trials=trials, footprint_mean=a, footprint_goal=goal,
                footprint_method=fp_method + ' (every %d frames)' % (recs[1] - recs[0] if len(recs) > 1 else 1))
    return fx0, v, fx, info


def _crop_eval(prm, tel, lens, out_w, out_h, fs, q_fn, optimize, mkplan, cache, video, crop):
    """M1 method: eval's homography-based visible area over a window >= Gyroflow's (+margin)."""
    if prm.target_area > 0:
        target = float(prm.target_area)
        crop['gyroflow_area'] = target
    else:
        dur = prm.match_dur if prm.match_dur > 0 else None
        target = gyroflow_crop_area(prm.fov_match, video, prm.match_start, dur, prm.match_step)
        crop['gyroflow_area'] = target
        crop['gyroflow_render'] = prm.fov_match
    crop['mode'] = 'match_eval'
    goal = target + prm.match_margin
    a0 = first_frame_at(tel.frame_pts, prm.match_start)
    a1 = tel.n_frames if prm.match_dur <= 0 else min(tel.n_frames, a0 + int(math.ceil(prm.match_dur * fs)))
    recs = np.arange(a0, a1, prm.match_step)
    if len(recs) > 400:
        recs = recs[np.linspace(0, len(recs) - 1, 400).astype(int)]
    orig = _orig_gray(video, recs)
    fx0 = float(np.interp(goal, [0.511, 0.792, 0.945, 0.996], [2000.0, 1600.0, 1400.0, 1250.0])) \
        * (lens.fx / 1405.13) * (out_w / 3840.0) * 0.965
    trials = []
    best = None
    m = None
    for trial in range(5):
        v, fx, info = optimize(q_fn, fx0)
        pl = mkplan(q_fn, v, fx)
        m = measure_crop_area(pl, video, recs, orig, cache=cache)
        trials.append(dict(fx0=fx0, area=m['area_mean'], area_min=m['area_min'], n=m['n'],
                           max_zoom=info['max_zoom'], binding=info['frac_binding']))
        _log(prm, f'crop trial {trial}: fx0 {fx0:.1f} -> eval-style area {m["area_mean"]:.4f} (goal {goal:.4f})')
        okay = m['area_mean'] >= target + 0.5 * prm.match_margin
        if okay and (best is None or m['area_mean'] < best[1]):
            best = (fx0, m['area_mean'], v, fx, info)
        if okay and m['area_mean'] - goal < 0.006:
            break
        ok_ = [t_ for t_ in trials if np.isfinite(t_['area'])]
        if len(ok_) >= 2 and abs(ok_[-1]['area'] - ok_[-2]['area']) > 1e-4:
            l1, l2 = math.log(ok_[-1]['fx0']), math.log(ok_[-2]['fx0'])
            a1_, a2_ = ok_[-1]['area'], ok_[-2]['area']
            lnew = l1 + (goal - a1_) * (l1 - l2) / (a1_ - a2_)
            fx0 = float(np.clip(math.exp(lnew), fx0 * 0.8, fx0 * 1.25))
        else:
            fx0 = fx0 * (m['area_mean'] / goal) ** 1.5
    if best is None:
        best = (fx0, m['area_mean'], v, fx, info)
        crop['warning'] = 'Gyroflow crop area not reached'
    fx0, _, v, fx, info = best
    crop['trials'] = trials
    return fx0, v, fx, info


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return repr(o)


# ============================================================================================ render


def render(video: str, plan_path: str, out_path: str, start_frame: int = 0, n_frames: Optional[int] = None,
           codec: str = 'hevc10', zero_base: bool = True, kernel: str = 'lanczos3', extra: tuple = (),
           quiet: bool = True, blur: Optional[str] = None) -> dict:
    """Render with the Metal renderer (app/renderer/.build/sprender). zero_base: output starts at t=0
    (deliverables people watch); False keeps the source timestamps (empty edit at the start).
    blur: a .spblur synthetic-shutter sidecar (AnalyzeParams.synth_blur) -> sprender --blur."""
    if not os.path.exists(SPRENDER):
        raise FileNotFoundError(f'{SPRENDER} missing: run app/renderer/build.sh')
    cmd = [SPRENDER, video, plan_path, out_path, '--start-frame', str(int(start_frame)), '--codec', codec,
           '--kernel', kernel]
    if blur:
        cmd += ['--blur', blur]
    if n_frames:
        cmd += ['--frames', str(int(n_frames))]
    if zero_base:
        cmd.append('--zero-base')
    cmd += list(extra)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f'sprender failed ({p.returncode}): {p.stderr[-2000:]}\n{p.stdout[-2000:]}')
    n = n_frames or 0
    return dict(cmd=cmd, seconds=dt, fps=(n / dt if n else None), stdout=p.stdout[-3000:])


# ============================================================================================ evaluation summary


def _calm_axes(npz_ref: str, npz: str, thr: float = 150.0, trim: int = 30) -> dict:
    """Calm-cruise (reference LF speed < thr) band x axis RMS (1920-eq px) of an eval signals file."""
    a, b = np.load(npz_ref), np.load(npz)
    fps = float(b['fps'])
    N = min(len(a['path_tx']), len(b['path_tx']))
    sp = a['lp_speed']
    sp = np.concatenate([[sp[0]], sp])[:N]
    base = np.arange(trim, N - trim)
    idx = base[sp[base] < thr]
    out = {}
    if len(idx) < 60:
        return out
    for nm, lo, hi in (('2-8', 2.0, 8.0), ('8-30', 8.0, None), ('hf', 2.0, None)):
        row = {}
        for ax_, key, s in (('x', 'path_tx', 1.0), ('y', 'path_ty', 1.0), ('roll', 'path_rot', R_ROLL_1920)):
            x = _hp(np.asarray(b[key][:N], float), fps, lo, hi) * s
            row[ax_] = float(np.sqrt(np.mean(x[idx] ** 2)))
        out[nm] = row
    return out


def summarize_eval(runs: dict, gate: float = 150.0) -> tuple[str, dict]:
    """runs: name -> base path (eval json/npz without extension); needs 'original'. Returns (markdown, dict)."""
    sys.path.insert(0, ROOT) if ROOT not in sys.path else None
    from eval.compare import load, paired
    from eval.run_baseline import gated_paired
    rows = {}
    for nm, base in runs.items():
        r = json.load(open(base + '.json'))
        m = r['metrics']
        b8 = [v_ for k_, v_ in m['bands'].items() if k_.startswith('8-')][0]
        rows[nm] = dict(hf=m['hf_jitter_px'], hf_dn=m['hf_jitter_px_denoised'], b28=m['bands']['2-8Hz']['combined_px'],
                        b8=b8['combined_px'], b8_rot=b8['rot_deg'], b8_tx=b8['tx_px'], b8_ty=b8['ty_px'],
                        roll=m['hf_rot_deg'], jello=m['jello']['jello_px'],
                        crop=r.get('ref', {}).get('visible_area_frac_mean', float('nan')),
                        lag=r.get('ref_alignment', {}).get('best_lag_frames'),
                        med1s=m.get('window', {}).get('median_px', float('nan')),
                        active=m.get('window', {}).get('median_px_active', float('nan')),
                        noise=m['noise_floor_px'])
    o = runs['original'] + '.npz'
    for nm, base in runs.items():
        g = gated_paired(o, base + '.npz', gate)
        rows[nm]['calm'] = g['b'] if g else float('nan')
        rows[nm]['calm_frac'] = g['frac'] if g else float('nan')
        rows[nm]['calm_axes'] = _calm_axes(o, base + '.npz', gate)
    comp = {}
    if 'stillpoint' in runs:
        sp_ = load(runs['stillpoint'] + '.json')
        for nm in runs:
            if nm != 'stillpoint':
                comp[nm] = paired(load(runs[nm] + '.json'), sp_)
    lines = ['| video | HF px | calm-cruise HF px | 2-8 Hz | 8-30 Hz | roll deg | 8-30 roll deg | jello | 1-s median | '
             'crop area | lag | win-rate (SP better) |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for nm, x in rows.items():
        w = comp.get(nm, {})
        wr = f"{w['b_better_frac'] * 100:.0f}% (p={w['wilcoxon_p']:.1g})" if w else '-'
        lines.append(f"| {nm} | {x['hf']:.3f} | {x['calm']:.3f} | {x['b28']:.3f} | {x['b8']:.3f} | {x['roll']:.4f} | "
                     f"{x['b8_rot']:.4f} | {x['jello']:.3f} | {x['med1s']:.3f} | {x['crop']:.3f} | {x['lag']} | {wr} |")
    return '\n'.join(lines), dict(rows=rows, paired=comp)
