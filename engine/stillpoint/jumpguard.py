"""Jump guard (engine v7): remove single-frame steps of the FINAL plan that the image does not confirm.

Why: single-frame jumps > 1 px that neither the original nor Gyroflow has are the most common gate failure on every
camera (v6: O3 13 in 10 windows, OA4 3 in 5, O4 Pro 6 in 4; mesh residual raised the O3 count 8 -> 18). Their
source is a one-frame event of the plan itself -- a gyro sample the picture does not share (O4 Pro false bursts,
held / dropped samples), a closed-loop correction step or a mesh-offset step: the plan then rotates the view by an
event the camera never made, and the output shows it.

Method (a verification pass on the finished plan, before the fill pass):
1. Candidates: the one-frame event the plan imposes on the view at each pair -- the velocity outlier of the
   virtual->camera rotation of the centre row (closedloop.gyro_event_vectors; it contains the gyro's and the
   corrections' events) plus the mesh's mean-offset step. Pairs above `cand_px` (1920-eq px) that are isolated
   (>= iso_ratio x the median event around them: inside a vibration burst the events alternate every frame, and
   removing one of them only makes its neighbours stand out), at most `max_frac` of the pairs (largest first).
2. Measure: the analysis' own preview residual (pipeline.measure_plan: rectilinear 960-px previews of the plan,
   DIS + ECC rotation) on each candidate pair and `context` pairs either side.
3. Decide: spike = residual(k) - median(residual of the trusted neighbours). It is a jump the image refutes when it
   is > `fix_px`, stands out from the neighbours' spread (`z` x MAD), every pair involved is trusted
   (conf >= conf_min), it points the way the plan's own event does (cos >= cos_min, when the event is mainly
   rotational) and it is no larger than gain_max x the plan's event (+ slack): a residual spike the plan cannot
   explain is a measurement failure, not a jump.
4. Fix: the view is rotated back by the spike from the next frame on, faded out over `decay_s` (raised cosine:
   the return is < 1 Hz, which the HF judge and a viewer do not see). In plan terms every row matrix of frame f
   becomes M_f @ Exp(-eps_f) (eps in the virtual frame); the virtual path, the crop solution and the mesh stay.
   A one-frame blip (two opposite spikes) becomes a one-frame correction.
5. Verify (`verify`): the candidate pairs are measured again on the fixed plan; a fix whose spike did not shrink
   below `verify_ratio` of the original is reverted (then the plan is rebuilt once more, unverified).

Cost: two measurement passes over ~(2 context + 2) frames per candidate, decoded by the analysis' FrameStream.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np
from scipy.ndimage import median_filter

from .closedloop import R_ROLL_1920, gyro_event_vectors
from .geom import mat_to_quat, qexp, qfix_sign, quat_to_mat
from .types import Plan

__all__ = ['JumpGuardParams', 'plan_axis_px', 'plan_events', 'select_candidates', 'find_spikes', 'step_eps',
           'apply_eps', 'jump_guard_plan']


@dataclass
class JumpGuardParams:
    cand_px: float = 0.6         # candidate: plan-imposed one-frame event (1920-eq px)
    iso_ratio: float = 2.5       # ... that is ISOLATED: >= iso_ratio x the median event over +-iso_half pairs (in
    iso_half: int = 10           # vibration the events alternate every frame; fixing one of them made its neighbours
                                 # stand out -- DJI_0028 38-58: 4 fixes, judge jumps 3 -> 4, calm 0.42 -> 0.50)
    max_frac: float = 0.06       # ... at most this fraction of the pairs (largest first)
    max_pairs: int = 3000        # ... and at most this many
    context: int = 2             # measured pairs either side of a candidate
    fix_px: float = 0.5          # minimum spike (1920-eq px) that is fixed
    z: float = 3.0               # spike >= z x the neighbours' MAD-sigma
    conf_min: float = 0.35       # every pair used must be at least this trusted
    cos_min: float = 0.5         # spike direction vs the plan's own event (rotational events)
    gain_max: float = 1.5        # spike <= gain_max x |plan event| + slack_px
    slack_px: float = 0.3
    decay_s: float = 0.6         # the fix fades out over this time (raised cosine)
    verify: bool = True
    verify_ratio: float = 0.7    # keep a fix only when the re-measured spike is < this x the original


def plan_axis_px(plan: Plan) -> np.ndarray:
    """rad -> 1920-eq px for (pitch, yaw, roll) at the plan's output focal (eval's convention)."""
    f1920 = float(np.min(plan.out_fx)) * 1920.0 / float(plan.out_w)
    return np.array([f1920, f1920, R_ROLL_1920])


def _v2c_quats(plan: Plan) -> np.ndarray:
    """Per-frame virtual->camera rotation of the centre row (the row matrices are M = R_cam^T R_virtual)."""
    jc = plan.n_rows // 2
    return qfix_sign(mat_to_quat(np.asarray(plan.row_mats[:, jc], dtype=np.float64)))


def plan_events(plan: Plan, ax: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """(rot (P,3) virtual-frame px, mesh (P,) px): the one-frame event the plan imposes on the view per pair --
    rotation (gyro + corrections, closedloop.gyro_event_vectors) and the velocity outlier of the mesh's mean
    offset (1920-eq px)."""
    ax = plan_axis_px(plan) if ax is None else ax
    F = plan.n_frames
    rot = gyro_event_vectors(_v2c_quats(plan), ax) if F >= 2 else np.zeros((0, 3))
    mesh_ev = np.zeros(max(F - 1, 0))
    m = getattr(plan, 'mesh', None)
    if m is not None and np.asarray(m).size and F >= 8:
        mm = np.asarray(m, dtype=np.float64).mean(axis=(1, 2)) * (1920.0 / plan.out_w)     # (F,2)
        v = np.diff(mm, axis=0)
        mesh_ev = np.linalg.norm(v - median_filter(v, size=(7, 1), mode='nearest'), axis=1)
    return rot, mesh_ev


def select_candidates(rot: np.ndarray, mesh_ev: np.ndarray, prm: JumpGuardParams,
                      segments: Optional[list] = None) -> np.ndarray:
    """Pair indices whose plan event exceeds cand_px (largest first, within the budget), sorted."""
    P = len(rot)
    if P < 2 * prm.context + 3:
        return np.zeros(0, np.int64)
    mag = np.linalg.norm(rot, axis=1) + mesh_ev
    mag[:prm.context] = 0.0
    mag[P - prm.context:] = 0.0
    for a, b in (segments or []):                     # never across / next to a shot boundary
        a = int(a)
        if 0 < a < P + 1:
            mag[max(a - 1 - prm.context, 0):min(a + prm.context, P)] = 0.0
    if prm.iso_ratio > 0:
        h = int(prm.iso_half)
        pad = np.pad(mag, h, mode='edge')
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * h + 1)
        ring = np.delete(win, [h - 1, h, h + 1], axis=1)
        mag = np.where(mag >= prm.iso_ratio * np.median(ring, axis=1), mag, 0.0)
    budget = int(min(prm.max_pairs, max(1, round(prm.max_frac * P))))
    idx = np.flatnonzero(mag > prm.cand_px)
    if len(idx) > budget:
        idx = idx[np.argsort(-mag[idx])[:budget]]
    return np.sort(idx).astype(np.int64)


def candidate_records(pairs: np.ndarray, context: int, F: int) -> np.ndarray:
    """Frames to render so that every candidate pair and `context` pairs either side are measured."""
    if len(pairs) == 0:
        return np.zeros(0, np.int64)
    m = np.zeros(F, bool)
    for k in pairs:
        m[max(int(k) - context, 0):min(int(k) + context + 2, F)] = True
    return np.flatnonzero(m).astype(np.int64)


def find_spikes(err: np.ndarray, conf: np.ndarray, measured: np.ndarray, pairs: np.ndarray, rot: np.ndarray,
                mesh_ev: np.ndarray, ax: np.ndarray, prm: JumpGuardParams) -> list[dict]:
    """Decide which candidate pairs carry a jump the image refutes. err (P,3) rad (virtual frame, NaN where not
    measured), conf (P,), measured (P,) bool. Returns [{pair, spike_rad (3,), spike_px, pred_px, cos, ...}]."""
    e = np.where(np.isfinite(err), err, np.nan) * ax[None, :]
    P = len(e)
    out = []
    for k in np.asarray(pairs, dtype=np.int64):
        k = int(k)
        if not (0 <= k < P) or not measured[k] or conf[k] < prm.conf_min or not np.all(np.isfinite(e[k])):
            continue
        nb = [j for j in range(k - prm.context, k + prm.context + 1)
              if j != k and 0 <= j < P and measured[j] and conf[j] >= prm.conf_min and np.all(np.isfinite(e[j]))]
        if len(nb) < 2:
            continue
        en = e[nb]
        base = np.median(en, axis=0)
        s = e[k] - base
        sp = float(np.linalg.norm(s))
        mad = float(np.median(np.linalg.norm(en - base[None, :], axis=1))) * 1.4826
        pr = rot[k]
        prn = float(np.linalg.norm(pr))
        me = float(mesh_ev[k])
        cos = float(s @ pr / max(sp * prn, 1e-12)) if prn > 0 else 0.0
        rec = dict(pair=k, spike_px=sp, pred_px=prn, mesh_px=me, cos=cos, mad_px=mad,
                   spike_rad=(s / ax).tolist(), conf=float(conf[k]))
        ok = sp > prm.fix_px and sp >= prm.z * mad
        ok &= sp <= prm.gain_max * (prn + me) + prm.slack_px
        if prn >= 2.0 * me:                       # mainly a rotational event: the spike must point its way
            ok &= cos >= prm.cos_min
        rec['fix'] = bool(ok)
        out.append(rec)
    return out


def step_eps(F: int, fixes: list[dict], fs: float, decay_s: float) -> np.ndarray:
    """(F,3) virtual-frame rotation (rad) per frame: each fix's spike from frame pair+1 on, faded out over
    decay_s with a raised cosine."""
    eps = np.zeros((F, 3))
    nd = max(1, int(round(decay_s * fs)))
    ramp = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, nd + 1) / (nd + 1)))     # 1 -> 0 (exclusive)
    w = np.concatenate([[1.0], ramp])
    for f in fixes:
        a = int(f['pair']) + 1
        if a >= F:
            continue
        n = min(len(w), F - a)
        eps[a:a + n] += w[:n, None] * np.asarray(f['spike_rad'], dtype=np.float64)[None, :]
    return eps


def apply_eps(plan: Plan, eps: np.ndarray) -> Plan:
    """New plan with every row matrix of frame f right-multiplied by Exp(-eps_f) (the view rotated back by eps,
    eps in the virtual frame). virt_q / mesh / focal stay; only frames with eps != 0 change."""
    eps = np.asarray(eps, dtype=np.float64)
    nz = np.flatnonzero(np.any(eps != 0, axis=1))
    rm = np.array(plan.row_mats, dtype=np.float64, copy=True)
    if len(nz):
        R = quat_to_mat(qexp(-eps[nz]))                                     # (n,3,3)
        rm[nz] = np.einsum('frij,fjk->frik', rm[nz], R)
    return replace(plan, row_mats=rm, meta=dict(plan.meta))


def jump_guard_plan(plan: Plan, measure: Callable[[Plan, np.ndarray], dict], fs: float,
                    prm: Optional[JumpGuardParams] = None, segments: Optional[list] = None,
                    log: Optional[Callable[[str], None]] = None) -> tuple[Plan, dict]:
    """Run the guard on a finished plan. measure(plan, records) -> dense dict (err (P,3) rad, conf, measured) of
    the plan's preview residual on those records (pipeline: measure_plan + _dense). Returns (plan, report)."""
    prm = prm or JumpGuardParams()
    t0 = time.perf_counter()
    F = plan.n_frames
    ax = plan_axis_px(plan)
    rot, mesh_ev = plan_events(plan, ax)
    pairs = select_candidates(rot, mesh_ev, prm, segments)
    rep = dict(n_pairs=max(F - 1, 0), n_candidates=int(len(pairs)), n_fixed=0, n_reverted=0, fixes=[],
               params={k: getattr(prm, k) for k in prm.__dataclass_fields__})
    if len(pairs) == 0:
        rep['seconds'] = time.perf_counter() - t0
        return plan, rep
    recs = candidate_records(pairs, prm.context, F)
    rep['n_records'] = int(len(recs))
    d0 = measure(plan, recs)
    spk = find_spikes(d0['err'], d0['conf'], d0['measured'], pairs, rot, mesh_ev, ax, prm)
    fixes = [s for s in spk if s['fix']]
    rep['n_measured_candidates'] = len(spk)
    rep['n_spikes_over_fix_px'] = int(sum(s['spike_px'] > prm.fix_px for s in spk))
    if not fixes:
        rep['seconds'] = time.perf_counter() - t0
        return plan, rep
    new = apply_eps(plan, step_eps(F, fixes, fs, prm.decay_s))
    if prm.verify:
        fp = np.array(sorted({int(f['pair']) for f in fixes}), np.int64)
        d1 = measure(new, candidate_records(fp, prm.context, F))
        again = {s['pair']: s for s in find_spikes(d1['err'], d1['conf'], d1['measured'], fp, rot, mesh_ev, ax,
                                                   replace(prm, fix_px=0.0, z=0.0, gain_max=1e9, cos_min=-2.0))}
        kept = []
        for f in fixes:
            a = again.get(f['pair'])
            f['after_px'] = None if a is None else a['spike_px']
            if a is not None and a['spike_px'] < prm.verify_ratio * f['spike_px']:
                kept.append(f)
            else:
                rep['n_reverted'] += 1
        if len(kept) != len(fixes):
            new = apply_eps(plan, step_eps(F, kept, fs, prm.decay_s)) if kept else plan
        fixes = kept
    rep['n_fixed'] = len(fixes)
    rep['fixes'] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items() if k != 'spike_rad'}
                    for f in sorted(fixes, key=lambda f: -f['spike_px'])[:60]]
    rep['max_fixed_px'] = max([f['spike_px'] for f in fixes], default=0.0)
    rep['seconds'] = time.perf_counter() - t0
    if log:
        log(f'jump guard: {rep["n_candidates"]} candidates ({rep.get("n_records", 0)} frames), '
            f'{rep["n_spikes_over_fix_px"]} spikes > {prm.fix_px} px, fixed {rep["n_fixed"]}, reverted '
            f'{rep["n_reverted"]} ({rep["seconds"]:.0f}s)')
    return new, rep
