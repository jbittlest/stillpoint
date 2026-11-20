"""Jump guard (engine v7, stillpoint.jumpguard) on synthetic plans with a simulated preview measurement.

Model (closedloop.py): preview content of frame k looks like a camera with orientation W_k = R_true_k M_k, where
M_k = R_est_k^T V_k is the plan's virtual->camera row matrix. With a static virtual path the measured pair residual
is log(W_k^T W_{k+1}). A FALSE gyro step (R_est steps, the camera did not) shows as a residual spike equal to the
plan's own event; a REAL jolt (both step) shows nothing.
"""
from __future__ import annotations

import numpy as np

from stillpoint.geom import Lens, mat_to_quat, qexp, qlog, qmul, qconj, quat_to_mat
from stillpoint.jumpguard import (JumpGuardParams, apply_eps, jump_guard_plan, plan_axis_px, plan_events,
                                  select_candidates, step_eps)
from stillpoint.types import Plan

F, ROWS, FS = 240, 4, 60.0
OUT_W, OUT_H, FX = 1920, 1080, 1000.0


def _plan(r_est_rv: np.ndarray) -> Plan:
    """Plan whose camera estimate is Exp(r_est_rv[k]) (virtual path = identity)."""
    M = np.transpose(quat_to_mat(qexp(r_est_rv)), (0, 2, 1))                 # R_est^T V, V = I
    rm = np.repeat(M[:, None], ROWS, axis=1)
    lens = Lens('pinhole', FX, FX, (OUT_W - 1) / 2, (OUT_H - 1) / 2, np.zeros(4), OUT_W, OUT_H)
    return Plan(src_w=OUT_W, src_h=OUT_H, out_w=OUT_W, out_h=OUT_H, lens=lens, frame_pts=np.arange(F) / FS,
                out_fx=np.full(F, FX), row_mats=rm, virt_q=np.tile([1.0, 0, 0, 0], (F, 1)), meta={})


def _measurer(r_true_rv: np.ndarray, noise_rad: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    Rt = quat_to_mat(qexp(r_true_rv))
    calls = []

    def measure(plan: Plan, recs):
        W = np.einsum('fij,fjk->fik', Rt, plan.row_mats[:, ROWS // 2])
        q = mat_to_quat(W)
        err = np.full((F - 1, 3), np.nan)
        conf = np.zeros(F - 1)
        meas = np.zeros(F - 1, bool)
        recs = np.asarray(recs)
        s = set(recs.tolist())
        for k in recs:
            if k + 1 in s and k + 1 < F:
                err[k] = qlog(qmul(qconj(q[k]), q[k + 1])) + rng.normal(0, noise_rad, 3)
                conf[k] = 0.9
                meas[k] = True
        calls.append(len(recs))
        return dict(err=err, conf=conf, measured=meas)

    measure.calls = calls
    return measure


def _jitter(seed=1, amp=2e-4):
    rng = np.random.default_rng(seed)
    t = np.arange(F) / FS
    return np.stack([amp * np.sin(2 * np.pi * (3 + i) * t + rng.uniform(0, 6)) for i in range(3)], 1)


def test_false_gyro_step_is_removed():
    shake = _jitter()
    a = np.array([0.0, 1.6 / FX, 0.0])                     # 1.6 px (1920-eq) false yaw step at frame 120
    est = shake.copy()
    est[121:] += a
    plan = _plan(est)
    meas = _measurer(shake, noise_rad=0.02 / FX)
    ax = plan_axis_px(plan)
    rot, _ = plan_events(plan, ax)
    assert np.linalg.norm(rot[120]) > 1.2
    new, rep = jump_guard_plan(plan, meas, FS, JumpGuardParams())
    assert rep['n_fixed'] == 1 and rep['fixes'][0]['pair'] == 120
    after = meas(new, np.arange(F))
    e = np.nan_to_num(after['err']) * ax
    jump = np.linalg.norm(e[120] - np.median(e[116:125], axis=0))
    assert jump < 0.15, jump
    # the fix fades out slowly (no new one-frame step anywhere)
    v = np.linalg.norm(np.diff(e, axis=0), axis=1)
    assert v[110:].max() < 0.3


def test_real_jolt_is_kept():
    shake = _jitter()
    a = np.array([1.5 / FX, 0.0, 0.0])
    est = shake.copy()
    est[121:] += a
    true = est.copy()                                     # the camera really moved: the image shows no residual
    plan = _plan(est)
    new, rep = jump_guard_plan(plan, _measurer(true, 0.02 / FX), FS, JumpGuardParams())
    assert rep['n_candidates'] >= 1
    assert rep['n_fixed'] == 0
    assert np.array_equal(new.row_mats, plan.row_mats)


def test_one_frame_blip_and_wrong_direction_measurement():
    shake = _jitter()
    est = shake.copy()
    est[61] += np.array([0.0, 0.0, 2.0 / 635.0])           # one-frame false roll blip (~2 px)
    plan = _plan(est)
    meas = _measurer(shake, noise_rad=0.01 / FX)
    new, rep = jump_guard_plan(plan, meas, FS, JumpGuardParams())
    assert rep['n_fixed'] == 2
    ax = plan_axis_px(plan)
    e = np.nan_to_num(meas(new, np.arange(F))['err']) * ax
    assert np.abs(e[58:64]).max() < 0.2
    # a measurement that disagrees with the plan's event (e.g. parallax) is not 'fixed'
    est2 = shake.copy()
    est2[121:] += np.array([0.0, 1.5 / FX, 0.0])
    true2 = shake.copy()
    true2[121:] += np.array([0.0, 3.0 / FX, 0.0])          # image moved twice as much, other way round
    _, rep2 = jump_guard_plan(_plan(est2), _measurer(true2, 0.0), FS, JumpGuardParams())
    assert rep2['n_fixed'] == 0


def test_budget_segments_and_eps_shape():
    rot = np.zeros((F - 1, 3))
    rot[[10, 50, 51, 100, 150], 1] = [0.7, 2.0, 0.9, 1.0, 3.0]
    prm = JumpGuardParams(max_frac=3 / (F - 1))
    c = select_candidates(rot, np.zeros(F - 1), prm, segments=[(0, 99), (100, F - 1)])
    assert c.tolist() == [50, 51, 150]                     # 100 is next to a shot boundary; budget = 3 largest
    eps = step_eps(F, [dict(pair=10, spike_rad=[0, 1e-3, 0])], FS, 0.5)
    assert np.all(eps[:11] == 0) and eps[11, 1] == 1e-3
    assert np.all(np.diff(eps[11:, 1]) <= 0) and eps[11 + 31:, 1].max() == 0.0
    p = _plan(np.zeros((F, 3)))
    q = apply_eps(p, np.zeros((F, 3)))
    assert np.array_equal(q.row_mats, p.row_mats)


def test_vibration_events_are_not_candidates():
    rot = np.zeros((F - 1, 3))
    rot[60:100, 2] = np.where(np.arange(40) % 2, 1.2, -1.2)    # a vibration burst: every pair is an 'event'
    rot[150, 2] = 1.5                                         # an isolated event
    c = select_candidates(rot, np.zeros(F - 1), JumpGuardParams(), segments=None)
    assert c.tolist() == [150]
