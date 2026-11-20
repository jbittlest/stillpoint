"""Gyro health (engine v7, stillpoint.gyrohealth): false single-axis bursts + fusion pull-back (O4 Pro ICM-40609-D).

Synthetic 1 kHz attitude: smooth manoeuvres + prop-like vibration on every axis, then o4fix-style false bursts
(one axis, 2-20 ms, 0.4-12 deg) followed by the camera's exponential pull-back (tau 12.5 s). The repair must find
them, restore the attitude, and leave a clean stream bit-for-bit unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from stillpoint.geom import Lens, qconj, qlog, qmul
from stillpoint.gyrohealth import (GyroHealthParams, body_rates, detect_bursts, health_summary, integrate_rates,
                                   repair_attitude, repair_telemetry)
from stillpoint.types import Telemetry

RATE = 1000.0


def _clean(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    t = 10.0 + np.arange(n) / RATE
    w = np.zeros((n, 3))
    for ax in range(3):
        for f in (0.3, 0.8, 2.0):
            w[:, ax] += rng.uniform(5, 40) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6))
        w[:, ax] += 4.0 * np.sin(2 * np.pi * rng.uniform(150, 250) * t) + rng.normal(0, 1.5, n)
    q0 = np.array([1.0, 0, 0, 0])
    return t, integrate_rates(q0, w[:-1], np.diff(t)), w


def _inject(t, q, n_b=12, seed=1, tau=12.5):
    rng = np.random.default_rng(seed)
    w, dt = body_rates(t, q)
    false = np.zeros_like(w)
    starts = np.sort(rng.choice(np.arange(500, len(w) - 500), n_b, replace=False))
    truth = []
    for s in starts:
        ax, width = int(rng.integers(0, 3)), int(rng.integers(2, 20))
        deg = float(rng.choice([-1, 1]) * rng.uniform(0.4, 12.0))
        sh = np.hanning(width + 2)[1:-1]
        false[s:s + width, ax] += deg * sh / sh.sum() * RATE
        truth.append((s, ax, deg))
    dtm = float(np.median(dt))
    step = lfilter([dtm], [1, -np.exp(-dtm / tau)], false, axis=0)
    return integrate_rates(q[0], w + false - step / tau, dt), truth


def _err_deg(a, b):
    return np.rad2deg(np.linalg.norm(qlog(qmul(qconj(a), b)), axis=1))


def test_rates_roundtrip_exact():
    t, q, _ = _clean(5000)
    w, dt = body_rates(t, q)
    assert _err_deg(integrate_rates(q[0], w, dt), q).max() < 1e-9


def test_bursts_found_and_repaired():
    t, q, _ = _clean()
    bad, truth = _inject(t, q)
    assert _err_deg(bad, q).max() > 5.0
    fixed, bursts, info = repair_attitude(t, bad, GyroHealthParams())
    found = {(b.axis, int(round((b.start + b.end) / 2 / 50))) for b in bursts}
    hits = sum(any(abs(b.start - s) < 30 and b.axis == ax for b in bursts) for s, ax, _ in truth)
    assert hits >= len(truth) - 1, (hits, truth, found)
    assert len(bursts) <= len(truth) + 1
    assert _err_deg(fixed, q).max() < 0.5
    w0, _ = body_rates(t, q)
    w1, _ = body_rates(t, fixed)
    assert np.percentile(np.abs(w1 - w0), 99.9) < 20.0


def test_clean_stream_is_untouched_and_real_multi_axis_jolt_kept():
    t, q, w = _clean(30000, seed=3)
    fixed, bursts, _ = repair_attitude(t, q, GyroHealthParams())
    assert bursts == [] and np.array_equal(fixed, q)
    # a real crash-like jolt moves several axes at once: not a single-axis burst
    w2 = w.copy()
    w2[15000:15008] += np.array([900.0, 700.0, 800.0])
    q2 = integrate_rates(q[0], w2[:-1], np.diff(t))
    _, b2, _ = repair_attitude(t, q2, GyroHealthParams())
    assert b2 == []


def test_detect_bursts_tolerates_off_nominal_rate():
    w = np.random.default_rng(0).normal(0, 3, (5000, 3))
    w[1000:1002, 2] -= 3800.0                               # 2-sample (2 ms) burst
    _, b = detect_bursts(w, 1000.0000004, GyroHealthParams())
    assert len(b) == 1 and b[0].axis == 2 and abs(b[0].area_deg + 7.6) < 0.3


def _tel(t, q, camera='DJI O4 Pro'):
    lens = Lens('kb4', 1000.0, 1000.0, 959.5, 539.5, np.zeros(4), 1920, 1080)
    ft = np.arange(t[0] + 0.1, t[-1] - 0.1, 1 / 59.94)
    return Telemetry(source='synthetic', camera=camera, width=1920, height=1080, fps=59.94, frame_pts=ft,
                     frame_t=ft, exposure_s=np.full(len(ft), 0.002), readout_s=0.015, lens=lens, imu_t=t, imu_q=q,
                     imu_rate=RATE, has_highrate=True, eis_baked=False, gravity_q=q, segments=[(0, len(ft) - 1)])


def test_repair_telemetry_and_summary():
    t, q, _ = _clean(40000, seed=5)
    bad, truth = _inject(t, q, n_b=6, seed=7)
    tel = _tel(t, bad)
    tel2, rep = repair_telemetry(tel)
    assert rep['checked'] and rep['repaired'] and rep['n_bursts'] >= 5
    assert tel2.gravity_q is tel2.imu_q
    assert _err_deg(tel2.imu_q, q).max() < 0.5
    s = health_summary(rep)
    assert s['status'] == 'false_bursts_repaired' and s['n_bursts'] == rep['n_bursts']
    assert 'ICM-40609-D' in s['message'] and len(s['worst']) <= 5 and s['bursts_per_min'] > 0
    # other cameras are not checked; a healthy O4 clip comes back unchanged
    tel_o3, rep_o3 = repair_telemetry(_tel(t, bad, camera='DJI O3 (FC8383)'))
    assert tel_o3.imu_q is bad and health_summary(rep_o3)['status'] == 'not_checked'
    tel_ok, rep_ok = repair_telemetry(_tel(t, q))
    assert tel_ok.imu_q is q and health_summary(rep_ok)['status'] == 'healthy'
