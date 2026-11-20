"""Gyro health (engine v7): detect and repair false single-axis gyro bursts in in-camera attitude streams.

The defect: DJI O4 Air Unit Pro units built from about Feb 2026 (and every O4 / O4 Lite) carry the TDK ICM-40609-D
gyro. Under motor vibration it records short false rotations on ONE sensor axis (a few ms, 0.25-12 deg), and the
camera's attitude fusion then pulls each false step back exponentially (tau ~ 12.5 s). A stabilizer that trusts the
attitude turns them into a jerk followed by seconds of slow sway. Public description and measurements: the o4fix
report (github.com/vadimbryl/o4fix, MIT, 2026-10); the detection rule and default thresholds below follow that
description (impulse 60 deg/s vs a 61 ms running median, axis purity 0.6, 2-25 ms wide, >= 0.25 deg, bursts merged
across 80 ms or 120 ms of jittery gap, straight-line replacement, pull-back time constant 12.5 s). This is an
independent implementation on Stillpoint's de-duplicated, camera-frame 1 kHz attitude (the camera frame is an axis
permutation of the body frame, so 'one axis' is preserved).

Repair (repair_attitude):
1. body rates w_i = log(q_i^-1 q_{i+1}) / dt_i, deg/s (true per-sample dt);
2. impulses: one axis departs from its running median by > impulse_dps while both other axes stay below purity x
   that departure; each run is widened while the departure is > impulse_dps / 5, kept if min_width <= width <=
   max_width and |area| >= min_area_deg; runs on one axis merge into a burst across short gaps (or longer ones that
   jitter sample to sample like false content: a real manoeuvre is smooth at 1 kHz);
3. each burst is replaced by a straight line between the median rates just before and after it;
4. the fusion pull-back of every removed false step s(t) (a first-order decay ds/dt = r(t) - s/tau, r = the removed
   rate) is removed as well: rate += s/tau;
5. the corrected rates are integrated back to quaternions on the same samples (exact identity when nothing changed).
No low-pass is applied: the smoother and the closed loop handle HF, and the burst list stays explainable.

The summary (`health_summary`) is what the app shows: status, bursts per minute, total false rotation removed, the
worst bursts with their times, and a plain-language message.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
from scipy.ndimage import median_filter

from .geom import qexp, qfix_sign, qlog, qmul, qconj, qnormalize

__all__ = ['GyroHealthParams', 'body_rates', 'integrate_rates', 'detect_bursts', 'remove_pullback',
           'repair_attitude', 'repair_telemetry', 'health_summary', 'camera_checked']


@dataclass
class GyroHealthParams:
    impulse_dps: float = 60.0
    purity: float = 0.6
    median_ms: float = 61.0
    pad_samples: int = 3
    min_width_ms: float = 2.0
    max_width_ms: float = 25.0
    min_area_deg: float = 0.25
    merge_ms: float = 80.0
    noisy_merge_ms: float = 120.0
    edge_ms: float = 15.0
    pullback_tau_s: float = 12.5        # 0 = do not remove the pull-back
    cameras: tuple = ('O4 Pro', 'O4 Air Unit', 'O4 Lite')   # substrings of Telemetry.camera that are checked
    repair: bool = True                 # False = detect + report only
    min_bursts_to_repair: int = 1


@dataclass
class Burst:
    start: int                 # first sample (inclusive)
    end: int                   # last sample (inclusive)
    axis: int                  # camera axis 0/1/2 (pitch x, yaw y, roll z)
    area_deg: float            # rotation removed (deg, signed)
    t_s: float = 0.0           # video-timeline time of the burst centre


def camera_checked(camera: str, prm: GyroHealthParams) -> bool:
    return any(c and c in str(camera) for c in prm.cameras)


def body_rates(t: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rates (N-1,3) deg/s camera frame, dt (N-1,) s) between consecutive attitude samples."""
    q = qfix_sign(np.asarray(q, dtype=np.float64))
    dt = np.diff(np.asarray(t, dtype=np.float64))
    w = qlog(qmul(qconj(q[:-1]), q[1:])) / np.maximum(dt, 1e-9)[:, None]
    return np.rad2deg(w), dt


def integrate_rates(q0: np.ndarray, rates_dps: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Inverse of body_rates: q_{i+1} = q_i Exp(w_i dt_i)."""
    inc = qexp(np.deg2rad(rates_dps) * dt[:, None])                       # (N-1,4)
    out = np.empty((len(inc) + 1, 4))
    out[0] = q0
    # sequential product in blocks (exact enough in float64; renormalised every block)
    cur = np.asarray(q0, dtype=np.float64)
    for i in range(len(inc)):
        cur = qmul(cur, inc[i])
        if i % 1024 == 1023:
            cur = qnormalize(cur)
        out[i + 1] = cur
    return qnormalize(out)


def _mergeable(gap_rates: np.ndarray, merge_n: int, noisy_n: int, thr: float) -> bool:
    gap = len(gap_rates) - 1
    if gap <= merge_n:
        return True
    return gap <= noisy_n and float(np.abs(np.diff(gap_rates)).mean()) > thr / 8.0


def detect_bursts(rates: np.ndarray, rate_hz: float, prm: GyroHealthParams) -> tuple[np.ndarray, list[Burst]]:
    """False single-axis bursts in body rates (N,3) deg/s -> (cleaned rates, bursts)."""
    n = len(rates)
    cleaned = np.array(rates, dtype=np.float64, copy=True)
    bursts: list[Burst] = []
    if n < 16:
        return cleaned, bursts
    ms = rate_hz / 1000.0
    win = int(prm.median_ms * ms) | 1
    base = median_filter(rates, size=(win, 1), mode='nearest')
    dev = np.abs(rates - base)
    thr = prm.impulse_dps
    merge_n, noisy_n = int(prm.merge_ms * ms), int(prm.noisy_merge_ms * ms)
    edge = max(int(prm.edge_ms * ms), 1)
    last = n - 1
    for ax in range(3):
        other = np.max(np.delete(dev, ax, axis=1), axis=1)
        hit = np.flatnonzero((dev[:, ax] > thr) & (other < prm.purity * dev[:, ax]))
        if len(hit) == 0:
            continue
        spans = []
        for run in np.split(hit, np.flatnonzero(np.diff(hit) > 2) + 1):
            a, b = int(run[0]), int(run[-1])
            while a > 0 and dev[a - 1, ax] > thr / 5:
                a -= 1
            while b < last and dev[b + 1, ax] > thr / 5:
                b += 1
            width = (b - a + 1) / ms
            area = float((rates[a:b + 1, ax] - base[a:b + 1, ax]).sum() / rate_hz)
            half = 0.5 / ms                       # half a sample of tolerance (the rate is never exactly nominal)
            if prm.min_width_ms - half <= width <= prm.max_width_ms + half and abs(area) >= prm.min_area_deg:
                spans.append([max(a - prm.pad_samples, 0), min(b + prm.pad_samples, last)])
        merged: list[list[int]] = []
        for a, b in sorted(spans):
            if merged and (a <= merged[-1][1] or _mergeable(rates[merged[-1][1]:a + 1, ax], merge_n, noisy_n, thr)):
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            pre = rates[max(a - edge, 0):a, ax]
            post = rates[b + 1:b + 1 + edge, ax]
            r0 = float(np.median(pre)) if len(pre) else None
            r1 = float(np.median(post)) if len(post) else None
            if r0 is None and r1 is None:
                continue
            r0 = r1 if r0 is None else r0
            r1 = r0 if r1 is None else r1
            line = np.linspace(r0, r1, b - a + 1)
            bursts.append(Burst(a, b, ax, float((rates[a:b + 1, ax] - line).sum() / rate_hz)))
            cleaned[a:b + 1, ax] = line
    bursts.sort(key=lambda z: z.start)
    return cleaned, bursts


def remove_pullback(rates: np.ndarray, removed: np.ndarray, dt: np.ndarray, tau_s: float) -> np.ndarray:
    """Add back the fusion's pull-back of the removed false steps: s' = r - s/tau (per axis), rate += s/tau."""
    if not tau_s or tau_s <= 0:
        return rates
    from scipy.signal import lfilter
    dtm = float(np.median(dt))
    step = lfilter([dtm], [1.0, -np.exp(-dtm / tau_s)], np.asarray(removed, dtype=np.float64), axis=0)
    return np.asarray(rates, dtype=np.float64) + step / tau_s
    s = np.zeros(3)
    decay = np.exp(-dt / tau_s)
    i0 = int(nz[0])
    for i in range(i0, len(out)):
        s = s * decay[i] + removed[i] * dt[i]
        if not np.any(np.abs(s) > 1e-9):
            # nothing pending: jump to the next removal
            nxt = nz[nz > i]
            if len(nxt) == 0:
                break
            continue
        out[i] += s / tau_s
    return out


def repair_attitude(t: np.ndarray, q: np.ndarray, prm: Optional[GyroHealthParams] = None
                    ) -> tuple[np.ndarray, list[Burst], dict]:
    """Repair one continuous attitude stream. Returns (q_new (N,4), bursts, info)."""
    prm = prm or GyroHealthParams()
    t = np.asarray(t, dtype=np.float64)
    q = qfix_sign(np.asarray(q, dtype=np.float64))
    if len(t) < 32:
        return q.copy(), [], dict(rate_hz=None)
    w, dt = body_rates(t, q)
    rate = float(1.0 / np.median(dt))
    cleaned, bursts = detect_bursts(w, rate, prm)
    for b in bursts:
        b.t_s = float(0.5 * (t[b.start] + t[min(b.end + 1, len(t) - 1)]))
    info = dict(rate_hz=rate)
    if not bursts or not prm.repair or len(bursts) < prm.min_bursts_to_repair:
        return q.copy(), bursts, info
    removed = w - cleaned
    cleaned = remove_pullback(cleaned, removed, dt, prm.pullback_tau_s)
    q_new = integrate_rates(q[0], cleaned, dt)
    q_new = qfix_sign(q_new)
    if q_new[0] @ q[0] < 0:
        q_new = -q_new
    ang = np.rad2deg(np.linalg.norm(qlog(qmul(qconj(q), q_new)), axis=1))
    info.update(max_change_deg=float(ang.max()), rms_change_deg=float(np.sqrt(np.mean(ang ** 2))))
    return q_new, bursts, info


def _streams(t: np.ndarray, gap_factor: float = 3.0) -> list[tuple[int, int]]:
    """Continuous [a, b) sample ranges (split at gaps > gap_factor x the median spacing)."""
    dt = np.diff(t)
    if len(dt) == 0:
        return [(0, len(t))]
    cut = np.flatnonzero(dt > gap_factor * np.median(dt)) + 1
    edges = np.r_[0, cut, len(t)]
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def repair_telemetry(tel, prm: Optional[GyroHealthParams] = None, force: bool = False):
    """(tel', report). Checks cameras matching prm.cameras (or every high-rate stream with force=True); repairs the
    attitude (imu_q, and gravity_q when it is the same fused stream) when bursts are found and prm.repair."""
    prm = prm or GyroHealthParams()
    rep = dict(checked=False, camera=str(tel.camera))
    if not tel.has_highrate or not (force or camera_checked(tel.camera, prm)):
        rep['status'] = 'not_checked'
        rep['reason'] = 'no high-rate attitude' if not tel.has_highrate else 'camera not affected by this defect'
        return tel, rep
    rep['checked'] = True
    t = np.asarray(tel.imu_t, dtype=np.float64)
    q = np.asarray(tel.imu_q, dtype=np.float64)
    q_new = q.copy()
    bursts: list[Burst] = []
    infos = []
    for a, b in _streams(t):
        qa, ba, ia = repair_attitude(t[a:b], q[a:b], prm)
        for z in ba:
            z.start += a
            z.end += a
        q_new[a:b] = qa
        bursts += ba
        infos.append(ia)
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    rep.update(n_bursts=len(bursts), duration_s=dur, streams=len(infos),
               rate_hz=infos[0].get('rate_hz') if infos else None,
               bursts=[dict(t_s=round(z.t_s, 4), axis='xyz'[z.axis], deg=round(z.area_deg, 3),
                            ms=round((z.end - z.start + 1) / max(infos[0].get('rate_hz') or 1000.0, 1.0) * 1e3, 1))
                       for z in bursts],
               max_change_deg=max([i.get('max_change_deg', 0.0) for i in infos], default=0.0),
               params={k: getattr(prm, k) for k in prm.__dataclass_fields__ if k != 'cameras'})
    repaired = bool(bursts) and prm.repair and len(bursts) >= prm.min_bursts_to_repair
    rep['repaired'] = repaired
    if not repaired:
        return tel, rep
    extra = dict(tel.extra)
    extra['gyro_repair'] = dict(n_bursts=len(bursts))
    g = tel.gravity_q
    if g is not None and np.shape(g) == np.shape(q) and np.allclose(g, q):
        g = q_new
    return replace(tel, imu_q=q_new, gravity_q=g, extra=extra), rep


def health_summary(rep: dict, vision: Optional[dict] = None) -> dict:
    """The app-facing 'gyro health' card from a repair_telemetry report (+ optional vision check counts)."""
    out = dict(status=rep.get('status'), checked=bool(rep.get('checked')), camera=rep.get('camera'))
    if not rep.get('checked'):
        out['status'] = 'not_checked'
        out['message'] = 'Gyro health check not needed for this camera.'
        out['reason'] = rep.get('reason')
        return out
    n = int(rep.get('n_bursts', 0))
    mins = max(float(rep.get('duration_s') or 0.0) / 60.0, 1e-9)
    degs = [abs(b['deg']) for b in rep.get('bursts', [])]
    out.update(n_bursts=n, bursts_per_min=round(n / mins, 2), false_rotation_deg_total=round(float(sum(degs)), 2),
               max_burst_deg=round(max(degs, default=0.0), 2), repaired=bool(rep.get('repaired')),
               worst=sorted(rep.get('bursts', []), key=lambda b: -abs(b['deg']))[:5],
               max_attitude_change_deg=round(float(rep.get('max_change_deg') or 0.0), 2))
    if vision:
        out['vision'] = vision
    if n == 0:
        out['status'] = 'healthy'
        out['message'] = 'No false gyro bursts found.'
    else:
        out['status'] = 'false_bursts_repaired' if out['repaired'] else 'false_bursts_found'
        out['message'] = (f'This unit\'s gyro recorded {n} false rotation burst{"s" if n != 1 else ""} '
                          f'({out["false_rotation_deg_total"]:.1f} deg in total, largest {out["max_burst_deg"]:.1f} deg). '
                          'This is a known O4 Pro / O4 gyro fault under motor vibration (TDK ICM-40609-D). '
                          + ('They were removed before stabilizing.' if out['repaired'] else 'They were not removed.'))
    return out
