"""Engine v8 closed-loop options: three-frame delta measurement (residual._delta_fit / delta_flow), measurement time
alignment (pipeline.measurement_time_offsets), per-row-band corrections (pipeline.BandCorrection, delta_dense) and
the IMU high-frequency attenuation (plan_build.attenuate_imu_hf). Synthetic data only (no footage)."""
from __future__ import annotations

import cv2
import numpy as np

from stillpoint.geom import pinhole_K, qexp, qlog, qmul, qconj, quat_to_mat
from stillpoint.residual import ResidualParams, measure_residuals

W, H, F_ = 640, 360, 420.0
K = pinhole_K(F_, W, H)


def _world(seed=3, size=(1400, 2400)):
    rng = np.random.default_rng(seed)
    img = rng.random(size).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 1.0) + 0.5 * cv2.GaussianBlur(rng.random(size).astype(np.float32), (0, 0), 2.5)
    img = (img - img.min()) / (img.max() - img.min())
    return (img * 220 + 20).astype(np.float32)


WORLD = _world()
KW = pinhole_K(F_, WORLD.shape[1], WORLD.shape[0])


def _view(rv, shift=None):
    """Preview of the world plane seen by a camera rotated by rv (camera->world), optional extra flow field
    (parallax stand-in) added to the source lookup."""
    R = quat_to_mat(qexp(np.asarray(rv, float)))
    Hm = KW @ R @ np.linalg.inv(K)          # output pixel -> world pixel
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    X = Hm[0, 0] * xs + Hm[0, 1] * ys + Hm[0, 2]
    Y = Hm[1, 0] * xs + Hm[1, 1] * ys + Hm[1, 2]
    Z = Hm[2, 0] * xs + Hm[2, 1] * ys + Hm[2, 2]
    mx, my = (X / Z).astype(np.float32), (Y / Z).astype(np.float32)
    if shift is not None:
        mx = mx + shift[0]
        my = my + shift[1]
    out = cv2.remap(WORLD, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return np.clip(out, 1, 255).astype(np.uint8)


def test_delta_direct_recovers_rotation_change_and_cancels_parallax():
    r = [np.zeros(3), np.array([4e-4, -3e-4, 6e-4]), np.array([5e-4, 2e-4, -2e-4]), np.array([1e-4, 2e-4, -6e-4])]
    ys = np.mgrid[0:H, 0:W][0]
    par = np.where(ys > H / 2, 0.8, 0.0).astype(np.float32)       # constant-velocity 'parallax', lower half
    imgs = [(k, _view(r[k], shift=(par * (k - 1), np.zeros_like(par)))) for k in range(4)]
    res = measure_residuals(iter(imgs), K, None, params=ResidualParams(delta_flow=True, delta_method='direct'),
                            workers=1)
    assert np.isnan(res['delta_knots'][0]).all()
    for i in (1, 2):
        truth = (r[i + 1] - r[i]) - (r[i] - r[i - 1])
        d = res['delta_knots'][i]
        assert np.all(np.abs(d[1, :2] - truth[:2]) * F_ < 0.08), (i, d[1], truth)
        assert np.all(np.abs(d[0] - d[2]) * F_ < 0.1)        # row-independent rotation: knots agree


def test_measure_residuals_delta_flow_threads():
    rs = [np.array([0.0, 0.0, 0.0]), np.array([3e-4, 0.0, 0.0]), np.array([3e-4, 4e-4, 0.0]),
          np.array([1e-4, 4e-4, 5e-4])]
    frames = [(k, _view(rv)) for k, rv in enumerate(rs)]
    p = ResidualParams(delta_flow=True)
    res = measure_residuals(iter(frames), K, None, params=p, workers=2)
    assert 'delta_knots' in res and res['delta_knots'].shape == (3, 3, 3)
    assert np.isnan(res['delta_knots'][0]).all()          # first pair: no previous frame
    e = res['err_rotvec']
    for i in (1, 2):
        got = res['delta_knots'][i, 1]
        want = e[i] - e[i - 1]
        # DIS over-reads sub-pixel flow (~1.3x here): the flow delta has the right direction and rough size
        assert np.dot(got, want) > 0.6 * np.linalg.norm(got) * np.linalg.norm(want), (i, got, want)
        assert 0.5 < np.linalg.norm(got) / np.linalg.norm(want) < 2.0
    assert (res['delta_support'][1:] > 0).all()
    assert np.isfinite(res['y_eff']).all()


def test_band_correction_scaled_maps_records():
    from stillpoint.pipeline import BandCorrection
    t = np.array([0.0, 0.004, 0.008, 0.0167, 0.0207, 0.0247])
    v = np.arange(18, dtype=float).reshape(6, 3) * 1e-4
    c = BandCorrection(t, v, np.array([0, 0, 0, 1, 1, 1]))
    s = c.scaled(np.array([1.0, 0.0]))
    assert np.allclose(s.rotvec_knots[:3], v[:3]) and np.allclose(s.rotvec_knots[3:], 0.0)
    assert s(np.array([0.004])).shape == (1, 4)


def test_delta_dense_keeps_lf_from_single_and_hf_from_delta():
    from stillpoint.pipeline import delta_dense
    fs = 60.0
    P = 600
    t = np.arange(P) / fs
    hf = 2e-4 * np.sin(2 * np.pi * 15 * t)[:, None] * np.array([1.0, -0.5, 0.3])
    lf = 3e-4 * np.sin(2 * np.pi * 0.3 * t)[:, None] * np.array([1.0, 1.0, 1.0])
    true = hf + lf
    rng = np.random.default_rng(0)
    single = true + 5e-5 * rng.standard_normal((P, 3))            # noisy single-pair errors
    D = np.full((P, 3, 3), np.nan)
    D[1:] = np.diff(true, axis=0)[:, None, :]
    dense = dict(err=single, conf=np.ones(P), measured=np.ones(P, bool), delta_knots=D)
    out = delta_dense(dense, fs, (-0.35, 0.0, 0.35), 360, xover_hz=4.0)
    e = out['err'][20:-20] - true[20:-20]
    assert np.sqrt(np.mean(e ** 2)) < 3e-5
    assert out['band_err'].shape == (P, 3, 3) and out['y_eff'].shape == (P, 1)


def test_attenuate_imu_hf_identity_and_lowpass():
    from stillpoint.plan_build import attenuate_imu_hf
    from stillpoint.types import Telemetry
    fs = 2000.0
    t = np.arange(0, 4.0, 1 / fs)
    rv = np.c_[0.2 * np.sin(2 * np.pi * 0.5 * t), 0.01 * np.sin(2 * np.pi * 150 * t), 0.002 * np.sin(2 * np.pi * 5 * t)]
    q = qexp(rv)

    from stillpoint.geom import Lens
    tel = Telemetry(source='synthetic', camera='test', width=W, height=H, fps=60.0, frame_pts=np.zeros(1),
                    frame_t=np.zeros(1), exposure_s=np.zeros(1), readout_s=0.01,
                    lens=Lens('pinhole', F_, F_, (W - 1) / 2, (H - 1) / 2, np.zeros(4), W, H),
                    imu_t=t, imu_q=q, imu_rate=fs, has_highrate=True, eis_baked=False)
    assert attenuate_imu_hf(tel, 0.0) is tel
    assert attenuate_imu_hf(tel, 40.0, 1.0) is tel
    out = attenuate_imu_hf(tel, 40.0, 0.0)
    d = qlog(qmul(qconj(q), out.imu_q))
    m = slice(400, -400)
    # the 150 Hz yaw component is removed, the slow parts are kept
    assert np.abs(d[m, 1]).max() > 0.008
    assert np.abs(d[m, 0]).max() < 2e-3 and np.abs(d[m, 2]).max() < 1.5e-3
