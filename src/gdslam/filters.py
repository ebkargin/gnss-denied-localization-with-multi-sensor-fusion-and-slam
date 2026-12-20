from __future__ import annotations

import numpy as np

from . import se2
from .ekf import CLONE, IB, ISL, ISR, IV, IW, N, NOISE, POSE, SCALE, PoseEKF

ANGLES = (2, CLONE.stop - 1)


def _sqrtm_psd(P):
    w, U = np.linalg.eigh(0.5 * (P + P.T))
    return U * np.sqrt(np.clip(w, 0.0, None))


class PoseUKF(PoseEKF):
    @staticmethod
    def _sigma(x, P, ang):
        n = len(x)
        L = _sqrtm_psd(P) * np.sqrt(n)
        X = np.vstack([x + L.T, x - L.T])
        for a in ang:
            X[:, a] = se2.wrap(X[:, a])
        return X

    @staticmethod
    def _mean(Y, ang):
        m = Y.mean(axis=0)
        for a in ang:
            m[a] = np.arctan2(np.sin(Y[:, a]).mean(), np.cos(Y[:, a]).mean())
        return m

    @staticmethod
    def _dev(Y, m, ang):
        D = Y - m
        for a in ang:
            D[:, a] = se2.wrap(D[:, a])
        return D

    def _state_angles(self, n):
        return [a for a in ANGLES if a < n]

    def _innovation(self, x, P, h, H, z, R, ang):
        sa = self._state_angles(len(x))
        X = self._sigma(x, P, sa)
        Z = np.array([h(xi) for xi in X])
        zm = self._mean(Z, ang)
        DZ = self._dev(Z, zm, ang)
        DX = self._dev(X, x, sa)
        w = 1.0 / len(X)
        S = w * DZ.T @ DZ + R
        C = w * DX.T @ DZ
        y = z - zm
        y[ang] = se2.wrap(y[ang])
        return y, S, C

    def propagate_pose(self, dt: float):
        sa = self._state_angles(N)
        X = self._sigma(self.x, self.P, sa)
        th, v, w = X[:, 2], X[:, IV], X[:, IW]
        thm = th + 0.5 * w * dt
        X[:, 0] += v * dt * np.cos(thm)
        X[:, 1] += v * dt * np.sin(thm)
        X[:, 2] = se2.wrap(th + w * dt)
        m = self._mean(X, sa)
        D = self._dev(X, m, sa)
        self.x = m
        self.P = D.T @ D / len(X)


class PosePF:
    def __init__(self, pose0, cfg: dict, seed: int = 0):
        self.cfg = cfg
        self.n = int(cfg.get("pf_particles", 2000))
        self.rng = np.random.default_rng(seed)
        n = self.n
        p = cfg.get("init_pos_std", 0.01)
        self.pts = np.tile(np.asarray(pose0, float), (n, 1))
        self.pts[:, :2] += p * self.rng.standard_normal((n, 2))
        self.pts[:, 2] += cfg.get("init_th_std", 0.005) * self.rng.standard_normal(n)
        self.bias = cfg.get("init_bias_std", 0.02) * self.rng.standard_normal(n)
        self.estimate_scale = bool(cfg.get("estimate_wheel_scale", False))
        s0 = cfg.get("init_scale_std", 0.005) if self.estimate_scale else 0.0
        self.scale = 1.0 + s0 * self.rng.standard_normal((n, 2))
        self.clone = self.pts.copy()
        self.logw = np.zeros(n)
        self.adaptations = 0
        self.resamples = 0
        self._wheel = None
        self._gyro = None
        self._v = 0.0
        self._w = 0.0

    @property
    def w(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def _ess(self):
        w = self.w
        return 1.0 / np.sum(w * w)

    def _bandwidth2(self, d):
        return (4.0 / (d + 2)) ** (2.0 / (d + 4)) * self.n ** (-2.0 / (d + 4))

    def _cov(self, A):
        w = self.w
        m = w @ A
        D = A - m
        return (D * w[:, None]).T @ D

    def _resample_if_needed(self):
        if self._ess() >= self.cfg.get("pf_resample_ess", 0.5) * self.n:
            return
        w = self.w
        u = (self.rng.random() + np.arange(self.n)) / self.n
        idx = np.minimum(np.searchsorted(np.cumsum(w), u), self.n - 1)
        A = np.c_[self.pts[:, :2], self._pose_th_dev(), self.bias, self.scale,
                  self.clone[:, :2], se2.wrap(self.clone[:, 2] - self.pts[:, 2])]
        h2 = self._bandwidth2(A.shape[1])
        cov = self._cov(A)
        mean = self.w @ A
        a = np.sqrt(1.0 - h2)
        A = a * A[idx] + (1.0 - a) * mean + self.rng.multivariate_normal(
            np.zeros(A.shape[1]), h2 * 0.5 * (cov + cov.T), self.n, method="eigh")
        th0 = self._mean_angle(self.pts[:, 2])
        self.pts = np.c_[A[:, :2], se2.wrap(th0 + A[:, 2])]
        self.bias = A[:, 3]
        self.scale = A[:, 4:6] if self.estimate_scale else np.ones((self.n, 2))
        self.clone = np.c_[A[:, 6:8], se2.wrap(self.pts[:, 2] + A[:, 8])]
        self.logw = np.zeros(self.n)
        self.resamples += 1

    def _mean_angle(self, a):
        w = self.w
        return float(np.arctan2(w @ np.sin(a), w @ np.cos(a)))

    def _pose_th_dev(self):
        return se2.wrap(self.pts[:, 2] - self._mean_angle(self.pts[:, 2]))

    def predict_velocity(self, dt: float):
        self._wheel = None
        self._gyro = None

    def update_wheels(self, dl, dr, dt, wheel_base):
        self._wheel = (dl, dr, dt, wheel_base)
        return np.nan, True

    def update_gyro(self, w_meas, std=None):
        self._gyro = (w_meas, self.cfg.get("gyro_noise_std", 3e-3) if std is None else std)
        return np.nan, True

    def propagate_pose(self, dt: float):
        c, n, rng = self.cfg, self.n, self.rng
        self.bias += c.get("bias_rw_std", 5e-4) * np.sqrt(dt) * rng.standard_normal(n)
        if self.estimate_scale:
            self.scale += c.get("scale_rw_std", 1e-5) * np.sqrt(dt) * rng.standard_normal((n, 2))
        if self._wheel is None:
            v = np.full(n, self._v) + c.get("accel_std", 1.0) * dt * rng.standard_normal(n)
            wheel_w = None
        else:
            dl, dr, dt_w, b = self._wheel
            var = c.get("wheel_noise_var_per_m", 1e-5)
            tick = c.get("wheel_tick", 5e-4)
            tl = dl / self.scale[:, 0] + np.sqrt(var * abs(dl) + tick ** 2 / 6) * rng.standard_normal(n)
            tr = dr / self.scale[:, 1] + np.sqrt(var * abs(dr) + tick ** 2 / 6) * rng.standard_normal(n)
            v = 0.5 * (tl + tr) / dt_w + c.get("wheel_v_extra_std", 0.0) * rng.standard_normal(n)
            wheel_w = (tr - tl) / (b * dt_w)
        if self._gyro is not None:
            g, std = self._gyro
            w = g - self.bias + std * rng.standard_normal(n)
            if wheel_w is not None:
                s2 = c.get("wheel_w_extra_std", 0.0) ** 2 + \
                    (c.get("wheel_noise_var_per_m", 1e-5) * (abs(self._wheel[0]) + abs(self._wheel[1]))
                     + 2 * c.get("wheel_tick", 5e-4) ** 2 / 6) / (self._wheel[3] * dt) ** 2
                self.logw += -0.5 * (wheel_w - w) ** 2 / s2
        elif wheel_w is not None:
            w = wheel_w + c.get("wheel_w_extra_std", 0.0) * rng.standard_normal(n)
        else:
            w = np.full(n, self._w) + c.get("alpha_std", 2.0) * dt * rng.standard_normal(n)
        th = self.pts[:, 2]
        thm = th + 0.5 * w * dt
        self.pts[:, 0] += v * dt * np.cos(thm)
        self.pts[:, 1] += v * dt * np.sin(thm)
        self.pts[:, 2] = se2.wrap(th + w * dt)
        self._v, self._w = float(self.w @ v), float(self.w @ w)
        self._resample_if_needed()

    def make_clone(self):
        self.clone = self.pts.copy()

    def reset_match_noise(self):
        pass

    def _rel(self):
        d = self.pts[:, :2] - self.clone[:, :2]
        c, s = np.cos(self.clone[:, 2]), np.sin(self.clone[:, 2])
        return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1],
                     se2.wrap(self.pts[:, 2] - self.clone[:, 2])]

    def relative_pose(self):
        r = self._rel()
        m = self.w @ r
        m[2] = self._mean_angle(r[:, 2])
        D = r - m
        D[:, 2] = se2.wrap(D[:, 2])
        return m, (D * self.w[:, None]).T @ D

    def update_relative(self, z, R, trusted=True, R_noise=None):
        r = self._rel()
        m, Prel = self.relative_pose()
        Rk = R + self._bandwidth2(3) * Prel
        y = z - r
        y[:, 2] = se2.wrap(y[:, 2])
        ym = z - m
        ym[2] = se2.wrap(ym[2])
        S = Prel + R
        nis = float(ym @ np.linalg.solve(S, ym))
        thr = self.cfg.get("adaptive_nis")
        if thr and nis > thr:
            if not trusted:
                return nis, False
            beta = min(nis / thr - 1.0, self.cfg.get("adaptive_max_scale", 100.0) - 1.0)
            cth, sth = np.cos(m[2]), np.sin(m[2])
            Rw = np.array([[cth, -sth, 0], [sth, cth, 0], [0, 0, 1.0]])
            Q = beta * Rw @ S @ Rw.T
            self.pts += self.rng.multivariate_normal(np.zeros(3), Q, self.n, method="eigh")
            self.pts[:, 2] = se2.wrap(self.pts[:, 2])
            self.bias += self.cfg.get("adaptive_bias_std", 0.01) * self.rng.standard_normal(self.n)
            self.adaptations += 1
            r = self._rel()
            y = z - r
            y[:, 2] = se2.wrap(y[:, 2])
            Rk = R + self._bandwidth2(3) * self.relative_pose()[1]
        self.logw += -0.5 * np.einsum("ij,ij->i", y @ np.linalg.inv(Rk), y)
        self._resample_if_needed()
        return nis, True

    def apply_correction(self, C):
        for A in (self.pts, self.clone):
            c, s = np.cos(C[2]), np.sin(C[2])
            x, y = A[:, 0].copy(), A[:, 1].copy()
            A[:, 0] = C[0] + c * x - s * y
            A[:, 1] = C[1] + s * x + c * y
            A[:, 2] = se2.wrap(A[:, 2] + C[2])

    @property
    def pose(self):
        w = self.w
        return np.array([w @ self.pts[:, 0], w @ self.pts[:, 1],
                         self._mean_angle(self.pts[:, 2])])

    @property
    def pose_cov(self):
        A = np.c_[self.pts[:, :2], self._pose_th_dev()]
        return self._cov(A)

    @property
    def x(self):
        x = np.zeros(N)
        x[POSE] = self.pose
        x[IV], x[IW] = self._v, self._w
        x[IB] = self.w @ self.bias
        x[SCALE] = self.w @ self.scale
        return x

    @property
    def P(self):
        P = np.zeros((N, N))
        P[POSE, POSE] = self.pose_cov
        P[IB, IB] = self._cov(self.bias[:, None])[0, 0]
        P[SCALE, SCALE] = self._cov(self.scale)
        return P


def make_filter(pose0, cfg: dict, seed: int = 0):
    kind = cfg.get("filter", "ekf")
    if kind == "ekf":
        return PoseEKF(pose0, cfg)
    if kind == "ukf":
        return PoseUKF(pose0, cfg)
    if kind == "pf":
        return PosePF(pose0, cfg, seed)
    raise ValueError(f"unknown filter {kind!r} (ekf | ukf | pf)")
