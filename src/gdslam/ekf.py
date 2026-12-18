from __future__ import annotations

import numpy as np

from . import se2

POSE = slice(0, 3)
SCALE = slice(6, 8)
CLONE = slice(8, 11)
IV, IW, IB, ISL, ISR = 3, 4, 5, 6, 7
N = 11


class PoseEKF:
    def __init__(self, pose0, cfg: dict):
        self.cfg = cfg
        self.x = np.zeros(N)
        self.x[POSE] = pose0
        self.x[CLONE] = pose0
        self.P = np.zeros((N, N))
        p = cfg.get("init_pos_std", 0.01)
        self.P[0, 0] = self.P[1, 1] = p ** 2
        self.P[2, 2] = cfg.get("init_th_std", 0.005) ** 2
        self.P[IV, IV] = 0.01 ** 2
        self.P[IW, IW] = 0.01 ** 2
        self.P[IB, IB] = cfg.get("init_bias_std", 0.02) ** 2
        self.x[SCALE] = 1.0
        self.estimate_scale = bool(cfg.get("estimate_wheel_scale", False))
        if self.estimate_scale:
            self.P[ISL, ISL] = self.P[ISR, ISR] = cfg.get("init_scale_std", 0.005) ** 2
        self.has_clone = False
        self.adaptations = 0

    def predict_velocity(self, dt: float):
        Q = np.zeros((N, N))
        Q[IV, IV] = (self.cfg.get("accel_std", 1.0) * dt) ** 2
        Q[IW, IW] = (self.cfg.get("alpha_std", 2.0) * dt) ** 2
        Q[IB, IB] = self.cfg.get("bias_rw_std", 5e-4) ** 2 * dt
        if self.estimate_scale:
            Q[ISL, ISL] = Q[ISR, ISR] = self.cfg.get("scale_rw_std", 1e-5) ** 2 * dt
        self.P = self.P + Q

    def propagate_pose(self, dt: float):
        x, y, th, v, w = self.x[:5]
        thm = th + 0.5 * w * dt
        c, s = np.cos(thm), np.sin(thm)
        self.x[0] = x + v * dt * c
        self.x[1] = y + v * dt * s
        self.x[2] = se2.wrap(th + w * dt)
        F = np.eye(N)
        F[0, 2] = -v * dt * s
        F[0, IV] = dt * c
        F[0, IW] = -0.5 * v * dt * dt * s
        F[1, 2] = v * dt * c
        F[1, IV] = dt * s
        F[1, IW] = 0.5 * v * dt * dt * c
        F[2, IW] = dt
        self.P = F @ self.P @ F.T

    def _update(self, y, H, R, gate=None):
        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        nis = float(y @ S_inv @ y)
        if gate is not None and nis > gate:
            return nis, False
        K = self.P @ H.T @ S_inv
        self.x = self.x + K @ y
        self.x[2] = se2.wrap(self.x[2])
        self.x[CLONE.stop - 1] = se2.wrap(self.x[CLONE.stop - 1])
        ikh = np.eye(N) - K @ H
        self.P = ikh @ self.P @ ikh.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return nis, True

    def update_wheels(self, dl: float, dr: float, dt: float, wheel_base: float):
        c = self.cfg
        tick = c.get("wheel_tick", 5e-4)
        var_l = c.get("wheel_noise_var_per_m", 1e-5) * abs(dl) + tick ** 2 / 6.0
        var_r = c.get("wheel_noise_var_per_m", 1e-5) * abs(dr) + tick ** 2 / 6.0
        z = np.array([(dl + dr) / (2 * dt), (dr - dl) / (wheel_base * dt)])
        R = np.array([
            [(var_l + var_r) / (4 * dt * dt), (var_r - var_l) / (2 * wheel_base * dt * dt)],
            [(var_r - var_l) / (2 * wheel_base * dt * dt), (var_l + var_r) / (wheel_base * dt) ** 2],
        ])
        R[0, 0] += c.get("wheel_v_extra_std", 0.0) ** 2
        R[1, 1] += c.get("wheel_w_extra_std", 0.0) ** 2
        h, H = self.wheel_model(self.x, wheel_base)
        y = z - h
        return self._update(y, H, R, c.get("wheel_gate"))

    @staticmethod
    def wheel_model(x, b):
        v, w, sl, sr = x[IV], x[IW], x[ISL], x[ISR]
        ul, ur = v - 0.5 * w * b, v + 0.5 * w * b
        h = np.array([0.5 * (sl * ul + sr * ur), (sr * ur - sl * ul) / b])
        H = np.zeros((2, N))
        H[0, IV], H[0, IW] = 0.5 * (sl + sr), 0.25 * b * (sr - sl)
        H[1, IV], H[1, IW] = (sr - sl) / b, 0.5 * (sl + sr)
        H[0, ISL], H[0, ISR] = 0.5 * ul, 0.5 * ur
        H[1, ISL], H[1, ISR] = -ul / b, ur / b
        return h, H

    def update_gyro(self, w_meas: float, std: float | None = None):
        H = np.zeros((1, N))
        H[0, IW] = 1.0
        H[0, IB] = 1.0
        std = self.cfg.get("gyro_noise_std", 3e-3) if std is None else std
        R = np.array([[std ** 2]])
        y = np.array([w_meas - self.x[IW] - self.x[IB]])
        return self._update(y, H, R, self.cfg.get("gyro_gate"))

    def make_clone(self):
        J = np.eye(N)
        J[CLONE, :] = 0.0
        J[CLONE.start, 0] = J[CLONE.start + 1, 1] = J[CLONE.start + 2, 2] = 1.0
        self.x = J @ self.x
        self.P = J @ self.P @ J.T
        self.has_clone = True

    def relative_pose(self):
        a, b = self.x[CLONE], self.x[POSE]
        ja, jb = se2.between_jacobians(a, b)
        J = np.zeros((3, N))
        J[:, POSE] = jb
        J[:, CLONE] = ja
        return se2.between(a, b), J @ self.P @ J.T

    def update_relative(self, z, R, trusted: bool = True):
        a, b = self.x[CLONE], self.x[POSE]
        ja, jb = se2.between_jacobians(a, b)
        H = np.zeros((3, N))
        H[:, POSE] = jb
        H[:, CLONE] = ja
        y = z - se2.between(a, b)
        y[2] = se2.wrap(y[2])
        thr = self.cfg.get("adaptive_nis")
        if thr:
            S = H @ self.P @ H.T + R
            nis = float(y @ np.linalg.solve(S, y))
            if nis > thr:
                if not trusted:
                    return nis, False
                beta = min(nis / thr - 1.0, self.cfg.get("adaptive_max_scale", 100.0) - 1.0)
                jb_inv = np.linalg.inv(jb)
                self.P[POSE, POSE] += beta * jb_inv @ S @ jb_inv.T
                self.P[IB, IB] += self.cfg.get("adaptive_bias_std", 0.01) ** 2
                self.adaptations += 1
        return self._update(y, H, R, self.cfg.get("icp_gate"))

    def apply_correction(self, C):
        self.x[POSE] = se2.compose(C, self.x[POSE])
        self.x[CLONE] = se2.compose(C, self.x[CLONE])
        J = np.eye(N)
        r = se2.rot(C[2])
        J[0:2, 0:2] = r
        J[CLONE.start:CLONE.start + 2, CLONE.start:CLONE.start + 2] = r
        self.P = J @ self.P @ J.T

    @property
    def pose(self):
        return self.x[POSE].copy()

    @property
    def pose_cov(self):
        return self.P[POSE, POSE].copy()
