from __future__ import annotations

import numpy as np

from gdslam.se2 import wrap


class DiffDriveRobot:
    def __init__(self, start_pose, wheel_base: float = 0.5):
        self.pose = np.asarray(start_pose, dtype=float).copy()
        self.wheel_base = wheel_base
        self.v = 0.0
        self.w = 0.0

    def step(self, v: float, w: float, dt: float):
        x, y, th = self.pose
        if abs(w) < 1e-9:
            x += v * dt * np.cos(th)
            y += v * dt * np.sin(th)
        else:
            r = v / w
            x += r * (np.sin(th + w * dt) - np.sin(th))
            y -= r * (np.cos(th + w * dt) - np.cos(th))
        self.pose = np.array([x, y, wrap(th + w * dt)])
        self.v, self.w = v, w

    def wheel_distances(self, dt: float):
        half = 0.5 * self.wheel_base * self.w * dt
        d = self.v * dt
        return d - half, d + half


class PathFollower:
    def __init__(self, route: np.ndarray, v_max=1.2, w_max=1.0, lookahead=1.0, k_heading=2.0):
        self.route = np.asarray(route, dtype=float)
        seg = np.diff(self.route, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.total = self.cum[-1]
        self.s = 0.0
        self.v_max, self.w_max = v_max, w_max
        self.lookahead, self.k = lookahead, k_heading
        self.done = False

    def _point_at(self, s) -> np.ndarray:
        s = np.clip(np.asarray(s, dtype=float), 0.0, self.total)
        i = np.minimum(np.searchsorted(self.cum, s, side="right") - 1, len(self.seg_len) - 1)
        f = (s - self.cum[i]) / np.maximum(self.seg_len[i], 1e-9)
        a, b = self.route[i], self.route[i + 1]
        return a + f[..., None] * (b - a)

    def _project(self, p: np.ndarray) -> float:
        ss = np.arange(self.s, min(self.s + 3.0, self.total) + 1e-9, 0.05)
        d = np.linalg.norm(self._point_at(ss) - p, axis=1)
        return float(ss[np.argmin(d)])

    def command(self, pose):
        p = pose[:2]
        self.s = self._project(p)
        if self.total - self.s < 0.2:
            self.done = True
            return 0.0, 0.0
        carrot = self._point_at(np.array([self.s + self.lookahead]))[0]
        err = wrap(np.arctan2(carrot[1] - p[1], carrot[0] - p[0]) - pose[2])
        w = float(np.clip(self.k * err, -self.w_max, self.w_max))
        v = self.v_max * max(0.0, np.cos(err)) ** 2
        v = max(v, 0.05) if abs(err) < np.pi / 2 else 0.0
        return v, w
