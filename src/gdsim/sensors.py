from __future__ import annotations

import numpy as np

from gdslam.scan import LaserScan

from .world import World, raycast


def _fault_active(f: dict, t: float, pos) -> bool:
    if "t_start" in f and t < f["t_start"]:
        return False
    if "t_end" in f and t > f["t_end"]:
        return False
    if "rect" in f:
        x0, y0, x1, y1 = f["rect"]
        if not (x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1):
            return False
    return True


class SensorSuite:
    def __init__(self, cfg: dict, faults: list, world: World, rng: np.random.Generator):
        self.cfg = cfg
        self.faults = faults or []
        self.world = world
        self.rng = rng
        w = cfg["wheel"]
        self.scale = np.asarray(w.get("scale_error", [1.0, 1.0]), dtype=float)
        self.tick = 1.0 / w.get("ticks_per_m", 2000.0)
        self._cum_cont = np.zeros(2)
        self._cum_ticks = np.zeros(2)
        g = cfg["gyro"]
        self.gyro_bias = float(g.get("bias_init", 0.0))
        lid = cfg["lidar"]
        self.angles = np.linspace(-np.pi, np.pi, int(lid["n_beams"]), endpoint=False)
        self.status = {}
        self._applied: set[int] = set()

    def _faults(self, kind: str, t: float, pos):
        return [f for f in self.faults if f["type"] == kind and _fault_active(f, t, pos)]

    def wheel(self, t: float, robot, dt: float):
        true_lr = np.array(robot.wheel_distances(dt))
        slip = np.zeros(2)
        zones = self._faults("wheel_slip", t, robot.pose)
        for f in zones:
            slip += self.rng.uniform(0.0, f.get("max_slip", 0.2), size=2)
        self.status["wheel_slip"] = bool(zones)
        var = self.cfg["wheel"].get("noise_var_per_m", 1e-5) * np.abs(true_lr)
        meas = true_lr * self.scale * (1.0 + slip) + self.rng.normal(0.0, np.sqrt(var))
        self._cum_cont += meas
        ticks = np.floor(self._cum_cont / self.tick)
        d_ticks = ticks - self._cum_ticks
        self._cum_ticks = ticks
        return d_ticks * self.tick

    def gyro(self, t: float, robot, dt: float):
        g = self.cfg["gyro"]
        self.gyro_bias += self.rng.normal(0.0, g.get("bias_rw_std", 0.0) * np.sqrt(dt))
        for i, f in enumerate(self.faults):
            if f["type"] == "gyro_bias_step" and i not in self._applied and t >= f["t"]:
                self.gyro_bias += f["delta"]
                self._applied.add(i)
        dropped = bool(self._faults("gyro_dropout", t, robot.pose))
        self.status["gyro_dropout"] = dropped
        if dropped:
            return None
        return robot.w + self.gyro_bias + self.rng.normal(0.0, g["noise_std"])

    def lidar(self, t: float, robot):
        lid = self.cfg["lidar"]
        blackout = bool(self._faults("lidar_blackout", t, robot.pose))
        degraded = self._faults("lidar_degraded", t, robot.pose)
        self.status["lidar_blackout"] = blackout
        self.status["lidar_degraded"] = bool(degraded)
        if blackout:
            return None
        noise = lid["noise_std"]
        drop = lid.get("dropout_prob", 0.0)
        for f in degraded:
            noise = max(noise, f.get("noise_std", noise))
            drop = max(drop, f.get("dropout_prob", drop))
        pose = robot.pose
        r = raycast(self.world.segments, pose[:2], self.angles + pose[2], lid["max_range"])
        hit = np.isfinite(r)
        r = r + self.rng.normal(0.0, noise, size=r.shape)
        r[self.rng.random(r.shape) < drop] = np.inf
        r[~hit] = np.inf
        r[(r <= 0.05) | (r > lid["max_range"])] = np.inf
        return LaserScan(r, self.angles, lid["max_range"])
