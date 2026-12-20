from __future__ import annotations

import numpy as np

from . import se2
from .filters import make_filter
from .icp import icp
from .loopclosure import Keyframe, LoopCloser
from .mapping import OccupancyGrid
from .posegraph import PoseGraph


class SlamSystem:
    def __init__(self, start_pose, cfg: dict, map_bounds, wheel_base: float):
        self.cfg = cfg
        seed = cfg["ekf"].get("pf_seed", 0)
        self.ekf = make_filter(start_pose, cfg["ekf"], seed)
        self.ekf_odom = make_filter(start_pose, cfg["ekf"], seed + 1)
        self.dead_reckoning = np.asarray(start_pose, dtype=float).copy()
        self.wheel_base = wheel_base
        be = cfg["backend"]
        self.graph = PoseGraph(be.get("kernel", "none"), be.get("kernel_param", 1.0))
        self.icp_cfg = cfg["icp"]
        self.loop = LoopCloser(cfg["loop_closure"], self.icp_cfg)
        self.kfs: list[Keyframe] = []
        self.map = OccupancyGrid(map_bounds, res=cfg["map"].get("res", 0.1))
        self.map_period = cfg["map"].get("rebuild_period", 10.0)
        self._map_dirty = False
        self._last_rebuild = -np.inf
        self.path_len = 0.0
        self.events: list[dict] = []
        self.icp_log: list[tuple] = []
        self.loops: list[dict] = []
        self.last_scan = None

    def on_proprio(self, dt: float, wheel, gyro, gyro_std=None):
        for f in (self.ekf, self.ekf_odom):
            f.predict_velocity(dt)
            if wheel is not None:
                f.update_wheels(wheel[0], wheel[1], dt, self.wheel_base)
            if gyro is not None:
                f.update_gyro(gyro, gyro_std)
            f.propagate_pose(dt)
        if wheel is not None:
            dl, dr = wheel
            ds, dth = 0.5 * (dl + dr), (dr - dl) / self.wheel_base
            self.dead_reckoning = se2.compose(
                self.dead_reckoning,
                np.array([ds * np.cos(0.5 * dth), ds * np.sin(0.5 * dth), dth]))
            self.path_len += abs(ds)

    def on_scan(self, t: float, scan):
        self.last_scan = scan
        if not self.kfs:
            self._new_keyframe(t, scan, first=True)
            return
        kf = self.kfs[-1]
        rel, _ = self.ekf.relative_pose()
        kc = self.cfg["keyframe"]
        need = (np.hypot(rel[0], rel[1]) > kc.get("dist", 1.0)
                or abs(rel[2]) > np.radians(kc.get("angle_deg", 20.0))
                or (kf.scan is None and scan is not None))
        if need:
            if scan is not None and kf.scan is not None:
                self._scan_match(t, scan, kf.scan, rel)
            else:
                for f in (self.ekf, self.ekf_odom):
                    f.reset_match_noise()
            self._new_keyframe(t, scan)
        if self._map_dirty and t - self._last_rebuild > self.map_period:
            self.rebuild_map(t)

    def _scan_match(self, t, scan, kf_scan, guess):
        res = icp(scan, kf_scan, guess, **self.icp_cfg)
        acc = self.cfg["icp_accept"]
        ok = res.ok(acc.get("min_inlier", 0.5), acc.get("max_rmse", 0.1), 0.0)
        nis = np.nan
        evals = np.linalg.eigvalsh(res.cov[:2, :2])
        if ok:
            trusted = (res.rmse <= acc.get("trusted_max_rmse", 0.035)
                       and res.inlier_ratio >= acc.get("trusted_min_inlier", 0.6)
                       and np.sqrt(evals[-1]) <= acc.get("trusted_max_std", np.inf))
            nis, ok = self.ekf.update_relative(res.pose, res.cov, trusted, res.cov_noise)
            self.ekf_odom.update_relative(res.pose, res.cov, trusted, res.cov_noise)
        else:
            for f in (self.ekf, self.ekf_odom):
                f.reset_match_noise()
        self.icp_log.append((t, float(ok), nis, np.sqrt(evals[-1]), np.sqrt(evals[0]),
                             res.inlier_ratio))

    def _new_keyframe(self, t, scan, first=False):
        if first:
            j = self.graph.add_node(self.ekf.pose)
        else:
            rel, cov = self.ekf.relative_pose()
            j = self.graph.add_node(self.ekf.pose)
            info = np.linalg.inv(cov + 1e-9 * np.eye(3))
            self.graph.add_edge(j - 1, j, rel, info, "odom")
        self.ekf.make_clone()
        self.ekf_odom.make_clone()
        kf = Keyframe(j, t, scan, self.path_len, odom_pose=self.ekf_odom.pose,
                      signature=None if scan is None else scan.signature())
        self.kfs.append(kf)
        if first:
            self.map.integrate(self.graph.poses[j], scan)
            return

        closed = False
        for c in self.loop.detect(self.kfs, self.graph.x):
            ev = dict(type="loop", t=t, i=c.i, j=c.j, z=c.z, accepted=c.accepted,
                      reason=c.reason, inlier_ratio=c.inlier_ratio, rmse=c.rmse)
            if c.accepted:
                info = np.linalg.inv(c.cov)
                ev["edge"] = self.graph.add_edge(c.i, c.j, c.z, info, "loop", t=t)
                closed = True
            self.events.append(ev)
            self.loops.append(ev)
        if closed:
            before = self.graph.poses[j].copy()
            opt = self.graph.optimize(self.cfg["backend"].get("max_iter", 20))
            after = self.graph.poses[j]
            C = se2.compose(after, se2.inverse(before))
            self.ekf.apply_correction(C)
            self.events.append(dict(type="correction", t=t, shift=float(np.hypot(C[0], C[1])),
                                    rot=float(C[2]), **opt))
            self._map_dirty = True
        else:
            self.map.integrate(self.graph.poses[j], scan)

    def rebuild_map(self, t=None):
        self.map.rebuild(self.graph.poses, [k.scan for k in self.kfs])
        self._map_dirty = False
        if t is not None:
            self._last_rebuild = t

    def finalize(self):
        if self.graph.edges:
            self.graph.optimize(self.cfg["backend"].get("max_iter", 20))
        self.rebuild_map()
        return self.graph.marginal_covariances()

    def loop_weights(self):
        w = self.graph.last_weights
        out = {}
        if w is None:
            return out
        for ev in self.loops:
            if "edge" in ev:
                out[ev["edge"]] = float(w[ev["edge"]])
        return out

    @property
    def pose(self):
        return self.ekf.pose
