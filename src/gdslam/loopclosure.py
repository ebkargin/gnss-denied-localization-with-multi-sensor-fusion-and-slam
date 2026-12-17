from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2 as chi2_dist

from . import se2
from .icp import icp


@dataclass
class Keyframe:
    idx: int
    t: float
    scan: object
    path_len: float
    odom_pose: np.ndarray = None
    signature: np.ndarray = field(default=None)


@dataclass
class LoopCandidate:
    i: int
    j: int
    z: np.ndarray
    cov: np.ndarray
    inlier_ratio: float
    rmse: float
    accepted: bool
    reason: str


class LoopCloser:
    def __init__(self, cfg: dict, icp_cfg: dict):
        self.cfg = cfg
        self.icp_cfg = icp_cfg
        self.cooldown = 0

    def _yaw_guess(self, a, b) -> float:
        pa, pb = a.range_profile(), b.range_profile()
        ssd = np.array([np.sum((pa - np.roll(pb, k)) ** 2) for k in range(0, len(pa), 2)])
        k = 2 * int(np.argmin(ssd))
        return float(se2.wrap(-k * (2 * np.pi / len(pa))))

    def detect(self, kfs: list, poses: np.ndarray) -> list[LoopCandidate]:
        c = self.cfg
        if not c.get("enabled", True):
            return []
        cur = kfs[-1]
        if cur.scan is None:
            return []
        if self.cooldown > 0:
            self.cooldown -= 1
            return []
        old = [k for k in kfs[:-1] if k.scan is not None and cur.idx - k.idx >= c.get("min_gap", 25)]
        if not old:
            return []
        mode = c.get("mode", "geometric")
        if mode == "geometric":
            d = np.array([np.linalg.norm(poses[k.idx, :2] - poses[cur.idx, :2]) for k in old])
            trav = np.array([max(cur.path_len - k.path_len, 0.0) for k in old])
            radius = np.minimum(c.get("search_radius", 5.0) + c.get("drift_trans", 0.03) * trav,
                                c.get("max_search_radius", 15.0))
            score = d / radius
            order = np.argsort(score)
            cands = [old[o] for o in order if score[o] < 1.0]
            guess_fn = lambda kf: se2.between(poses[kf.idx], poses[cur.idx])
        elif mode == "appearance":
            sig = cur.signature
            dist = np.array([np.abs(k.signature - sig).sum() for k in old])
            order = np.argsort(dist)
            cands = [old[o] for o in order if dist[o] < c.get("max_signature_dist", 0.25)]
            guess_fn = lambda kf: np.array([0.0, 0.0, self._yaw_guess(cur.scan, kf.scan)])
        else:
            raise ValueError(f"unknown loop closure mode {mode}")

        results = []
        for kf in cands[: c.get("max_candidates", 3)]:
            guess = guess_fn(kf)
            res = icp(cur.scan, kf.scan, guess, corr_dist=tuple(c.get("corr_dist", (2.0, 0.3))),
                      **self.icp_cfg)
            ok = res.ok(c.get("min_inlier", 0.75), c.get("max_rmse", 0.06), c.get("min_eig", 0.05))
            reason = "accepted" if ok else "poor_fit"
            if ok and c.get("gate", True) and mode == "geometric":
                travelled = max(cur.path_len - kf.path_len, 0.0)
                st = c.get("drift_trans", 0.03) * travelled + 0.3
                sr = c.get("drift_rot", 0.002) * travelled + 0.05
                diff = se2.between(guess, res.pose)
                m = diff[0] ** 2 / st ** 2 + diff[1] ** 2 / st ** 2 + diff[2] ** 2 / sr ** 2
                if m > chi2_dist.ppf(0.999, 3):
                    ok, reason = False, "gated"
            results.append(LoopCandidate(kf.idx, cur.idx, res.pose, res.cov,
                                         res.inlier_ratio, res.rmse, ok, reason))
            if ok:
                self.cooldown = c.get("cooldown", 3)
                break
        return results
