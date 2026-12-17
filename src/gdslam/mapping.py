from __future__ import annotations

import numpy as np

from . import se2


class OccupancyGrid:
    def __init__(self, bounds, res: float = 0.1, margin: float = 3.0,
                 l_occ: float = 0.85, l_free: float = -0.4, l_clamp: float = 5.0,
                 free_beam_stride: int = 2):
        xmin, ymin, xmax, ymax = bounds
        self.res = res
        self.origin = np.array([xmin - margin, ymin - margin])
        self.shape = (int(np.ceil((ymax - ymin + 2 * margin) / res)),
                      int(np.ceil((xmax - xmin + 2 * margin) / res)))
        self.log = np.zeros(self.shape, dtype=np.float32)
        self.l_occ, self.l_free, self.l_clamp = l_occ, l_free, l_clamp
        self.stride = free_beam_stride

    def _cells(self, pts):
        ij = np.floor((pts - self.origin) / self.res).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.shape[0])
        return ij[ok, 1] * self.shape[1] + ij[ok, 0]

    def integrate(self, pose, scan):
        if scan is None or len(scan) == 0:
            return
        r = scan.ranges[scan.hit][:: self.stride]
        a = scan.angles[scan.hit][:: self.stride] + pose[2]
        steps = np.arange(0.0, scan.max_range, self.res)
        tt = steps[None, :]
        mask = tt < (r[:, None] - self.res)
        px = pose[0] + tt * np.cos(a)[:, None]
        py = pose[1] + tt * np.sin(a)[:, None]
        free = np.stack([px[mask], py[mask]], axis=1)
        occ = se2.transform_points(pose, scan.points)
        flat = self.log.ravel()
        free_c = np.unique(self._cells(free))
        occ_c = np.unique(self._cells(occ))
        flat[free_c] += self.l_free
        flat[occ_c] += self.l_occ - self.l_free * np.isin(occ_c, free_c)
        np.clip(flat, -self.l_clamp, self.l_clamp, out=flat)

    def rebuild(self, poses, scans):
        self.log[:] = 0.0
        for p, s in zip(poses, scans):
            self.integrate(p, s)

    def probability(self) -> np.ndarray:
        return 1.0 - 1.0 / (1.0 + np.exp(self.log))

    @property
    def extent(self):
        return (self.origin[0], self.origin[0] + self.shape[1] * self.res,
                self.origin[1], self.origin[1] + self.shape[0] * self.res)
