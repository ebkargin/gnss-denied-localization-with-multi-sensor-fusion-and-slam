from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


class LaserScan:
    def __init__(self, ranges: np.ndarray, angles: np.ndarray, max_range: float):
        self.ranges = np.asarray(ranges, dtype=float)
        self.angles = np.asarray(angles, dtype=float)
        self.max_range = max_range
        self.hit = np.isfinite(self.ranges)
        r = self.ranges[self.hit]
        a = self.angles[self.hit]
        self.points = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
        self._tree = None
        self._normals = None
        self._normal_ok = None

    def __len__(self):
        return len(self.points)

    @property
    def tree(self) -> cKDTree:
        if self._tree is None:
            self._tree = cKDTree(self.points)
        return self._tree

    def normals(self, k: int = 7, max_extent: float = 1.0, planarity: float = 0.05):
        if self._normals is None:
            n = len(self.points)
            if n < k:
                self._normals = np.zeros((n, 2))
                self._normal_ok = np.zeros(n, dtype=bool)
                return self._normals, self._normal_ok
            dist, idx = self.tree.query(self.points, k=k)
            nb = self.points[idx]
            centered = nb - nb.mean(axis=1, keepdims=True)
            cov = np.einsum("nki,nkj->nij", centered, centered) / k
            evals, evecs = np.linalg.eigh(cov)
            self._normals = evecs[:, :, 0]
            self._normal_ok = (dist[:, -1] < max_extent) & (
                evals[:, 0] < planarity * np.maximum(evals[:, 1], 1e-12))
        return self._normals, self._normal_ok

    def signature(self, n_bins: int = 24) -> np.ndarray:
        r = np.where(self.hit, self.ranges, self.max_range)
        h, _ = np.histogram(r, bins=n_bins, range=(0.0, self.max_range))
        return h / max(h.sum(), 1)

    def range_profile(self) -> np.ndarray:
        return np.where(self.hit, self.ranges, self.max_range)
