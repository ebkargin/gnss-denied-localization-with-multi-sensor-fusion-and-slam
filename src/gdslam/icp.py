from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import se2
from .scan import LaserScan


@dataclass
class IcpResult:
    pose: np.ndarray
    cov: np.ndarray
    inlier_ratio: float
    rmse: float
    min_eig: float
    iterations: int
    converged: bool
    cov_noise: np.ndarray | None = None

    def ok(self, min_inlier=0.6, max_rmse=0.1, min_eig=0.0) -> bool:
        return (self.converged and self.inlier_ratio >= min_inlier
                and self.rmse <= max_rmse and self.min_eig >= min_eig)


def icp(src: LaserScan, dst: LaserScan, init, *, max_iter: int = 30,
        corr_dist=(1.0, 0.3), huber: float = 0.05, inlier_dist: float = 0.1,
        sigma: float = 0.02, cov_inflation: float = 10.0,
        min_std=(0.01, 0.01, 0.002), max_var: float = 100.0,
        degenerate_ratio: float = 0.0) -> IcpResult:
    T = np.asarray(init, dtype=float).copy()
    fail = IcpResult(T, np.diag([max_var] * 3), 0.0, np.inf, 0.0, 0, False)
    if len(src) < 10 or len(dst) < 10:
        return fail
    normals, nok = dst.normals()
    if nok.sum() < 10:
        return fail
    src_pts = src.points
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        frac = min(1.0, (it - 1) / max(1, max_iter // 2))
        dmax = corr_dist[0] + frac * (corr_dist[1] - corr_dist[0])
        p = se2.transform_points(T, src_pts)
        d, idx = dst.tree.query(p, distance_upper_bound=dmax)
        valid = np.isfinite(d)
        valid[valid] &= nok[idx[valid]]
        if valid.sum() < 10:
            return fail
        q = dst.points[idx[valid]]
        n = normals[idx[valid]]
        pv = p[valid]
        r = np.einsum("ij,ij->i", n, pv - q)
        rel = pv - T[:2]
        dpdth = np.stack([-rel[:, 1], rel[:, 0]], axis=1)
        J = np.column_stack([n[:, 0], n[:, 1], np.einsum("ij,ij->i", n, dpdth)])
        a = np.abs(r)
        w = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-12))
        H = J.T @ (w[:, None] * J)
        g = J.T @ (w * r)
        delta = -np.linalg.solve(H + 1e-6 * np.trace(H) * np.eye(3) / 3.0, g)
        T = T + delta
        T[2] = se2.wrap(T[2])
        if np.linalg.norm(delta[:2]) < 1e-4 and abs(delta[2]) < 1e-5 and frac >= 1.0:
            converged = True
            break
    else:
        converged = True

    p = se2.transform_points(T, src_pts)
    d, idx = dst.tree.query(p, distance_upper_bound=corr_dist[1])
    valid = np.isfinite(d)
    valid[valid] &= nok[idx[valid]]
    if valid.sum() < 10:
        return fail
    q = dst.points[idx[valid]]
    n = normals[idx[valid]]
    pv = p[valid]
    r = np.einsum("ij,ij->i", n, pv - q)
    inl = np.abs(r) < inlier_dist
    inlier_ratio = float(inl.sum()) / len(src_pts)
    rmse = float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else np.inf
    rel = pv[inl] - T[:2]
    J = np.column_stack([n[inl, 0], n[inl, 1],
                         n[inl, 0] * -rel[:, 1] + n[inl, 1] * rel[:, 0]])
    H = J.T @ J
    sig2 = max(sigma, rmse if np.isfinite(rmse) else sigma) ** 2 * cov_inflation
    evals, evecs = np.linalg.eigh(H)
    var = np.minimum(sig2 / np.maximum(evals, 1e-12), max_var)
    cov = evecs @ np.diag(var) @ evecs.T + np.diag(np.square(min_std))
    cov_noise = cov.copy()
    et, vt = np.linalg.eigh(H[:2, :2])
    if degenerate_ratio > 0 and et[0] < degenerate_ratio * et[1]:
        u = np.array([vt[0, 0], vt[1, 0], 0.0])
        cov = cov + max_var * np.outer(u, u)
    min_eig = float(et[0]) / max(inl.sum(), 1)
    return IcpResult(T, cov, inlier_ratio, rmse, min_eig, it, converged, cov_noise)
