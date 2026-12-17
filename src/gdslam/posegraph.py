from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from . import se2


def robust_weight(chi2: np.ndarray, kernel: str, param: float):
    if kernel in (None, "none"):
        return chi2, np.ones_like(chi2)
    if kernel == "huber":
        e = np.sqrt(chi2)
        w = np.where(e <= param, 1.0, param / np.maximum(e, 1e-12))
        rho = np.where(e <= param, chi2, 2 * param * e - param ** 2)
        return rho, w
    if kernel == "cauchy":
        c2 = param ** 2
        return c2 * np.log1p(chi2 / c2), 1.0 / (1.0 + chi2 / c2)
    if kernel == "dcs":
        s = np.minimum(1.0, 2 * param / (param + chi2))
        return s ** 2 * chi2 + param * (s - 1) ** 2, s ** 2
    raise ValueError(f"unknown kernel {kernel}")


class PoseGraph:
    def __init__(self, kernel: str = "none", kernel_param: float = 1.0):
        self.poses: list[np.ndarray] = []
        self.edges: list[dict] = []
        self.kernel = kernel
        self.kernel_param = kernel_param
        self.last_weights = None

    def add_node(self, pose) -> int:
        self.poses.append(np.asarray(pose, dtype=float).copy())
        return len(self.poses) - 1

    def add_edge(self, i: int, j: int, z, info, kind: str = "odom", **meta) -> int:
        self.edges.append(dict(i=i, j=j, z=np.asarray(z, float), info=np.asarray(info, float),
                               kind=kind, **meta))
        return len(self.edges) - 1

    @property
    def x(self) -> np.ndarray:
        return np.array(self.poses) if self.poses else np.zeros((0, 3))

    def _arrays(self):
        I = np.array([e["i"] for e in self.edges])
        J = np.array([e["j"] for e in self.edges])
        Z = np.array([e["z"] for e in self.edges])
        Om = np.array([e["info"] for e in self.edges])
        robust = np.array([e["kind"] == "loop" for e in self.edges])
        return I, J, Z, Om, robust

    def _errors(self, x, I, J, Z):
        d = se2.between_batch(x[I], x[J])
        c, s = np.cos(Z[:, 2]), np.sin(Z[:, 2])
        tx, ty = d[:, 0] - Z[:, 0], d[:, 1] - Z[:, 1]
        e = np.stack([c * tx + s * ty, -s * tx + c * ty, se2.wrap(d[:, 2] - Z[:, 2])], axis=1)
        return e

    def _cost(self, x, I, J, Z, Om, robust):
        e = self._errors(x, I, J, Z)
        chi2 = np.einsum("ei,eij,ej->e", e, Om, e)
        rho, w = robust_weight(chi2, self.kernel, self.kernel_param)
        rho = np.where(robust, rho, chi2)
        w = np.where(robust, w, 1.0)
        return float(rho.sum()), e, w

    def _linearize(self, x, I, J, Z, Om, robust):
        n = len(x)
        _, e, w = self._cost(x, I, J, Z, Om, robust)
        xi, xj = x[I], x[J]
        c, s = np.cos(xi[:, 2]), np.sin(xi[:, 2])
        dx, dy = xj[:, 0] - xi[:, 0], xj[:, 1] - xi[:, 1]
        cz, sz = np.cos(Z[:, 2]), np.sin(Z[:, 2])
        E = len(I)
        A = np.zeros((E, 3, 3))
        B = np.zeros((E, 3, 3))
        A[:, 0, 0], A[:, 0, 1], A[:, 0, 2] = -c, -s, -s * dx + c * dy
        A[:, 1, 0], A[:, 1, 1], A[:, 1, 2] = s, -c, -c * dx - s * dy
        A[:, 2, 2] = -1.0
        B[:, 0, 0], B[:, 0, 1] = c, s
        B[:, 1, 0], B[:, 1, 1] = -s, c
        B[:, 2, 2] = 1.0
        Rz = np.zeros((E, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1] = cz, sz, -sz, cz
        Rz[:, 2, 2] = 1.0
        A = Rz @ A
        B = Rz @ B
        Omw = Om * w[:, None, None]
        At, Bt = A.transpose(0, 2, 1), B.transpose(0, 2, 1)
        Hii, Hij, Hjj = At @ Omw @ A, At @ Omw @ B, Bt @ Omw @ B
        bi = np.einsum("eij,ej->ei", At @ Omw, e)
        bj = np.einsum("eij,ej->ei", Bt @ Omw, e)

        r3 = np.arange(3)
        def blocks(rows, cols, vals):
            rr = (3 * rows[:, None, None] + r3[None, :, None]).repeat(3, 2)
            cc = (3 * cols[:, None, None] + r3[None, None, :]).repeat(3, 1)
            return rr.ravel(), cc.ravel(), vals.ravel()
        parts = [blocks(I, I, Hii), blocks(I, J, Hij), blocks(J, I, Hij.transpose(0, 2, 1)),
                 blocks(J, J, Hjj)]
        rows = np.concatenate([p[0] for p in parts])
        cols = np.concatenate([p[1] for p in parts])
        vals = np.concatenate([p[2] for p in parts])
        H = sp.csr_matrix((vals, (rows, cols)), shape=(3 * n, 3 * n))
        b = np.zeros(3 * n)
        np.add.at(b, (3 * I[:, None] + r3).ravel(), bi.ravel())
        np.add.at(b, (3 * J[:, None] + r3).ravel(), bj.ravel())
        anchor = sp.csr_matrix((np.full(3, 1e9), (r3, r3)), shape=(3 * n, 3 * n))
        return H + anchor, b, w

    def optimize(self, max_iter: int = 20, tol: float = 1e-6) -> dict:
        if not self.edges:
            return dict(iterations=0, cost=0.0)
        I, J, Z, Om, robust = self._arrays()
        x = self.x
        cost, _, _ = self._cost(x, I, J, Z, Om, robust)
        lam = 1e-4
        it = 0
        for it in range(1, max_iter + 1):
            H, b, _ = self._linearize(x, I, J, Z, Om, robust)
            Hd = H + lam * sp.diags(H.diagonal())
            dx = spsolve(Hd.tocsc(), -b).reshape(-1, 3)
            x_new = x + dx
            x_new[:, 2] = se2.wrap(x_new[:, 2])
            new_cost, _, _ = self._cost(x_new, I, J, Z, Om, robust)
            if np.isfinite(new_cost) and new_cost < cost:
                x, rel = x_new, (cost - new_cost) / max(cost, 1e-12)
                cost = new_cost
                lam = max(lam / 3.0, 1e-9)
                if rel < tol or np.abs(dx).max() < 1e-6:
                    break
            else:
                lam *= 5.0
                if lam > 1e6:
                    break
        self.poses = [p for p in x]
        _, _, w = self._cost(x, I, J, Z, Om, robust)
        self.last_weights = w
        return dict(iterations=it, cost=cost)

    def marginal_covariances(self) -> np.ndarray | None:
        n = len(self.poses)
        if n == 0 or n > 2500 or not self.edges:
            return None
        I, J, Z, Om, robust = self._arrays()
        H, _, _ = self._linearize(self.x, I, J, Z, Om, robust)
        cov = np.linalg.inv(H.toarray())
        idx = np.arange(n)
        return np.stack([cov[3 * i:3 * i + 3, 3 * i:3 * i + 3] for i in idx])
