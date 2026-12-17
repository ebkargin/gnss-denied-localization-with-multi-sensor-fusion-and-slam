from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import chi2

from . import se2


def pose_errors(gt: np.ndarray, est: np.ndarray) -> np.ndarray:
    e = est - gt
    e[:, 2] = se2.wrap(e[:, 2])
    return e


def ate(gt: np.ndarray, est: np.ndarray) -> dict:
    e = pose_errors(gt, est)
    d = np.hypot(e[:, 0], e[:, 1])
    return dict(rmse=float(np.sqrt(np.mean(d ** 2))), mean=float(d.mean()),
                max=float(d.max()), final=float(d[-1]),
                yaw_rmse_deg=float(np.degrees(np.sqrt(np.mean(e[:, 2] ** 2)))))


def rpe(gt: np.ndarray, est: np.ndarray, delta: float = 10.0) -> dict:
    step = np.hypot(*np.diff(gt[:, :2], axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    j = np.searchsorted(cum, cum + delta)
    ok = j < len(gt)
    i, j = np.nonzero(ok)[0], j[ok]
    if len(i) == 0:
        return dict(trans_rmse=np.nan, rot_rmse_deg=np.nan, drift_pct=np.nan)
    rg = se2.between_batch(gt[i], gt[j])
    re = se2.between_batch(est[i], est[j])
    d = se2.between_batch(rg, re)
    t = np.hypot(d[:, 0], d[:, 1])
    return dict(trans_rmse=float(np.sqrt(np.mean(t ** 2))),
                rot_rmse_deg=float(np.degrees(np.sqrt(np.mean(d[:, 2] ** 2)))),
                drift_pct=float(100.0 * np.mean(t) / delta))


def nees(gt: np.ndarray, est: np.ndarray, covs: np.ndarray) -> np.ndarray:
    e = pose_errors(gt, est)
    return np.einsum("ni,nij,nj->n", e, np.linalg.inv(covs), e)


def nees_band(dof: int = 3, runs: int = 1, conf: float = 0.95):
    a = (1.0 - conf) / 2.0
    return (chi2.ppf(a, runs * dof) / runs, chi2.ppf(1.0 - a, runs * dof) / runs)


def consistency_summary(n: np.ndarray, dof: int = 3, runs: int = 1) -> dict:
    lo, hi = nees_band(dof, runs)
    return dict(mean_nees=float(np.mean(n)), expected=float(dof),
                band=[float(lo), float(hi)],
                frac_in_band=float(np.mean((n >= lo) & (n <= hi))),
                frac_above=float(np.mean(n > hi)))


def map_quality(prob: np.ndarray, gt_walls: np.ndarray, res: float,
                reference: np.ndarray | None = None, tol: float = 0.2) -> dict:
    occ = prob > 0.65
    if not occ.any():
        return dict(precision=0.0, mean_err=np.nan, recall=0.0)
    dist_true = distance_transform_edt(~gt_walls) * res
    err = dist_true[occ]
    out = dict(precision=float(np.mean(err <= tol)), mean_err=float(err.mean()),
               occupied_cells=int(occ.sum()))
    if reference is not None:
        ref = reference > 0.65
        dist_est = distance_transform_edt(~occ) * res
        out["recall"] = float(np.mean(dist_est[ref] <= tol)) if ref.any() else np.nan
    return out
