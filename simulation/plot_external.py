from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "simulation")]

from gdsim.world import build_world
from viz import COLORS, INK, apply_style, draw_walls

EXTERNAL = {
    "robot_localization": ("#f2a600", "robot_localization (EKF: teker + gyro)"),
    "slam_toolbox": ("#ee7fac", "slam_toolbox (Karto + Ceres)"),
}


def main():
    ap = argparse.ArgumentParser(description="Compare our estimator with the external ROS 2 baselines of a Gazebo compare run.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--world", default="industrial_hall")
    args = ap.parse_args()

    d = np.load(args.run_dir / "log.npz")
    t, gt = d["t"], d["gt"]
    series = {
        "filter_only": (t, d["filter_only"], COLORS["filter_only"], "Sadece filtre (bizim EKF)"),
        "slam": (t, d["slam"], COLORS["slam"], "SLAM (bizim EKF + pose graph)"),
    }
    for name, (color, label) in EXTERNAL.items():
        f = args.run_dir / f"external_{name}.npy"
        if f.exists():
            a = np.load(f)
            series[name] = (a[:, 0], a[:, 1:4], color, label)

    apply_style()
    fig, (ax, axe) = plt.subplots(2, 1, figsize=(11, 8.6), gridspec_kw=dict(height_ratios=[1.1, 1]))
    draw_walls(ax, build_world(args.world))
    ax.plot(gt[:, 0], gt[:, 1], "--", color=INK, lw=1.2, label="Gerçek konum (ground truth)")
    for ts, p, color, label in series.values():
        ax.plot(p[:, 0], p[:, 1], color=color, lw=1.6, label=label)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Yörüngeler · {args.run_dir.name}", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)

    for ts, p, color, label in series.values():
        g = gt[np.clip(np.searchsorted(t, ts), 0, len(t) - 1)]
        err = np.hypot(p[:, 0] - g[:, 0], p[:, 1] - g[:, 1])
        rmse = float(np.sqrt(np.mean(err ** 2)))
        shown = np.where(err > 1e-3, err, np.nan)
        axe.plot(ts, shown, color=color, lw=1.0, label=f"{label}: ATE {rmse:.2f} m")
    axe.set_yscale("log")
    axe.set_xlabel("zaman [s]")
    axe.set_ylabel("konum hatası [m] (log)")
    axe.set_title("Konum hatası: LiDAR'sız füzyon drift eder, scan matching + loop closure sınırlar",
                  loc="left", fontweight="bold")
    axe.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)

    fig.tight_layout()
    out = args.run_dir / "external.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
