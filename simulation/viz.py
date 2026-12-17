from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
WALL = "#9a9a9a"
COLORS = {"gt": INK, "slam": "#257de0", "filter_only": "#f47230", "dead_reckoning": "#00b894"}
LABELS = {
    "gt": "Gerçek konum (ground truth)",
    "slam": "SLAM (EKF + pose graph)",
    "filter_only": "Sadece filtre (EKF, loop closure yok)",
    "dead_reckoning": "Dead reckoning (sadece teker)",
}
GOOD, WARNING, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
STATUS_ROWS = [
    ("LiDAR", "lidar_blackout", CRITICAL, "LiDAR kesintisi"),
    ("LiDAR", "lidar_degraded", SERIOUS, "LiDAR bozulması (toz/duman)"),
    ("Gyro", "gyro_dropout", CRITICAL, "Gyro kesintisi"),
    ("Teker", "wheel_slip", WARNING, "Teker kayması"),
]


def apply_style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2,
        "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 1.5, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    })


def draw_walls(ax, world):
    segs = world.segments.reshape(-1, 2, 2)
    ax.add_collection(LineCollection(segs, colors=WALL, linewidths=1.0, zorder=1))
    xmin, ymin, xmax, ymax = world.bounds
    ax.set_xlim(xmin - 2, xmax + 2)
    ax.set_ylim(ymin - 2, ymax + 2)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def cov_ellipse(cov2, n_sigma=3.0):
    evals, evecs = np.linalg.eigh(cov2)
    evals = np.maximum(evals, 1e-12)
    ang = np.degrees(np.arctan2(evecs[1, -1], evecs[0, -1]))
    return 2 * n_sigma * np.sqrt(evals[-1]), 2 * n_sigma * np.sqrt(evals[0]), ang


def status_spans(t, flags):
    flags = np.asarray(flags, dtype=bool)
    if not flags.any():
        return []
    d = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
    return [(t[s], max(t[e] - t[s], t[1] - t[0])) for s, e in zip(starts, ends)]


def draw_status(ax, t, status: dict, events=()):
    rows = ["Teker", "Gyro", "LiDAR"]
    handles = []
    for row, key, color, text in STATUS_ROWS:
        spans = status_spans(t, status.get(key, []))
        if spans:
            ax.broken_barh(spans, (rows.index(row) - 0.35, 0.7), color=color)
            handles.append(Patch(color=color, label=text))
    for te, row, text in events:
        ax.plot([te], [rows.index(row)], marker="v", ms=9, color=SERIOUS, mec=SURFACE, ls="")
        handles.append(Line2D([], [], marker="v", ms=8, color=SERIOUS, ls="", label=text))
    ax.set_yticks(range(3), rows)
    ax.set_ylim(-0.6, 2.6)
    ax.grid(False)
    ax.set_xlabel("zaman [s]")
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.1), fontsize=7)
    else:
        ax.text(0.5, 0.5, "Sensör arızası yok", transform=ax.transAxes, ha="center",
                va="center", color=INK2)


def fault_events(cfg):
    return [(f["t"], "Gyro", f"Gyro bias sıçraması (+{f['delta']} rad/s)")
            for f in cfg.get("faults", []) if f["type"] == "gyro_bias_step"]


def loop_segments(loops, kf_poses):
    good, bad = [], []
    for ev in loops:
        if not ev.get("accepted"):
            continue
        seg = [kf_poses[ev["i"], :2], kf_poses[ev["j"], :2]]
        (good if ev.get("correct") else bad).append(seg)
    return good, bad


class LiveView:
    def __init__(self, world, cfg, live=True, record=None, fps=10):
        apply_style()
        self.world = world
        self.live = live
        self.fig = plt.figure(figsize=(14, 10.5))
        gs = self.fig.add_gridspec(4, 1, height_ratios=[3.0, 3.0, 1.6, 0.6], hspace=0.45)
        self.ax_traj = self.fig.add_subplot(gs[0])
        self.ax_map = self.fig.add_subplot(gs[1])
        self.ax_err = self.fig.add_subplot(gs[2])
        self.ax_stat = self.fig.add_subplot(gs[3], sharex=self.ax_err)
        self.fig.suptitle(f"Konu 14 · GNSS-denied localization & SLAM · senaryo: {cfg['name']}",
                          x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)

        ax = self.ax_traj
        draw_walls(ax, world)
        ax.set_title("Kestirim vs gerçek konum (filtre için 3σ elipsi)")
        self.lines = {}
        for key, ls in [("dead_reckoning", "-"), ("filter_only", "-"), ("slam", "-"), ("gt", "--")]:
            self.lines[key], = ax.plot([], [], ls, color=COLORS[key], label=LABELS[key],
                                       lw=1.2 if key == "gt" else 1.5, zorder=3)
        self.scan = ax.scatter([], [], s=2, color=CRITICAL, zorder=4, label="Anlık LiDAR taraması")
        self.robot, = ax.plot([], [], "o", color=COLORS["slam"], ms=7, mec=SURFACE, mew=2, zorder=5)
        self.ell = Ellipse((0, 0), 0, 0, fill=False, ec=COLORS["filter_only"], lw=1.5, zorder=5)
        ax.add_patch(self.ell)
        self.lc_good = LineCollection([], colors=GOOD, linewidths=1.2, zorder=2)
        self.lc_bad = LineCollection([], colors=CRITICAL, linewidths=1.5, zorder=2)
        ax.add_collection(self.lc_good)
        ax.add_collection(self.lc_bad)
        handles = [self.lines[k] for k in ("gt", "slam", "filter_only", "dead_reckoning")] + [
            self.scan, Line2D([], [], color=GOOD, label="Loop closure (doğru)"),
            Line2D([], [], color=CRITICAL, label="Loop closure (yanlış)")]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        self.info = ax.text(1.01, 0.02, "", transform=ax.transAxes, va="bottom", fontsize=8,
                            color=INK, family="monospace")

        axm = self.ax_map
        axm.set_title("SLAM'in oluşturduğu occupancy grid haritası")
        self.img = axm.imshow(np.zeros((2, 2)), cmap="Greys", vmin=0, vmax=1, origin="lower",
                              interpolation="nearest")
        self.map_path, = axm.plot([], [], color=COLORS["slam"], lw=1.0)
        axm.set_aspect("equal")
        axm.set_xlabel("x [m]")
        axm.set_ylabel("y [m]")

        axe = self.ax_err
        axe.set_title("Konum hatası ‖p̂ − p‖")
        self.err_lines = {k: axe.plot([], [], color=COLORS[k], label=LABELS[k])[0]
                          for k in ("dead_reckoning", "filter_only", "slam")}
        axe.set_ylabel("hata [m]")
        axe.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        self.fig.subplots_adjust(left=0.05, right=0.80, top=0.94, bottom=0.05)

        self.events = fault_events(cfg)
        self.writer = None
        if record:
            from matplotlib.animation import PillowWriter
            self.writer = PillowWriter(fps=fps)
            self.writer.setup(self.fig, str(record), dpi=70)
        if live:
            plt.ion()
            self.fig.show()

    def update(self, t, log, system, loops):
        gt = np.asarray(log["gt"])
        est = {"slam": np.asarray(log["slam"]), "filter_only": np.asarray(log["filter_only"]),
               "dead_reckoning": np.asarray(log["dead_reckoning"])}
        ts = np.asarray(log["t"])
        self.lines["gt"].set_data(gt[:, 0], gt[:, 1])
        for k, v in est.items():
            self.lines[k].set_data(v[:, 0], v[:, 1])
            self.err_lines[k].set_data(ts, np.hypot(*(v[:, :2] - gt[:, :2]).T))
        p = est["slam"][-1]
        self.robot.set_data([p[0]], [p[1]])
        if system.last_scan is not None and len(system.last_scan):
            from gdslam.se2 import transform_points
            pts = transform_points(p, system.last_scan.points)
            self.scan.set_offsets(pts)
        else:
            self.scan.set_offsets(np.empty((0, 2)))
        w, h, ang = cov_ellipse(np.asarray(log["filter_cov"][-1])[:2, :2])
        self.ell.set_center(est["filter_only"][-1][:2])
        self.ell.set_width(w)
        self.ell.set_height(h)
        self.ell.set_angle(ang)
        good, bad = loop_segments(loops, system.graph.x)
        self.lc_good.set_segments(good)
        self.lc_bad.set_segments(bad)

        self.img.set_data(system.map.probability())
        self.img.set_extent(system.map.extent)
        kf = system.graph.x
        self.map_path.set_data(kf[:, 0], kf[:, 1])

        self.ax_err.set_xlim(0, max(t, 10))
        top = max(1.0, max(np.nanmax(l.get_ydata()) for l in self.err_lines.values()) * 1.1)
        self.ax_err.set_ylim(0, top)
        self.ax_stat.cla()
        draw_status(self.ax_stat, ts, {k: log["status"][k] for k in log["status"]},
                    [e for e in self.events if e[0] <= t])
        self.ax_stat.set_xlim(0, max(t, 10))

        n_acc = sum(1 for e in loops if e["accepted"])
        n_bad = sum(1 for e in loops if e["accepted"] and not e.get("correct"))
        self.info.set_text(f"t = {t:6.1f} s\nkeyframe: {len(system.kfs)}\n"
                           f"loop closure: {n_acc} kabul ({n_bad} yanlış)\n"
                           f"SLAM hatası: {np.hypot(*(p[:2] - gt[-1, :2])):.2f} m")
        if self.writer:
            self.writer.grab_frame()
        if self.live:
            self.fig.canvas.draw_idle()
            plt.pause(0.001)

    def close(self):
        if self.writer:
            self.writer.finish()
        if self.live:
            plt.ioff()
            plt.show()
        plt.close(self.fig)


def summary_figures(res: dict, world, out_dir: Path):
    apply_style()
    out_dir = Path(out_dir)
    t, gt = res["t"], res["gt"]
    est = {k: res[k] for k in ("slam", "filter_only", "dead_reckoning")}
    name = res["name"]

    fig, ax = plt.subplots(figsize=(13, 5.6))
    draw_walls(ax, world)
    for k in ("dead_reckoning", "filter_only"):
        ax.plot(est[k][:, 0], est[k][:, 1], color=COLORS[k], label=LABELS[k], zorder=3)
    ax.plot(res["kf_slam"][:, 0], res["kf_slam"][:, 1], color=COLORS["slam"],
            label=LABELS["slam"] + " · son optimize", zorder=4)
    ax.plot(gt[:, 0], gt[:, 1], "--", color=INK, lw=1.2, label=LABELS["gt"], zorder=5)
    good, bad = loop_segments(res["loops"], res["kf_slam"])
    ax.add_collection(LineCollection(good, colors=GOOD, linewidths=1.0, zorder=2))
    ax.add_collection(LineCollection(bad, colors=CRITICAL, linewidths=1.5, zorder=2))
    handles, _ = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color=GOOD, label=f"Loop closure, doğru ({len(good)})"),
                Line2D([], [], color=CRITICAL, label=f"Loop closure, yanlış ({len(bad)})")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"Yörüngeler · {name}")
    fig.tight_layout()
    fig.savefig(out_dir / "trajectories.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(5, 1, figsize=(12, 12), sharex=True,
                            gridspec_kw=dict(height_ratios=[2, 2, 2, 1.6, 0.8]))
    ax = axs[0]
    for k in ("dead_reckoning", "filter_only", "slam"):
        ax.plot(t, np.hypot(*(est[k][:, :2] - gt[:, :2]).T), color=COLORS[k], label=LABELS[k])
    ax.plot(res["kf_t"], np.hypot(*(res["kf_slam"][:, :2] - res["kf_gt"][:, :2]).T), ".",
            color=COLORS["slam"], ms=3, alpha=0.6, label="SLAM keyframe (smoothing, son hali)")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, None)
    ax.set_ylabel("konum hatası [m] (log)")
    ax.set_title("a) Konum hatası: filtreleme drift eder, loop closure geri çeker")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))

    ax = axs[1]
    cov = res["filter_cov"]
    e = est["filter_only"] - gt
    for i, (lab, alpha) in enumerate([("x", 1.0), ("y", 0.6)]):
        s3 = 3 * np.sqrt(cov[:, i, i])
        ax.plot(t, e[:, i], color=COLORS["filter_only"], alpha=alpha, label=f"hata {lab}")
        ax.plot(t, s3, color=INK2, lw=1.0, ls=["-", ":"][i], label=f"±3σ {lab}")
        ax.plot(t, -s3, color=INK2, lw=1.0, ls=["-", ":"][i])
    ax.set_ylabel("[m]")
    ax.set_title("b) Sadece filtre: hata ve filtrenin kendi belirsizliği (3σ)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), ncol=1)

    ax = axs[2]
    lo, hi = res["metrics"]["nees_filter"]["band"]
    ax.semilogy(t, np.maximum(res["nees_filter"], 1e-3), color=COLORS["filter_only"],
                label="NEES (sadece filtre)")
    ax.axhspan(lo, hi, color=GRID, alpha=0.9, label="χ²(3) %95 bandı")
    ax.axhline(3.0, color=INK2, lw=1.0, ls="--", label="beklenen = 3")
    ax.set_ylabel("NEES")
    ax.set_title("c) Tutarlılık: belirsizlik gerçek hatayı açıklıyor mu?")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))

    ax = axs[3]
    icp = res["icp_log"]
    if len(icp):
        ax.semilogy(icp[:, 0], icp[:, 3], ".", ms=2, color=COLORS["slam"],
                    label="ICP en belirsiz yön (std)")
        ax.semilogy(icp[:, 0], icp[:, 4], ".", ms=2, color=INK2, label="ICP en iyi yön (std)")
    ax.set_ylabel("std [m]")
    ax.set_title("d) Gözlemlenebilirlik: koridorda scan matching bir yönde bilgi taşımaz")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))

    draw_status(axs[4], t, res["status"], res["fault_events"])
    axs[4].set_xlim(t[0], t[-1])
    fig.tight_layout()
    fig.savefig(out_dir / "errors.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(3, 1, figsize=(12, 13))
    mq = res["metrics"]["map"]
    for ax, key, title in [
        (axs[0], "reference", "Referans: aynı taramalar gerçek pozlarla (ideal)"),
        (axs[1], "filter_only", "Sadece filtre pozlarıyla"),
        (axs[2], "slam", "SLAM (optimize edilmiş keyframe pozları)"),
    ]:
        ax.imshow(res["maps"][key], cmap="Greys", vmin=0, vmax=1, origin="lower",
                  extent=res["map_extent"], interpolation="nearest")
        q = mq.get(key, {})
        sub = (f" · precision {q['precision']:.2f}, recall {q.get('recall', np.nan):.2f}"
               if q else "")
        ax.set_title(title + sub)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    fig.tight_layout()
    fig.savefig(out_dir / "maps.png", dpi=130)
    plt.close(fig)
