from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "simulation")]

FILTERS = [("ekf", "EKF", "#f47230"), ("ukf", "UKF", "#257de0"), ("pf", "PF (2000 parçacık)", "#00b894")]


def load(scenario):
    out = {}
    for key, label, color in FILTERS:
        d = ROOT / "results" / "monte_carlo" / (scenario if key == "ekf" else f"{scenario}_{key}")
        if (d / "summary.json").exists():
            out[key] = (label, color, json.loads((d / "summary.json").read_text(encoding="utf-8")),
                        dict(np.load(d / "anees.npz")))
    return out


def plot(scenario, data):
    import matplotlib.pyplot as plt
    from viz import AXIS, INK2, apply_style

    apply_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [3, 1]})
    band = next(iter(data.values()))[2]["anees_band"]
    ax.axhspan(*band, color="#e7e7e7", zorder=0, label=f"%95 ANEES bandı [{band[0]:.2f}, {band[1]:.2f}]")
    ax.axhline(3, color=INK2, ls="--", lw=1.0, label="beklenen = 3")
    for k, (label, color, s, a) in data.items():
        m = a["t"] > 4.0
        ax.plot(a["t"][m], a["anees"][m], color=color, lw=1.8,
                label=f"{label}: bantta %{100 * s['filter']['frac_in_band']:.0f}")
    ax.set_yscale("log")
    ax.set_xlabel("zaman [s]")
    ax.set_ylabel("ANEES (log)")
    ax.set_title(f"{scenario}: tutarlılık (20 koşunun ortalama NEES'i)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False)

    for i, (k, (label, color, s, a)) in enumerate(data.items()):
        y = a["ate_filter"]
        x = i + np.linspace(-0.18, 0.18, len(y))
        bx.scatter(x, y, s=22, color=color, edgecolor="white", linewidth=1.0, zorder=3)
        bx.plot([i - 0.28, i + 0.28], [y.mean()] * 2, color=INK2, lw=1.5, zorder=4)
    bx.set_xticks(range(len(data)), [v[0].split(" ")[0] for v in data.values()])
    bx.set_ylabel("filtre ATE [m]")
    bx.set_ylim(bottom=0)
    bx.set_title("doğruluk (nokta = koşu, çizgi = ortalama)", loc="left", fontweight="bold")
    for b in (ax, bx):
        b.grid(True, color="#e7e7e7")
        for sp in b.spines.values():
            sp.set_color(AXIS)
    fig.tight_layout()
    out = ROOT / "results" / "monte_carlo" / f"filters_{scenario}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    for scenario in sys.argv[1:] or ["baseline"]:
        data = load(scenario)
        print(f"\n{scenario}")
        print("| Filtre | ANEES ort. (medyan) | Bantta | Üstünde | Altında | Filtre ATE | SLAM smoothed ATE | Süre / koşu |")
        print("|---|---|---|---|---|---|---|---|")
        for k, (label, color, s, a) in data.items():
            f, af, sm = s["filter"], s["ate_filter"], s["ate_smoothed"]
            print(f"| {label} | {f['anees_time_mean']:.2f} ({f['anees_time_median']:.2f}) | "
                  f"%{100 * f['frac_in_band']:.0f} | %{100 * f['frac_above']:.0f} | %{100 * f['frac_below']:.0f} | "
                  f"{af['mean']:.2f} ± {af['std']:.2f} m | {sm['mean']:.2f} ± {sm['std']:.2f} m | "
                  f"{s.get('runtime_s_mean', float('nan')):.0f} s |")
        print("figür:", plot(scenario, data))


if __name__ == "__main__":
    main()
