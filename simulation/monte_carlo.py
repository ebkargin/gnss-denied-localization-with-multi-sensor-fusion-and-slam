from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "simulation")]
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import numpy as np
from scipy.stats import chi2

DOF = 3
WHEEL_SCALE_STD = 0.002


def run_one(path: str, seed: int, randomize: bool, filt: str = "ekf") -> dict:
    from config import load_config
    from run import simulate

    cfg = load_config(path, {"seed": seed})
    cfg["estimator"]["ekf"]["filter"] = filt
    if randomize:
        rng = np.random.default_rng(seed + 1_000_003)
        s = cfg["sensors"]
        s["wheel"]["scale_error"] = (1.0 + rng.normal(0.0, WHEEL_SCALE_STD, 2)).tolist()
        s["gyro"]["bias_init"] = float(rng.normal(0.0, cfg["estimator"]["ekf"].get("init_bias_std", 0.02)))
    res, _ = simulate(cfg, verbose=False)
    m = res["metrics"]
    return dict(
        seed=seed, t=res["t"], nees=res["nees_filter"], runtime=m["runtime_s"],
        nees_smoothed=res.get("nees_smoothed", np.zeros(0)),
        ate_filter=m["ate_online"]["filter_only"]["rmse"],
        ate_smoothed=m["ate_keyframes"]["slam_smoothed"]["rmse"],
        lc_accepted=m["loop_closure"]["accepted"],
        lc_wrong=m["loop_closure"]["accepted"] - m["loop_closure"]["accepted_correct"],
        completed=m["route_completed"],
    )


def band(n_runs: int, level=0.95):
    a = (1 - level) / 2
    return chi2.ppf(a, DOF * n_runs) / n_runs, chi2.ppf(1 - a, DOF * n_runs) / n_runs


def analyse(runs: list[dict]) -> tuple[dict, dict]:
    n = len(runs)
    length = min(len(r["t"]) for r in runs)
    t = runs[0]["t"][:length]
    E = np.vstack([r["nees"][:length] for r in runs])
    moving = t > 4.0
    anees = E.mean(axis=0)
    lo, hi = band(n)
    lo1, hi1 = band(1)
    a = anees[moving]
    sm = np.concatenate([r["nees_smoothed"] for r in runs]) if runs[0]["nees_smoothed"].size else np.zeros(0)
    ate_f = np.array([r["ate_filter"] for r in runs])
    ate_s = np.array([r["ate_smoothed"] for r in runs])
    summary = dict(
        runs=n, seeds=[r["seed"] for r in runs],
        anees_band=[lo, hi],
        filter=dict(
            anees_time_mean=float(a.mean()), anees_time_median=float(np.median(a)),
            frac_in_band=float(np.mean((a >= lo) & (a <= hi))),
            frac_above=float(np.mean(a > hi)), frac_below=float(np.mean(a < lo)),
            single_run_frac_in_band=float(np.mean((E[:, moving] >= lo1) & (E[:, moving] <= hi1))),
        ),
        smoothed=dict(
            mean=float(sm.mean()) if sm.size else None,
            median=float(np.median(sm)) if sm.size else None,
            frac_in_single_run_band=float(np.mean((sm >= lo1) & (sm <= hi1))) if sm.size else None,
        ),
        ate_filter=dict(mean=float(ate_f.mean()), std=float(ate_f.std(ddof=1)), max=float(ate_f.max())),
        ate_smoothed=dict(mean=float(ate_s.mean()), std=float(ate_s.std(ddof=1)),
                          median=float(np.median(ate_s)), max=float(ate_s.max())),
        loop_closures=dict(accepted_mean=float(np.mean([r["lc_accepted"] for r in runs])),
                           wrong_mean=float(np.mean([r["lc_wrong"] for r in runs])),
                           runs_with_wrong=int(sum(r["lc_wrong"] > 0 for r in runs))),
        all_completed=bool(all(r["completed"] for r in runs)),
    )
    arrays = dict(t=t, nees=E, anees=anees, ate_filter=ate_f, ate_smoothed=ate_s, smoothed_nees=sm)
    return summary, arrays


def plot(summary: dict, arrays: dict, title: str, out: Path):
    import matplotlib.pyplot as plt
    from viz import AXIS, COLORS, INK2, apply_style

    apply_style()
    t, E, anees = arrays["t"], arrays["nees"], arrays["anees"]
    lo, hi = summary["anees_band"]
    m = t > 4.0
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for row in E:
        ax.plot(t[m], row[m], color=AXIS, lw=0.5, alpha=0.5)
    ax.plot([], [], color=AXIS, lw=1.0, label=f"tek koşu NEES ({len(E)} koşu)")
    ax.axhspan(lo, hi, color="#e7e7e7", zorder=0,
               label=f"χ²({DOF}·{len(E)})/{len(E)} %95 bandı [{lo:.2f}, {hi:.2f}]")
    ax.axhline(DOF, color=INK2, ls="--", lw=1.0, label=f"beklenen = {DOF}")
    ax.plot(t[m], anees[m], color=COLORS["filter_only"], lw=1.8, label="ANEES (koşular üzerinde ortalama)")
    ax.set_yscale("log")
    ax.set_xlabel("zaman [s]")
    ax.set_ylabel("NEES (log)")
    f = summary["filter"]
    ax.set_title(f"{title}: ANEES zamanın %{100 * f['frac_in_band']:.0f}'i bantta · "
                 f"%{100 * f['frac_above']:.0f}'i üstünde (aşırı güven) · "
                 f"%{100 * f['frac_below']:.0f}'i altında (aşırı temkin)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Monte Carlo consistency test: average NEES (ANEES) over independent runs.")
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=1000, help="seeds are seed0 .. seed0+runs-1")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--randomize-systematic", action="store_true")
    ap.add_argument("--filter", default="ekf", choices=["ekf", "ukf", "pf"],
                    help="estimation method for the front end (same measurements)")
    ap.add_argument("--out", default=str(ROOT / "results" / "monte_carlo"))
    args = ap.parse_args()

    jobs = [(str(Path(p).resolve()), args.seed0 + k) for p in args.scenarios for k in range(args.runs)]
    results: dict[str, list] = {p: [] for p, _ in jobs}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, p, s, args.randomize_systematic, args.filter): (p, s)
                for p, s in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            p, s = futs[fut]
            results[p].append(fut.result())
            print(f"[{i}/{len(jobs)}] {Path(p).stem} seed {s} done ({time.time() - t0:.0f} s)", flush=True)

    from config import load_config
    for p, runs in results.items():
        runs.sort(key=lambda r: r["seed"])
        name = (load_config(p)["name"] + ("_random" if args.randomize_systematic else "")
                + ("" if args.filter == "ekf" else f"_{args.filter}"))
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        summary, arrays = analyse(runs)
        summary.update(scenario=name, randomize_systematic=args.randomize_systematic,
                       method=args.filter,
                       runtime_s_mean=float(np.mean([r["runtime"] for r in runs])))
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(out / "anees.npz", **arrays)
        plot(summary, arrays, name, out / "anees.png")
        f, s = summary["filter"], summary["ate_smoothed"]
        print(f"\n=== {name} ({summary['runs']} koşu)")
        print(f"  ANEES zaman ortalaması {f['anees_time_mean']:.2f} (medyan {f['anees_time_median']:.2f}), "
              f"bant [{summary['anees_band'][0]:.2f}, {summary['anees_band'][1]:.2f}]: "
              f"%{100 * f['frac_in_band']:.0f} içinde, %{100 * f['frac_above']:.0f} üstünde")
        print(f"  filtre ATE {summary['ate_filter']['mean']:.2f} ± {summary['ate_filter']['std']:.2f} m, "
              f"SLAM smoothed ATE {s['mean']:.2f} ± {s['std']:.2f} m (medyan {s['median']:.2f}, en kötü {s['max']:.2f})")
        print(f"  loop closure ort. {summary['loop_closures']['accepted_mean']:.1f} kabul / "
              f"{summary['loop_closures']['wrong_mean']:.1f} yanlış; yanlışlı koşu {summary['loop_closures']['runs_with_wrong']}")
        print(f"  çıktılar: {out}")


if __name__ == "__main__":
    main()
