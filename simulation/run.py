from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "simulation"))

from config import load_config
from gdsim.robot import DiffDriveRobot, PathFollower
from gdsim.sensors import SensorSuite
from gdsim.world import build_world
from gdslam import metrics, se2
from gdslam.mapping import OccupancyGrid
from gdslam.pipeline import SlamSystem

STATUS_KEYS = ("lidar_blackout", "lidar_degraded", "gyro_dropout", "wheel_slip")


def label_loop(ev, kf_gt, trans_tol=0.5, rot_tol=np.radians(5.0)):
    true_rel = se2.between(kf_gt[ev["i"]], kf_gt[ev["j"]])
    d = se2.between(true_rel, ev["z"])
    ev["correct"] = bool(np.hypot(d[0], d[1]) < trans_tol and abs(d[2]) < rot_tol)
    ev["true_error"] = float(np.hypot(d[0], d[1]))


def simulate(cfg: dict, live=False, record=None, viz_every=1.0, verbose=True) -> tuple[dict, object]:
    rng = np.random.default_rng(cfg["seed"])
    world = build_world(cfg["world"])
    rc = cfg["robot"]
    robot = DiffDriveRobot(world.start_pose, rc["wheel_base"])
    ctrl = PathFollower(world.route, rc["v_max"], rc["w_max"], rc["lookahead"])
    sensors = SensorSuite(cfg["sensors"], cfg["faults"], world, rng)
    cfg["estimator"]["ekf"].setdefault("pf_seed", int(cfg.get("seed", 0)) * 7 + 11)
    system = SlamSystem(world.start_pose, cfg["estimator"], world.bounds, rc["wheel_base"])
    dt, every, t_max = cfg["sim"]["dt"], cfg["sim"]["lidar_every"], cfg["sim"]["t_max"]

    view = None
    if live or record:
        from viz import LiveView
        view = LiveView(world, cfg, live=live, record=record)

    log = defaultdict(list)
    log["status"] = {k: [] for k in STATUS_KEYS}
    kf_gt: list[np.ndarray] = []
    t, step, last_view, wall0 = 0.0, 0, -np.inf, time.time()
    while not ctrl.done and t < t_max:
        v, w = ctrl.command(robot.pose)
        robot.step(v, w, dt)
        t += dt
        step += 1
        wheel = sensors.wheel(t, robot, dt)
        gyro = sensors.gyro(t, robot, dt)
        system.on_proprio(dt, wheel, gyro)
        if step % every == 0:
            n_kf = len(system.kfs)
            system.on_scan(t, sensors.lidar(t, robot))
            kf_gt += [robot.pose.copy()] * (len(system.kfs) - n_kf)
        for ev in system.events:
            if ev["type"] == "loop":
                label_loop(ev, kf_gt)
                if verbose and ev["accepted"]:
                    tag = "doğru" if ev["correct"] else "YANLIŞ"
                    print(f"  t={t:6.1f}s loop closure kf{ev['i']}<->kf{ev['j']} ({tag}, "
                          f"gerçek hata {ev['true_error']:.2f} m)")
        system.events.clear()

        log["t"].append(t)
        log["gt"].append(robot.pose.copy())
        log["slam"].append(system.pose)
        log["filter_only"].append(system.ekf_odom.pose)
        log["filter_cov"].append(system.ekf_odom.pose_cov)
        log["dead_reckoning"].append(system.dead_reckoning.copy())
        log["gyro_bias_true"].append(sensors.gyro_bias)
        log["gyro_bias_est"].append(system.ekf.x[5])
        for k in STATUS_KEYS:
            log["status"][k].append(sensors.status.get(k, False))
        if view and t - last_view >= viz_every:
            view.update(t, log, system, system.loops)
            last_view = t

    covs = system.finalize()
    if view:
        view.update(t, log, system, system.loops)
        view.close()
    res = evaluate(cfg, world, system, log, kf_gt, covs)
    res["runtime_s"] = time.time() - wall0
    res["metrics"]["runtime_s"] = res["runtime_s"]
    res["metrics"]["sim_time_s"] = t
    res["metrics"]["route_completed"] = bool(ctrl.done)
    return res, world


def evaluate(cfg, world, system, log, kf_gt, covs) -> dict:
    res = {k: np.asarray(log[k]) for k in ("t", "gt", "slam", "filter_only", "filter_cov",
                                            "dead_reckoning", "gyro_bias_true", "gyro_bias_est")}
    res["status"] = {k: np.asarray(v) for k, v in log["status"].items()}
    res["name"] = cfg["name"]
    from viz import fault_events
    res["fault_events"] = fault_events(cfg)
    gt = res["gt"]
    kf_gt = np.asarray(kf_gt)
    kf_slam = system.graph.x
    kf_odom = np.array([k.odom_pose for k in system.kfs])
    res.update(kf_gt=kf_gt, kf_slam=kf_slam, kf_odom=kf_odom,
               kf_t=np.array([k.t for k in system.kfs]), loops=system.loops,
               icp_log=np.asarray(system.icp_log))

    m = {"scenario": cfg["name"], "description": cfg.get("description", ""), "seed": cfg["seed"]}
    m["ate_online"] = {k: metrics.ate(gt, res[k]) for k in ("dead_reckoning", "filter_only", "slam")}
    m["ate_keyframes"] = {"filter_only": metrics.ate(kf_gt, kf_odom),
                          "slam_smoothed": metrics.ate(kf_gt, kf_slam)}
    m["rpe_10m"] = {k: metrics.rpe(gt, res[k], 10.0) for k in ("dead_reckoning", "filter_only", "slam")}
    m["rpe_10m"]["slam_smoothed"] = metrics.rpe(kf_gt, kf_slam, 10.0)

    res["nees_filter"] = metrics.nees(gt, res["filter_only"], res["filter_cov"])
    m["nees_filter"] = metrics.consistency_summary(res["nees_filter"])
    if covs is not None:
        res["nees_smoothed"] = metrics.nees(kf_gt, kf_slam, covs)
        m["nees_smoothed"] = metrics.consistency_summary(res["nees_smoothed"])

    loops = system.loops
    weights = system.loop_weights()
    acc = [e for e in loops if e["accepted"]]
    wrong = [e for e in acc if not e["correct"]]
    m["loop_closure"] = dict(
        candidates_checked=len(loops), accepted=len(acc), accepted_correct=len(acc) - len(wrong),
        accepted_wrong=len(wrong),
        rejected={r: sum(1 for e in loops if e["reason"] == r) for r in ("poor_fit", "gated")},
        mean_final_weight_correct=float(np.mean([weights[e["edge"]] for e in acc if e["correct"]]))
        if len(acc) > len(wrong) else None,
        mean_final_weight_wrong=float(np.mean([weights[e["edge"]] for e in wrong])) if wrong else None,
    )
    icp = res["icp_log"]
    if len(icp):
        m["scan_matching"] = dict(attempts=len(icp), used_fraction=float(icp[:, 1].mean()),
                                  adaptations=system.ekf_odom.adaptations)

    res_m = cfg["estimator"]["map"].get("res", 0.1)
    scans = [k.scan for k in system.kfs]
    maps = {}
    for key, poses in (("reference", kf_gt), ("filter_only", kf_odom), ("slam", kf_slam)):
        grid = OccupancyGrid(world.bounds, res=res_m)
        grid.rebuild(poses, scans)
        maps[key] = grid.probability()
    walls, _ = world.occupancy_raster(res_m, margin=3.0)
    walls = walls[: maps["slam"].shape[0], : maps["slam"].shape[1]]
    m["map"] = {k: metrics.map_quality(maps[k], walls, res_m, reference=maps["reference"])
                for k in maps}
    res["maps"] = maps
    res["map_extent"] = grid.extent
    m["keyframes"] = len(system.kfs)
    m["bias_final"] = dict(true=float(res["gyro_bias_true"][-1]), est=float(res["gyro_bias_est"][-1]))
    from gdslam.ekf import SCALE
    m["wheel_scale"] = dict(true=[float(v) for v in cfg["sensors"]["wheel"].get("scale_error", [1.0, 1.0])],
                            est=[float(v) for v in system.ekf_odom.x[SCALE]],
                            std=[float(v) for v in np.sqrt(np.diag(system.ekf_odom.P)[SCALE])],
                            estimated=system.ekf_odom.estimate_scale)
    res["metrics"] = m
    return res


def print_summary(m: dict):
    print(f"\n=== {m['scenario']}: {m['description']}")
    print(f"  süre: sim {m['sim_time_s']:.0f} s, hesap {m['runtime_s']:.0f} s, "
          f"rota tamamlandı: {m['route_completed']}, keyframe: {m['keyframes']}")
    print("  ATE RMSE [m] (online):   " + ", ".join(
        f"{k}={v['rmse']:.2f}" for k, v in m["ate_online"].items()))
    print(f"  ATE RMSE [m] (keyframe): filtre={m['ate_keyframes']['filter_only']['rmse']:.2f}, "
          f"SLAM smoothed={m['ate_keyframes']['slam_smoothed']['rmse']:.2f}")
    print("  RPE drift %/10 m:        " + ", ".join(
        f"{k}={v['drift_pct']:.2f}" for k, v in m["rpe_10m"].items()))
    nf = m["nees_filter"]
    print(f"  NEES filtre: ort {nf['mean_nees']:.1f} (beklenen 3, bant {nf['band'][0]:.2f}-"
          f"{nf['band'][1]:.2f}), bant içinde %{100 * nf['frac_in_band']:.0f}")
    if "nees_smoothed" in m:
        ns = m["nees_smoothed"]
        print(f"  NEES smoothed: ort {ns['mean_nees']:.1f}, bant içinde %{100 * ns['frac_in_band']:.0f}")
    lc = m["loop_closure"]
    print(f"  loop closure: {lc['accepted']} kabul ({lc['accepted_wrong']} yanlış), "
          f"red: {lc['rejected']}, son ağırlık doğru/yanlış: "
          f"{lc['mean_final_weight_correct']} / {lc['mean_final_weight_wrong']}")
    print("  harita precision/recall: " + ", ".join(
        f"{k}={v['precision']:.2f}/{v.get('recall', float('nan')):.2f}" for k, v in m["map"].items()))


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run a scenario: simulate, estimate, evaluate, plot.")
    ap.add_argument("scenarios", nargs="+", help="scenario YAML file(s)")
    ap.add_argument("--live", action="store_true", help="show the animated view")
    ap.add_argument("--record", help="save the animated view as a GIF (single scenario)")
    ap.add_argument("--viz-every", type=float, default=1.0, help="view refresh period [sim s]")
    ap.add_argument("--seed", type=int, help="override the scenario seed")
    ap.add_argument("--out", default=str(ROOT / "results"), help="output root folder")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    import matplotlib
    if not args.live:
        matplotlib.use("Agg")
    from viz import summary_figures

    for path in args.scenarios:
        overrides = {"seed": args.seed} if args.seed is not None else None
        cfg = load_config(path, overrides)
        out = Path(args.out) / cfg["name"]
        out.mkdir(parents=True, exist_ok=True)
        if not args.quiet:
            print(f"\n>>> {cfg['name']} çalışıyor ...")
        res, world = simulate(cfg, live=args.live, record=args.record,
                              viz_every=args.viz_every, verbose=not args.quiet)
        with open(out / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(_jsonable(res["metrics"]), f, indent=2, ensure_ascii=False)
        np.savez_compressed(out / "log.npz", **{k: res[k] for k in (
            "t", "gt", "slam", "filter_only", "filter_cov", "dead_reckoning", "kf_t", "kf_gt",
            "kf_slam", "kf_odom", "nees_filter", "icp_log")})
        summary_figures(res, world, out)
        print_summary(res["metrics"])
        print(f"  çıktılar: {out}")


if __name__ == "__main__":
    main()
