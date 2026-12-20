import numpy as np
import pytest

from gdsim.world import build_world, min_clearance, raycast
from gdslam import se2
from gdslam.icp import icp
from gdslam.posegraph import PoseGraph
from gdslam.scan import LaserScan


def test_between_jacobians_match_finite_differences():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=3), rng.normal(size=3)
    ja, jb = se2.between_jacobians(a, b)
    eps = 1e-6
    for k in range(3):
        d = np.zeros(3); d[k] = eps
        na = (se2.between(a + d, b) - se2.between(a - d, b)) / (2 * eps)
        nb = (se2.between(a, b + d) - se2.between(a, b - d)) / (2 * eps)
        assert np.allclose(ja[:, k], na, atol=1e-6)
        assert np.allclose(jb[:, k], nb, atol=1e-6)


def test_compose_inverse_roundtrip():
    a, b = np.array([1.0, -2.0, 0.7]), np.array([0.3, 0.5, -2.9])
    assert np.allclose(se2.compose(a, se2.between(a, b)), b)
    assert np.allclose(se2.compose(a, se2.inverse(a)), 0.0, atol=1e-12)


def test_route_is_collision_free():
    w = build_world("industrial_hall")
    assert min_clearance(w.route, w.segments) > 1.0


def test_raycast_hits_wall_at_known_distance():
    segs = np.array([[5.0, -5.0, 5.0, 5.0]])
    r = raycast(segs, [0.0, 0.0], np.array([0.0, np.pi]), 10.0)
    assert r[0] == pytest.approx(5.0)
    assert np.isinf(r[1])


def _scan_at(world, pose, n=360, max_range=15.0):
    ang = np.linspace(-np.pi, np.pi, n, endpoint=False)
    r = raycast(world.segments, pose[:2], ang + pose[2], max_range)
    return LaserScan(r, ang, max_range)


def test_icp_recovers_relative_pose():
    w = build_world("industrial_hall")
    a = np.array([20.0, 20.0, 0.1])
    b = se2.compose(a, np.array([0.6, -0.2, 0.08]))
    res = icp(_scan_at(w, b), _scan_at(w, a), np.zeros(3))
    assert res.ok()
    assert np.allclose(res.pose, se2.between(a, b), atol=1e-3)


def test_icp_is_degenerate_in_featureless_corridor():
    w = build_world("industrial_hall")
    a = np.array([80.0, 20.0, 0.0])
    b = se2.compose(a, np.array([0.5, 0.0, 0.0]))
    res = icp(_scan_at(w, b), _scan_at(w, a), np.zeros(3))
    evals, evecs = np.linalg.eigh(res.cov[:2, :2])
    assert abs(evecs[0, -1]) > 0.99
    assert evals[-1] > 100 * evals[0]


def test_pose_graph_square_loop_with_outlier():
    truth = [np.array([0, 0, 0.0]), np.array([1, 0, np.pi / 2]),
             np.array([1, 1, np.pi]), np.array([0, 1, -np.pi / 2])]
    for kernel in ("none", "dcs"):
        g = PoseGraph(kernel, 1.0)
        noisy = [truth[0]] + [t + np.array([0.1, -0.1, 0.05]) for t in truth[1:]]
        for p in noisy:
            g.add_node(p)
        info = np.eye(3) * 100
        for i in range(3):
            g.add_edge(i, i + 1, se2.between(truth[i], truth[i + 1]), info)
        g.add_edge(3, 0, se2.between(truth[3], truth[0]), info, "loop")
        g.add_edge(2, 0, np.array([3.0, 3.0, 1.0]), info, "loop")
        g.optimize(50)
        err = max(np.linalg.norm(p[:2] - t[:2]) for p, t in zip(g.poses, truth))
        if kernel == "dcs":
            assert err < 0.01
            assert g.last_weights[-1] < 0.05
        else:
            assert err > 0.1


def test_short_run_end_to_end():
    import matplotlib
    matplotlib.use("Agg")
    import run
    from config import load_config
    cfg = load_config("simulation/scenarios/baseline.yaml", {"sim": {"t_max": 40.0}})
    res, _ = run.simulate(cfg, verbose=False)
    m = res["metrics"]
    assert m["keyframes"] > 20
    assert m["ate_online"]["filter_only"]["rmse"] < 1.0
    assert m["nees_filter"]["frac_in_band"] > 0.5


def test_gazebo_world_is_in_sync_with_python_world():
    import importlib.util
    from pathlib import Path
    pkg = Path(__file__).resolve().parents[1] / "simulation/ros2_ws/src/gdslam_ros"
    spec = importlib.util.spec_from_file_location("export_world", pkg / "scripts/export_world.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    committed = (pkg / "worlds/industrial_hall.world").read_text(encoding="utf-8")
    assert committed == mod.export()


def test_wheel_model_jacobian():
    from gdslam.ekf import N, PoseEKF
    rng = np.random.default_rng(3)
    x = rng.normal(size=N)
    x[6:8] = 1.0 + 0.01 * rng.normal(size=2)
    h0, H = PoseEKF.wheel_model(x, 0.5)
    Hn = np.zeros_like(H)
    for k in range(N):
        d = np.zeros(N); d[k] = 1e-6
        Hn[:, k] = (PoseEKF.wheel_model(x + d, 0.5)[0] - PoseEKF.wheel_model(x - d, 0.5)[0]) / 2e-6
    assert np.allclose(H, Hn, atol=1e-6)


def test_wheel_scale_is_estimated():
    import sys
    sys.path.insert(0, "simulation")
    from config import load_config
    from run import simulate
    cfg = load_config("simulation/scenarios/baseline.yaml", {"sim": {"t_max": 120}})
    res, _ = simulate(cfg, verbose=False)
    est = res["metrics"]["wheel_scale"]["est"]
    assert abs(est[0] - 0.998) < 0.002 and abs(est[1] - 1.003) < 0.002, est


def test_ukf_matches_ekf_on_linear_update():
    from gdslam.ekf import N, PoseEKF
    from gdslam.filters import PoseUKF
    rng = np.random.default_rng(5)
    A = rng.normal(size=(N, N))
    P = A @ A.T * 1e-3
    x = rng.normal(size=N) * 0.1
    a, b = PoseEKF((0, 0, 0), {}), PoseUKF((0, 0, 0), {})
    for f in (a, b):
        f.x, f.P = x.copy(), P.copy()
        f.update_gyro(0.3, 0.01)
    assert np.allclose(a.x, b.x, atol=1e-9) and np.allclose(a.P, b.P, atol=1e-9)


@pytest.mark.parametrize("kind", ["ukf", "pf"])
def test_alternative_filters_track(kind):
    import sys
    sys.path.insert(0, "simulation")
    from config import load_config
    from run import simulate
    cfg = load_config("simulation/scenarios/baseline.yaml",
                      {"sim": {"t_max": 40.0}, "estimator": {"ekf": {"filter": kind}}})
    res, _ = simulate(cfg, verbose=False)
    m = res["metrics"]
    assert m["ate_online"]["filter_only"]["rmse"] < 0.3
    assert m["nees_filter"]["frac_in_band"] > (0.5 if kind == "pf" else 0.7)
