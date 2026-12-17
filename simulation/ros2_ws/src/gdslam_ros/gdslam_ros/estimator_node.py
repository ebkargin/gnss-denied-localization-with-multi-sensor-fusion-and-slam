from __future__ import annotations

import array
import json
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import rclpy
import rclpy.executors
import rclpy.time
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import Imu, JointState, LaserScan as LaserScanMsg
from std_msgs.msg import Bool, ColorRGBA, String
from tf2_ros import Buffer, TransformBroadcaster, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .common import odom_to_pose, quat_from_yaw, setup_paths, stamp_sec

ROOT = setup_paths()
import matplotlib

matplotlib.use("Agg")
import run
from config import load_config
from gdsim.world import build_world
from gdslam import se2
from gdslam.pipeline import SlamSystem
from gdslam.scan import LaserScan
from viz import summary_figures

GOOD = ColorRGBA(r=0.04, g=0.67, b=0.14, a=1.0)
BAD = ColorRGBA(r=0.86, g=0.24, b=0.24, a=1.0)


def scan_from_msg(msg: LaserScanMsg) -> LaserScan:
    r = np.asarray(msg.ranges, dtype=float)
    ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
    bad = ~np.isfinite(r) | (r >= msg.range_max * 0.999) | (r <= msg.range_min)
    r[bad] = np.inf
    return LaserScan(r, ang, msg.range_max)


class EstimatorNode(Node):
    def __init__(self):
        super().__init__("gdslam_estimator")
        scenario = self.declare_parameter("scenario", "").value
        self.cfg = load_config(scenario)
        out = self.declare_parameter("out_dir", "").value
        self.out_dir = Path(out) if out else ROOT / "results" / f"gazebo_{self.cfg['name']}"
        self.wheel_r = float(self.declare_parameter("wheel_radius", 0.1).value)
        self.left = self.declare_parameter("left_joint", "wheel_left_joint").value
        self.right = self.declare_parameter("right_joint", "wheel_right_joint").value
        self.publish_tf = bool(self.declare_parameter("publish_tf", True).value)
        self.log_external = bool(self.declare_parameter("log_external", False).value)
        self.ext = defaultdict(list)
        self.rl_pose = None
        if self.log_external:
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.create_subscription(Odometry, "odometry/filtered", self.on_rl, 50)
        self.world = build_world(self.cfg["world"])
        est = self.cfg["estimator"]
        self.system = SlamSystem(self.world.start_pose, est, self.world.bounds,
                                 self.cfg["robot"]["wheel_base"])
        self.gyro_std = est["ekf"].get("gyro_noise_std", 3e-3)

        self.last_wheels = None
        self.imu_buf: deque = deque(maxlen=400)
        self.scan_q: deque = deque()
        self.gt_buf: deque = deque(maxlen=500)
        self.odom_pose = None
        self.last_scan_rx = -math.inf
        self.last_none_scan = -math.inf
        self.status = {}
        self.log = defaultdict(list)
        self.log["status"] = {k: [] for k in run.STATUS_KEYS}
        self.kf_gt: list = []
        self.t = 0.0
        self.done = False
        self.finished = False
        self.wall0 = time.time()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, "gdslam/pose", 10)
        self.pub_fpose = self.create_publisher(PoseWithCovarianceStamped, "gdslam/filter_pose", 10)
        self.pub_path = self.create_publisher(PathMsg, "gdslam/path", 1)
        self.pub_fpath = self.create_publisher(PathMsg, "gdslam/filter_path", 1)
        self.pub_gtpath = self.create_publisher(PathMsg, "gdslam/gt_path", 1)
        self.pub_map = self.create_publisher(OccupancyGrid, "gdslam/map", latched)
        self.pub_loops = self.create_publisher(MarkerArray, "gdslam/loop_closures", 1)
        self.tf = TransformBroadcaster(self)

        self.create_subscription(JointState, "wheel_states", self.on_wheels, 50)
        imu_qos = QoSProfile(depth=500, history=HistoryPolicy.KEEP_LAST,
                             reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Imu, "imu", self.on_imu, imu_qos)
        self.create_subscription(LaserScanMsg, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "ground_truth/odom", self.on_gt, 50)
        self.create_subscription(Odometry, "odom", self.on_odom, 50)
        self.create_subscription(String, "fault_status", self.on_status, 10)
        self.create_subscription(Bool, "route_done", self.on_done, latched)
        wall = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(2.0, self.publish_visuals, clock=wall)
        self.last_wheel_wall = time.time()
        self.create_timer(2.0, self.watchdog, clock=wall)
        self.map_every = 3
        self.vis_count = 0
        self.diag = dict(steps=0, steps_without_gyro=0, imu_samples=0, scans=0, max_scan_lag=0.0)
        self.get_logger().info(f"scenario '{self.cfg['name']}', results -> {self.out_dir}")

    def on_imu(self, msg):
        self.imu_buf.append((stamp_sec(msg.header.stamp), msg.angular_velocity.z))

    def on_scan(self, msg):
        t = stamp_sec(msg.header.stamp)
        self.last_scan_rx = t
        self.scan_q.append((t, scan_from_msg(msg)))

    def on_gt(self, msg):
        self.gt_buf.append((stamp_sec(msg.header.stamp), odom_to_pose(msg)))

    def on_odom(self, msg):
        self.odom_pose = odom_to_pose(msg)

    def on_rl(self, msg):
        self.rl_pose = se2.compose(self.world.start_pose, odom_to_pose(msg))

    def log_external_step(self, t):
        if self.rl_pose is not None:
            self.ext["robot_localization"].append((t, self.rl_pose.copy()))
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_footprint", rclpy.time.Time())
        except Exception:
            return
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.ext["slam_toolbox"].append(
            (t, np.array([tf.transform.translation.x, tf.transform.translation.y, yaw])))

    def on_status(self, msg):
        self.status = json.loads(msg.data)

    def on_done(self, msg):
        if msg.data:
            self.done = True

    def watchdog(self):
        if self.finished:
            return
        silent = time.time() - self.last_wheel_wall
        if silent > 10.0:
            self.get_logger().warn(f"no /wheel_states for {silent:.0f} s - is the robot spawned?",
                                   throttle_duration_sec=30.0)
        if self.done and silent > 2.0:
            if self.log["t"]:
                self.finish()
            else:
                self.get_logger().error("route done but no sensor data was received")
                raise SystemExit

    def gt_at(self, t):
        if not self.gt_buf:
            return self.world.start_pose.copy()
        ts = np.fromiter((g[0] for g in self.gt_buf), float)
        k = int(np.searchsorted(ts, t))
        if k <= 0 or k >= len(ts):
            return self.gt_buf[min(max(k, 0), len(ts) - 1)][1].copy()
        (ta, a), (tb, b) = self.gt_buf[k - 1], self.gt_buf[k]
        f = (t - ta) / max(tb - ta, 1e-9)
        d = se2.between(a, b)
        return se2.compose(a, f * d)

    def on_wheels(self, msg: JointState):
        if self.finished:
            return
        t = stamp_sec(msg.header.stamp)
        self.last_wheel_wall = time.time()
        pos = dict(zip(msg.name, msg.position))
        if self.left not in pos or self.right not in pos:
            return
        l, r = pos[self.left], pos[self.right]
        if self.last_wheels is None:
            self.last_wheels = (t, l, r)
            return
        t0, l0, r0 = self.last_wheels
        dt = t - t0
        if dt <= 0:
            return
        self.last_wheels = (t, l, r)
        self.t = t
        self.diag["steps"] += 1
        all_samples = [w for ti, w in self.imu_buf if t0 < ti <= t]
        self.diag["imu_samples"] += len(all_samples)
        self.diag["steps_without_gyro"] += int(not all_samples)

        while self.scan_q and self.scan_q[0][0] <= t0:
            ts, scan = self.scan_q.popleft()
            self._count_scan(t0 - ts)
            self.process_scan(ts, scan)

        def advance(ta, tb):
            if tb - ta <= 1e-6:
                return
            fa, fb = (ta - t0) / dt, (tb - t0) / dt
            wheel = ((l - l0) * (fb - fa) * self.wheel_r, (r - r0) * (fb - fa) * self.wheel_r)
            samples = [w for ti, w in self.imu_buf if ta < ti <= tb]
            if samples:
                gyro, gstd = float(np.mean(samples)), self.gyro_std / math.sqrt(len(samples))
            elif all_samples:
                gyro, gstd = float(np.mean(all_samples)), self.gyro_std
            else:
                gyro, gstd = None, None
            self.system.on_proprio(tb - ta, wheel, gyro, gstd)

        tc = t0
        while self.scan_q and self.scan_q[0][0] <= t:
            ts, scan = self.scan_q.popleft()
            advance(tc, ts)
            tc = ts
            self._count_scan(0.0)
            self.process_scan(ts, scan)
        advance(tc, t)

        if t - self.last_scan_rx > 0.3 and t - self.last_none_scan >= 0.1:
            self.last_none_scan = t
            self.process_scan(t, None)

        self.log_step(t)
        if self.log_external:
            self.log_external_step(t)
        self.publish_pose(t)
        if self.done:
            self.finish()

    def _count_scan(self, lag):
        self.diag["scans"] += 1
        self.diag["max_scan_lag"] = max(self.diag["max_scan_lag"], lag)
        self.diag["late_scans"] = self.diag.get("late_scans", 0) + int(lag > 0)

    def process_scan(self, ts, scan):
        n = len(self.system.kfs)
        self.system.on_scan(ts, scan)
        self.kf_gt += [self.gt_at(ts)] * (len(self.system.kfs) - n)
        for ev in self.system.events:
            if ev["type"] == "loop":
                run.label_loop(ev, self.kf_gt)
                if ev["accepted"]:
                    tag = "correct" if ev["correct"] else "WRONG"
                    self.get_logger().info(f"t={ts:6.1f}s loop closure kf{ev['i']}<->kf{ev['j']} "
                                           f"({tag}, true error {ev['true_error']:.2f} m)")
        self.system.events.clear()

    def log_step(self, t):
        s, lg = self.system, self.log
        lg["t"].append(t)
        lg["gt"].append(self.gt_at(t))
        lg["slam"].append(s.pose)
        lg["filter_only"].append(s.ekf_odom.pose)
        lg["filter_cov"].append(s.ekf_odom.pose_cov)
        lg["dead_reckoning"].append(s.dead_reckoning.copy())
        lg["gyro_bias_true"].append(self.status.get("gyro_bias_true", np.nan))
        lg["gyro_bias_est"].append(s.ekf.x[5])
        for k in run.STATUS_KEYS:
            lg["status"][k].append(bool(self.status.get(k, False)))

    def _pose_msg(self, pose, cov, stamp):
        m = PoseWithCovarianceStamped()
        m.header.stamp = stamp
        m.header.frame_id = "map"
        m.pose.pose.position.x, m.pose.pose.position.y = float(pose[0]), float(pose[1])
        m.pose.pose.orientation = quat_from_yaw(float(pose[2]))
        c = np.zeros((6, 6))
        idx = [0, 1, 5]
        c[np.ix_(idx, idx)] = cov
        m.pose.covariance = c.ravel().tolist()
        return m

    def publish_pose(self, t):
        stamp = rclpy.time.Time(seconds=t).to_msg()
        s = self.system
        self.pub_pose.publish(self._pose_msg(s.pose, s.ekf.pose_cov, stamp))
        self.pub_fpose.publish(self._pose_msg(s.ekf_odom.pose, s.ekf_odom.pose_cov, stamp))
        if self.publish_tf and self.odom_pose is not None:
            m_o = se2.compose(s.pose, se2.inverse(self.odom_pose))
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = "map"
            tf.child_frame_id = "odom"
            tf.transform.translation.x, tf.transform.translation.y = float(m_o[0]), float(m_o[1])
            tf.transform.rotation = quat_from_yaw(float(m_o[2]))
            self.tf.sendTransform(tf)

    def _path(self, poses, stamp, step=1):
        p = PathMsg()
        p.header.stamp = stamp
        p.header.frame_id = "map"
        for q in poses[::step]:
            ps = PoseStamped()
            ps.header = p.header
            ps.pose.position.x, ps.pose.position.y = float(q[0]), float(q[1])
            ps.pose.orientation = quat_from_yaw(float(q[2]))
            p.poses.append(ps)
        return p

    def publish_visuals(self):
        if not self.log["t"]:
            return
        stamp = rclpy.time.Time(seconds=self.t).to_msg()
        self.pub_path.publish(self._path(self.system.graph.x, stamp))
        self.pub_fpath.publish(self._path(self.log["filter_only"], stamp, 10))
        self.pub_gtpath.publish(self._path(self.log["gt"], stamp, 10))

        self.vis_count += 1
        kf = self.system.graph.x
        grid = self.system.map
        msg = OccupancyGrid()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        self.publish_loops(kf, msg.header)
        if self.vis_count % self.map_every != 1 and not self.finished:
            return
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        msg.info.resolution = float(grid.res)
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.position.x, msg.info.origin.position.y = map(float, grid.origin)
        prob = grid.probability()
        data = np.where(grid.log == 0.0, -1, np.round(prob * 100)).astype(np.int8)
        msg.data = array.array("b", data.tobytes())
        self.pub_map.publish(msg)

    def publish_loops(self, kf, header):
        arr = MarkerArray()
        mk = Marker()
        mk.header = header
        mk.ns, mk.id, mk.type, mk.action = "loops", 0, Marker.LINE_LIST, Marker.ADD
        mk.scale.x = 0.15
        mk.pose.orientation.w = 1.0
        for ev in self.system.loops:
            if ev.get("accepted") and ev["i"] < len(kf) and ev["j"] < len(kf):
                for k in (ev["i"], ev["j"]):
                    mk.points.append(Point(x=float(kf[k, 0]), y=float(kf[k, 1]), z=0.3))
                    mk.colors.append(GOOD if ev.get("correct") else BAD)
        arr.markers.append(mk)
        self.pub_loops.publish(arr)

    def finish(self):
        self.finished = True
        self.get_logger().info("route done - optimising and evaluating ...")
        covs = self.system.finalize()
        res = run.evaluate(self.cfg, self.world, self.system, self.log, self.kf_gt, covs)
        m = res["metrics"]
        m["platform"] = "gazebo"
        m["diagnostics"] = dict(self.diag, mean_imu_samples_per_step=self.diag["imu_samples"]
                                / max(self.diag["steps"], 1))
        self.get_logger().info(f"diagnostics: {m['diagnostics']}")
        m["runtime_s"] = time.time() - self.wall0
        m["sim_time_s"] = self.t
        m["route_completed"] = True
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.ext:
            from gdslam import metrics
            m["external"] = {}
            ts, gt = res["t"], res["gt"]
            for name, rows in self.ext.items():
                te = np.array([r[0] for r in rows])
                pe = np.array([r[1] for r in rows])
                g = gt[np.clip(np.searchsorted(ts, te), 0, len(ts) - 1)]
                m["external"][name] = dict(ate=metrics.ate(g, pe), rpe_10m=metrics.rpe(g, pe, 10.0))
                np.save(self.out_dir / f"external_{name}.npy", np.column_stack([te, pe]))
            for name, e in m["external"].items():
                self.get_logger().info(f"{name}: ATE RMSE {e['ate']['rmse']:.2f} m, "
                                       f"drift {e['rpe_10m']['drift_pct']:.2f} %/10 m")
        with open(self.out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(run._jsonable(m), f, indent=2, ensure_ascii=False)
        np.savez_compressed(self.out_dir / "log.npz", **{k: res[k] for k in (
            "t", "gt", "slam", "filter_only", "filter_cov", "dead_reckoning", "kf_t", "kf_gt",
            "kf_slam", "kf_odom", "nees_filter", "icp_log")})
        res["name"] = f"gazebo_{self.cfg['name']}"
        summary_figures(res, self.world, self.out_dir)
        self.publish_visuals()
        run.print_summary(m)
        self.get_logger().info(f"results written to {self.out_dir}")
        raise SystemExit


def main():
    rclpy.init()
    node = EstimatorNode()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
