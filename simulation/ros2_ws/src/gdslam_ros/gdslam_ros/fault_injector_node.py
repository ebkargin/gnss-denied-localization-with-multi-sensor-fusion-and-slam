from __future__ import annotations

import json

import numpy as np
import rclpy
import rclpy.executors
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import String

from .common import odom_to_pose, setup_paths, stamp_sec

setup_paths()
from config import load_config
from gdsim.sensors import _fault_active
from gdsim.world import build_world


class FaultInjector(Node):
    def __init__(self):
        super().__init__("fault_injector")
        scenario = self.declare_parameter("scenario", "").value
        cfg = load_config(scenario)
        seed = int(self.declare_parameter("seed", cfg.get("seed", 1)).value)
        self.self_filter = float(self.declare_parameter("self_filter_range", 0.45).value)
        self.rng = np.random.default_rng(seed + 1000)
        self.faults = cfg.get("faults") or []
        self.base_dropout = cfg["sensors"]["lidar"].get("dropout_prob", 0.0)
        self.base_bias = cfg["sensors"]["gyro"].get("bias_init", 0.0)
        self.pose = build_world(cfg["world"]).start_pose.copy()
        self.slip_offset = {}
        self.last_pos = {}
        self.status = dict(lidar_blackout=False, lidar_degraded=False, gyro_dropout=False,
                           wheel_slip=False, gyro_bias_true=self.base_bias)

        self.pub_scan = self.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
        self.pub_imu = self.create_publisher(Imu, "imu", qos_profile_sensor_data)
        self.pub_wheels = self.create_publisher(JointState, "wheel_states", 50)
        self.pub_status = self.create_publisher(String, "fault_status", 10)
        self.create_subscription(LaserScan, "scan_raw", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Imu, "imu_raw", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(JointState, "joint_states", self.on_joints, 50)
        self.create_subscription(Odometry, "ground_truth/odom", self.on_gt, 50)
        self.get_logger().info(f"{len(self.faults)} fault(s) loaded from {scenario}")

    def _active(self, kind, t):
        return [f for f in self.faults if f["type"] == kind and _fault_active(f, t, self.pose)]

    def on_gt(self, msg):
        self.pose = odom_to_pose(msg)

    def on_scan(self, msg: LaserScan):
        t = stamp_sec(msg.header.stamp)
        blackout = bool(self._active("lidar_blackout", t))
        degraded = self._active("lidar_degraded", t)
        self.status["lidar_blackout"] = blackout
        self.status["lidar_degraded"] = bool(degraded)
        if blackout:
            return
        r = np.asarray(msg.ranges, dtype=float)
        r[r < self.self_filter] = np.inf
        drop = self.base_dropout
        extra_noise = 0.0
        for f in degraded:
            drop = max(drop, f.get("dropout_prob", drop))
            extra_noise = max(extra_noise, f.get("noise_std", 0.0))
        finite = np.isfinite(r) & (r < msg.range_max)
        if extra_noise > 0:
            r[finite] += self.rng.normal(0.0, extra_noise, finite.sum())
        r[self.rng.random(r.shape) < drop] = np.inf
        msg.ranges = r.astype(np.float32).tolist()
        self.pub_scan.publish(msg)

    def on_imu(self, msg: Imu):
        t = stamp_sec(msg.header.stamp)
        dropped = bool(self._active("gyro_dropout", t))
        self.status["gyro_dropout"] = dropped
        step = sum(f["delta"] for f in self.faults if f["type"] == "gyro_bias_step" and t >= f["t"])
        self.status["gyro_bias_true"] = self.base_bias + step
        if dropped:
            return
        msg.angular_velocity.z += step
        self.pub_imu.publish(msg)

    def on_joints(self, msg: JointState):
        t = stamp_sec(msg.header.stamp)
        zones = self._active("wheel_slip", t)
        self.status["wheel_slip"] = bool(zones)
        out = JointState()
        out.header = msg.header
        out.name = list(msg.name)
        pos = []
        for name, p in zip(msg.name, msg.position):
            dp = p - self.last_pos.get(name, p)
            self.last_pos[name] = p
            off = self.slip_offset.get(name, 0.0)
            for f in zones:
                off += dp * self.rng.uniform(0.0, f.get("max_slip", 0.2))
            self.slip_offset[name] = off
            pos.append(p + off)
        out.position = pos
        self.pub_wheels.publish(out)
        self.pub_status.publish(String(data=json.dumps(self.status)))


def main():
    rclpy.init()
    node = FaultInjector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
