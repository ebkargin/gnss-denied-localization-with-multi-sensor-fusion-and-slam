from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np


def repo_root() -> Path:
    env = os.environ.get("GDSLAM_ROOT")
    if env:
        return Path(env)
    from ._repo import ROOT
    return Path(ROOT)


def setup_paths() -> Path:
    root = repo_root()
    for p in (root / "src", root / "simulation"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return root


def stamp_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_from_yaw(yaw: float):
    from geometry_msgs.msg import Quaternion
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


def odom_to_pose(msg) -> np.ndarray:
    p = msg.pose.pose
    return np.array([p.position.x, p.position.y, yaw_from_quat(p.orientation)])


def gazebo_args(cfg: dict) -> dict:
    s = cfg["sensors"]
    scale = s["wheel"].get("scale_error", [1.0, 1.0])
    return {
        "wheel_radius_left": f"{0.1 * scale[0]:.5f}",
        "wheel_radius_right": f"{0.1 * scale[1]:.5f}",
        "gyro_noise": str(s["gyro"]["noise_std"]),
        "gyro_bias": str(s["gyro"].get("bias_init", 0.0)),
        "lidar_noise": str(s["lidar"]["noise_std"]),
        "lidar_range": str(s["lidar"]["max_range"]),
    }
