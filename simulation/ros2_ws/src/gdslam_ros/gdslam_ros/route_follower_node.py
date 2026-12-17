from __future__ import annotations

import numpy as np
import rclpy
import rclpy.executors
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

from .common import odom_to_pose, setup_paths, stamp_sec

setup_paths()
from config import load_config
from gdsim.robot import PathFollower
from gdsim.world import build_world


class RouteFollower(Node):
    def __init__(self):
        super().__init__("route_follower")
        cfg = load_config(self.declare_parameter("scenario", "").value)
        self.start_delay = float(self.declare_parameter("start_delay", 3.0).value)
        rc = cfg["robot"]
        world = build_world(cfg["world"])
        self.follower = PathFollower(world.route, rc["v_max"], rc["w_max"], rc["lookahead"])
        self.t_max = cfg["sim"]["t_max"]
        self.pose = None
        self.t0 = None
        self.t = 0.0
        self.done_sent = False
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_done = self.create_publisher(Bool, "route_done", latched)
        self.create_subscription(Odometry, "ground_truth/odom", self.on_gt, 50)
        self.create_timer(0.05, self.tick)
        self.get_logger().info(f"route: {len(world.route)} waypoints, "
                               f"{self.follower.total:.0f} m")

    def on_gt(self, msg):
        self.pose = odom_to_pose(msg)
        self.t = stamp_sec(msg.header.stamp)
        if self.t0 is None:
            self.t0 = self.t

    def tick(self):
        cmd = Twist()
        if self.pose is not None and self.t - self.t0 >= self.start_delay and not self.done_sent:
            if self.follower.done or self.t - self.t0 > self.t_max:
                self.done_sent = True
                self.pub_done.publish(Bool(data=True))
                self.get_logger().info(f"route finished at t={self.t:.1f} s")
            else:
                v, w = self.follower.command(self.pose)
                cmd.linear.x, cmd.angular.z = float(v), float(w)
        self.pub.publish(cmd)


def main():
    rclpy.init()
    node = RouteFollower()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
