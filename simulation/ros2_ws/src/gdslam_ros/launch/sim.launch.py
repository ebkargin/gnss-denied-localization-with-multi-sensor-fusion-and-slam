import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent,
                            IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    import xacro
    from gdslam_ros.common import gazebo_args, setup_paths
    root = setup_paths()
    from config import load_config
    from gdsim.world import build_world

    scenario = LaunchConfiguration("scenario").perform(context)
    if not scenario:
        scenario = str(root / "simulation" / "scenarios" / "baseline.yaml")
    scenario = os.path.abspath(scenario)
    cfg = load_config(scenario)
    world = build_world(cfg["world"])
    share = get_package_share_directory("gdslam_ros")
    gz_share = get_package_share_directory("gazebo_ros")
    gui = LaunchConfiguration("gui").perform(context).lower() == "true"
    rviz = LaunchConfiguration("rviz").perform(context).lower() == "true"
    speed = float(LaunchConfiguration("speed").perform(context))
    out_dir = LaunchConfiguration("out_dir").perform(context)
    compare = LaunchConfiguration("compare").perform(context).lower() == "true"

    xargs = {**gazebo_args(cfg), "publish_odom_tf": "false" if compare else "true"}
    robot_desc = xacro.process_file(os.path.join(share, "urdf", "robot.urdf.xacro"),
                                    mappings=xargs).toxml()
    sim = {"use_sim_time": True}
    common = {"scenario": scenario, **sim}
    x, y, yaw = (float(v) for v in world.start_pose)

    world_file = os.path.join(share, "worlds", f"{cfg['world']}.world")
    warn = []
    if speed > 1.0:
        warn = [LogInfo(msg=f"WARNING speed:={speed}: sensor timestamps become unreliable "
                            "in Gazebo Classic; use speed:=1 for results you report")]
    if speed != 1.0:
        text = open(world_file, encoding="utf-8").read().replace(
            "<real_time_update_rate>500</real_time_update_rate>",
            f"<real_time_update_rate>{int(500 * speed)}</real_time_update_rate>")
        fd, world_file = tempfile.mkstemp(suffix=".world", prefix="gdslam_")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)

    spawn = Node(package="gazebo_ros", executable="spawn_entity.py", output="screen",
                 arguments=["-topic", "robot_description", "-entity", "gdslam_robot",
                            "-x", str(x), "-y", str(y), "-z", "0.01", "-Y", str(yaw),
                            "-timeout", "120"])

    def _spawn_exit(event, _ctx):
        if event.returncode != 0:
            return [LogInfo(msg="robot could not be spawned - shutting down"),
                    EmitEvent(event=Shutdown(reason="spawn failed"))]
        return []

    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gz_share, "launch", "gzserver.launch.py")),
            launch_arguments={"world": world_file, "verbose": "false"}.items()),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": robot_desc, **sim}]),
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=_spawn_exit)),
        Node(package="gdslam_ros", executable="fault_injector_node", parameters=[common],
             output="screen"),
        Node(package="gdslam_ros", executable="route_follower_node", parameters=[common],
             output="screen"),
    ]
    estimator = Node(package="gdslam_ros", executable="estimator_node", output="screen",
                     parameters=[{**common, "out_dir": out_dir, "publish_tf": not compare,
                                  "log_external": compare}])
    actions += [
        estimator,
        RegisterEventHandler(OnProcessExit(target_action=estimator, on_exit=[
            EmitEvent(event=Shutdown(reason="estimator finished"))])),
    ]
    if compare:
        actions += [
            Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node",
                 parameters=[os.path.join(share, "config", "ekf_compare.yaml")], output="log"),
            Node(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox",
                 parameters=[os.path.join(share, "config", "slam_toolbox.yaml")], output="log"),
            Node(package="tf2_ros", executable="static_transform_publisher", output="log",
                 arguments=["--x", str(x), "--y", str(y), "--yaw", str(yaw),
                            "--frame-id", "map", "--child-frame-id", "slam_map"]),
        ]
    if gui:
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(gz_share, "launch", "gzclient.launch.py"))))
    if rviz:
        actions.append(Node(package="rviz2", executable="rviz2", output="log",
                            arguments=["-d", os.path.join(share, "rviz", "gdslam.rviz")],
                            parameters=[sim]))
    return warn + actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="",
                              description="scenario YAML (default: simulation/scenarios/baseline.yaml)"),
        DeclareLaunchArgument("gui", default_value="false", description="start gzclient"),
        DeclareLaunchArgument("rviz", default_value="true", description="start RViz"),
        DeclareLaunchArgument("speed", default_value="1.0",
                              description="target real-time factor; >1 is for quick looks "
                                          "only (sensor timing degrades)"),
        DeclareLaunchArgument("compare", default_value="false",
                              description="also run robot_localization + slam_toolbox"),
        DeclareLaunchArgument("out_dir", default_value="",
                              description="results folder (default results/gazebo_<name>)"),
        OpaqueFunction(function=_setup),
    ])
