"""Launch the ROS 2 nodes for a saved-map navigation run."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = str(Path(__file__).with_name("params.yaml"))
    components = {
        "map_server": ("nav2_map_server", "map_server"),
        "amcl": ("nav2_amcl", "amcl"),
        "planner_server": ("nav2_planner", "planner_server"),
        "controller_server": ("nav2_controller", "controller_server"),
        "behavior_server": ("nav2_behaviors", "behavior_server"),
        "bt_navigator": ("nav2_bt_navigator", "bt_navigator"),
    }
    launch = LaunchDescription([DeclareLaunchArgument("map_yaml")])
    for name, (package, executable) in components.items():
        parameters = [params]
        if name == "map_server":
            parameters.append({"yaml_filename": LaunchConfiguration("map_yaml")})
        launch.add_action(Node(package=package, executable=executable, name=name, parameters=parameters,
                               output="screen"))
    launch.add_action(Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                           name="lifecycle_manager_demo", output="screen",
                           parameters=[{"autostart": True, "node_names": list(components)}]))
    return launch
