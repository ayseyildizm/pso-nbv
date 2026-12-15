import os
import yaml

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder
from ament_index_python.packages import get_package_share_directory


OBJECT_CENTER = (0.50, -0.30, 0.90)
OBJECT_SIZE   = (0.16, 0.10, 0.12)


def generate_launch_description():
    pkg_dir = get_package_share_directory("ur5e_d455_description")

    robot_ip          = LaunchConfiguration("robot_ip")
    use_mock_hardware = LaunchConfiguration("use_mock_hardware")

    args = [
        DeclareLaunchArgument("robot_ip", default_value="192.168.1.118"),
        DeclareLaunchArgument("use_mock_hardware", default_value="false"),
    ]

    mappings = {
        "name": "ur",
        "ur_type": "ur5e",
        "tf_prefix": "",
        "safety_limits": "true",
        "robot_ip": "192.168.1.118",
        "use_mock_hardware": "false",
    }
    moveit_config = (
        MoveItConfigsBuilder("ur5e_d455", package_name="ur5e_d455_description")
        .robot_description(file_path="urdf/ur5e_d455_real.urdf.xacro", mappings=mappings)
        .robot_description_semantic(file_path="config/ur5e_d455.srdf")
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .planning_pipelines(default_planning_pipeline="ompl", pipelines=["ompl"])
        .to_moveit_configs()
    )

    use_sim_time = {"use_sim_time": False}

    ur_control = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("ur_robot_driver"), "launch", "ur_control.launch.py")),
        launch_arguments={
            "ur_type": "ur5e",
            "robot_ip": robot_ip,
            "use_mock_hardware": use_mock_hardware,
            "launch_rviz": "false",
            "initial_joint_controller": "scaled_joint_trajectory_controller",
        }.items(),
    )

    realsense = Node(
        package="realsense2_camera", executable="realsense2_camera_node",
        name="camera", namespace="camera", output="screen",
        parameters=[{
            "align_depth.enable": True,
            "pointcloud.enable": True,
            "publish_tf": False,
            "depth_module.depth_profile": "848x480x30",
            "rgb_camera.color_profile": "848x480x30",
        }],
        remappings=[
            ("~/color/image_raw",                      "/camera/color/image_rect_color"),
            ("~/aligned_depth_to_color/image_raw",     "/camera/aligned_depth_to_color/image_raw"),
            ("~/aligned_depth_to_color/camera_info",   "/camera/aligned_depth_to_color/camera_info"),
            ("~/depth/color/points",                   "/camera/depth_registered/points"),
        ],
    )

    rsp = Node(
        package="robot_state_publisher", executable="robot_state_publisher",
        output="screen", parameters=[moveit_config.robot_description, use_sim_time],
    )

    with open(os.path.join(pkg_dir, "config", "moveit_controllers.yaml")) as f:
        moveit_controllers = yaml.safe_load(f)
    move_group = TimerAction(period=6.0, actions=[Node(
        package="moveit_ros_move_group", executable="move_group", output="screen",
        parameters=[moveit_config.to_dict(), moveit_controllers, use_sim_time],
    )])

    TABLE_TOP_Z = 0.515
    obstacles = [2.0, 2.0, 0.04, 0.0, 0.0, TABLE_TOP_Z, 0.0, 0.0, 0.0, 1.0]
    obstacles += [OBJECT_SIZE[0], OBJECT_SIZE[1], OBJECT_SIZE[2],
                  OBJECT_CENTER[0], OBJECT_CENTER[1], OBJECT_CENTER[2],
                  0.0, 0.0, 0.0, 1.0]
    _riser_lo, _riser_hi = TABLE_TOP_Z, 0.85
    obstacles += [0.12, 0.10, (_riser_hi - _riser_lo),
                  OBJECT_CENTER[0], OBJECT_CENTER[1], (_riser_lo + _riser_hi) / 2,
                  0.0, 0.0, 0.0, 1.0]
    arm_control_node = TimerAction(period=10.0, actions=[Node(
        package="abb_control", executable="arm_control_node", name="arm_control",
        output="screen",
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            os.path.join(pkg_dir, "config", "arm_control.yaml"),
            {"obstacles": obstacles},
            use_sim_time,
        ],
    )])

    return LaunchDescription(args + [
        ur_control,
        realsense,
        rsp,
        move_group,
        arm_control_node,
    ])
