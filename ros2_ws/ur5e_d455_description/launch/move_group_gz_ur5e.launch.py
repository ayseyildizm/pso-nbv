import os
import sys
import tempfile
import yaml

from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, ExecuteProcess, TimerAction
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder
from ament_index_python.packages import get_package_share_directory

# Repository root (set by run_gz_sim.sh). Meshes, occluder manifests and the planner's
# fair_comparison_config.py are read from there.
PSO_NBV_ROOT = os.environ.get("PSO_NBV_ROOT", "")
if not os.path.isfile(os.path.join(
        PSO_NBV_ROOT, "src", "viewpoint_planning", "src", "viewpoint_planners", "fair_comparison_config.py")):
    raise RuntimeError(
        "PSO_NBV_ROOT must point at the pso-nbv repository (start the simulation with ./run_gz_sim.sh)")
MESHES_DIR = os.path.join(PSO_NBV_ROOT, "src", "simulation_environment", "meshes")
SIM_ENV_DIR = os.path.join(PSO_NBV_ROOT, "src", "simulation_environment")

# TARGET_GEOMETRY is shared with the planner (test_*_node.py), so the target pose and scale
# in Gazebo match the ground-truth mesh used for evaluation.
sys.path.insert(0, os.path.join(PSO_NBV_ROOT, "src", "viewpoint_planning", "src", "viewpoint_planners"))
from fair_comparison_config import TARGET_GEOMETRY, TOMATO_MESH, TOMATO_SUBMESHES  # noqa: E402
from fair_comparison_config import plant_yaw_rad, yaw_matrix, tomato_plant_box  # noqa: E402


def generate_launch_description():
    pkg_dir = get_package_share_directory("ur5e_d455_description")

    occ = os.environ.get("OCC", "none")
    _world_map = {
        "pso_simple":   "ur5e_world_pso_simple.sdf",
        "pso_complex":  "ur5e_world_pso_complex.sdf",
    }
    if occ.startswith("pso_plant"):
        # plant scenario: the box-free base world; its target model is replaced below
        # by TOMATO_MESH yawed by plant_yaw_rad()
        world_name = "ur5e_world.sdf"
    elif occ in _world_map or occ == "none":
        world_name = _world_map.get(occ, "ur5e_world.sdf")
    elif occ.startswith("pso_rand") and os.path.exists(
            os.path.join(pkg_dir, "worlds", f"ur5e_world_{occ}.sdf")):
        # randomized scenes written by make_random_scenes.py
        world_name = f"ur5e_world_{occ}.sdf"
    else:
        raise RuntimeError(f"Unknown OCC='{occ}'. Use: none, pso_simple, pso_complex, "
                           "pso_plant_y<deg>, pso_rand<k>")
    world_file = os.path.join(pkg_dir, "worlds", world_name)

    # The world files reference the meshes as file://@MESHES_DIR@/...; fill in this checkout's path.
    with open(world_file) as _f:
        _world = _f.read().replace("@MESHES_DIR@", MESHES_DIR)
    _tmp = tempfile.NamedTemporaryFile(suffix=".sdf", delete=False, mode="w", prefix="gz_world_")
    _tmp.write(_world)
    _tmp.close()
    world_file = _tmp.name

    # bunny and mug use the <model name="bunny"> pose of the base world file as is; stop if it
    # differs from the pose the planner assumes for the ground-truth mesh.
    with open(world_file) as _f:
        _base_content = _f.read()
    if '<model name="bunny">' in _base_content:
        import re as _re_pose
        _pose_match = _re_pose.search(
            r'<model name="bunny">.*?<pose>([-\d.eE]+) ([-\d.eE]+) ([-\d.eE]+)',
            _base_content, _re_pose.DOTALL)
        _actual_pose = tuple(float(v) for v in _pose_match.groups()) if _pose_match else None
        _expected_pose = TARGET_GEOMETRY["bunny"]["pose"]
        if _actual_pose is None or any(
                abs(a - e) > 1e-6 for a, e in zip(_actual_pose, _expected_pose)):
            raise RuntimeError(
                f"[TARGET_GEOMETRY] {world_name}'s bunny <pose> ({_actual_pose}) does not match "
                f"TARGET_GEOMETRY['bunny']['pose']={_expected_pose} "
                f"(fair_comparison_config.py). Update one to match the other; otherwise the "
                f"ground-truth mesh used for evaluation is offset from the object in Gazebo."
            )

    target = os.environ.get("TARGET", "bunny").lower()
    if target == "mug":
        import re
        meshes_dir = MESHES_DIR
        with open(world_file) as f:
            content = f.read()
        content = content.replace(
            f"{meshes_dir}/bunny.dae",
            f"{meshes_dir}/coffee_mug.dae",
        )
        _bunny_scale = "{:g} {:g} {:g}".format(*TARGET_GEOMETRY["bunny"]["scale"])
        _mug_scale = "{:g} {:g} {:g}".format(*TARGET_GEOMETRY["mug"]["scale"])
        content = content.replace(f"<scale>{_bunny_scale}</scale>", f"<scale>{_mug_scale}</scale>")
        content = content.replace('<model name="bunny">', '<model name="coffee_mug">')
        content = re.sub(
            r'(<model name="coffee_mug">[^<]*(?:<[^/](?:[^<]|<(?!/model))*?)*?)'
            r'<collision name="collision">.*?</collision>',
            r'\1<collision name="collision">'
            r'<geometry><box><size>0.12 0.08 0.10</size></box></geometry>'
            r'</collision>',
            content,
            count=1,
            flags=re.DOTALL,
        )
        tmp = tempfile.NamedTemporaryFile(
            suffix=".sdf", delete=False, mode="w", prefix="gz_world_mug_"
        )
        tmp.write(content)
        tmp.close()
        world_file = tmp.name
        print(f"[TARGET=mug] Patched world written to {world_file}")

    elif target == "tomato":
        import re
        meshes_dir = MESHES_DIR
        tomato_dae = f"{meshes_dir}/tomato/meshes/{TOMATO_MESH}.dae"
        present_submeshes = TOMATO_SUBMESHES.get(
            TOMATO_MESH, TOMATO_SUBMESHES["tomato6"])
        with open(world_file) as f:
            content = f.read()
        def _vis(name, submesh, r, g, b):
            if submesh not in present_submeshes:
                return ""
            return (
                f'        <visual name="{name}">\n'
                f'          <geometry><mesh>\n'
                f'            <uri>file://{tomato_dae}</uri>\n'
                f'            <submesh><name>{submesh}</name></submesh>\n'
                f'            <scale>0.4 0.4 0.4</scale>\n'
                f'          </mesh></geometry>\n'
                f'          <material>\n'
                f'            <ambient>{r} {g} {b} 1</ambient>\n'
                f'            <diffuse>{r} {g} {b} 1</diffuse>\n'
                f'            <emissive>{r*0.3:.2f} {g*0.3:.2f} {b*0.3:.2f} 1</emissive>\n'
                f'          </material>\n'
                f'        </visual>\n'
            )
        tt = os.environ.get("TOMATO_TARGET", "blossom").lower()
        if tt == "fruit":
            _bc, _lc, _blc, _fc = (
                (0.18, 0.08, 0.02),
                (0.05, 0.28, 0.05),
                (0.70, 0.60, 0.05),
                (0.80, 0.10, 0.10),
            )
        elif tt == "all":
            _bc = _lc = _blc = _fc = (0.80, 0.10, 0.10)
        else:
            _bc, _lc, _blc, _fc = (
                (0.18, 0.08, 0.02),
                (0.05, 0.28, 0.05),
                (0.80, 0.10, 0.10),
                (0.75, 0.35, 0.00),
            )
        visuals = (
            _vis("branch1",   "Branch1",   *_bc) +
            _vis("leaf1",     "Leaf1",     *_lc) +
            _vis("leaf2",     "Leaf2",     *_lc) +
            _vis("blossom1",  "Blossom1",  *_blc) +
            _vis("blossom2",  "Blossom2",  *_blc) +
            _vis("blossom3",  "Blossom3",  *_blc) +
            _vis("fruit1",    "Fruit1",    *_fc) +
            _vis("fruit2",    "Fruit2",    *_fc) +
            _vis("fruit3",    "Fruit3",    *_fc) +
            _vis("fruit4",    "Fruit4",    *_fc)
        )
        if occ.startswith("pso_plant"):
            _bc_c, _bc_s = tomato_plant_box()
            _pose = "0.5 -0.50 0.9 0 0 {:.9f}".format(plant_yaw_rad())
            _coll = ('          <pose>{:.4f} {:.4f} {:.4f} 0 0 0</pose>\n'.format(*_bc_c) +
                     '          <geometry>\n'
                     '            <box><size>{:.4f} {:.4f} {:.4f}</size></box>\n'.format(*_bc_s))
            _model_re = r'<model name="(?:bunny|tomato)">.*?</model>'
        else:
            _pose = "0.5 -0.50 0.9 0 0 0"
            _coll = ('          <geometry>\n'
                     '            <box><size>0.30 0.30 0.58</size></box>\n')
            _model_re = r'<model name="bunny">.*?</model>'
        tomato_model = (
            '    <model name="tomato">\n'
            '      <static>true</static>\n'
            f'      <pose>{_pose}</pose>\n'
            '      <link name="link">\n'
            '        <collision name="collision">\n'
            + _coll +
            '          </geometry>\n'
            '        </collision>\n'
            + visuals +
            '      </link>\n'
            '    </model>'
        )
        content = re.sub(
            _model_re,
            tomato_model,
            content,
            count=1,
            flags=re.DOTALL,
        )
        tmp = tempfile.NamedTemporaryFile(
            suffix=".sdf", delete=False, mode="w", prefix="gz_world_tomato_"
        )
        tmp.write(content)
        tmp.close()
        world_file = tmp.name
        print(f"[TARGET=tomato] Patched world written to {world_file}")

    mappings = {
        "name": "ur",
        "ur_type": "ur5e",
        "tf_prefix": "",
        "safety_limits": "true",
        "safety_pos_margin": "0.15",
        "safety_k_position": "20",
        "simulation_controllers": os.path.join(
            get_package_share_directory("ur_simulation_gz"), "config", "ur_controllers.yaml"
        ),
    }

    use_sim_time = {"use_sim_time": True}

    moveit_config = (
        MoveItConfigsBuilder("ur5e_d455", package_name="ur5e_d455_description")
        .robot_description(file_path="urdf/ur5e_d455.urdf.xacro", mappings=mappings)
        .robot_description_semantic(file_path="config/ur5e_d455.srdf")
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .planning_pipelines(default_planning_pipeline="ompl", pipelines=["ompl"])
        .to_moveit_configs()
    )

    robot_description_str = moveit_config.robot_description["robot_description"]

    _gz_cmd = ["gz", "sim", "-r", world_file]
    if os.environ.get("HEADLESS", "0") == "1":
        _gz_cmd.insert(2, "-s")
    gz_sim = ExecuteProcess(
        cmd=_gz_cmd,
        output="screen",
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[moveit_config.robot_description, use_sim_time],
    )

    spawn_robot = TimerAction(
        period=4.0,
        actions=[
            Node(
                package="ros_gz_sim",
                executable="create",
                arguments=["-world", "bunny_world",
                           "-name", "ur", "-topic", "robot_description",
                           "-x", "0.0", "-y", "0.0", "-z", "0.0"],
                output="screen",
            )
        ],
    )

    ros_gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        ],
        remappings=[
            ("/camera/image",       "/camera/color/image_rect_color"),
            ("/camera/depth_image", "/camera/aligned_depth_to_color/image_raw"),
            ("/camera/camera_info", "/camera/aligned_depth_to_color/camera_info"),
        ],
        parameters=[use_sim_time],
        output="screen",
    )

    joint_state_broadcaster_spawner = TimerAction(
        period=5.0,
        actions=[
            Node(
                package="controller_manager",
                executable="spawner",
                arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
                output="screen",
            )
        ],
    )

    jtc_spawner = TimerAction(
        period=10.0,
        actions=[
            Node(
                package="controller_manager",
                executable="spawner",
                arguments=["scaled_joint_trajectory_controller", "--controller-manager", "/controller_manager"],
                output="screen",
            )
        ],
    )

    with open(os.path.join(pkg_dir, "config", "moveit_controllers.yaml")) as f:
        moveit_controllers = yaml.safe_load(f)

    move_group = TimerAction(
        period=8.0,
        actions=[
            Node(
                package="moveit_ros_move_group",
                executable="move_group",
                output="screen",
                parameters=[moveit_config.to_dict(), moveit_controllers, use_sim_time],
            )
        ],
    )

    abb_control_dir = get_package_share_directory("abb_control")

    import re as _re
    import json as _json
    import numpy as _np
    obstacles = [2.0, 2.0, 0.02, 0.0, 0.0, -0.01, 0.0, 0.0, 0.0, 1.0]
    try:
        with open(world_file) as _f:
            _w = _f.read()
        _m = _re.search(
            r'<model name=[\'"]bunny[\'"]>.*?<pose>([-\d.eE]+) ([-\d.eE]+) ([-\d.eE]+)',
            _w, _re.S)
        if _m:
            _bx, _by, _bz = (float(v) for v in _m.groups())
            _lo = (_bx - 0.083, _by - 0.084, _bz - 0.030)
            _hi = (_bx + 0.124, _by + 0.081, _bz + 0.175)
            obstacles += [_hi[0] - _lo[0], _hi[1] - _lo[1], _hi[2] - _lo[2],
                          (_lo[0] + _hi[0]) / 2, (_lo[1] + _hi[1]) / 2,
                          (_lo[2] + _hi[2]) / 2, 0.0, 0.0, 0.0, 1.0]
            print(f"[obstacles] bunny box at ({_bx}, {_by}, {_bz}) added")
    except Exception as _e:
        print(f"[obstacles] WARN: could not add object box: {_e}")
    if occ.startswith("pso_"):
        # PSO scenarios (make_pso_scenarios.py): occluder boxes as MoveIt obstacles
        _mp = os.path.join(SIM_ENV_DIR, f"pso_occluders_{occ[4:]}.json")
        with open(_mp) as _f:
            _man = _json.load(_f)
        for _p in _man.get("panels", []):
            _c, _h = _p["center"], _p["half"]
            obstacles += [2 * _h[0], 2 * _h[1], 2 * _h[2],
                          _c[0], _c[1], _c[2], 0.0, 0.0, 0.0, 1.0]
        print(f"[obstacles] {len(_man.get('panels', []))} occluder box(es) "
              f"from {os.path.basename(_mp)}")
        if occ.startswith("pso_plant"):
            # the plant itself (not an F1 occluder): its bounding box, yawed with the plant
            _yaw = plant_yaw_rad()
            _c, _sz = tomato_plant_box()
            _cw = _c @ yaw_matrix(_yaw) + _np.array(TARGET_GEOMETRY["tomato"]["pose"])
            obstacles += [*_sz.tolist(), *_cw.tolist(), 0.0, 0.0, float(_np.sin(_yaw / 2)), float(_np.cos(_yaw / 2))]
            print(f"[obstacles] plant box {_sz.round(3)} at {_cw.round(3)}, yaw {_np.rad2deg(_yaw):.0f} deg")

    arm_control_node = TimerAction(
        period=12.0,
        actions=[
            Node(
                package="abb_control",
                executable="arm_control_node",
                name="arm_control",
                output="screen",
                parameters=[
                    moveit_config.robot_description,
                    moveit_config.robot_description_semantic,
                    moveit_config.robot_description_kinematics,
                    os.path.join(pkg_dir, "config", "arm_control.yaml"),
                    os.path.join(pkg_dir, "config", "obstacles.yaml"),
                    {"obstacles": obstacles},
                    use_sim_time,
                ],
            )
        ],
    )

    set_gz_plugin_path = AppendEnvironmentVariable(
        "GZ_SIM_SYSTEM_PLUGIN_PATH", "/opt/ros/jazzy/lib"
    )

    return LaunchDescription([
        set_gz_plugin_path,
        gz_sim,
        robot_state_publisher,
        spawn_robot,
        ros_gz_bridge,
        joint_state_broadcaster_spawner,
        jtc_spawner,
        move_group,
        arm_control_node,
    ])
