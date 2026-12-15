import os
import json
import math
import time
import datetime

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")

from utils.torch_utils import quaternion_to_matrix

import ros2_node

from abb_control.arm_control_client import ArmControlClient
from perception.perceiver import Perceiver
from viewpoint_planners.viewpoint_sampler import ViewpointSampler
from utils.py_utils import numpy_to_pose
from viewpoint_planners import ik_feasibility as ikf
from viewpoint_planners.planner_eval_mixin import save_recon_points

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from pso_planner import PsoPlanner
    from random_planner import RandomPlanner
    from best_of_n_planner import BestOfNPlanner
    from multistart_gradient_planner import MultiStartGradientPlanner
except ModuleNotFoundError:
    from viewpoint_planners.pso_planner import PsoPlanner
    from viewpoint_planners.random_planner import RandomPlanner
    from viewpoint_planners.best_of_n_planner import BestOfNPlanner
    from viewpoint_planners.multistart_gradient_planner import MultiStartGradientPlanner

from metrics import compute_all_metrics, detect_occlusion_type, save_and_print

try:
    from fair_comparison_config import (
        GRID_SIZE as FC_GRID_SIZE,
        get_target_position as fc_get_target_position,
        jitter_start_pose as fc_jitter_start_pose,
        seed_for_trial as fc_seed_for_trial,
        BASE_SEED,
        load_panel_occluders,
        TOMATO_MESH,
        MESH_DIR,
    )
except ModuleNotFoundError:
    from viewpoint_planners.fair_comparison_config import (
        GRID_SIZE as FC_GRID_SIZE,
        get_target_position as fc_get_target_position,
        jitter_start_pose as fc_jitter_start_pose,
        seed_for_trial as fc_seed_for_trial,
        BASE_SEED,
        load_panel_occluders,
        TOMATO_MESH,
        MESH_DIR,
    )

from plots.plot_coverage import plot_coverage_progression
from plots.plot_trajectory_3d import plot_3d_trajectory
from plots.plot_reconstruction import (
    plot_reconstruction_comparison,
    plot_reconstruction_evolution_grid,
    plot_reconstruction_single_iter,
)

PLANNER    = os.environ.get("PLANNER", "pso").lower()
EXPERIMENT = os.environ.get("EXPERIMENT", "D").upper()
_default_iters = 20 if EXPERIMENT == "C" else 5
NUM_ITERS  = int(os.environ.get("NUM_ITERS", _default_iters))
NUM_TRIALS = int(os.environ.get("NUM_TRIALS", 1))
TRIAL_START = int(os.environ.get("TRIAL_START", 0))  # rerun later trials alone, same jitter/seed
N_PARTICLES = int(os.environ.get("N_PARTICLES", 4))  # PSO particles, best-of-n candidates, gradient chains
# PSO ablation settings
PSO_W      = float(os.environ.get("PSO_W", 1.5))
PSO_MEMORY = int(os.environ.get("PSO_MEMORY", 3))
PSO_SELECT = os.environ.get("PSO_SELECT", "current").lower()
GRAD_LR    = float(os.environ.get("GRAD_LR", 0.03))  # multi-start chains (read by gradient_nbv_planner)

TARGET_POSITION = fc_get_target_position()

METHOD_NAMES = {"pso": "PSO", "random": "Random",
                "bestofn": "BestOfN", "multistart": "MultiStartGradient"}
if PLANNER not in METHOD_NAMES:
    raise SystemExit(f"PLANNER must be one of {sorted(METHOD_NAMES)}, got '{PLANNER}'")
if PSO_SELECT not in ("current", "gbest"):
    raise SystemExit(f"PSO_SELECT must be 'current' or 'gbest', got '{PSO_SELECT}'")
METHOD_NAME = METHOD_NAMES[PLANNER]


def get_mesh_coordinates():
    import xml.etree.ElementTree as ET
    from scipy.spatial import KDTree
    meshes = MESH_DIR
    ns = {"ns": "http://www.collada.org/2005/11/COLLADASchema"}
    target = os.environ.get("TARGET", "bunny").lower()

    if target == "mug":
        root = ET.parse(f"{meshes}/coffee_mug.dae").getroot()
        arr = root.find(".//ns:float_array[@id='coffee_mug-mesh-positions-array']", ns)
        vertices = np.array(list(map(float, arr.text.split()))).reshape(-1, 3)
        coords = vertices + np.array([0.5, -0.30, 0.85])
    elif target == "tomato":
        root = ET.parse(f"{meshes}/tomato/meshes/{TOMATO_MESH}.dae").getroot()
        tt = os.environ.get("TOMATO_TARGET", "blossom").lower()
        if tt == "fruit":
            target_nodes = {"Fruit1", "Fruit2", "Fruit3", "Fruit4"}
        elif tt == "all":
            target_nodes = {"Branch1", "Leaf1", "Leaf2",
                            "Blossom1", "Blossom2", "Blossom3",
                            "Fruit1", "Fruit2", "Fruit3", "Fruit4"}
        else:  # blossom
            target_nodes = {"Blossom1", "Blossom2", "Blossom3"}
        arr_ids = set()
        for node in root.findall(".//ns:visual_scene//ns:node", ns):
            if node.get("name", "") in target_nodes:
                for inst in node.findall(".//ns:instance_geometry", ns):
                    url = inst.get("url", "").lstrip("#")
                    arr_ids.add(url.replace("-mesh", "") + "-mesh-positions-array")
        all_verts = []
        for fa in root.findall(".//ns:float_array", ns):
            if fa.get("id", "") in arr_ids:
                verts = np.array(list(map(float, fa.text.split()))).reshape(-1, 3)
                all_verts.append(verts)
        vertices = np.vstack(all_verts)
        # COLLADA Y-up to Gazebo Z-up: world=(dae_x, -dae_z, dae_y)
        vertices_converted = np.column_stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]])
        # OCC=pso_plant_y<deg>: Gazebo yaws the plant about its pose origin (0 for all other OCC)
        try:
            from fair_comparison_config import plant_yaw_rad, yaw_matrix
        except ImportError:
            from viewpoint_planners.fair_comparison_config import plant_yaw_rad, yaw_matrix
        vertices_converted = vertices_converted @ yaw_matrix(plant_yaw_rad())
        coords = vertices_converted * 0.4 + np.array([0.5, -0.50, 0.9])
    else:
        root = ET.parse(f"{meshes}/bunny.dae").getroot()
        arr = root.find(".//ns:float_array[@id='bun_zipper-mesh-positions-array']", ns)
        vertices = np.array(list(map(float, arr.text.split()))).reshape(-1, 3)
        vertices_converted = np.column_stack([
            -vertices[:, 0],
            vertices[:, 2],
            vertices[:, 1] - 0.05,
        ])
        scale = np.array([1.2, 1.2, 1.2])
        coords = vertices_converted * scale + np.array([0.5, -0.30, 0.85])

    return coords, KDTree(coords)


# D455 color-to-depth extrinsic: camera_link = camera_color_frame
# + R_cws @ [0, +0.059, 0]
_D455_COLOR_TO_DEPTH = np.array([0.0, 0.059, 0.0])



def _guarded_random_update(self, depth_image, semantics, viewpoint):
    depth_image = torch.tensor(depth_image, dtype=torch.float32, device=self.device)
    position = torch.tensor(viewpoint[:3], dtype=torch.float32, device=self.device)
    orientation = torch.tensor(viewpoint[3:], dtype=torch.float32, device=self.device)
    from utils.torch_utils import transform_from_rotation_translation
    transform = transform_from_rotation_translation(
        orientation[None, :], position[None, :]
    )
    coverage = self.voxel_grid.insert_depth_and_semantics(
        depth_image, semantics, transform
    )
    if coverage is not None and hasattr(coverage, "cpu"):
        coverage = coverage.cpu().numpy()
    return coverage


RandomPlanner.update_voxel_grid = _guarded_random_update


def insertion_pose(viewpoint):
    q = torch.tensor(viewpoint[3:], dtype=torch.float32)
    R_cws = quaternion_to_matrix(q[None, :])[0].numpy()
    vp = np.array(viewpoint, dtype=float, copy=True)
    vp[:3] += R_cws @ _D455_COLOR_TO_DEPTH
    return vp


def make_run_dir(occ):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"run_{ts}_exp{EXPERIMENT}_{occ}_{METHOD_NAME}"
    d = os.path.join("results", name)
    os.makedirs(d, exist_ok=True)
    return d


def _trial_seed(trial_idx):
    s = fc_seed_for_trial(trial_idx)
    return BASE_SEED if s is None else s


def build_planner(start_pose, image_size, intrinsics, mesh_coords, mesh_tree, trial_idx):
    if PLANNER == "bestofn":
        return BestOfNPlanner(
            start_pose=start_pose,
            mesh_coordinates=mesh_coords,
            mesh_tree=mesh_tree,
            grid_size=np.array(FC_GRID_SIZE, dtype=float),
            grid_center=TARGET_POSITION,
            image_size=image_size,
            intrinsics=intrinsics,
            target_params=TARGET_POSITION,
            n_candidates=N_PARTICLES,
            seed=_trial_seed(trial_idx),
        )
    if PLANNER == "multistart":
        return MultiStartGradientPlanner(
            start_pose=start_pose,
            mesh_coordinates=mesh_coords,
            mesh_tree=mesh_tree,
            grid_size=np.array(FC_GRID_SIZE, dtype=float),
            grid_center=TARGET_POSITION,
            image_size=image_size,
            intrinsics=intrinsics,
            target_params=TARGET_POSITION,
            n_chains=N_PARTICLES,
            seed=_trial_seed(trial_idx),
        )
    if PLANNER == "pso":
        return PsoPlanner(
            start_pose=start_pose,
            mesh_coordinates=mesh_coords,
            mesh_tree=mesh_tree,
            grid_size=np.array(FC_GRID_SIZE, dtype=float),
            grid_center=TARGET_POSITION,
            image_size=image_size,
            intrinsics=intrinsics,
            target_params=TARGET_POSITION,
            n_particles=N_PARTICLES,
            w=PSO_W,
            memory=PSO_MEMORY,
            select=PSO_SELECT,
        )
    else:
        return RandomPlanner(
            start_pose=start_pose,
            mesh_coordinates=mesh_coords,
            mesh_tree=mesh_tree,
            grid_size=np.array(FC_GRID_SIZE, dtype=float),
            grid_center=TARGET_POSITION,
            image_size=image_size,
            intrinsics=intrinsics,
            target_params=TARGET_POSITION,
        )


def next_view(planner):
    if PLANNER == "pso":
        vp, util = planner.pso_view()
        return vp, float(util)
    elif PLANNER == "bestofn":
        vp, util = planner.next_view()
        return vp, float(util)
    elif PLANNER == "multistart":
        vp, util = planner.next_view(TARGET_POSITION)
        return vp, float(util)
    else:
        vp, loss, _ = planner.random_view()
        return vp, float(loss)


def run_single_trial(trial_idx, occ, run_dir, mesh_coords, mesh_tree,
                     arm, perceiver, sampler):
    trial_dir = os.path.join(run_dir, f"trial_{trial_idx:02d}")
    os.makedirs(trial_dir, exist_ok=True)
    print(f"\n{'='*60}\n  {METHOD_NAME} TRIAL {trial_idx+1}/{NUM_TRIALS} | "
          f"Occlusion: {occ}\n{'='*60}\n")

    start_pose = sampler.predefine_start_pose(TARGET_POSITION)
    start_pose = fc_jitter_start_pose(start_pose, trial_idx)
    arm.move_arm_to_pose(numpy_to_pose(start_pose))

    cam_info = perceiver.get_camera_info()
    image_size = np.array([cam_info.width, cam_info.height])
    intrinsics = np.array(cam_info.k).reshape(3, 3)

    planner = build_planner(start_pose, image_size, intrinsics,
                            mesh_coords, mesh_tree, trial_idx)

    # occluded part of the target before the first view
    planner.set_occluded_mesh_points()

    coverages = [0.0]; recalls = [0.0]; precisions = [0.0]
    distances = [0.0]; times = [0.0]
    tp = [0]; fp = [0]; fn = [0]
    sigmas = [0.0]; occ_recalls = [0.0]
    move_successes = [] 
    recon_snapshots = []
    trail = [start_pose[:3].copy()]

    for i in range(NUM_ITERS):
        print(f"--- {METHOD_NAME} Iteration {i+1}/{NUM_ITERS} ---")
        t0 = time.time()
        viewpoint, loss = next_view(planner)
        ok = arm.move_arm_to_pose(numpy_to_pose(viewpoint))
        move_successes.append(bool(ok))
        time.sleep(1.0)
        if ok:
            depth, _, sem = perceiver.run()
            if depth is not None and sem is not None:
                cov = planner.update_voxel_grid(depth, sem, insertion_pose(viewpoint))
                cov = float(cov) if cov is not None else coverages[-1]
            else:
                cov = coverages[-1]
            d = math.sqrt(sum((viewpoint[k]-trail[-1][k])**2 for k in range(3)))
            trail.append(viewpoint[:3].copy())
            distances.append(distances[-1] + d)
        else:
            cov = coverages[-1]
            distances.append(distances[-1])
        coverages.append(cov)
        times.append(times[-1] + (time.time() - t0))

        diag = (EXPERIMENT == "D" and i == NUM_ITERS - 1)
        occ_positions = None
        if occ.startswith("pso_"):
            occ_positions = load_panel_occluders()
        f1, rec, prec = planner.calculate_F1(
            occluder_positions=occ_positions, diagnose=diag)
        recalls.append(rec); precisions.append(prec)
        tp.append(planner.last_tp); fp.append(planner.last_fp); fn.append(planner.last_fn)
        sigmas.append(planner.compute_sigma())
        occ_recalls.append(planner.compute_occluded_recall())

        snap = planner.target_voxels
        recon_snapshots.append(
            snap.copy() if isinstance(snap, np.ndarray) and snap.ndim == 2
            else np.zeros((0, 3)))

        print(f"[{METHOD_NAME}] coverage={cov:.4f} | "
              f"loss={loss:.4f} | F1={f1:.4f} | recall={rec:.4f} | "
              f"precision={prec:.4f} | occ_recall={occ_recalls[-1]:.4f}")

    save_recon_points(os.path.join(trial_dir, f"recon_points_{occ}.npz"), planner, recon_snapshots)

    ray_calls = [0] * len(coverages)

    results = compute_all_metrics(
        coverages=coverages, recalls=recalls, precisions=precisions,
        distances=distances, times=times, ray_calls=ray_calls,
        method_name=METHOD_NAME, occlusion_type=occ,
        params={"planner": METHOD_NAME, "trial": trial_idx,
                "seed": fc_seed_for_trial(trial_idx)},
        target_voxels=planner.target_voxels, mesh_coordinates=mesh_coords,
        move_successes=move_successes,
    )
    results["tp_series"] = tp; results["fp_series"] = fp; results["fn_series"] = fn
    results["sigma_series"] = sigmas
    results["occluded_recall_series"] = occ_recalls
    results["ik_filter"] = ikf.IK_FILTER
    results["ik_rejected_series"] = list(getattr(planner, "ik_rejected", []))
    if PLANNER in ("bestofn", "multistart"):
        results["params"]["n_particles"] = N_PARTICLES
        results["params"]["planner_seed"] = planner.seed
        if PLANNER == "multistart":
            results["params"]["grad_lr"] = GRAD_LR
    if PLANNER == "pso":
        results["params"]["n_particles"] = N_PARTICLES
        results["params"]["pso_w"] = PSO_W
        results["params"]["pso_memory"] = PSO_MEMORY
        results["params"]["pso_select"] = PSO_SELECT
        results["params"]["pso_seed"] = planner.seed
        try:
            planner.save_swarm_log(os.path.join(trial_dir, f"swarm_pso_{occ}.npz"),
                                   move_successes=move_successes)
        except Exception as e:
            print(f"  [swarm] saving swarm log failed: {e}")
    save_and_print(results, prefix=os.path.join(trial_dir, "metrics"),
                   experiment=EXPERIMENT)

    def _try(fn, label):
        try:
            fn()
        except Exception as e:
            print(f"  [plot] {label} failed: {e}")

    _try(lambda: plot_coverage_progression(
        coverages={METHOD_NAME: coverages},
        save_path=os.path.join(trial_dir, f"coverage_{PLANNER}_{occ}.png"),
        title=f"{METHOD_NAME} Coverage (Occlusion: {occ})",
    ), "coverage")

    _try(lambda: plot_3d_trajectory(
        trail=trail,
        mesh_coordinates=mesh_coords,
        occlusion_type=occ,
        save_path=os.path.join(trial_dir, f"trajectory_3d_{PLANNER}_{occ}.png"),
        title=f"{METHOD_NAME} 3D Trajectory (Occlusion: {occ})",
        method_label=METHOD_NAME,
    ), "trajectory")

    _try(lambda: plot_reconstruction_comparison(
        target_voxels=planner.target_voxels,
        mesh_coordinates=mesh_coords,
        save_path=os.path.join(trial_dir, f"reconstruction_{PLANNER}_{occ}.png"),
        method_label=METHOD_NAME,
    ), "reconstruction")

    if recon_snapshots:
        _try(lambda: plot_reconstruction_evolution_grid(
            voxel_snapshots=recon_snapshots,
            mesh_coordinates=mesh_coords,
            save_path=os.path.join(trial_dir,
                                   f"reconstruction_evolution_{PLANNER}_{occ}.png"),
            method_label=METHOD_NAME,
        ), "reconstruction_evolution")

        iter_dir = os.path.join(trial_dir, "reconstruction_per_iter")
        os.makedirs(iter_dir, exist_ok=True)
        for i, snap in enumerate(recon_snapshots):
            _try(lambda snap=snap, i=i: plot_reconstruction_single_iter(
                target_voxels=snap,
                mesh_coordinates=mesh_coords,
                iteration=i + 1,
                save_path=os.path.join(iter_dir,
                                       f"reconstruction_{PLANNER}_{occ}_view{i+1:02d}.png"),
                method_label=METHOD_NAME,
            ), f"reconstruction_view{i+1}")

    return results


if __name__ == "__main__":
    ros2_node.init(f"{PLANNER}_test")

    arm = ArmControlClient()
    ikf.init(ros2_node.get_node())
    perceiver = Perceiver()
    sampler = ViewpointSampler()

    occ = detect_occlusion_type()

    _t0 = time.time()
    while time.time() - _t0 < 300:
        _d, _, _s = perceiver.run()
        if _d is not None and _s is not None:
            print(f"[baseline] camera stream up after {time.time() - _t0:.0f}s")
            break
        time.sleep(2)
    else:
        print("[baseline] WARNING: no camera data after 300s, proceeding anyway")

    mesh_coords, mesh_tree = get_mesh_coordinates()
    run_dir = make_run_dir(occ)

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"experiment": EXPERIMENT, "planner": METHOD_NAME,
                   "num_iters": NUM_ITERS, "num_trials": NUM_TRIALS, "trial_start": TRIAL_START,
                   "base_seed": BASE_SEED, "ik_filter": ikf.IK_FILTER, "ik_timeout": ikf.IK_TIMEOUT,
                   "move_retries": int(os.environ.get("MOVE_RETRIES", 0)),
                   "grid_size": [float(v) for v in FC_GRID_SIZE],
                   "occlusion": occ,
                   "n_particles": N_PARTICLES if PLANNER != "random" else None,
                   "pso_w": PSO_W if PLANNER == "pso" else None,
                   "pso_memory": PSO_MEMORY if PLANNER == "pso" else None,
                   "pso_select": PSO_SELECT if PLANNER == "pso" else None,
                   "grad_lr": GRAD_LR if PLANNER == "multistart" else None,
                   "timestamp": datetime.datetime.now().isoformat()}, f, indent=2)

    print(f"\nRun directory: {run_dir}")
    print(f"{METHOD_NAME} baseline | {NUM_ITERS} viewpoints | "
          f"{NUM_TRIALS} trial(s) | Occlusion: {occ}\n")

    all_results = [run_single_trial(t, occ, run_dir, mesh_coords, mesh_tree,
                                    arm, perceiver, sampler)
                   for t in range(TRIAL_START, TRIAL_START + NUM_TRIALS)]
    print(f"\n{METHOD_NAME} baseline complete.")
    ros2_node.shutdown()
