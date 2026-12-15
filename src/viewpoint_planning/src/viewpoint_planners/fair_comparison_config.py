"""Settings shared by all planners."""
import os
import re
import numpy as np

# <repo>/src/simulation_environment: meshes and occluder manifests.
SIM_ENV_DIR = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "simulation_environment"))
MESH_DIR = os.path.join(SIM_ENV_DIR, "meshes")


# Target pose and scale in Gazebo, also used for the ground-truth mesh.
TARGET_GEOMETRY = {
    "bunny":  {"pose": (0.5, -0.30, 0.85), "scale": (1.2, 1.2, 1.2)},
    "mug":    {"pose": (0.5, -0.30, 0.85), "scale": (1.0, 1.0, 1.0)},
    "tomato": {"pose": (0.5, -0.50, 0.90), "scale": (0.4, 0.4, 0.4)},
}

# Tomato model for TARGET=tomato (meshes/tomato/meshes/<name>.dae, only tomato9 is included).
TOMATO_MESH = os.environ.get("TOMATO_MESH", "tomato9")

# Submesh nodes of each tomato model.
TOMATO_SUBMESHES = {
    "tomato6":  {"Branch1", "Leaf1", "Leaf2", "Blossom1", "Blossom2", "Blossom3",
                 "Fruit1", "Fruit2", "Fruit3", "Fruit4"},
    "tomato7":  {"Branch1", "Leaf1", "Leaf2", "Blossom1", "Blossom2", "Blossom3",
                 "Fruit1", "Fruit2", "Fruit3"},
    "tomato9":  {"Branch1", "Leaf1", "Leaf2", "Blossom1", "Blossom2", "Blossom3",
                 "Fruit2"},
    "tomato10": {"Branch1", "Leaf1", "Leaf2", "Blossom1", "Blossom2", "Blossom3",
                 "Fruit1", "Fruit3", "Fruit4"},
}


# Target nodes for TOMATO_TARGET.
TOMATO_TARGET_NODES = {
    "fruit":   {"Fruit1", "Fruit2", "Fruit3", "Fruit4"},
    "blossom": {"Blossom1", "Blossom2", "Blossom3"},
    "all":     {"Branch1", "Leaf1", "Leaf2", "Blossom1", "Blossom2", "Blossom3",
                "Fruit1", "Fruit2", "Fruit3", "Fruit4"},
}


# OCC=pso_plant_y<deg>: plant rotated by <deg> about z (0 for other scenarios).
def plant_yaw_rad() -> float:
    m = re.fullmatch(r"pso_plant_y(\d{3})", os.environ.get("OCC", "").lower())
    return float(np.deg2rad(float(m.group(1)))) if m else 0.0


def yaw_matrix(yaw: float) -> np.ndarray:
    """Right-multiply row vectors: v @ yaw_matrix(a) rotates v by a about z."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def tomato_model_points(nodes) -> np.ndarray:
    """Vertices of the given DAE nodes of TOMATO_MESH in the (scaled, unrotated) model frame."""
    import xml.etree.ElementTree as ET
    ns = {"ns": "http://www.collada.org/2005/11/COLLADASchema"}
    path = os.path.join(MESH_DIR, "tomato", "meshes", f"{TOMATO_MESH}.dae")
    root = ET.parse(os.path.normpath(path)).getroot()
    ids = set()
    for node in root.findall(".//ns:visual_scene//ns:node", ns):
        if node.get("name", "") in nodes:
            for inst in node.findall(".//ns:instance_geometry", ns):
                ids.add(inst.get("url", "").lstrip("#").replace("-mesh", "") + "-mesh-positions-array")
    v = np.vstack([np.array(fa.text.split(), float).reshape(-1, 3)
                   for fa in root.findall(".//ns:float_array", ns) if fa.get("id", "") in ids])
    v = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])  # COLLADA Y-up -> Gazebo Z-up
    return v * np.array(TARGET_GEOMETRY["tomato"]["scale"])


def tomato_plant_box():
    """(centre, size) of the whole plant's bounding box in the model frame (collision box)."""
    v = tomato_model_points(TOMATO_TARGET_NODES["all"])
    lo, hi = v.min(0), v.max(0)
    return (lo + hi) / 2, hi - lo


# Target point (centre of the ROI).
def get_target_position() -> np.ndarray:
    tp_env = os.environ.get("TARGET_POS")
    if tp_env:
        return np.array([float(v) for v in tp_env.split(",")])
    target = os.environ.get("TARGET", "bunny").lower()
    if target == "tomato":
        tt = os.environ.get("TOMATO_TARGET", "blossom").lower()
        if os.environ.get("OCC", "").lower().startswith("pso_plant"):
            # bounding-box centre of the (yawed) target nodes of TOMATO_MESH
            v = tomato_model_points(TOMATO_TARGET_NODES.get(tt, TOMATO_TARGET_NODES["blossom"]))
            v = v @ yaw_matrix(plant_yaw_rad()) + np.array(TARGET_GEOMETRY["tomato"]["pose"])
            return (v.min(0) + v.max(0)) / 2
        if tt == "fruit":
            return np.array([0.50, -0.50, 1.16])   # Fruit1-4 centroid
        elif tt == "all":
            return np.array([0.50, -0.50, 1.20])   # full plant centroid
        else:
            return np.array([0.50, -0.50, 1.30])   # Blossom1-3 centroid

    return np.array([0.50, -0.30, 0.92])



# VoxelGrid reconstruction volume
GRID_SIZE  = np.array([0.3, 0.6, 0.3])
VOXEL_SIZE = np.array([0.003])
ROI_HALF        = float(os.environ.get("ROI_HALF", 0.095))  # m
F1_THRESH_SCALE = 4.0  # x voxel_size


# Camera workspace: start pose +/- these half-widths, lower y bound extended by CAM_WRAP_Y.
def _cam_halfwidths() -> np.ndarray:
    env = os.environ.get("CAM_HW")
    if env:
        return np.array([float(v) for v in env.split(",")], dtype=np.float32)
    return np.array([0.35, 0.10, 0.22], dtype=np.float32)


CAMERA_BOUNDS_HALFWIDTHS = _cam_halfwidths()
CAM_WRAP_Y = float(os.environ.get("CAM_WRAP_Y", 0.60))

# Minimum camera-to-target distance (depth below 0.40 m is discarded).
MIN_STANDOFF = float(os.environ.get("CAM_MIN_STANDOFF", 0.45))


def project_to_workspace(position, target, lo, hi):
    """Clamp position to the box [lo, hi], then move it along y out of the MIN_STANDOFF sphere."""
    p = np.minimum(np.maximum(np.asarray(position, dtype=float)[:3], lo), hi)
    t = np.asarray(target, dtype=float)[:3]
    r2 = MIN_STANDOFF ** 2 - (p[0] - t[0]) ** 2 - (p[2] - t[2]) ** 2
    if r2 > 0 and (p[1] - t[1]) ** 2 < r2:
        dy = np.sqrt(r2)
        side = 1.0 if p[1] >= t[1] else -1.0
        y = t[1] + side * dy
        if not (lo[1] <= y <= hi[1]):
            y = t[1] - side * dy
        p[1] = min(max(y, lo[1]), hi[1])
    return p


def push_out_of_standoff(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Push position radially out to MIN_STANDOFF from the target if it is closer."""
    p = np.array(position, dtype=float, copy=True)
    t = np.asarray(target, dtype=float)[:3]
    vec = p[:3] - t
    dist = float(np.linalg.norm(vec))
    if dist >= MIN_STANDOFF:
        return p
    if dist < 1e-6:
        vec = np.array([0.0, 1.0, 0.0])
        dist = 1.0
    p[:3] = t + vec / dist * MIN_STANDOFF
    return p


def camera_bounds_for_start(start_pose: np.ndarray) -> np.ndarray:
    s = np.asarray(start_pose, dtype=np.float32)[:3]
    lo = s - CAMERA_BOUNDS_HALFWIDTHS
    hi = s + CAMERA_BOUNDS_HALFWIDTHS
    lo[1] -= CAM_WRAP_Y
    return np.array([lo, hi], dtype=np.float32)


def load_panel_occluders():
    """Occluder boxes from pso_occluders_<name>.json, or None."""
    import json
    occ = os.environ.get("OCC", "").lower()
    if not occ.startswith("pso_"):
        return None
    path = os.path.join(SIM_ENV_DIR, f"pso_occluders_{occ[4:]}.json")
    if not os.path.exists(path):
        print(f"[panels] WARNING: no manifest found (looked for {path}) ")
        return None
    with open(path) as f:
        data = json.load(f)
    out = [(np.array(p["center"], dtype=float), np.array(p["half"], dtype=float))
           for p in data.get("panels", [])]
    print(f"[panels] loaded {len(out)} occluder AABB(s) "
          f"(scenario: {data.get('scenario', '?')}) from {os.path.basename(path)}")
    return out or None


def reach_bounds_for_start(start_pose: np.ndarray) -> np.ndarray:
    return camera_bounds_for_start(start_pose)



# Start-pose jitter: none for trial 0, seed BASE_SEED + t for trial t > 0.
START_JITTER = 0.03
BASE_SEED    = int(os.environ.get("BASE_SEED", 42))


def seed_for_trial(trial_idx: int):
    return None if trial_idx == 0 else (BASE_SEED + trial_idx)


def jitter_start_pose(start_pose: np.ndarray, trial_idx: int) -> np.ndarray:
    pose = np.array(start_pose, dtype=float).copy()
    seed = seed_for_trial(trial_idx)
    if seed is not None:
        rng = np.random.default_rng(seed)
        pose[:3] = pose[:3] + rng.uniform(-START_JITTER, START_JITTER, size=3)
    return pose
