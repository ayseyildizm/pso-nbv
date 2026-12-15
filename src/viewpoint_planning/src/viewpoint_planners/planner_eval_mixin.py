"""
This is shared evaluation code for all baseline planners. Just for the measurements.
"""

import os
import numpy as np
from scipy.spatial import KDTree
try:
    from fair_comparison_config import ROI_HALF
except ModuleNotFoundError:
    from viewpoint_planners.fair_comparison_config import ROI_HALF


def save_recon_points(path, planner, snapshots):
    """Save the target voxels of each iteration and the ground-truth mesh (offline evaluation)."""
    target = planner.target_params
    if hasattr(target, "detach"):
        target = target.detach().cpu().numpy()
    vs = planner.voxel_grid.voxel_size
    if hasattr(vs, "detach"):
        vs = vs.detach().cpu().numpy()
    snaps = [np.asarray(s, dtype=np.float32).reshape(-1, 3) for s in snapshots]
    np.savez_compressed(
        path,
        points=np.concatenate(snaps) if snaps else np.zeros((0, 3), np.float32),
        counts=np.array([len(s) for s in snaps]),   # points per iteration
        mesh=np.asarray(planner.mesh_coordinates, dtype=np.float32),
        target=np.asarray(target, dtype=np.float32),
        roi_half=float(os.environ.get("ROI_HALF", ROI_HALF)),
        voxel_size=float(np.asarray(vs).reshape(-1)[0]),
    )


def init_eval_state(planner):
    """Initialise the evaluation attributes the mixin relies on."""
    planner.target_voxels = np.array(0)
    planner.all_target_voxels = np.zeros((0, 3))
    planner.occluded_mesh_points = None
    planner.last_tp = 0
    planner.last_fp = 0
    planner.last_fn = 0


class PlannerEvalMixin:
    """Evaluation helpers shared by the PSO and Random planners."""

    def get_occupied_points(self):
        voxel_points, sem_conf_scores, sem_class_ids = (
            self.voxel_grid.get_occupied_points()
        )
        return (
            voxel_points.cpu().numpy(),
            sem_conf_scores.cpu().numpy(),
            sem_class_ids.cpu().numpy(),
        )

    # F1 / recall / precision
    def calculate_F1(self, occluder_positions=None, match_threshold=None,
                     diagnose=False):
        voxel_points, _, sem_class = self.get_occupied_points()

        self.last_tp = 0
        self.last_fp = 0
        self.last_fn = 0

        if len(voxel_points) == 0:
            self.target_voxels = np.zeros((0, 3))
            return 0, 0, 0

        # Keep only target-class voxels (Burusa: class 0 = fruit node)
        sem_class = np.asarray(sem_class)
        if sem_class.shape[0] == voxel_points.shape[0]:
            voxel_points = voxel_points[sem_class == 0]

        if len(voxel_points) == 0:
            self.target_voxels = np.zeros((0, 3))
            return 0, 0, 0

        # Mask out known occluder voxels
        if occluder_positions:
            keep = np.ones(len(voxel_points), dtype=bool)
            for center, half in occluder_positions:
                in_occ = np.all(
                    np.abs(voxel_points - np.array(center)) <= np.array(half),
                    axis=1,
                )
                keep &= ~in_occ
            voxel_points = voxel_points[keep]

        if len(voxel_points) == 0:
            self.target_voxels = np.zeros((0, 3))
            return 0, 0, 0

        self.all_target_voxels = voxel_points.copy()

        # Clip voxels and mesh to the ROI cube around the target
        target = self.target_params
        if hasattr(target, "detach"):
            target = target.detach().cpu().numpy()
        target = np.asarray(target)
        roi_half = float(os.environ.get("ROI_HALF", ROI_HALF))
        voxel_points = voxel_points[
            np.all(np.abs(voxel_points - target) <= roi_half, axis=1)
        ]
        roi_mesh = self.mesh_coordinates[
            np.all(np.abs(self.mesh_coordinates - target) <= roi_half, axis=1)
        ]

        if len(voxel_points) == 0 or len(roi_mesh) == 0:
            self.target_voxels = np.zeros((0, 3))
            return 0, 0, 0

        self.target_voxels = voxel_points
        mesh_tree = KDTree(roi_mesh)
        voxel_tree = KDTree(voxel_points)

        if match_threshold is None:
            vs = self.voxel_grid.voxel_size
            if hasattr(vs, "detach"):
                vs = vs.detach().cpu().numpy()
            vsize = float(np.asarray(vs).reshape(-1)[0])
            match_threshold = float(os.environ.get("F1_THRESH", vsize * 4.0))
        half = match_threshold

        if diagnose:
            d, _ = mesh_tree.query(voxel_points)
            pct = np.percentile(d, [0, 25, 50, 75, 100]) * 1000
            print(f"  [F1 DIAG][{type(self).__name__}] voxel->mesh nearest (mm): "
                  f"min={pct[0]:.1f} med={pct[2]:.1f} max={pct[4]:.1f} | "
                  f"thr={half*1000:.1f}mm | within thr="
                  f"{float(np.mean(d <= half))*100:.1f}%")

        d_tp, _ = mesh_tree.query(voxel_points, k=1, p=np.inf)
        nr_correct = int(np.sum(d_tp <= half))

        d_rec, _ = voxel_tree.query(roi_mesh, k=1, p=np.inf)
        nr_recalled = int(np.sum(d_rec <= half))

        self.last_tp = nr_correct
        self.last_fp = len(voxel_points) - nr_correct
        self.last_fn = len(roi_mesh) - nr_recalled

        precision = nr_correct / len(voxel_points)
        recall = nr_recalled / len(roi_mesh)
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall > 0 else 0)
        return f1, recall, precision

    # Occluded recall
    def set_occluded_mesh_points(self):
        voxel_points, _, _ = self.get_occupied_points()
        vs = self.voxel_grid.voxel_size
        if hasattr(vs, "detach"):
            vs = vs.detach().cpu().numpy()
        half = float(np.asarray(vs).reshape(-1)[0]) * 4.0
        if len(voxel_points) == 0:
            self.occluded_mesh_points = self.mesh_coordinates.copy()
            return
        voxel_tree = KDTree(voxel_points)
        d_nn, _ = voxel_tree.query(self.mesh_coordinates, k=1, p=np.inf)
        unseen = self.mesh_coordinates[d_nn > half]
        self.occluded_mesh_points = (unseen.copy() if len(unseen)
                                     else np.zeros((0, 3)))
        print(f"[{type(self).__name__}] Occluded after view 0: "
              f"{len(self.occluded_mesh_points)}/{len(self.mesh_coordinates)} "
              f"({100*len(self.occluded_mesh_points)/len(self.mesh_coordinates):.1f}%)")

    def compute_occluded_recall(self) -> float:
        if self.occluded_mesh_points is None or len(self.occluded_mesh_points) == 0:
            return 0.0
        voxel_points, _, _ = self.get_occupied_points()
        if len(voxel_points) == 0:
            return 0.0
        voxel_tree = KDTree(voxel_points)
        vs = self.voxel_grid.voxel_size
        if hasattr(vs, "detach"):
            vs = vs.detach().cpu().numpy()
        half = float(np.asarray(vs).reshape(-1)[0]) * 4.0
        d_nn, _ = voxel_tree.query(self.occluded_mesh_points, k=1, p=np.inf)
        recovered = int(np.sum(d_nn <= half))
        return recovered / len(self.occluded_mesh_points)

    # Sigma
    def compute_sigma(self) -> float:
        if (not isinstance(self.target_voxels, np.ndarray)
                or self.target_voxels.ndim < 2):
            return 0.0
        if len(self.target_voxels) == 0:
            return 0.0
        centroid = self.target_voxels.mean(axis=0)
        dists = np.linalg.norm(self.target_voxels - centroid, axis=1)
        return float(dists.mean())
