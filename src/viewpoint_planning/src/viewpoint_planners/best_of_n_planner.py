import torch
import numpy as np

from scene_representation.voxel_grid import VoxelGrid
from utils.torch_utils import look_at_rotation, transform_from_rotation_translation

from viewpoint_planners.planner_eval_mixin import PlannerEvalMixin, init_eval_state
from viewpoint_planners import ik_feasibility as ikf
from viewpoint_planners.fair_comparison_config import (
    GRID_SIZE as FC_GRID_SIZE,
    VOXEL_SIZE as FC_VOXEL_SIZE,
    camera_bounds_for_start,
    project_to_workspace,
)


class BestOfNPlanner(PlannerEvalMixin):
    """Best-of-n sampling baseline: moves to the best of n random reachable views."""

    def __init__(
        self,
        start_pose: np.array,
        mesh_coordinates: np.array,
        mesh_tree,
        grid_size: np.array = FC_GRID_SIZE,
        voxel_size: np.array = FC_VOXEL_SIZE,
        grid_center: np.array = np.array([0.5, -0.4, 1.1]),
        image_size: np.array = np.array([600, 450]),
        intrinsics: np.array = np.array(
            [
                [685.5028076171875, 0.0, 485.35955810546875],
                [0.0, 685.6409912109375, 270.7330627441406],
                [0.0, 0.0, 1.0],
            ],
        ),
        num_pts_per_ray: int = 128,
        num_features: int = 4,
        target_params: np.array = np.array([0.5, -0.4, 1.1]),
        n_candidates: int = 4,
        seed: int = 0,
    ) -> None:
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.target_params = torch.tensor(target_params, dtype=torch.float32, device=self.device)
        self.voxel_grid = VoxelGrid(
            grid_size=torch.tensor(grid_size, dtype=torch.float32, device=self.device),
            voxel_size=torch.tensor(voxel_size, dtype=torch.float32, device=self.device),
            grid_center=torch.tensor(grid_center, dtype=torch.float32, device=self.device),
            width=image_size[0],
            height=image_size[1],
            fx=intrinsics[0, 0],
            fy=intrinsics[1, 1],
            cx=intrinsics[0, 2],
            cy=intrinsics[1, 2],
            num_pts_per_ray=num_pts_per_ray,
            num_features=num_features,
            target_params=self.target_params,
            device=self.device,
        )
        self.mesh_coordinates = mesh_coordinates
        self.mesh_tree = mesh_tree
        self.n_candidates = n_candidates
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.cam_lo, self.cam_hi = camera_bounds_for_start(np.asarray(start_pose[:3]))
        self.target_np = np.asarray(target_params, dtype=float)
        self.viewpoint = np.asarray(start_pose, dtype=float)
        self.ik_rejected = []  # per view: candidate draws rejected as IK-unreachable
        init_eval_state(self)

    def update_voxel_grid(self, depth_image, semantics, viewpoint):
        depth_image = torch.tensor(depth_image, dtype=torch.float32, device=self.device)
        position = torch.tensor(viewpoint[:3], dtype=torch.float32, device=self.device)
        orientation = torch.tensor(viewpoint[3:], dtype=torch.float32, device=self.device)
        transform = transform_from_rotation_translation(
            orientation[None, :], position[None, :]
        )
        return self.voxel_grid.insert_depth_and_semantics(depth_image, semantics, transform)

    def _viewpoint(self, position):
        pos = torch.tensor(position, dtype=torch.float32, device=self.device)
        vp = np.zeros(7)
        vp[:3] = position
        vp[3:] = look_at_rotation(pos, self.target_params).detach().cpu().numpy()
        return vp

    def _draw_reachable(self):
        """One uniform sample in the workspace, redrawn while IK-unreachable
        (same rule as the random planner). Returns (viewpoint, rejections)."""
        rejected = 0
        for _ in range(ikf.MAX_DRAWS):
            p = self.cam_lo + self.rng.random(3) * (self.cam_hi - self.cam_lo)
            p = project_to_workspace(p, self.target_np, self.cam_lo, self.cam_hi)
            vp = self._viewpoint(p)
            if ikf.is_reachable(vp):
                return vp, rejected
            rejected += 1
        return None, rejected

    def next_view(self):
        candidates, utilities, rejected = [], [], 0
        for _ in range(self.n_candidates):
            vp, r = self._draw_reachable()
            rejected += r
            if vp is None:
                continue
            pos = torch.tensor(vp[:3], dtype=torch.float32, device=self.device)
            utilities.append(float(self.voxel_grid.compute_gain(pos, self.target_params)[0]))
            candidates.append(vp)
        self.ik_rejected.append(rejected)
        if not candidates:  # nothing reachable: stay in place
            return self.viewpoint, float("nan")
        best = int(np.argmin(utilities))  # utility is a loss: lower is better
        self.viewpoint = candidates[best]
        return self.viewpoint, utilities[best]
