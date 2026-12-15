import torch
import numpy as np

from utils.torch_utils import look_at_rotation, transform_from_rotation_translation

from viewpoint_planners.planner_eval_mixin import PlannerEvalMixin, init_eval_state
from viewpoint_planners.gradient_nbv_planner import GradientNBVPlanner
from viewpoint_planners import ik_feasibility as ikf
from viewpoint_planners.fair_comparison_config import (
    GRID_SIZE as FC_GRID_SIZE,
    camera_bounds_for_start,
    project_to_workspace,
)


class MultiStartGradientPlanner(PlannerEvalMixin):
    """Multi-start gradient baseline: n gradient chains, camera moves to the best one."""

    def __init__(
        self,
        start_pose: np.array,
        mesh_coordinates: np.array,
        mesh_tree,
        grid_size: np.array = FC_GRID_SIZE,
        grid_center: np.array = np.array([0.5, -0.4, 1.1]),
        image_size: np.array = np.array([600, 450]),
        intrinsics: np.array = None,
        target_params: np.array = np.array([0.5, -0.4, 1.1]),
        n_chains: int = 4,
        seed: int = 0,
    ) -> None:
        self.seed = seed
        rng = np.random.default_rng(seed)
        target_np = np.asarray(target_params, dtype=float)
        cam_lo, cam_hi = camera_bounds_for_start(np.asarray(start_pose[:3]))

        def chain(pose):
            return GradientNBVPlanner(
                start_pose=pose,
                grid_size=grid_size,
                grid_center=grid_center,
                image_size=image_size,
                intrinsics=intrinsics,
                target_params=target_params,
                mesh_coordinates=mesh_coordinates,
                mesh_tree=mesh_tree,
            )

        self.chains = [chain(np.asarray(start_pose, dtype=float))]
        self.device = self.chains[0].device
        self.voxel_grid = self.chains[0].voxel_grid
        self.target_params = torch.tensor(target_params, dtype=torch.float32, device=self.device)
        self.start_rejected = 0
        for _ in range(n_chains - 1):
            for _ in range(ikf.MAX_DRAWS):
                p = cam_lo + rng.random(3) * (cam_hi - cam_lo)
                p = project_to_workspace(p, target_np, cam_lo, cam_hi)
                pose = np.zeros(7)
                pose[:3] = p
                pose[3:] = look_at_rotation(
                    torch.tensor(p, dtype=torch.float32, device=self.device), self.target_params
                ).detach().cpu().numpy()
                if ikf.is_reachable(pose):
                    break
                self.start_rejected += 1
            else:  # no reachable draw: start at the start pose
                pose = np.asarray(start_pose, dtype=float)
            c = chain(pose)
            c.voxel_grid = self.voxel_grid  # all chains plan on the same map
            self.chains.append(c)

        self.mesh_coordinates = mesh_coordinates
        self.mesh_tree = mesh_tree
        self.ik_rejected = []  # per view: IK backtracking steps summed over the chains
        init_eval_state(self)

    def update_voxel_grid(self, depth_image, semantics, viewpoint):
        # viewpoint = depth-sensor pose
        depth_image = torch.tensor(depth_image, dtype=torch.float32, device=self.device)
        position = torch.tensor(viewpoint[:3], dtype=torch.float32, device=self.device)
        orientation = torch.tensor(viewpoint[3:], dtype=torch.float32, device=self.device)
        transform = transform_from_rotation_translation(
            orientation[None, :], position[None, :]
        )
        return self.voxel_grid.insert_depth_and_semantics(depth_image, semantics, transform)

    def next_view(self, target_pos):
        for c in self.chains:
            c.next_best_view(target_pos=target_pos)  # one AdamW step, IK backtracking
        self.ik_rejected.append(int(sum(c.ik_rejected[-1] for c in self.chains)))
        utilities = []
        with torch.no_grad():
            for c in self.chains:
                pos = c.camera_params.data[:3].detach().clone()
                utilities.append(float(self.voxel_grid.compute_gain(pos, self.target_params)[0]))
        best = int(np.argmin(utilities))  # utility is a loss: lower is better
        return self.chains[best].get_viewpoint(), utilities[best]
