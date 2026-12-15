import torch
import numpy as np

from scene_representation.voxel_grid import VoxelGrid
from viewpoint_planners.viewpoint_sampler import ViewpointSampler
from utils.py_utils import numpy_to_pose, numpy_to_pose_array
from utils.torch_utils import transform_from_rotation_translation

from viewpoint_planners.planner_eval_mixin import PlannerEvalMixin, init_eval_state
from viewpoint_planners import ik_feasibility as ikf
from viewpoint_planners.fair_comparison_config import (
    GRID_SIZE as FC_GRID_SIZE,
    VOXEL_SIZE as FC_VOXEL_SIZE,
    camera_bounds_for_start,
    push_out_of_standoff,
    project_to_workspace,
)


class _NoOpVisualizer:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class RandomPlanner(PlannerEvalMixin):
    """
    Random viewpoint sampler baseline.
    """

    def __init__(
        self,
        start_pose: np.array,
        mesh_coordinates: np.array = None,
        mesh_tree=None,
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
        num_samples: int = 1,
        target_params: np.array = np.array([0.5, -0.4, 1.1]),
    ) -> None:
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        grid_size = torch.tensor(grid_size, dtype=torch.float32, device=self.device)
        voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=self.device)
        grid_center = torch.tensor(grid_center, dtype=torch.float32, device=self.device)
        self.random_params(start_pose, target_params)
        self.voxel_grid = VoxelGrid(
            grid_size=grid_size,
            voxel_size=voxel_size,
            grid_center=grid_center,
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
        self.num_samples = num_samples
        self.view_sampler = ViewpointSampler(num_samples)
        self.viewpoint = start_pose
        self.target_position = target_params
        self.rviz_visualizer = _NoOpVisualizer()  # ROS 2: no-op stub

        self.mesh_coordinates = mesh_coordinates
        self.mesh_tree = mesh_tree
        init_eval_state(self)
        self.ik_rejected = []  # per view: samples skipped as IK-unreachable

    def random_params(self, start_pose: np.array, target_params: np.array) -> None:
        self.target_params = torch.tensor(
            target_params, dtype=torch.float32, device=self.device,
        )
        cam_lo, cam_hi = camera_bounds_for_start(np.asarray(start_pose[:3]))
        self.camera_bounds = np.array(
            [
                [*cam_lo.tolist(),
                 target_params[0] - 0.1, target_params[1] - 0.1, target_params[2] - 0.1],
                [*cam_hi.tolist(),
                 target_params[0] + 0.1, target_params[1] + 0.1, target_params[2] + 0.1],
            ]
        )

    def update_voxel_grid(self, depth_image, semantics, viewpoint):
        depth_image = torch.tensor(depth_image, dtype=torch.float32, device=self.device)
        position = torch.tensor(viewpoint[:3], dtype=torch.float32, device=self.device)
        orientation = torch.tensor(viewpoint[3:], dtype=torch.float32, device=self.device)
        transform = transform_from_rotation_translation(
            orientation[None, :], position[None, :]
        )
        coverage = self.voxel_grid.insert_depth_and_semantics(
            depth_image, semantics, transform
        )
        if coverage is not None:
            coverage = coverage.cpu().numpy()
        return coverage

    def random_view(self) -> np.array:
        # Draw neighbour samples until one is IK-reachable (shared filter, ik_feasibility;
        # with IK_FILTER off the first draw is always accepted, as before).
        rejected = 0
        for _ in range(ikf.MAX_DRAWS):
            view_samples = self.view_sampler.random_neighbour_sampler(
                self.viewpoint[:3],
                self.target_position,
                camera_limits=self.camera_bounds[:, :3],
                target_limits=self.camera_bounds[:, 3:],
            )
            random_index = np.random.randint(self.num_samples)
            viewpoint = view_samples[random_index, :7]
            # Sensor near-clip standoff (see fair_comparison_config.MIN_STANDOFF)
            viewpoint = push_out_of_standoff(
                viewpoint, self.target_params.cpu().numpy()
            )
            # The standoff push can leave the camera workspace; project onto
            # box-and-standoff (shared rule, fair_comparison_config.project_to_workspace).
            viewpoint[:3] = project_to_workspace(viewpoint[:3], self.target_params.cpu().numpy(),
                                                 self.camera_bounds[0, :3], self.camera_bounds[1, :3])
            if ikf.is_reachable(viewpoint):
                break
            rejected += 1
        self.ik_rejected.append(rejected)
        self.target_position = view_samples[random_index, 7:]
        self.viewpoint = viewpoint
        return self.viewpoint, 0.0, 1

    def visualize(self):
        pass
