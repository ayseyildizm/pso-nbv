import torch
import torch.nn as nn
import numpy as np
import time

from scene_representation.voxel_grid import VoxelGrid
from viewpoint_planners.viewpoint_sampler import ViewpointSampler
from utils.py_utils import numpy_to_pose, numpy_to_pose_array
from utils.torch_utils import look_at_rotation, transform_from_rotation_translation

from viewpoint_planners.planner_eval_mixin import PlannerEvalMixin, init_eval_state
from viewpoint_planners import ik_feasibility as ikf
from viewpoint_planners.fair_comparison_config import (
    GRID_SIZE as FC_GRID_SIZE,
    VOXEL_SIZE as FC_VOXEL_SIZE,
    MIN_STANDOFF,
    camera_bounds_for_start,
    project_to_workspace,
)

class _NoOpVisualizer:
    """RViz visualizer stub (RViz is not used)."""
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class PsoPlanner(PlannerEvalMixin):
    """
    Particle Swarm Optimization viewpoint planner.
    """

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
        num_samples: int = 1,
        target_params: np.array = np.array([0.5, -0.4, 1.1]),
        c1: float = 1.25,
        c2: float = 0.5,
        w: float = 1.5,
        bc: float = 0.75,
        n_particles: int = 4,
        memory: int = 3,
        select: str = "current",
    ) -> None:
        """
        Initialize the planner
        :param grid_size: size of the voxel grid in meters
        :param voxel_size: size of the voxels in meters
        :param grid_center: center of the voxel grid in meters
        :param image_size: size of the image in pixels
        :param num_pts_per_ray: number of points sampled per ray
        :param num_features: number of features per voxel
        :param memory: personal-best memory length (iterations)
        :param select: "current" (best particle of this iteration) or "gbest"
        """
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        grid_size = torch.tensor(grid_size, dtype=torch.float32, device=self.device)
        voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=self.device)
        grid_center = torch.tensor(grid_center, dtype=torch.float32, device=self.device)
        self.optimization_params(start_pose, target_params)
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
        self.rviz_visualizer = _NoOpVisualizer()

        self.mesh_coordinates = mesh_coordinates
        self.mesh_tree = mesh_tree

        # Hyperparameters of the algorithm
        self.c1 = c1
        self.c2 = c2
        self.w = w
        self.bc = bc
        
        self.n_particles = n_particles
        self.seed = int(time.time())
        np.random.seed(self.seed)

        # Generate random numbers for `self.n_particles` particles, each with 3 features (x,y,z coordinates --> rotation always computed with look_at_rotation function)
        random_values = np.random.rand(self.n_particles, 3)
       
        cam_lo, cam_hi = camera_bounds_for_start(np.asarray(start_pose[:3]))
        random_values = random_values * (cam_hi - cam_lo) + cam_lo
        # keep the initial particles out of the standoff sphere
        random_values = np.array([project_to_workspace(v, target_params, cam_lo, cam_hi)
                                  for v in random_values])

        self.X = torch.tensor(
            random_values, dtype=torch.float32, device=self.device,
        )

        velocities = np.random.rand(self.n_particles, 3)
        for i in range(self.n_particles):
            if self.X[i][0] < self.target_params[0]:
                velocities[i][0] = velocities[i][0] * 0.12
            else:
                velocities[i][0] = velocities[i][0] * -0.12
            if self.X[i][1] < self.target_params[1]:
                velocities[i][1] = velocities[i][1] * 0.06
            else:
                velocities[i][1] = velocities[i][1] * -0.06
            if self.X[i][2] < self.target_params[2]:
                velocities[i][2] = velocities[i][2] * 0.09
            else:
                velocities[i][2] = velocities[i][2] * -0.09

        self.V = torch.tensor(velocities, dtype=torch.float32, device=self.device)
        self.init = True
        self.pbest = self.X
        self.pbest_obj = np.zeros(self.n_particles)

        self.recall = memory
        self.select = select
        self.obj_history = np.array(
            [[[np.inf, []] for _ in range(self.recall)] for _ in range(n_particles)],
            dtype=object
        )

        i = 0
        for x in self.X:
            self.pbest_obj[i] = self.voxel_grid.compute_gain(x, self.target_params)[0]
            i += 1
        # kinematically unreachable particles can never become pbest/gbest (IK_FILTER=1)
        self._ik_ok = self._ik_mask(self.X)
        self.pbest_obj[~self._ik_ok] = ikf.IK_PENALTY
        self.ik_rejected = [int((~self._ik_ok).sum())]

        for i in range(len(self.obj_history)):
            self._push_obj_history(i, self.pbest_obj[i], self.X[i].detach().cpu().numpy())

        self.pbest = torch.tensor(
            np.array([min(particle, key=lambda x: x[0])[1] for particle in self.obj_history]),
            dtype=torch.float32, device=self.device,
        )
        self.pbest_obj = np.array(
            [min(particle, key=lambda x: x[0])[0] for particle in self.obj_history]
        )
        self.gbest = self.pbest[self.pbest_obj.argmin()]
        self.gbest_obj = self.pbest_obj.min()
        self.particle_trajectories = [self.X.detach().cpu().numpy()]

        # swarm state per iteration, entry 0 = initial swarm
        self.swarm_log = []
        self._log_swarm(self.pbest_obj.copy(), int(self.pbest_obj.argmin()))

        init_eval_state(self)

    def optimization_params(self, start_pose: np.array, target_params: np.array) -> None:
        self.target_params = torch.tensor(
            target_params, dtype=torch.float32, device=self.device,
        )
        cam_lo, cam_hi = camera_bounds_for_start(np.asarray(start_pose[:3]))
        self.camera_bounds = torch.tensor(
            [
                [*cam_lo.tolist(),
                 target_params[0] - 0.1, target_params[1] - 0.1, target_params[2] - 0.1],
                [*cam_hi.tolist(),
                 target_params[0] + 0.1, target_params[1] + 0.1, target_params[2] + 0.1],
            ],
            dtype=torch.float32, device=self.device,
        )

    def update_voxel_grid(self, depth_image, semantics, viewpoint):
        """
        Process depth and semantic images and insert them into the voxel grid
        :param depth_image: depth image (H, W)
        :param semantics: confidence scores and class ids (H, W, 2)
        :param viewpoint: camera position (xyz) and orientation (wxyz) w.r.t the 'world_frame'
        """
        depth_image = torch.tensor(depth_image, dtype=torch.float32, device=self.device)
        position = torch.tensor(viewpoint[:3], dtype=torch.float32, device=self.device)
        orientation = torch.tensor(viewpoint[3:], dtype=torch.float32, device=self.device)
        transform = transform_from_rotation_translation(
            orientation[None, :], position[None, :]
        )
        coverage = self.voxel_grid.insert_depth_and_semantics(
            depth_image, semantics, transform
        )
        return coverage

    def update(self) -> np.array:
        "Function to do one iteration of particle swarm optimization"
        r1, r2 = np.random.rand(2, self.n_particles) + 0.25
        r1 = torch.tensor(r1.reshape(self.n_particles, 1), dtype=torch.float32, device=self.device)
        r2 = torch.tensor(r2.reshape(self.n_particles, 1), dtype=torch.float32, device=self.device)

        self.V = (self.w * self.V
                  + self.c1 * r1 * (self.pbest - self.X)
                  + self.c2 * r2 * (self.gbest.repeat(self.n_particles, 1) - self.X))
        self.X = self.X + self.V

        for i in range(self.n_particles):
            for j in range(3):
                if self.X[i][j] >= self.camera_bounds[1][j]:
                    bouncing_force = self.camera_bounds[1][j] - self.X[i][j]
                    self.X[i][j] = self.camera_bounds[1][j]
                    self.V[i][j] = bouncing_force * self.bc
                if self.X[i][j] <= self.camera_bounds[0][j]:
                    bouncing_force = self.camera_bounds[0][j] - self.X[i][j]
                    self.X[i][j] = self.camera_bounds[0][j]
                    self.V[i][j] = bouncing_force * self.bc
            # push out of the MIN_STANDOFF sphere
            vec = self.X[i, :3] - self.target_params[:3]
            dist = torch.norm(vec)
            if dist < MIN_STANDOFF:
                if dist < 1e-6:
                    vec = torch.tensor([0.0, 1.0, 0.0], device=self.device)
                    dist = torch.tensor(1.0, device=self.device)
                self.X[i, :3] = self.target_params[:3] + vec / dist * MIN_STANDOFF
            # back into the workspace
            self.X[i, :3] = torch.tensor(project_to_workspace(
                self.X[i, :3].detach().cpu().numpy(), self.target_params[:3].cpu().numpy(),
                self.camera_bounds[0][:3].cpu().numpy(), self.camera_bounds[1][:3].cpu().numpy()),
                dtype=torch.float32, device=self.device)

        self.particle_trajectories.append(self.X.detach().cpu().numpy())

        obj = np.zeros(self.n_particles)
        i = 0
        for x in self.X:
            obj[i] = self.voxel_grid.compute_gain(x, self.target_params)[0]
            i += 1
        self._ik_ok = self._ik_mask(self.X)
        obj[~self._ik_ok] = ikf.IK_PENALTY
        self.ik_rejected.append(int((~self._ik_ok).sum()))

        for i in range(len(self.obj_history)):
            self._push_obj_history(i, obj[i], self.X[i].detach().cpu().numpy())

        self.pbest = torch.tensor(
            np.array([min(particle, key=lambda x: x[0])[1] for particle in self.obj_history]),
            dtype=torch.float32, device=self.device,
        )
        self.pbest_obj = np.array(
            [min(particle, key=lambda x: x[0])[0] for particle in self.obj_history]
        )
        self.gbest = self.pbest[self.pbest_obj.argmin()]
        self.gbest_obj = self.pbest_obj.min()
        return obj

    def _ik_mask(self, X):
        """True where the particle's camera pose has an IK solution."""
        ok = np.ones(len(X), dtype=bool)
        for k, x in enumerate(X):
            vp = np.zeros(7)
            vp[:3] = x.detach().cpu().numpy()
            vp[3:] = look_at_rotation(x, self.target_params).detach().cpu().numpy()
            ok[k] = ikf.is_reachable(vp)
        return ok

    def _push_obj_history(self, i, utility, position):
        hist = self.obj_history[i]
        for k in range(self.recall - 1):
            hist[k][0] = hist[k + 1][0]
            hist[k][1] = hist[k + 1][1]
        hist[self.recall - 1][0] = utility
        hist[self.recall - 1][1] = position

    def pso_view(self) -> np.array:
        "determine which viewpoint (out of the simulated particles) to move the robot to for updating the grid"
        if self.init:
            self.init = False
            pos = self.gbest
            vp_utility = self.gbest_obj
        else:
            obj = self.update()
            pos = self.X[obj.argmin()]
            vp_utility = obj.min()
            chosen = int(obj.argmin())
            if obj.min() >= ikf.IK_PENALTY and self.gbest_obj < ikf.IK_PENALTY:
                # no particle reachable this iteration: go to the best reachable one so far
                pos, vp_utility, chosen = self.gbest, self.gbest_obj, -1
            if self.select == "gbest":
                pos, vp_utility, chosen = self.gbest, self.gbest_obj, -1
            self._log_swarm(obj, chosen)

        quat = look_at_rotation(pos, self.target_params)
        viewpoint = np.zeros(7)
        viewpoint[:3] = pos.detach().cpu().numpy()
        viewpoint[3:] = quat.detach().cpu().numpy()
        return viewpoint, vp_utility

    def _log_swarm(self, utilities, chosen):
        self.swarm_log.append({
            "positions": self.X.detach().cpu().numpy().copy(),
            "velocities": self.V.detach().cpu().numpy().copy(),
            "utilities": np.asarray(utilities, dtype=float).copy(),
            "pbest": self.pbest.detach().cpu().numpy().copy(),
            "pbest_obj": np.asarray(self.pbest_obj, dtype=float).copy(),
            "gbest": self.gbest.detach().cpu().numpy().copy(),
            "gbest_obj": float(self.gbest_obj),
            "chosen": chosen,
            "reachable": self._ik_ok.copy(),
        })

    def save_swarm_log(self, path, move_successes=None):
        """Save the swarm log as .npz."""
        log = self.swarm_log
        np.savez_compressed(
            path,
            positions=np.stack([e["positions"] for e in log]),
            velocities=np.stack([e["velocities"] for e in log]),
            utilities=np.stack([e["utilities"] for e in log]),
            pbest=np.stack([e["pbest"] for e in log]),
            pbest_obj=np.stack([e["pbest_obj"] for e in log]),
            gbest=np.stack([e["gbest"] for e in log]),
            gbest_obj=np.array([e["gbest_obj"] for e in log]),
            chosen=np.array([e["chosen"] for e in log]),  # -1 = gbest
            reachable=np.stack([e["reachable"] for e in log]),
            ik_filter=np.array(ikf.IK_FILTER),
            move_successes=np.array(move_successes if move_successes is not None else [], dtype=bool),
            target=self.target_params.detach().cpu().numpy(),
            camera_bounds=self.camera_bounds.detach().cpu().numpy(),
            params=np.array([self.w, self.c1, self.c2, self.bc, self.n_particles, self.recall, self.seed]),
            param_names=np.array(["w", "c1", "c2", "bc", "n_particles", "memory", "seed"]),
        )

    def visualize(self):
        pass
