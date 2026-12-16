# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""SoLO mid-level training task: reach a single lookahead goal through the frozen PULSE prior."""

import math
import pathlib

import numpy as np
import torch

from phc.env.tasks.humanoid_latent_task import HumanoidLatentTask
from phc.utils import torch_utils

GOAL_OBS_DIM = 4  # x, y offset of the goal in the root frame, its distance and its heading
CLOCK_OBS_DIM = 3  # a constant pair (0, 1) and the fraction of the episode budget that is left
LIBRARY_SKIP_FIRST = 2  # frames dropped at the start of every library episode
LIBRARY_SKIP_LAST = 1  # frames dropped at the end of every library episode
LIBRARY_FPS = 30.0
ACCEL_CELL_SPEED_WIDTH = 1.0  # m/s, speed bin width of the speed-and-acceleration balanced sampler
ACCEL_CELL_THRESHOLD = 0.5  # m/s^2, |acceleration| below this counts as steady


def goal_features(offset_xy):
    """4-D goal vector of root-frame offsets (m, 2): x, y, distance, heading."""
    dx, dy = offset_xy[:, 0], offset_xy[:, 1]
    distance = torch.sqrt(dx * dx + dy * dy + 1e-12)
    heading = torch.atan2(dy, dx)
    return torch.stack([dx, dy, distance, heading], dim=-1)


def rotate_about_z(angle, quat, vel, ang_vel):
    """Rotate root orientations (xyzw) and the planar parts of root velocities by `angle` about the z axis."""
    sin_h, cos_h = torch.sin(angle * 0.5), torch.cos(angle * 0.5)
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    quat = torch.stack(
        [cos_h * x - sin_h * y, cos_h * y + sin_h * x, cos_h * z + sin_h * w, cos_h * w - sin_h * z], dim=-1
    )
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    for v in (vel, ang_vel):
        vx, vy = v[:, 0].clone(), v[:, 1].clone()
        v[:, 0] = cos_a * vx - sin_a * vy
        v[:, 1] = sin_a * vx + cos_a * vy
    return quat, vel, ang_vel


class HumanoidGoalReach(HumanoidLatentTask):
    """Reach a goal placed at a random distance and heading around the humanoid (Sec. 3).

    Observation: proprioception, the 4-D goal vector and three clock entries (a constant pair and the fraction
    of the episode budget that is left). Reward: sparse, paid on arrival within the distance-graded threshold.
    Episodes start from frames of the reference-state library,
    drawn with the speed-balanced sampler and a random yaw, and end on arrival, on a fall, at the episode budget
    and, with `terminate_on_distance_increase`, as soon as the goal distance exceeds its minimum so far.
    """

    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        super().__init__(
            cfg=cfg,
            sim_params=sim_params,
            physics_engine=physics_engine,
            device_type=device_type,
            device_id=device_id,
            headless=headless,
        )
        env_cfg = cfg["env"]
        self._goal_distance_min, self._goal_distance_max = (float(x) for x in env_cfg["goal_distance_range"])
        self._goal_heading_max = float(env_cfg["goal_heading_max"])
        self._reward_type = str(env_cfg["reward"])
        if self._reward_type == "sparse":
            self._reach_reward = float(env_cfg["reach_reward"])
        self._threshold_base = float(env_cfg["arrival_threshold"])
        self._graded_threshold = bool(env_cfg["graded_threshold"])
        if self._graded_threshold:
            self._threshold_lo = float(env_cfg["graded_threshold_min"])
            self._graded_r_lo, self._graded_r_hi = (float(x) for x in env_cfg["graded_threshold_distances"])
        self._terminate_on_reach = bool(env_cfg["terminate_on_reach"])
        self._terminate_on_distance_increase = bool(env_cfg["terminate_on_distance_increase"])
        if self._terminate_on_distance_increase:
            self._distance_increase_tolerance = float(env_cfg["distance_increase_tolerance"])
            self._distance_increase_grace_steps = int(env_cfg["distance_increase_grace_steps"])
        self._random_spawn_yaw = bool(env_cfg["random_spawn_yaw"])

        self._goal_xy = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.float32)
        self._reached = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._arrival_threshold = torch.full((self.num_envs,), self._threshold_base, device=self.device)
        self._goal_distance = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self._closest_distance = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # kept so the random stream matches the released results
        for shape in ((64, self.get_obs_size()), (64,), (3, 64), (3,)):
            torch.empty(shape).uniform_()
        self._skip_random_draws(self.num_envs)

        self._load_library(str(env_cfg["library_dir"]))
        self._library_cells = None  # None: every frame is equally likely
        sampling = str(env_cfg["library_sampling"])
        if sampling == "speed_balanced":
            self._library_cells = self._speed_bins(
                float(env_cfg["library_speed_bin_width"]), float(env_cfg["library_speed_max"])
            )
        elif sampling == "speed_accel_balanced":
            self._library_cells = self._speed_accel_cells(float(env_cfg["library_speed_max"]))

    def get_task_obs_size(self):
        """Size of the goal vector plus the clock entries."""
        return GOAL_OBS_DIM + CLOCK_OBS_DIM

    def _skip_random_draws(self, n):
        """Draw and discard one set of random numbers for n environments."""
        # kept so the random stream matches the released results
        torch.rand(n, 1, device=self.device)
        if n < 3:
            torch.randint(0, 3, (n,), device=self.device)
        else:
            torch.randperm(n, device=self.device)

    # ---- reference-state library -----------------------------------------------------------------------------

    def _load_library(self, library_dir):
        """Load the reference-state library: every frame of every recorded episode is one reset state."""
        files = sorted(pathlib.Path(library_dir).glob("*.npz"))
        keys = ("root_pos", "root_quat", "root_vel", "root_ang_vel", "dof_pos", "dof_vel")
        frames = {k: [] for k in keys}
        accel = []
        for f in files:
            episode = np.load(f, allow_pickle=True)
            lo, hi = LIBRARY_SKIP_FIRST, int(episode["ep_len"]) - LIBRARY_SKIP_LAST
            for k in keys:
                frames[k].append(episode[k][lo:hi].astype(np.float32))
            speed = np.linalg.norm(frames["root_vel"][-1][:, :2], axis=-1)
            accel.append(
                (np.gradient(speed) * LIBRARY_FPS).astype(np.float32) if len(speed) > 2 else np.zeros_like(speed)
            )
        self._lib_accel = torch.tensor(np.concatenate(accel, axis=0), device=self.device)
        self._lib_root_pos = torch.tensor(np.concatenate(frames["root_pos"], axis=0), device=self.device)
        self._lib_root_quat = torch.tensor(np.concatenate(frames["root_quat"], axis=0), device=self.device)
        self._lib_root_vel = torch.tensor(np.concatenate(frames["root_vel"], axis=0), device=self.device)
        self._lib_root_ang_vel = torch.tensor(np.concatenate(frames["root_ang_vel"], axis=0), device=self.device)
        self._lib_dof_pos = torch.tensor(np.concatenate(frames["dof_pos"], axis=0), device=self.device)
        self._lib_dof_vel = torch.tensor(np.concatenate(frames["dof_vel"], axis=0), device=self.device)
        self._lib_size = self._lib_root_pos.shape[0]
        print(f"[library] {len(files)} episodes, {self._lib_size} frames from {library_dir}")

    def _speed_bins(self, bin_width, speed_max):
        """Frame indices of the library stratified by planar root speed (the speed-balanced sampler)."""
        speeds = torch.norm(self._lib_root_vel[:, :2], dim=-1)
        n_bins = max(1, int(round(speed_max / bin_width)))
        bin_ids = torch.clamp((speeds / bin_width).long(), 0, n_bins - 1)
        bins = [torch.where(bin_ids == b)[0] for b in range(n_bins)]
        bins = [b for b in bins if len(b) > 0]
        print(
            f"[library] speed-balanced sampling over {len(bins)} bins of {bin_width:.2f} m/s: {[len(b) for b in bins]}"
        )
        return bins

    def _speed_accel_cells(self, speed_max):
        """Frame indices stratified by speed and by decelerating / steady / accelerating."""
        speeds = torch.norm(self._lib_root_vel[:, :2], dim=-1)
        n_bins = max(1, int(round(speed_max / ACCEL_CELL_SPEED_WIDTH)))
        speed_bin = torch.clamp((speeds / ACCEL_CELL_SPEED_WIDTH).long(), 0, n_bins - 1)
        accel_class = torch.ones_like(speed_bin)
        accel_class = torch.where(self._lib_accel < -ACCEL_CELL_THRESHOLD, torch.zeros_like(accel_class), accel_class)
        accel_class = torch.where(self._lib_accel > ACCEL_CELL_THRESHOLD, torch.full_like(accel_class, 2), accel_class)
        cells = [torch.where((speed_bin == s) & (accel_class == a))[0] for s in range(n_bins) for a in range(3)]
        cells = [c for c in cells if len(c) > 0]
        print(f"[library] speed-and-acceleration balanced sampling over {len(cells)} cells: {[len(c) for c in cells]}")
        return cells

    def _sample_library_frames(self, n):
        """Indices of n library frames: a uniformly drawn cell, then a uniformly drawn frame of that cell."""
        if self._library_cells is None:
            return torch.randint(0, self._lib_size, (n,), device=self.device)
        cell = torch.randint(0, len(self._library_cells), (n,), device=self.device)
        idx = torch.zeros(n, device=self.device, dtype=torch.long)
        for i in range(n):
            frames = self._library_cells[int(cell[i].item())]
            idx[i] = frames[int(torch.randint(0, len(frames), (1,)).item())]
        return idx

    def _library_state(self, n):
        """n reset states from the library, at the origin and, with `random_spawn_yaw`, rotated by a random yaw."""
        idx = self._sample_library_frames(n)
        root_pos = self._lib_root_pos[idx].clone()
        root_pos[:, 0:2] = 0.0
        root_rot = self._lib_root_quat[idx].clone()
        root_vel = self._lib_root_vel[idx].clone()
        root_ang_vel = self._lib_root_ang_vel[idx].clone()
        if self._random_spawn_yaw:
            yaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.pi
            root_rot, root_vel, root_ang_vel = rotate_about_z(yaw, root_rot, root_vel, root_ang_vel)
        return (
            root_pos,
            root_rot,
            root_vel,
            root_ang_vel,
            self._lib_dof_pos[idx].clone(),
            self._lib_dof_vel[idx].clone(),
        )

    def _reset_ref_state_init(self, env_ids):
        """Reference-state initialization from the library."""
        n = len(env_ids)
        root_pos, root_rot, root_vel, root_ang_vel, dof_pos, dof_vel = self._library_state(n)
        # The rigid-body states, which enter the first observation, come from a reference-motion frame of the prior.
        motion_ids, motion_times, _, _, _, _, _, _, rb_pos, rb_rot, body_vel, body_ang_vel = self._sample_ref_state(
            env_ids
        )
        self._set_env_state(
            env_ids=env_ids,
            root_pos_list=[root_pos],
            root_rot_list=[root_rot],
            dof_pos_list=[dof_pos],
            root_vel_list=[root_vel],
            root_ang_vel_list=[root_ang_vel],
            dof_vel_list=[dof_vel],
            rigid_body_pos_list=[rb_pos],
            rigid_body_rot_list=[rb_rot],
            rigid_body_vel_list=[body_vel],
            rigid_body_ang_vel_list=[body_ang_vel],
        )
        self._reset_ref_env_ids = env_ids
        self._reset_ref_motion_ids = motion_ids
        self._reset_ref_motion_times = motion_times
        self._motion_start_times[env_ids] = motion_times
        self._sampled_motion_ids[env_ids] = motion_ids

    # ---- goal, observation, reward, termination --------------------------------------------------------------

    def _root_xy(self, env_ids=None):
        """Planar root positions (a view of the simulation state)."""
        root_states = self._humanoid_root_states_list[0]
        if env_ids is None:
            return root_states[:, 0:2]
        return root_states[env_ids, 0:2]

    def _heading_quat_inv(self, env_ids):
        """Rotations from the world frame to the heading frame of each root."""
        return torch_utils.calc_heading_quat_inv(self._humanoid_root_states_list[0][env_ids, 3:7])

    def _in_root_frame(self, env_ids, points_xy):
        """Offsets of world points (n, k, 2) from the root of their environment, in its heading frame (n * k, 2)."""
        n, k = points_xy.shape[0], points_xy.shape[1]
        offset = torch.zeros(n, k, 3, device=self.device, dtype=torch.float32)
        offset[..., 0:2] = points_xy - self._root_xy(env_ids).unsqueeze(1)
        heading_inv = self._heading_quat_inv(env_ids).unsqueeze(1).expand(-1, k, -1).reshape(n * k, 4)
        return torch_utils.my_quat_rotate(heading_inv, offset.reshape(n * k, 3))[:, 0:2]

    def _clock_obs(self, env_ids):
        """Constant pair (0, 1) and the fraction of the episode budget that is left, shape (n, 3)."""
        n = env_ids.shape[0]
        budget = float(self.max_episode_length)
        time_left = ((budget - self.progress_buf[env_ids].float()) / budget).clamp(min=0.0, max=1.0)
        return torch.stack([torch.zeros(n, device=self.device), torch.ones(n, device=self.device), time_left], dim=-1)

    def _compute_task_obs(self, env_ids=None):
        """4-D goal vector followed by the clock entries."""
        goal = goal_features(self._in_root_frame(env_ids, self._goal_xy[env_ids].unsqueeze(1)))
        return [torch.cat([goal, self._clock_obs(env_ids)], dim=-1)]

    def _reset_task(self, env_ids):
        """Place a new goal at a random distance and heading and set its arrival threshold."""
        n = len(env_ids)
        if n == 0:
            return
        self._skip_random_draws(n)
        root_xy = self._root_xy(env_ids).clone()
        distance = torch.empty(n, device=self.device, dtype=torch.float32).uniform_(
            self._goal_distance_min, self._goal_distance_max
        )
        heading_max = max(self._goal_heading_max, 0.0)
        heading = torch.empty(n, device=self.device, dtype=torch.float32).uniform_(-heading_max, heading_max)
        offset = torch.zeros(n, 3, device=self.device, dtype=torch.float32)
        offset[:, 0:2] = torch.stack([distance * torch.cos(heading), distance * torch.sin(heading)], dim=-1)
        heading_inv = self._heading_quat_inv(env_ids)
        heading_quat = torch.cat([-heading_inv[:, 0:3], heading_inv[:, 3:4]], dim=-1)
        self._goal_xy[env_ids] = root_xy + torch_utils.my_quat_rotate(heading_quat, offset)[:, 0:2]
        if self._graded_threshold:
            # delta(r) = delta_lo + (delta_base - delta_lo) clip((r - r_lo) / (r_hi - r_lo), 0, 1)
            base, lo = self._threshold_base, self._threshold_lo
            frac = torch.clamp(
                (distance - self._graded_r_lo) / max(self._graded_r_hi - self._graded_r_lo, 1e-06), 0.0, 1.0
            )
            self._arrival_threshold[env_ids] = torch.clamp(lo + (base - lo) * frac, min(lo, base), base)
        self._reached[env_ids] = False
        start_distance = torch.sqrt(
            ((self._goal_xy[env_ids] - root_xy) * (self._goal_xy[env_ids] - root_xy)).sum(dim=-1) + 1e-12
        )
        self._closest_distance[env_ids] = start_distance
        self._goal_distance[env_ids] = start_distance

    def _compute_reward(self, actions):
        """Sparse reward R on arrival within the threshold."""
        offset = self._goal_xy - self._root_xy()
        distance = torch.sqrt((offset * offset).sum(dim=-1) + 1e-12)
        self._goal_distance[:] = distance
        self._reached[:] = distance < self._arrival_threshold
        self.rew_buf[:] = self._reached.float() * self._reach_reward

    def _compute_reset(self):
        """Add the arrival and distance-increase terminations to those of the base task."""
        super()._compute_reset()
        if self._terminate_on_reach:
            self.reset_buf[:] = torch.maximum(self.reset_buf, self._reached.to(self.reset_buf.dtype))
        if self._terminate_on_distance_increase:
            in_grace = self.progress_buf <= self._distance_increase_grace_steps
            increased = self._goal_distance > self._closest_distance + self._distance_increase_tolerance
            self.reset_buf[:] = torch.maximum(self.reset_buf, (increased & ~in_grace).to(self.reset_buf.dtype))
        self._closest_distance[:] = torch.minimum(self._closest_distance, self._goal_distance)
