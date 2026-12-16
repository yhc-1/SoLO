# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Speed / turn-rate command task: the low level of the PULSE pipeline baseline."""

import numpy as np
import torch
from isaacgym.torch_utils import quat_from_angle_axis, torch_rand_float

from phc.env.tasks.humanoid_latent_task import HumanoidLatentTask
from phc.utils import torch_utils

COMMAND_OBS_DIM = 6
NUM_TURN_DIRECTIONS = 3  # straight, left, right


def speed_command_obs(speed, turn_rate):
    """Observation of a (v, omega) command.

    Returns [v, one-hot turn direction (straight, left, right), left turn rate, right turn rate], shape (n, 6).
    """
    direction = torch.where(
        turn_rate > 0,
        torch.ones_like(turn_rate, dtype=torch.long),
        torch.where(
            turn_rate < 0,
            torch.full_like(turn_rate, 2, dtype=torch.long),
            torch.zeros_like(turn_rate, dtype=torch.long),
        ),
    )
    one_hot = torch.nn.functional.one_hot(direction, num_classes=NUM_TURN_DIRECTIONS).to(torch.float32)
    left = torch.clamp(turn_rate, min=0.0).unsqueeze(-1)
    right = torch.clamp(-turn_rate, min=0.0).unsqueeze(-1)
    return torch.cat([speed.unsqueeze(-1), one_hot, left, right], dim=-1)


def speed_command_reward(root_state, speed, turn_rate, sigma_speed, sigma_turn_rate):
    """Dense Gaussian reward on the forward-speed error plus one on the yaw-rate error, each in [0, 1]."""
    heading_rot_inv = torch_utils.calc_heading_quat_inv(root_state[:, 3:7])
    forward_speed = torch_utils.my_quat_rotate(heading_rot_inv, root_state[:, 7:10])[:, 0]
    yaw_rate = root_state[:, 12]
    reward = torch.exp(-0.5 * ((speed - forward_speed) / sigma_speed).pow(2)) + torch.exp(
        -0.5 * ((turn_rate - yaw_rate) / sigma_turn_rate).pow(2)
    )
    reward = torch.where(torch.isfinite(reward), reward, torch.zeros_like(reward))
    return torch.clamp(reward, min=0.0, max=10.0)


class HumanoidSpeedCommand(HumanoidLatentTask):
    """Low-level policy of the PULSE pipeline: track a commanded forward speed v and turn rate omega.

    Every episode draws one command: v uniform in `speed_range` (rounded to 0.1 m/s) and a turn direction
    (straight, left, right, balanced over the environments being reset) with a turn-rate magnitude uniform in
    `turn_rate_range_deg`. The humanoid starts at the origin facing +x in the pose of a random reference-motion
    frame, with a random planar root velocity.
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
        self._speed_min, self._speed_max = (float(x) for x in env_cfg["speed_range"])
        self._turn_rate_min_deg, self._turn_rate_max_deg = (float(x) for x in env_cfg["turn_rate_range_deg"])
        self._sigma_speed = env_cfg["reward_sigma_speed"]
        self._sigma_turn_rate = env_cfg["reward_sigma_turn_rate"]
        self._init_speed_max = env_cfg["init_speed_max"]
        self._speed_cmd = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self._turn_rate_cmd = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self._turn_rate_mag = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        # kept so the random stream matches the released results
        self._sample_command(torch.arange(self.num_envs, device=self.device))

    def get_task_obs_size(self):
        """Size of the command observation."""
        return COMMAND_OBS_DIM

    def _balanced_turn_directions(self, n):
        """n turn directions (0 straight, 1 left, 2 right) in equal shares, randomly permuted."""
        if n < NUM_TURN_DIRECTIONS:
            return torch.randint(0, NUM_TURN_DIRECTIONS, (n,), device=self.device, dtype=torch.long)
        share, rest = divmod(n, NUM_TURN_DIRECTIONS)
        directions = torch.cat(
            [
                torch.full((share + (1 if d < rest else 0),), d, device=self.device, dtype=torch.long)
                for d in range(NUM_TURN_DIRECTIONS)
            ],
            dim=0,
        )
        return directions[torch.randperm(n, device=self.device)]

    def _sample_command(self, env_ids):
        """Draw the speed and the turn direction of a new command; the turn-rate magnitude is `_turn_rate_mag`."""
        n = env_ids.shape[0]
        speed = torch_rand_float(self._speed_min, self._speed_max, (n, 1), device=self.device).squeeze(-1)
        speed = torch.clamp(torch.round(speed * 10.0) / 10.0, min=self._speed_min, max=self._speed_max)
        direction = self._balanced_turn_directions(n)
        magnitude = self._turn_rate_mag[env_ids]
        turn_rate = torch.where(
            direction == 1,
            magnitude,
            torch.where(direction == 2, -magnitude, torch.zeros(n, device=self.device, dtype=torch.float32)),
        )
        self._speed_cmd[env_ids] = speed
        self._turn_rate_cmd[env_ids] = turn_rate

    def _reset_task(self, env_ids):
        """Draw the command of the next episode."""
        n = len(env_ids)
        if n == 0:
            return
        magnitude_deg = torch.empty(n, device=self.device, dtype=torch.float32).uniform_(
            self._turn_rate_min_deg, self._turn_rate_max_deg
        )
        self._turn_rate_mag[env_ids] = magnitude_deg * float(np.pi / 180.0)
        self._sample_command(env_ids)

    def _reset_ref_state_init(self, env_ids):
        """Start at the origin facing +x, in a reference-motion pose with a random planar root velocity."""
        n = len(env_ids)
        (
            motion_ids,
            motion_times,
            root_pos,
            _,
            dof_pos,
            root_vel,
            root_ang_vel,
            dof_vel,
            rb_pos,
            rb_rot,
            body_vel,
            body_ang_vel,
        ) = self._sample_ref_state(env_ids)
        root_pos[:, 0:2] = 0.0
        yaw = torch.zeros(n, device=self.device, dtype=torch.float32)
        z_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32)
        root_rot = quat_from_angle_axis(yaw, z_axis)
        root_vel[:, 0:2] = torch_rand_float(-self._init_speed_max, self._init_speed_max, (n, 2), device=self.device)
        root_vel[:, 2] = 0.0
        self._set_env_state(
            env_ids=env_ids,
            root_pos_list=[root_pos],
            root_rot_list=[root_rot],
            dof_pos_list=[dof_pos],
            root_vel_list=[root_vel],
            root_ang_vel_list=[torch.zeros_like(root_ang_vel)],
            dof_vel_list=[torch.zeros_like(dof_vel)],
            rigid_body_pos_list=[rb_pos],
            rigid_body_rot_list=[rb_rot],
            rigid_body_vel_list=[torch.zeros_like(body_vel)],
            rigid_body_ang_vel_list=[torch.zeros_like(body_ang_vel)],
        )
        self._reset_ref_env_ids = env_ids
        self._reset_ref_motion_ids = motion_ids
        self._reset_ref_motion_times = motion_times
        self._motion_start_times[env_ids] = motion_times
        self._sampled_motion_ids[env_ids] = motion_ids

    def _compute_task_obs(self, env_ids=None):
        """Observation of the current command."""
        return [speed_command_obs(self._speed_cmd[env_ids], self._turn_rate_cmd[env_ids])]

    def _compute_reward(self, actions):
        """Dense Gaussian reward on the speed and yaw-rate errors."""
        self.rew_buf[:] = speed_command_reward(
            self._humanoid_root_states_list[0],
            self._speed_cmd,
            self._turn_rate_cmd,
            self._sigma_speed,
            self._sigma_turn_rate,
        )
