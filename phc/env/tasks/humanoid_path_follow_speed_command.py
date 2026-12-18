# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""High level of the PULSE pipeline baseline: pure pursuit over the speed-command low level (evaluation)."""

import math

import torch

from phc.env.tasks.humanoid_path_follow import HumanoidPathFollow, pure_pursuit_turn_rate, yaw_of
from phc.env.tasks.humanoid_speed_command import COMMAND_OBS_DIM, speed_command_obs


class HumanoidPathFollowSpeedCommand(HumanoidPathFollow):
    """Converts the lookahead goal of `HumanoidPathFollow` into the (v, omega) command of `HumanoidSpeedCommand`.

    omega is the pure-pursuit turn rate towards the goal; v is the planned speed in timed tracking, the
    commanded speed in the drive demo and `cruise_speed` otherwise.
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
        self._cruise_speed = float(env_cfg["cruise_speed"])
        self._steer_gain = float(env_cfg["pure_pursuit_gain"])
        self._steer_max_rate = float(env_cfg["pure_pursuit_max_turn_rate"])
        self._steer_deadband = math.radians(float(env_cfg["pure_pursuit_deadband_deg"]))
        self._speed_cmd = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self._turn_rate_cmd = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

    def get_task_obs_size(self):
        """Size of the command observation."""
        return COMMAND_OBS_DIM

    def _compute_task_obs(self, env_ids=None):
        """Observation of the current command."""
        return [speed_command_obs(self._speed_cmd[env_ids], self._turn_rate_cmd[env_ids])]

    def _update_goal(self, env_ids):
        """Set the lookahead goal, then the (v, omega) command that steers towards it."""
        super()._update_goal(env_ids)
        env_ids = env_ids[~self._path_complete[env_ids]]
        if env_ids.numel() == 0:
            return
        root = self._humanoid_root_states_list[0]
        to_goal = self._goal_xy[env_ids] - root[env_ids, 0:2]
        heading_error = torch.atan2(to_goal[:, 1], to_goal[:, 0]) - yaw_of(root[env_ids, 3:7])
        heading_error = torch.atan2(torch.sin(heading_error), torch.cos(heading_error))
        if self._timed_tracking:
            speed = self._planned_speed[env_ids].clone()
        elif self._drive is not None:
            speed = self._drive_command(env_ids)[1]
        else:
            speed = torch.full((env_ids.shape[0],), self._cruise_speed, device=self.device, dtype=torch.float32)
        self._speed_cmd[env_ids] = speed
        self._turn_rate_cmd[env_ids] = pure_pursuit_turn_rate(
            heading_error, self._steer_gain, self._steer_max_rate, self._steer_deadband
        )
