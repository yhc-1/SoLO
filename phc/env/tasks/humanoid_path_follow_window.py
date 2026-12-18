# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Path following and timed tracking through the waypoint-window interface (evaluation)."""

import torch

from phc.env.tasks.humanoid_goal_reach import CLOCK_OBS_DIM
from phc.env.tasks.humanoid_path_follow import HumanoidPathFollow


class HumanoidPathFollowWindow(HumanoidPathFollow):
    """Feeds the plan of `HumanoidPathFollow` to the baseline trained by `HumanoidTrajWindow`.

    The window holds `num_waypoints` path points spaced by the commanded speed times `waypoint_dt`, ahead of the
    reference point of the schedule (path following) or of the projection of the root (timed tracking). The
    commanded speed is the planned speed in timed tracking and `reference_speed` otherwise. In the drive demo
    the waypoints lie on the straight line from the root in the commanded direction, the first one at the root.
    """

    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        env_cfg = cfg["env"]
        self._num_waypoints = int(env_cfg["num_waypoints"])
        self._waypoint_dt = float(env_cfg["waypoint_dt"])
        super().__init__(
            cfg=cfg,
            sim_params=sim_params,
            physics_engine=physics_engine,
            device_type=device_type,
            device_id=device_id,
            headless=headless,
        )

    def get_task_obs_size(self):
        """Size of the waypoint window plus the clock entries."""
        return 2 * self._num_waypoints + CLOCK_OBS_DIM

    def _commanded_speed(self, env_ids):
        """Planned speed in timed tracking, the speed of the drive in the demo, the reference speed otherwise."""
        if self._timed_tracking:
            return self._planned_speed[env_ids]
        if self._drive is not None:
            return self._drive_command(env_ids)[1]
        return torch.full((env_ids.shape[0],), self._reference_speed, device=self.device)

    def _compute_task_obs(self, env_ids=None):
        """The waypoint window followed by the clock entries."""
        n = env_ids.shape[0]
        speed = self._commanded_speed(env_ids)
        if self._timed_tracking:
            s_start = self._arc[env_ids]
        else:
            s_start = self.progress_buf[env_ids].float() * self.dt * self._reference_speed
        ahead = torch.arange(1, 1 + self._num_waypoints, device=self.device, dtype=torch.float32)
        s_window = s_start.unsqueeze(-1) + ahead.unsqueeze(0) * (speed * self._waypoint_dt).unsqueeze(-1)
        s_window = s_window.clamp(min=0.0, max=self._path_length)
        waypoints = self._path_at(s_window.reshape(-1)).view(n, self._num_waypoints, 2)
        if self._drive is not None:
            heading = self._drive_command(env_ids)[0]
            direction = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1).unsqueeze(1)
            reach = (ahead.unsqueeze(0) - 1.0) * (speed * self._waypoint_dt).unsqueeze(-1)
            waypoints = self._root_xy(env_ids).unsqueeze(1) + reach.unsqueeze(-1) * direction
        offsets = self._in_root_frame(env_ids, waypoints)
        return [torch.cat([offsets.reshape(n, 2 * self._num_waypoints), self._clock_obs(env_ids)], dim=-1)]
