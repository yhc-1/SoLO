# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Window baseline, trained with the budget and initialization of the SoLO mid-level policy."""

import torch

from phc.env.tasks.humanoid_goal_reach import CLOCK_OBS_DIM, HumanoidGoalReach
from phc.env.util.traj_generator import TrajGenerator


class HumanoidTrajWindow(HumanoidGoalReach):
    """PACER-style baseline that follows a random timed trajectory (Sec. 4.1).

    Every episode draws a trajectory with random speed and turns that starts at the humanoid.

    Observation: proprioception, the next `num_waypoints` trajectory points, `waypoint_dt` apart, as root-frame
    x, y, and the clock entries. Reward: dense exp(-k d^2) on the distance d to the time-indexed trajectory
    point; the episode also ends when d exceeds `tracking_fail_distance`.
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
        self._speed_min, self._speed_max = (float(x) for x in env_cfg["speed_range"])
        self._tracking_reward_scale = float(env_cfg["tracking_reward_scale"])
        self._tracking_fail_distance = float(env_cfg["tracking_fail_distance"])
        self._all_env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._traj_gen = TrajGenerator(
            self.num_envs,
            self.max_episode_length * self.dt,
            int(env_cfg["traj_num_verts"]),
            self.device,
            float(env_cfg["traj_turn_rate_max"]),
            self._speed_min,
            self._speed_max,
            float(env_cfg["traj_accel_max"]),
            float(env_cfg["traj_sharp_turn_prob"]),
        )
        self._traj_gen.reset(self._all_env_ids, self._humanoid_root_states_list[0][:, 0:3])

    def get_task_obs_size(self):
        """Size of the waypoint window plus the clock entries."""
        return 2 * self._num_waypoints + CLOCK_OBS_DIM

    def _waypoints(self, env_ids):
        """The next `num_waypoints` trajectory points of each environment, shape (n, num_waypoints, 3)."""
        t_now = self.progress_buf[env_ids] * self.dt
        offsets = torch.arange(self._num_waypoints, device=self.device, dtype=torch.float32) * self._waypoint_dt
        times = t_now.unsqueeze(-1) + offsets.unsqueeze(0)
        env_ids_tiled = torch.broadcast_to(env_ids.unsqueeze(-1), times.shape)
        points = self._traj_gen.calc_pos(env_ids_tiled.flatten(), times.flatten())
        return points.view(env_ids.shape[0], self._num_waypoints, 3)

    def _compute_task_obs(self, env_ids=None):
        """The waypoint window followed by the clock entries."""
        n = env_ids.shape[0]
        offsets = self._in_root_frame(env_ids, self._waypoints(env_ids)[..., 0:2])
        return [torch.cat([offsets.reshape(n, 2 * self._num_waypoints), self._clock_obs(env_ids)], dim=-1)]

    def _compute_reward(self, actions):
        """Dense reward on the distance to the time-indexed trajectory point."""
        target = self._traj_gen.calc_pos(self._all_env_ids, (self.progress_buf * self.dt).float())
        offset = target[..., 0:2] - self._root_xy()
        self.rew_buf[:] = torch.exp(-self._tracking_reward_scale * (offset * offset).sum(dim=-1))

    def _compute_reset(self):
        """Terminations of the goal-reach task plus the loss of the trajectory point."""
        target = self._traj_gen.calc_pos(self._all_env_ids, (self.progress_buf * self.dt).float())
        offset = target[..., 0:2] - self._root_xy()
        lost = (offset * offset).sum(dim=-1) > self._tracking_fail_distance * self._tracking_fail_distance
        super()._compute_reset()
        self._terminate_buf[:] = torch.where(lost, torch.ones_like(self._terminate_buf), self._terminate_buf)
        self.reset_buf[:] = torch.where(lost, torch.ones_like(self.reset_buf), self.reset_buf)

    def _reset_task(self, env_ids):
        """Draw the trajectory of the next episode."""
        super()._reset_task(env_ids)
        self._traj_gen.reset(env_ids, self._humanoid_root_states_list[0][env_ids, 0:3])
