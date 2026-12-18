# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""High-level planners that drive a trained mid-level policy along a path (evaluation)."""

import math
import os

import numpy as np
import torch

from phc.env.tasks.drive import REST_SPEED, load_drive
from phc.env.tasks.humanoid_goal_reach import HumanoidGoalReach, rotate_about_z
from phc.env.tasks.mppi_planner import MIN_LOOKAHEAD, MPPISpeedPlanner
from phc.utils import torch_utils

PROJECTION_BACK = 1.0  # m, the projection onto the path searches this far behind the last projection
PROJECTION_AHEAD = 3.0  # m, and this far ahead of it
PATH_END_TOLERANCE = 0.5  # m, the path is complete once the projection is this close to its end
STRAIGHT_VERTICES_PER_M = 50  # vertex density of the synthetic straight path
STRAIGHT_NOMINAL_SPEED = 4.0  # m/s, speed profile assigned to the synthetic straight path
FOOT_BODY_IDS = [3, 4, 7, 8]  # L_Ankle, L_Toe, R_Ankle, R_Toe


def yaw_of(quat):
    """Yaw angle of quaternions (..., 4) in xyzw order."""
    siny_cosp = 2.0 * (quat[..., 3] * quat[..., 2] + quat[..., 0] * quat[..., 1])
    cosy_cosp = 1.0 - 2.0 * (quat[..., 1] * quat[..., 1] + quat[..., 2] * quat[..., 2])
    return torch.atan2(siny_cosp, cosy_cosp)


def pure_pursuit_turn_rate(heading_error, gain, max_rate, deadband):
    """Turn rate of the pure-pursuit steering law: proportional, saturated, zero inside the deadband."""
    turn_rate = torch.clamp(gain * heading_error, min=-max_rate, max=max_rate)
    return torch.where(heading_error.abs() < deadband, torch.zeros_like(turn_rate), turn_rate)


class HumanoidPathFollow(HumanoidGoalReach):
    """Drives the single-goal policy along a path by moving its lookahead goal (Sec. 3, "High-Level Planners").

    The path is a course or trajectory file (`course_file`, vertices `ref_xy`, moved to start at the origin) or,
    without one, a straight line of `straight_length` metres. After every control step the goal of the next
    step is set in one of three ways:

    * fixed lookahead (default): the root is projected onto the path and the goal is placed d_s ahead of the
      projection, d_s = clip(v_ref(s) * lookahead_horizon_steps * dt, lookahead_min, lookahead_max);
    * `time_indexed`: the goal is the reference point that advances along the path at `reference_speed`;
    * `timed_tracking`: vertex j of the path is due at control step j. An MPPI planner chooses the speed, capped
      by `speed_cap` and the optional per-arc `speed_cap_file`, and the goal is placed at the lookahead that
      conveys this speed.

    With `stanley_gain` > 0 the first two shift the goal against the cross-track error. The episode ends when
    the path is complete, on a fall or at the episode budget. The humanoid starts at the path start in a
    library state rotated to the initial path direction. With `record_dir` every episode is saved as an .npz
    file.

    With `drive_file` there is no path: the goal is placed in a commanded direction at the lookahead that
    conveys a commanded speed (the drive demo, phc/env/tasks/drive.py).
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
        self._lookahead_min = float(env_cfg["lookahead_min"])
        self._lookahead_max = float(env_cfg["lookahead_max"])
        self._lookahead_horizon_steps = int(env_cfg["lookahead_horizon_steps"])
        self._stanley_gain = float(env_cfg["stanley_gain"])
        self._time_indexed = bool(env_cfg["time_indexed"])
        self._reference_speed = float(env_cfg["reference_speed"])
        self._timed_tracking = bool(env_cfg["timed_tracking"])

        self._load_path(str(env_cfg["course_file"] or ""), float(env_cfg["straight_length"]))
        self._arc = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)  # projection of the root
        self._arc_max = torch.zeros(self.num_envs, device=self.device)  # furthest projection of the episode
        self._path_complete = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._align_library_to_path()

        self._planned_speed = None
        self._speed_cap_s = None
        self._speed_cap_v = None
        self._calibration = tuple(float(a) for a in env_cfg["speed_calibration"])
        if self._timed_tracking:
            self._planned_speed = torch.full((self.num_envs,), float(env_cfg["speed_min"]), device=self.device)
            speed_cap = None
            if env_cfg["speed_cap_file"]:
                cap = np.load(str(env_cfg["speed_cap_file"]))
                self._speed_cap_s = torch.tensor(np.asarray(cap["s"], np.float32), device=self.device)
                self._speed_cap_v = torch.tensor(np.asarray(cap["v"], np.float32), device=self.device)
                speed_cap = (
                    self._speed_cap_s.cpu().numpy().astype(np.float64),
                    self._speed_cap_v.cpu().numpy().astype(np.float64),
                )
            self._planner = MPPISpeedPlanner(
                self._path_s.cpu().numpy().astype(np.float64),
                self._path_xy.cpu().numpy().astype(np.float64),
                dt=float(self.dt),
                v_min=float(env_cfg["speed_min"]),
                v_max=float(env_cfg["speed_cap"]),
                calibration=self._calibration,
                speed_cap=speed_cap,
                seed=int(env_cfg["mppi_seed"]),
            )

        self._drive = None
        if env_cfg["drive_file"]:
            self._drive = load_drive(str(env_cfg["drive_file"]), self.device, self.gym, self.viewer)
            self._drive_last = (0.0, 0.0)  # command in force during the last control step
            self._planned_speed = torch.zeros(self.num_envs, device=self.device)
            # restarts are drawn from the library states at rest
            self._library_cells = [torch.where(torch.norm(self._lib_root_vel[:, :2], dim=-1) < REST_SPEED)[0]]

        self._record_dir = str(env_cfg["record_dir"] or "")
        self._record_label = str(env_cfg["record_label"])
        self._record_count = 0
        if self._record_dir:
            os.makedirs(self._record_dir, exist_ok=True)
            self._record_steps = [[] for _ in range(self.num_envs)]
            self._record_action = None

    # ---- path ------------------------------------------------------------------------------------------------

    def _load_path(self, course_file, straight_length):
        """Build the path polyline with its arc length, curvature and reference speed per vertex."""
        if course_file:
            line = np.asarray(np.load(course_file)["ref_xy"], dtype=np.float32)
            line = line - line[0:1]
        else:
            xs = np.linspace(0.0, straight_length, int(straight_length * STRAIGHT_VERTICES_PER_M) + 1, dtype=np.float32)
            line = np.stack([xs, np.zeros_like(xs)], axis=-1)
        step = np.diff(line, axis=0)
        step_len = np.linalg.norm(step, axis=-1)
        s = np.concatenate([[0.0], np.cumsum(step_len)]).astype(np.float32)
        heading = np.arctan2(step[:, 1], step[:, 0])
        turn = np.arctan2(np.sin(np.diff(heading)), np.cos(np.diff(heading)))
        kappa = np.zeros(len(line), dtype=np.float32)
        kappa[1:-1] = (np.abs(turn) / np.maximum((step_len[1:] + step_len[:-1]) / 2, 1e-06)).astype(np.float32)
        if len(kappa) > 5:
            kappa = np.convolve(kappa, np.ones(5) / 5, mode="same").astype(np.float32)
        if course_file:
            # speed at which the vertices are traversed when one vertex is due per control step
            v_ref = np.zeros(len(line), dtype=np.float32)
            v_ref[1:] = (step_len / max(float(self.dt), 1e-06)).astype(np.float32)
            v_ref[0] = v_ref[1] if len(v_ref) > 1 else 0.0
        else:
            v_ref = np.full(len(line), STRAIGHT_NOMINAL_SPEED, dtype=np.float32)
        self._path_xy = torch.tensor(line, device=self.device, dtype=torch.float32)
        self._path_s = torch.tensor(s, device=self.device, dtype=torch.float32)
        self._path_kappa = torch.tensor(kappa, device=self.device, dtype=torch.float32)
        self._path_v_ref = torch.tensor(v_ref, device=self.device, dtype=torch.float32)
        self._path_length = float(s[-1])

    def _project(self, env_ids, points_xy):
        """Arc length of the path vertex nearest to each point, searched around the last projection of its env."""
        n = points_xy.shape[0]
        out = torch.zeros(n, device=self.device, dtype=torch.float32)
        for i in range(n):
            s_last = float(self._arc[int(env_ids[i].item())].item())
            window = (self._path_s >= s_last - PROJECTION_BACK) & (self._path_s <= s_last + PROJECTION_AHEAD)
            d2 = ((self._path_xy[window] - points_xy[i].unsqueeze(0)) ** 2).sum(dim=-1)
            out[i] = self._path_s[window][int(torch.argmin(d2).item())]
        return out

    def _path_at(self, s_vals):
        """Path position at arc lengths s (linear interpolation between vertices), shape (n, 2)."""
        n = s_vals.shape[0]
        out = torch.zeros(n, 2, device=self.device, dtype=torch.float32)
        for i in range(n):
            s_i = max(0.0, min(float(s_vals[i].item()), self._path_length))
            j = int(torch.searchsorted(self._path_s, torch.tensor(s_i, device=self.device)).item())
            j = max(1, min(j, self._path_xy.shape[0] - 1))
            s_lo = float(self._path_s[j - 1].item())
            s_hi = float(self._path_s[j].item())
            a = (s_i - s_lo) / (s_hi - s_lo)
            out[i] = (1.0 - a) * self._path_xy[j - 1] + a * self._path_xy[j]
        return out

    def _v_ref_at(self, s_vals):
        """Reference speed of the path at arc lengths s."""
        n = s_vals.shape[0]
        out = torch.zeros(n, device=self.device, dtype=torch.float32)
        for i in range(n):
            j = int(torch.searchsorted(self._path_s, torch.tensor(float(s_vals[i].item()), device=self.device)).item())
            out[i] = self._path_v_ref[max(0, min(j, self._path_v_ref.shape[0] - 1))]
        return out

    def _align_library_to_path(self):
        """Rotate every library state about z so that its root faces the initial direction of the path."""
        start_dir = self._path_xy[1] - self._path_xy[0]
        path_yaw = float(math.atan2(float(start_dir[1].item()), float(start_dir[0].item())))
        self._lib_root_quat, self._lib_root_vel, self._lib_root_ang_vel = rotate_about_z(
            path_yaw - yaw_of(self._lib_root_quat), self._lib_root_quat, self._lib_root_vel, self._lib_root_ang_vel
        )

    # ---- planners --------------------------------------------------------------------------------------------

    def _reset_task(self, env_ids):
        """Restart at the path start and set the first goal."""
        super()._reset_task(env_ids)
        if len(env_ids) == 0:
            return
        self._arc[env_ids] = 0.0
        self._arc_max[env_ids] = 0.0
        self._path_complete[env_ids] = False
        if self._drive is not None:
            self._drive.restart()
        self._update_goal(env_ids)

    def post_physics_step(self):
        """After the step: record it, then set the goal of the environments that continue."""
        super().post_physics_step()
        if self._drive is not None:
            self._drive.steps += 1
        if self._record_dir:
            self._record_step()
            self._save_finished_episodes()
        if self._drive is not None and self._drive.done and bool(self.reset_buf[0].item()):
            print("[drive] finished", flush=True)
            os._exit(0)  # a drive runs over many episodes: it ends here, not at an episode count
        # the goal set here enters the observation of the next control step
        active = ~self._path_complete & (self.reset_buf == 0)
        if bool(active.any().item()):
            self._update_goal(active.nonzero(as_tuple=False).flatten())

    def _compute_reset(self):
        """End the episode when the path is complete (besides a fall and the episode budget)."""
        # reaching an intermediate goal is not an arrival
        self._reached[~self._path_complete] = False
        super()._compute_reset()
        self.reset_buf[self._path_complete] = 1
        if self._drive is not None and self._drive.touches_wall(self._humanoid_root_states_list[0][0, 0:2]):
            self.reset_buf[0] = 1

    def _update_goal(self, env_ids):
        """Set the goal of the given environments from their current root position."""
        root_xy = self._humanoid_root_states_list[0][env_ids, 0:2]
        if self._drive is not None:
            self._drive.advance(root_xy[0])
            if self._drive.done:
                self._path_complete[env_ids] = True
            heading, speed = self._drive_command(env_ids)
            self._drive_last = (float(heading[0].item()), float(speed[0].item()))
            self._planned_speed[env_ids] = speed
            direction = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)
            self._goal_xy[env_ids] = root_xy + self._calibrated_lookahead(speed).unsqueeze(-1) * direction
            return
        s_cur = self._project(env_ids, root_xy)
        if self._timed_tracking:
            # progress along the path never moves backwards
            self._arc_max[env_ids] = torch.maximum(self._arc_max[env_ids], s_cur)
            s_cur = self._arc_max[env_ids]
        self._arc[env_ids] = s_cur
        done = s_cur >= self._path_length - PATH_END_TOLERANCE
        if self._timed_tracking:
            done = done | (self.progress_buf[env_ids].long() >= self.max_episode_length - 1)
        self._path_complete[env_ids[done]] = True
        if bool(done.all().item()):
            return
        env_ids, s_cur = env_ids[~done], s_cur[~done]
        if self._timed_tracking:
            goal = self._timed_tracking_goal(env_ids, s_cur)
        else:
            goal = self._lookahead_goal(env_ids, s_cur)
        self._goal_xy[env_ids] = goal

    def _lookahead_goal(self, env_ids, s_cur):
        """Goal a lookahead distance ahead of the projection, or on the time-indexed reference."""
        if self._time_indexed:
            t = self.progress_buf[env_ids].float() * self.dt
            goal = self._path_at((t * self._reference_speed).clamp(max=self._path_length))
        else:
            lookahead = (self._v_ref_at(s_cur) * self._lookahead_horizon_steps * float(self.dt)).clamp(
                min=self._lookahead_min, max=self._lookahead_max
            )
            goal = self._path_at((s_cur + lookahead).clamp(max=self._path_length))
        if self._stanley_gain > 0.0:
            # shift the goal against the cross-track error, measured along the path normal at the goal
            root_xy = self._humanoid_root_states_list[0][env_ids, 0:2]
            s_goal = self._project(env_ids, goal)
            eps = 0.1
            tangent = self._path_at((s_goal + eps).clamp(max=self._path_length)) - self._path_at(
                (s_goal - eps).clamp(min=0.0)
            )
            tangent = tangent / torch.sqrt((tangent * tangent).sum(dim=-1, keepdim=True) + 1e-06)
            normal = torch.stack([-tangent[:, 1], tangent[:, 0]], dim=-1)
            # the root is projected again: the search window now sits at the updated projection
            root_offset = root_xy - self._path_at(self._project(env_ids, root_xy))
            cross_track = (root_offset * normal).sum(dim=-1, keepdim=True)
            goal = goal - self._stanley_gain * cross_track * normal
        return goal

    def _timed_tracking_goal(self, env_ids, s_cur):
        """Plan the speed against the schedule with MPPI and place the goal at the lookahead that conveys it."""
        root = self._humanoid_root_states_list[0][int(env_ids[0].item())]
        yaw = float(torch_utils.calc_heading(root[3:7].unsqueeze(0))[0].item())
        planner_state = np.array([float(root[0]), float(root[1]), yaw, float(torch.norm(root[7:9]).item())])
        step = int(self.progress_buf[env_ids].long()[0].item())
        speed = torch.full_like(s_cur, self._planner.plan(planner_state, step, float(s_cur[0].item())))
        if self._speed_cap_s is not None:
            speed = torch.minimum(speed, self._interp(self._speed_cap_s, self._speed_cap_v, s_cur))
        self._planned_speed[env_ids] = speed
        return self._path_at((s_cur + self._calibrated_lookahead(speed)).clamp(max=self._path_length))

    def _calibrated_lookahead(self, speed):
        """Lookahead that conveys `speed`: the calibrated v(d_s) = a2 d_s^2 + a1 d_s + a0 inverted on its rising branch."""
        a2, a1, a0 = self._calibration
        v_vertex = a0 - a1 * a1 / (4.0 * a2)
        vq = speed.clamp(max=v_vertex - 0.001)
        sq = torch.sqrt((a1 * a1 - 4.0 * a2 * (a0 - vq)).clamp(min=0.0))
        return torch.minimum((-a1 + sq) / (2.0 * a2), (-a1 - sq) / (2.0 * a2)).clamp(min=MIN_LOOKAHEAD)

    def _update_camera(self):
        """In the drive demo the viewer camera follows the humanoid along the commanded direction."""
        drive = getattr(self, "_drive", None)
        if drive is None or not drive.look(self._humanoid_root_states_list[0][0, 0:3]):
            super()._update_camera()

    def _drive_command(self, env_ids):
        """Heading and speed commanded by the drive to the given environments."""
        return self._drive.command(self._humanoid_root_states_list[0][env_ids, 0:2])

    @staticmethod
    def _interp(xk, yk, x):
        """Linear interpolation of (xk sorted, yk) at x, clamped to the end points."""
        j = torch.searchsorted(xk, x).clamp(1, len(xk) - 1)
        x0, x1 = (xk[j - 1], xk[j])
        y0, y1 = (yk[j - 1], yk[j])
        a = ((x - x0) / (x1 - x0).clamp(min=1e-06)).clamp(0.0, 1.0)
        return y0 + a * (y1 - y0)

    # ---- recording -------------------------------------------------------------------------------------------

    def step(self, actions):
        """Advance one control step, remembering the latent action for the recording."""
        if self._record_dir:
            self._record_action = actions.detach().cpu().numpy().copy()
        super().step(actions)

    def _record_step(self):
        """Append the state after this control step to the episode buffer of every environment."""
        root = self._humanoid_root_states_list[0][: self.num_envs].detach().cpu().numpy()
        dof_pos = self._dof_pos_list[0].detach().cpu().numpy()
        dof_vel = self._dof_vel_list[0].detach().cpu().numpy()
        feet_pos = self._rigid_body_pos_list[0][: self.num_envs].detach().cpu().numpy()[:, FOOT_BODY_IDS, :]
        feet_vel = self._rigid_body_vel_list[0][: self.num_envs].detach().cpu().numpy()[:, FOOT_BODY_IDS, :]
        reward = self.rew_buf[: self.num_envs].detach().cpu().numpy()
        reached = self._reached.detach().cpu().numpy()
        reset = self.reset_buf[: self.num_envs].detach().cpu().numpy()
        obs = self.obs_buf[: self.num_envs].detach().cpu().numpy()
        for e in range(self.num_envs):
            entry = {
                "root_pos": root[e, 0:3].copy(),
                "root_quat": root[e, 3:7].copy(),
                "root_vel": root[e, 7:10].copy(),
                "root_ang_vel": root[e, 10:13].copy(),
                "dof_pos": dof_pos[e].copy(),
                "dof_vel": dof_vel[e].copy(),
                "rew": float(reward[e]),
                "success": bool(reached[e]),
                "reset": bool(reset[e]),
                "action": self._record_action[e].copy(),  # latent action of this step
                "feet_pos": feet_pos[e].copy(),
                "feet_vel": feet_vel[e].copy(),
                "ll_obs": obs[e].copy(),  # observation of the next step
            }
            if self._planned_speed is not None:
                entry["v_cmd"] = float(self._planned_speed[e].item())
            if self._drive is not None:
                entry["drive_heading"], entry["drive_speed"] = self._drive_last
                entry.update(self._drive.record())
            self._record_steps[e].append(entry)

    def _save_finished_episodes(self):
        """Write `<record_dir>/<record_label>_ep<k>.npz` for every environment whose episode just ended."""
        for e in range(self.num_envs):
            if not bool(self.reset_buf[e].item()):
                continue
            steps = self._record_steps[e]
            self._record_steps[e] = []
            episode = {}
            for k, first in steps[0].items():
                values = [s[k] for s in steps]
                episode[k] = np.stack(values, axis=0) if hasattr(first, "shape") else np.asarray(values)
            episode["step"] = np.arange(len(steps), dtype=np.int64)
            episode["arm"] = np.asarray(self._record_label, dtype="<U64")
            episode["ep_len"] = np.int64(len(steps))
            episode["success_episode"] = bool(any(s["success"] for s in steps))
            episode["goal_xy"] = self._goal_xy[e].detach().cpu().numpy().copy()
            episode["path_xy"] = self._path_xy.detach().cpu().numpy().astype(np.float32)
            episode["path_s"] = self._path_s.detach().cpu().numpy().astype(np.float32)
            episode["path_kappa"] = self._path_kappa.detach().cpu().numpy().astype(np.float32)
            episode["path_v_profile"] = self._path_v_ref.detach().cpu().numpy().astype(np.float32)
            episode["path_total_len"] = np.float32(self._path_length)
            # the next four keep the key names of the released recordings: lookahead range, time-indexed reference
            episode["dispatch_ds_min"] = np.float32(self._lookahead_min)
            episode["dispatch_ds_max"] = np.float32(self._lookahead_max)
            episode["time_indexed_dispatch"] = bool(self._time_indexed)
            episode["time_indexed_v"] = np.float32(self._reference_speed)
            episode["arc_s_final"] = np.float32(self._arc[e].item())
            name = f"{self._record_label}_ep{self._record_count:03d}.npz"
            self._record_count += 1
            np.savez_compressed(os.path.join(self._record_dir, name), **episode)
            print(f"[record] saved {name}  steps={len(steps)}")
