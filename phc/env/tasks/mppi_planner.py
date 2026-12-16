# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""MPPI speed planner of the timed trajectory-tracking high level (Sec. 3 and 4.3)."""

import numpy as np

MIN_LOOKAHEAD = 0.5  # m, smallest lookahead distance the calibrated speed map returns


class Bicycle:
    """Kinematic surrogate of the humanoid chasing a lookahead goal; state (x, y, heading, speed)."""

    def __init__(self, v_max, dt, omega_max=3.0, a_max=4.0, kp_theta=3.0, kp_v=2.0, d_sat=3.4):
        self.v_max = v_max
        self.dt = dt
        self.omega_max = omega_max
        self.a_max = a_max
        self.kp_theta = kp_theta
        self.kp_v = kp_v
        self.d_sat = d_sat

    @staticmethod
    def _wrap(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def step(self, state, goal_xy):
        """Advance the states (..., 4) by one control step towards the goals (..., 2).

        The heading turns towards the goal at a bounded rate; the speed approaches v_max * tanh(distance / d_sat)
        with bounded acceleration.
        """
        x, y, th, v = (state[..., 0], state[..., 1], state[..., 2], state[..., 3])
        dx = goal_xy[..., 0] - x
        dy = goal_xy[..., 1] - y
        dist = np.hypot(dx, dy)
        omega = np.clip(self.kp_theta * self._wrap(np.arctan2(dy, dx) - th), -self.omega_max, self.omega_max)
        th_new = th + omega * self.dt
        v_des = self.v_max * np.tanh(dist / max(self.d_sat, 1e-06))
        v_new = v + np.clip(self.kp_v * (v_des - v), -self.a_max, self.a_max) * self.dt
        th_mid = self._wrap(th + 0.5 * omega * self.dt)
        x_new = x + v_new * np.cos(th_mid) * self.dt
        y_new = y + v_new * np.sin(th_mid) * self.dt
        return np.stack([x_new, y_new, th_new, v_new], axis=-1)


class MPPISpeedPlanner:
    """Plans the commanded speed against the time schedule of a reference trajectory.

    Each call samples `num_samples` speed sequences over `horizon` control steps around the previous plan, rolls
    the surrogate along the path with the speed conveyed as the lookahead of the goal, scores the distance to the
    scheduled reference points plus a smoothness term, and returns the first speed of the weighted plan.

    path_s, path_xy   arc length and position of the reference vertices; vertex j is scheduled at control step j
    calibration       (a2, a1, a0) of v(d_s) = a2 d_s^2 + a1 d_s + a0, inverted to convey a speed as a lookahead
    speed_cap         optional per-arc speed cap: arc lengths and speeds, interpolated linearly
    """

    def __init__(
        self,
        path_s,
        path_xy,
        dt,
        v_min,
        v_max,
        calibration,
        speed_cap=None,
        seed=42,
        num_samples=48,
        horizon=30,
        sigma_v=0.8,
        w_smooth=0.05,
        temperature=0.5,
    ):
        self.path_s = path_s
        self.path_xy = path_xy
        self.v_min = v_min
        self.v_max = v_max
        self.calibration = calibration
        self.speed_cap = speed_cap
        self.num_samples = num_samples
        self.horizon = horizon
        self.sigma_v = sigma_v
        self.w_smooth = w_smooth
        self.temperature = temperature
        self.bicycle = Bicycle(v_max=v_max, dt=dt)
        self.plan_v = np.full(horizon, min(3.0, v_max))
        self.rng = np.random.default_rng(seed)

    def lookahead(self, v):
        """Lookahead distance d_s that conveys the speed v."""
        a2, a1, a0 = self.calibration
        v_vertex = a0 - a1 * a1 / (4.0 * a2)
        vq = np.minimum(v, v_vertex - 0.001)
        sq = np.sqrt(np.maximum(a1 * a1 - 4.0 * a2 * (a0 - vq), 0.0))
        return np.maximum(np.minimum((-a1 + sq) / (2 * a2), (-a1 - sq) / (2 * a2)), MIN_LOOKAHEAD)

    def _path_at(self, s):
        """Path position at arc lengths s (linear interpolation between vertices)."""
        j = np.clip(np.searchsorted(self.path_s, s), 1, len(self.path_s) - 1)
        s_lo = self.path_s[j - 1]
        s_hi = self.path_s[j]
        a = (s - s_lo) / np.where(s_hi - s_lo > 1e-06, s_hi - s_lo, 1.0)
        return self.path_xy[j - 1] + a[..., None] * (self.path_xy[j] - self.path_xy[j - 1])

    def plan(self, root_state, step, s_now):
        """Speed command for the root state (x, y, heading, speed) at control step `step` and arc length `s_now`."""
        H, K = (self.horizon, self.num_samples)
        s_end = self.path_s[-1]
        eps = self.rng.normal(0.0, self.sigma_v, size=(K, H))
        u = np.clip(self.plan_v[None] + eps, self.v_min, self.v_max)
        u[0] = self.plan_v
        ref = self.path_xy[np.minimum(step + 1 + np.arange(H), len(self.path_xy) - 1)]
        state = np.broadcast_to(np.asarray(root_state, np.float64), (K, 4)).copy()
        s_roll = np.full(K, float(s_now))
        err = np.zeros((K, H))
        for k in range(H):
            vk = u[:, k]
            if self.speed_cap is not None:
                vk = np.minimum(vk, np.interp(s_roll, *self.speed_cap))
            goal = self._path_at(np.clip(s_roll + self.lookahead(vk), 0.0, s_end))
            new_state = self.bicycle.step(state, goal)
            s_roll = np.clip(
                s_roll + np.hypot(new_state[:, 0] - state[:, 0], new_state[:, 1] - state[:, 1]), 0.0, s_end
            )
            state = new_state
            err[:, k] = np.hypot(state[:, 0] - ref[k, 0], state[:, 1] - ref[k, 1])
        cost = (err**2).mean(axis=1) + self.w_smooth * (np.diff(u, axis=1) ** 2).mean(axis=1)
        w = np.exp(-(cost - cost.min()) / max(self.temperature, 1e-06))
        w /= w.sum() + 1e-12
        u_new = (w[:, None] * u).sum(axis=0)
        self.plan_v = np.roll(u_new, -1)
        self.plan_v[-1] = self.plan_v[-2]
        return float(np.clip(u_new[0], self.v_min, self.v_max))
