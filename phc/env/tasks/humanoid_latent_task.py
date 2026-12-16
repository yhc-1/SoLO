# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Common base of the tasks that act in the latent space of the frozen PULSE prior."""

import torch

# imported the way phc/run_hydra.py imports it, so that its isinstance check recognises the task
from env.tasks.humanoid_amp_task import HumanoidAMPTask
from phc.env.tasks.humanoid import compute_humanoid_reset
from phc.utils.flags import flags

OBS_CLIP = 100.0  # observations are clipped to [-OBS_CLIP, OBS_CLIP]
ARENA_MARGIN_TRAIN = 0.1  # m, tolerance on the arena bound during training
ARENA_MARGIN_TEST = 30.0  # m, tolerance on the arena bound when a trained policy is played back


class HumanoidLatentTask(HumanoidAMPTask):
    """SMPL humanoid driven through the frozen PULSE decoder.

    The action is a latent of the PULSE prior; the decoder maps it, together with the proprioceptive state, to
    joint targets. An episode ends when the humanoid falls, when the episode budget is used up or, if the
    configuration defines `arena_half_extent`, when the root leaves that rectangle around the world origin.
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
        self.initialize_z_models()
        self._arena_bound = None
        self._left_arena = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        half_extent = cfg["env"].get("arena_half_extent", None)
        if half_extent is not None:
            half_x, half_y = (float(x) for x in half_extent)
            self._arena_bound = torch.tensor([-half_x, half_x, -half_y, half_y], device=self.device)

    def _setup_character_props(self, key_bodies):
        """Size the action space as the PULSE latent."""
        super()._setup_character_props(key_bodies)
        self._setup_character_props_z()

    def step(self, actions):
        """Decode the latent action with the PULSE prior and advance the simulation by one control step."""
        self.step_z(actions)

    def post_physics_step(self):
        """Compute reward, terminations and the next observation after a control step."""
        # the arena test uses the root state from before this step's simulation refresh
        if self._arena_bound is not None:
            self._left_arena = self._outside_arena()
        super().post_physics_step()

    def _outside_arena(self):
        """Mask of the environments whose root is outside the arena."""
        root_pos = self._humanoid_root_states_list[0][..., 0:3]
        margin = ARENA_MARGIN_TEST if flags.test else ARENA_MARGIN_TRAIN
        outside_x = torch.logical_or(
            root_pos[..., 0] < self._arena_bound[0] - margin, root_pos[..., 0] > self._arena_bound[1] + margin
        )
        outside_y = torch.logical_or(
            root_pos[..., 1] < self._arena_bound[2] - margin, root_pos[..., 1] > self._arena_bound[3] + margin
        )
        return torch.logical_or(outside_x, outside_y)

    def _compute_observations(self, env_ids=None):
        """Assemble the observation, then clip it and replace non-finite entries by zero."""
        super()._compute_observations(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs).to(self.device)
        obs = torch.clamp(self.obs_buf[env_ids], min=-OBS_CLIP, max=OBS_CLIP)
        self.obs_buf[env_ids] = torch.where(torch.isfinite(obs), obs, torch.zeros_like(obs))

    def _compute_reset(self):
        """Terminate on a fall, at the episode budget and on leaving the arena."""
        self.reset_buf[:], self._terminate_buf[:] = compute_humanoid_reset(
            self.reset_buf,
            self.progress_buf,
            self._contact_forces_list[0],
            self._contact_body_ids,
            self._rigid_body_pos_list[0],
            self.max_episode_length,
            self._enable_early_termination,
            self._termination_heights,
        )
        if self._arena_bound is not None:
            self.reset_buf[:] = torch.logical_or(self.reset_buf, self._left_arena)
            self._terminate_buf[:] = torch.logical_or(self._terminate_buf, self._left_arena)
