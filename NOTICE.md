# Notice: third-party code, models and data

SoLO is built on **PULSE** (Luo et al., *Universal Humanoid Motion Representations for
Physics-Based Control*, ICLR 2024, https://github.com/ZhengyiLuo/PULSE). The simulation
environment, the learning code and the frozen low-level latent decoder that every policy in
this repository drives all come from that work. This file lists what was taken from where,
under which terms, and what was added for SoLO.

## Source code

| Origin | What is used here | License |
|---|---|---|
| [PULSE](https://github.com/ZhengyiLuo/PULSE) (Luo et al., ICLR 2024) and [PHC](https://github.com/ZhengyiLuo/PHC) (Luo et al., ICCV 2023) | The SMPL humanoid environment in Isaac Gym, the AMP/PPO learning code, the motion library and the loader of the PULSE latent decoder: the files listed under "Files from PULSE / PHC" below. We started from the copy of this code distributed with [SMPLOlympics](https://github.com/SMPLOlympics/SMPLOlympics) (Luo et al., 2024), a later release by the same authors. | BSD 3-Clause Clear License, Copyright (c) 2023 Carnegie Mellon University, Copyright (c) 2018-2023 NVIDIA Corporation (reproduced in `LICENSE`). The PULSE repository ships no separate license file and asks users to follow the licenses of the repositories it builds on. |
| [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) (NVIDIA) | The task and vectorized-environment framework and the AMP agent that PULSE and PHC are built on; these files carry `Copyright (c) 2018-2023, NVIDIA Corporation` headers with the license text, which are kept. | BSD 3-Clause (see the file headers) |
| [PyTorch3D](https://github.com/facebookresearch/pytorch3d) (Meta) | `phc/utils/pytorch3d_transforms.py` (rotation conversions) | BSD License (see the file header) |

The original copyright headers of all of these files are retained.

### Files from PULSE / PHC

Identical to the upstream files:

- `phc/__init__.py`
- `phc/data/assets/mjcf/smpl_0_humanoid.xml`
- `phc/data/assets/mjcf/smpl_1_humanoid.xml`
- `phc/data/assets/mjcf/smpl_humanoid.xml`
- `phc/data/assets/urdf/block_projectile.urdf`
- `phc/data/assets/urdf/block_projectile_large.urdf`
- `phc/data/cfg/robot/smpl_humanoid.yaml`
- `phc/data/cfg/sim/default_sim.yaml`
- `phc/env/__init__.py`
- `phc/env/tasks/__init__.py`
- `phc/env/tasks/base_task.py`
- `phc/env/tasks/humanoid_amp.py`
- `phc/env/tasks/humanoid_amp_task.py`
- `phc/env/tasks/humanoid_amp_z.py`
- `phc/env/tasks/humanoid_z.py`
- `phc/env/tasks/vec_task.py`
- `phc/env/tasks/vec_task_wrappers.py`
- `phc/env/util/gym_util.py`
- `phc/env/util/traj_generator.py`
- `phc/learning/__init__.py`
- `phc/learning/amp_datasets.py`
- `phc/learning/amp_network_builder.py`
- `phc/learning/amp_network_z_builder.py`
- `phc/learning/amp_players.py`
- `phc/learning/common_agent.py`
- `phc/learning/common_player.py`
- `phc/learning/loss_functions.py`
- `phc/learning/network_builder.py`
- `phc/learning/network_loader.py`
- `phc/learning/pnn.py`
- `phc/learning/replay_buffer.py`
- `phc/learning/vq_quantizer.py`
- `phc/utils/__init__.py`
- `phc/utils/config.py`
- `phc/utils/draw_utils.py`
- `phc/utils/flags.py`
- `phc/utils/logger.py`
- `phc/utils/motion_lib_base.py`
- `phc/utils/motion_lib_smpl.py`
- `phc/utils/pytorch3d_transforms.py`
- `phc/utils/running_mean_std.py`
- `phc/utils/torch_utils.py`

Modified for SoLO:

- `phc/data/cfg/config.yaml` (defaults point to the configurations of this repository; `checkpoint` key)
- `phc/env/tasks/humanoid.py` (per-user temporary directory for the generated humanoid model)
- `phc/learning/amp_agent.py` (guards against non-finite losses and gradients; normalization statistics frozen during evaluation)
- `phc/learning/amp_models.py` (guards against non-finite observations and policy outputs)
- `phc/run_hydra.py` (entry point: only the builders used here are registered; `checkpoint=` argument)
- `phc/utils/parse_task.py` (task registry reduced to the tasks of this repository)

### Files written for SoLO

- `phc/data/cfg/env/env_goal_reach.yaml`
- `phc/data/cfg/env/env_path_follow.yaml`
- `phc/data/cfg/env/env_path_follow_speed_command.yaml`
- `phc/data/cfg/env/env_path_follow_window.yaml`
- `phc/data/cfg/env/env_speed_command.yaml`
- `phc/data/cfg/env/env_traj_window_pacer.yaml`
- `phc/data/cfg/learning/ppo_mid_level.yaml`
- `phc/data/cfg/learning/ppo_speed_command.yaml`
- `phc/env/tasks/humanoid_goal_reach.py`
- `phc/env/tasks/humanoid_latent_task.py`
- `phc/env/tasks/humanoid_path_follow.py`
- `phc/env/tasks/humanoid_path_follow_speed_command.py`
- `phc/env/tasks/humanoid_path_follow_window.py`
- `phc/env/tasks/humanoid_speed_command.py`
- `phc/env/tasks/humanoid_traj_window.py`
- `phc/env/tasks/mppi_planner.py`
- `phc/env/tasks/drive.py`
- `experiments/`
- `demo/`
- `train.py`
- `path_following/*.py`
- `trajectory_tracking/*.py`

These are Copyright (c) 2026 The SoLO authors and released under the same BSD 3-Clause
Clear License (`LICENSE`). The PACER-style window baseline and the speed-command low level
are our re-implementations of those interfaces inside this code base; no code from the PACER
repository is included.

## Python packages installed as dependencies (not redistributed)

| Package | Use | License |
|---|---|---|
| NVIDIA Isaac Gym Preview 4 | physics simulation | NVIDIA Isaac Gym license (separate download) |
| [rl_games](https://github.com/Denys88/rl_games) | PPO implementation | MIT |
| [SMPLSim](https://github.com/ZhengyiLuo/SMPLSim) | SMPL humanoid model construction, skeleton utilities | BSD 3-Clause |
| PyTorch, NumPy, SciPy, Hydra and the other packages in `environment.yml` | | their respective licenses |

## Models and data downloaded by the user (not redistributed)

| Item | Source | Terms |
|---|---|---|
| PULSE latent decoder (`output/HumanoidIm/pulse_vae_iclr/Humanoid.pth`) | released by the PULSE authors; fetched by `download_data.sh` | as released by the PULSE authors |
| Motion and body-shape files `sample_data/amass_isaac_*.pkl` | released by the PULSE authors, derived from [AMASS](https://amass.is.tue.mpg.de/); fetched by `download_data.sh` | AMASS license |
| SMPL body model v1.1.0 (`data/smpl/`) | https://smpl.is.tue.mpg.de/ (registration required) | SMPL model license |

## Data included in this repository

| Item | Origin |
|---|---|
| `checkpoints/*.pth` | Policies trained by us. They are mid-level (or, for `pulse.pth`, velocity-command) policies that output latent codes for the PULSE decoder; they do not contain the PULSE decoder weights. |
| `libraries/` | Simulator states recorded from policies we trained on top of the PULSE decoder. |
| `path_following/courses/` | Procedurally generated by `path_following/generate_courses.py`. |
| `trajectory_tracking/trajectories/` | 2-D paths derived from the basketball clips of [Sports-Traj / UniTraj](https://github.com/colorfulfuture/UniTraj-pytorch) (Xu and Fu, 2025; code under Apache-2.0), whose base data is provided by Stats Perform. We did not find a license for the base data; if distributing these paths conflicts with its terms, please email the authors (addresses are in the paper) and we will remove them. See `trajectory_tracking/README.md`. |

## Acknowledgement

We thank the authors of PULSE, PHC and SMPLOlympics for releasing their code and models,
on which this work is built. If you use this repository, please cite PULSE and PHC in
addition to SoLO:

```bibtex
@inproceedings{luo2024universal,
  title     = {Universal Humanoid Motion Representations for Physics-Based Control},
  author    = {Zhengyi Luo and Jinkun Cao and Josh Merel and Alexander Winkler and Jing Huang and Kris M. Kitani and Weipeng Xu},
  booktitle = {The Twelfth International Conference on Learning Representations},
  year      = {2024},
  url       = {https://openreview.net/forum?id=OrOd8PxOO2}
}

@inproceedings{Luo2023PerpetualHC,
  title     = {Perpetual Humanoid Control for Real-time Simulated Avatars},
  author    = {Zhengyi Luo and Jinkun Cao and Alexander W. Winkler and Kris Kitani and Weipeng Xu},
  booktitle = {International Conference on Computer Vision (ICCV)},
  year      = {2023}
}
```
