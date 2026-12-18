# SoLO: Single-lookahead Latent Humanoid cOntroller for Robust Trajectory Tracking

Code, trained weights, benchmark data and evaluation scripts for the AAAI 2027 paper
([arXiv:2612.14127](https://arxiv.org/abs/2612.14127),
[project page](https://yhc-1.github.io/SoLO/)).

SoLO is a mid-level controller over a frozen latent humanoid skill prior. Its entire command
is one 4-D lookahead goal placed a distance `d_s` ahead on the path. It is trained with a
sparse reach reward, a reference-state library for initialization, speed-balanced reset
sampling and a distance-graded arrival threshold. Speed is never commanded: it emerges from
`d_s`, and a measured calibration `v(d_s)` lets a planner use the lookahead as a speed
control. The same frozen checkpoint is evaluated on path following (a lookahead dispatcher)
and on timed trajectory tracking (an MPPI planner).

**This repository is built on [PULSE](https://github.com/ZhengyiLuo/PULSE)** (Luo et al., ICLR
2024). The simulated SMPL humanoid, the learning code and the frozen latent decoder that all
policies drive come from PULSE and [PHC](https://github.com/ZhengyiLuo/PHC). See
[License and acknowledgements](#license-and-acknowledgements) and [`NOTICE.md`](NOTICE.md).

## Contents

| | |
|---|---|
| `train.py` | trains any of the three methods |
| [`path_following/`](path_following/README.md) | **path-following benchmark**: course generator, the 50 generated courses, evaluation and scoring (Sec. 4.2; Table 1, Figure 7) |
| [`trajectory_tracking/`](trajectory_tracking/README.md) | **timed trajectory tracking**: preparation script, the 1,300 trajectories, MPPI evaluation with backoff, scoring (Sec. 4.3; Table 2, Figure 9) |
| [`demo/`](#demo-drive-the-humanoid-and-race) | **playable demo**: drive the humanoid from the keyboard with any of the three methods, and race them on walled courses |
| `experiments/methods.py` | the three methods compared: interface, checkpoint, training recipe |
| `checkpoints/` | trained weights of the three methods |
| `libraries/` | reference-state libraries used for initialization |
| `phc/` | simulation environment and learning code (PULSE / PHC) with the SoLO tasks (`phc/env/tasks/`) |

## Installation

Tested on Ubuntu 22.04 with Python 3.8, PyTorch 1.13.1 (CUDA 11.6), Isaac Gym Preview 4 and
RTX 6000 Ada GPUs.

```bash
conda env create -f environment.yml && conda activate solo
# Isaac Gym Preview 4 (NVIDIA download, not on PyPI)
cd <isaacgym_root>/python && pip install -e . && cd -
# SMPL body model v1.1.0 (registration at https://smpl.is.tue.mpg.de/):
#   data/smpl/SMPL_NEUTRAL.pkl, SMPL_MALE.pkl, SMPL_FEMALE.pkl
# PULSE latent decoder and the AMASS-derived motion and body-shape files read by the environment
bash download_data.sh
```

## Inference with the released weights

All commands run from the repository root.

```bash
# one path-following rollout of SoLO at V = 3 m/s on one course, then score it
python path_following/evaluate.py --methods solo --courses bezier100_s1099 --speeds 3.0 --seeds 42 --out runs/demo_pf
python path_following/score.py --root runs/demo_pf --methods solo

# one basketball trajectory under the MPPI planner with backoff, three methods
python trajectory_tracking/evaluate.py --methods solo pacer pulse --trajectories bball_0148 --seed 42 --out runs/demo_tt
python trajectory_tracking/score.py --root runs/demo_tt --methods solo pacer pulse --seeds 42
```

`--courses` and `--trajectories` take any names from the two list files:

| list | contents |
|---|---|
| [`path_following/courses/index.csv`](path_following/courses/index.csv) | the 50 courses: name, family (`geometry` or `bezier`), length |
| [`trajectory_tracking/trajectories/index.csv`](trajectory_tracking/trajectories/index.csv) | the 1,300 trajectories: name, length, mean speed, source |

Evaluation is headless and writes one recording (`.npz`: root state, joint state, action and
the reference path it was run on) per rollout; the scorers read only these recordings.

### Methods and checkpoints

| name | in the paper | interface |
|---|---|---|
| `solo` | SoLO (ours) | single 4-D lookahead goal |
| `pacer` | PACER | 10 timed waypoints, dense reward |
| `pulse` | PULSE | (v, ω) command low level + pure-pursuit high level |

`checkpoints/<name>.pth` holds the weights behind the paper's numbers (network and
observation normalization; the optimizer state was removed to keep the files small).

## Reproducing the paper

`--gpus` takes the GPU ids to use and `--jobs-per-gpu` the number of parallel simulations on
each. All sweeps skip work that is already done, so they can be interrupted and restarted.

### Table 1 and Figure 7: path following at matched speed

```bash
python path_following/evaluate.py --methods solo pacer pulse --gpus 0 1 2      # 50 courses x 5 speeds x 10 seeds
python path_following/score.py --methods solo pacer pulse --pareto pareto.pdf
```

### Table 2 and Figure 9: timed trajectory tracking

```bash
for seed in 42 43 44; do
  python trajectory_tracking/evaluate.py --methods solo pacer pulse --seed $seed --gpus 0 1 2
done
python trajectory_tracking/score.py --methods solo pacer pulse --seeds 42 43 44 --plot clean_rate.pdf
```

### Expected results

Values printed by the scorers of this repository for the released weights. Rollouts are
deterministic for a given seed, except that the GPU simulator ends about 1 % of them at a
different frame from run to run, so a cell of a full re-run can move by a fraction of a point.

**Table 1** (path following; CTE in m / completion in %, mean ± std over 10 seeds)

| V (m/s) | SoLO | PACER | PULSE |
|---|---|---|---|
| 2 | 0.05 / 97.4 ± 0.9 | 0.14 / 93.8 ± 2.4 | 0.34 / 96.0 ± 0.0 |
| 3 | 0.11 / 98.4 ± 0.8 | 0.31 / 95.8 ± 1.9 | 0.72 / 76.2 ± 6.2 |
| 4 | 0.23 / 95.0 ± 1.8 | 0.53 / 80.2 ± 6.0 | 2.36 / 91.6 ± 1.7 |
| 5 | 0.41 / 71.4 ± 2.5 | 0.85 / 45.6 ± 9.0 | 3.80 / 63.2 ± 3.7 |

**Table 2** (timed tracking; clean rate in %, mean ± std over seeds 42, 43, 44)

| | SoLO first / final | PACER first / final | PULSE first / final |
|---|---|---|---|
| 0.5–5.5 m/s | 65.8 ± 4.4 / 96.2 ± 2.1 | 31.7 ± 1.3 / 69.7 ± 2.2 | 8.8 ± 1.3 / 22.3 ± 4.1 |
| 5.5–7.0 m/s | 13.3 ± 4.0 / 95.6 ± 0.2 | 2.0 ± 0.7 / 27.6 ± 1.2 | 0.1 ± 0.2 / 9.4 ± 0.7 |
| all | 53.7 ± 3.9 / 96.1 ± 1.6 | 24.8 ± 1.0 / 60.0 ± 1.7 | 6.8 ± 1.0 / 19.3 ± 3.2 |
| attempts of clean runs | 2.2 ± 0.2 | 3.4 ± 0.1 | 3.8 ± 0.0 |
| speed-cap reduction (%) | 20.6 ± 1.5 | 34.6 ± 0.6 | 46.7 ± 1.5 |

On the common success set (235 trajectories on average): arrival-time error 0.84 / 0.88 /
1.17 s and distance error 1.36 / 1.44 / 1.82 m for SoLO / PACER / PULSE.

Compute, on one RTX 6000 Ada GPU with 7 parallel rollouts: the 2,500 path-following rollouts
of one method for Table 1 take 10 to 16 hours and one tracking pass of a method over the
1,300 trajectories takes 3 to 10 hours.

## Demo: drive the humanoid and race

In the demo the three methods are commanded like a game character, by a direction and a speed, and each
interface is fed from that same command: SoLO gets one goal in the commanded direction at the lookahead that
conveys the commanded speed, PACER gets its waypoints on the straight line in that direction, spaced by the
speed, and PULSE gets the speed and the pure-pursuit turn rate towards the direction.

```bash
# drive from the keyboard in the viewer window, camera behind the humanoid (needs a display); solo, pacer or pulse
python demo/play.py solo

# the same from a timed key script, headless and recorded
python demo/play.py solo --keys demo/abrupt.keys --out runs/demo_play/solo
```

| key | command |
|---|---|
| `W` / `S` | speed up / down by 1 m/s (1.5 to 5 m/s) |
| `A` / `D` | turn 90° left / right |
| `Q` / `E` | turn 45° left / right |
| left `SHIFT` | sprint (5 m/s) on / off |
| `TAB` | camera behind the humanoid / first person (viewer) |

The race puts every method on a walled course, a corridor 2.5 m wide around a course of the path-following
benchmark, once per commanded speed from 2 to 5.5 m/s. A scripted player steers along the centre line and
holds the commanded speed; a fall or a touch of a wall costs a 2 s restart at rest on the centre line. The
ranking by time to the end is printed and `--plot` draws all runs from above.

```bash
python demo/race.py --course bezier100_s1216 --gpus 0 1 2 --plot race.png     # 3 methods x 8 speeds
```

The races of the [project page](https://yhc-1.github.io/SoLO/) are the courses `bezier100_s1216`, `s1509`,
`s413`, `s484`, `s1612`, `s619`, `s1622` and `s1528`.

## Training

```bash
python train.py solo --seed 42 --gpu 0            # -> runs/train/solo_seed42/Humanoid.pth, about 3 h on one RTX 6000 Ada
python train.py <name> --seed 42 --gpu 0          # any of solo, pacer, pulse
```

`solo` and `pacer` are 3-layer MLPs trained with PPO for 1,500 epochs with 1,024 parallel
environments and 80-step episodes (about 3 hours); `pulse` is the velocity-command low level
of the PULSE pipeline (5,000 epochs, 4,096 environments).

Retrained weights are evaluated without touching the released ones. Collect them as
`<dir>/<name>.pth` and pass `--checkpoints <dir>` to the evaluators. The trajectory-tracking
planner drives a single-goal policy through that policy's own measured `v(d_s)` calibration
and top speed (`calibration` and `v_cap` in `experiments/methods.py` hold the values of the
released checkpoints), so measure them for a retrained single-goal policy first:

```bash
mkdir -p runs/retrained && cp runs/train/solo_seed42/Humanoid.pth runs/retrained/solo.pth
python trajectory_tracking/calibrate.py solo --checkpoint runs/retrained/solo.pth \
    --save runs/retrained/calibration.json --gpu 0
python trajectory_tracking/evaluate.py --methods solo --checkpoints runs/retrained --out runs/retrained_tt
python trajectory_tracking/score.py --methods solo --checkpoints runs/retrained --root runs/retrained_tt
```

## Modifying the code

<details>
<summary>Code map: where each part of the method lives</summary>

| file | role |
|---|---|
| `phc/env/tasks/humanoid_goal_reach.py` | **SoLO mid-level training task**: 4-D goal observation, sparse reach reward, distance-graded arrival threshold, reference-state library with speed-balanced sampling, terminations |
| `phc/env/tasks/humanoid_path_follow.py` | **high-level planners** driving the single goal: lookahead dispatcher, time-indexed reference, MPPI timed tracking; episode recorder |
| `phc/env/tasks/mppi_planner.py` | MPPI speed planner |
| `phc/env/tasks/drive.py` | demo: direction-and-speed command from the keyboard, a key script or a scripted course player |
| `phc/env/tasks/humanoid_traj_window.py` | training task of the PACER-style window baseline |
| `phc/env/tasks/humanoid_path_follow_window.py` | the same planners for the window baseline |
| `phc/env/tasks/humanoid_speed_command.py` | (v, ω) command low level of the PULSE pipeline |
| `phc/env/tasks/humanoid_path_follow_speed_command.py` | PULSE pipeline at evaluation: pure pursuit over the speed-command low level |
| `phc/env/tasks/humanoid_latent_task.py` | shared base: stepping the frozen PULSE decoder, common terminations |
| `phc/data/cfg/env/*.yaml` | one self-contained configuration per task and training recipe |
| everything else under `phc/` | PULSE / PHC code (see [`NOTICE.md`](NOTICE.md)) |

</details>

## License and acknowledgements

This repository is released under the BSD 3-Clause Clear License ([`LICENSE`](LICENSE)), the
license of the code it is built on.

SoLO builds directly on **PULSE** (Luo et al., ICLR 2024): every policy here acts in the
latent space of the frozen PULSE decoder, and the humanoid environment and learning code are
those of PULSE and PHC (Luo et al., ICCV 2023), in the version distributed with SMPLOlympics
(Luo et al., 2024). Those files keep their original copyright notices (Carnegie Mellon
University; NVIDIA Corporation). [`NOTICE.md`](NOTICE.md) lists which files come from
upstream, which were written for SoLO, and the terms of every third-party model and dataset
(PULSE decoder, AMASS, SMPL, Sports-Traj). We are grateful to the authors of PULSE, PHC and
SMPLOlympics for making their work available.

## Citation

```bibtex
@inproceedings{solo2027,
  title     = {SoLO: Single-lookahead Latent Humanoid cOntroller for Robust Trajectory Tracking},
  author    = {Chen, Yuhao and Xu, Yifeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2612.14127},
  archivePrefix = {arXiv}
}
```

Please also cite PULSE and PHC (BibTeX in [`NOTICE.md`](NOTICE.md)).
