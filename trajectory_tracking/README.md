# Timed trajectory tracking

Code and data of the timed trajectory-tracking benchmark (Sec. 4.3 of the paper; Table 2,
and Figure 9).

```
trajectory_tracking/
  trajectories/bball_*.npz   the 1,300 reference trajectories
  trajectories/index.csv     length, mean speed and source of every trajectory
  prepare_basketball.py      builds both from the Sports-Traj basketball dataset
  evaluate.py                MPPI tracking with the backoff protocol
  calibrate.py               measures a single-goal policy's v(d_s) calibration and top speed
  score.py                   clean rates, backoff statistics, timing and distance errors, Figure 9
```
The MPPI speed planner itself runs inside the simulation environment
(`phc/env/tasks/mppi_planner.py`, used by `phc/env/tasks/humanoid_path_follow.py`).

## Protocol

The reference prescribes vertex *j* at time *t_j = j / 30* s (one vertex per control step)
within a corridor of half-width *B* = 1.0 m. At every step an MPPI planner chooses the speed
that best keeps the agent on schedule and passes it through the method's own interface: the
lookahead distance `d_s` via the measured calibration `v(d_s)` for single-goal policies, the
waypoint spacing for window policies, the speed command for velocity-command policies. The
planned speed is capped at the method's realized top speed (`v_cap` in
`experiments/methods.py`).

A run is **clean** if every vertex is visited within *B*, the agent never leaves the
corridor, and it does not fall. After a failed attempt the speed cap is lowered by 25 %
(floor 1.2 m/s) in a 5 m window around the failure point, and from the fourth attempt on
along the whole trajectory up to that point; at most 6 attempts are made.

```bash
# all 1,300 trajectories, three methods, one evaluation seed (resumable)
python trajectory_tracking/evaluate.py --methods solo pacer pulse --seed 42 --gpus 0 1 2
# Table 2 / Figure 9 from three seeds
python trajectory_tracking/score.py --methods solo pacer pulse --seeds 42 43 44 --plot clean_rate.pdf
```

`evaluate.py` writes, under `runs/trajectory_tracking/seed<seed>/<method>/`: the recording of
the last attempt of each trajectory (`<trajectory>/*.npz`), `attempts.jsonl` (the corridor
check of every attempt), `results.jsonl` (attempts and outcome per trajectory),
`speed_caps/` (the per-arc speed cap in force after backoff) and `logs/`.
One trajectory takes 20 s to 2.5 min depending on the number of attempts; a full pass of one
method over the 1,300 trajectories takes 3 to 10 hours on one RTX 6000 Ada GPU with 7 parallel
rollouts.

`score.py` reports the first-attempt and final clean rates within the shared training range
(0.5-5.5 m/s), beyond it (5.5-7.0 m/s) and overall, the mean number of attempts of clean
runs, the speed-cap reduction of backed-off runs, and the per-vertex arrival-time error and
distance error on the trajectories that all listed methods track cleanly.

### Calibrating a retrained policy

```bash
python trajectory_tracking/calibrate.py solo --checkpoint runs/retrained/solo.pth \
    --save runs/retrained/calibration.json --gpu 0
```
runs the policy on a straight course at fixed lookahead distances of 1 to 7 m, fits
`v(d_s) = a2 d_s^2 + a1 d_s + a0` to the realized cruise speeds and stores the coefficients
and the top speed. `evaluate.py --checkpoints runs/retrained` then plans with these values
instead of those of the released checkpoint (`calibration` and `v_cap` in
`experiments/methods.py`).

## Data: 1,300 basketball trajectories

The references are 1,300 trajectories from the Sports-Traj basketball dataset, speed-balanced:
100 trajectories per 0.5 m/s mean-speed bin from 0.5 to 7.0 m/s. The files in
`trajectory_tracking/trajectories/` are the exact references behind every trajectory-tracking
number in the paper.

### File format

`trajectory_tracking/trajectories/bball_0000.npz` to `bball_1299.npz`, one trajectory per file:

| key | type | meaning |
|---|---|---|
| `ref_xy` | float32, shape (n, 2) | planar positions in metres, one vertex per source frame, first vertex at the origin |
| `n` | int64 | number of vertices |
| `arc` | float64 | path length of `ref_xy` in metres |
| `dur` | float64 | `n / 25` seconds |
| `vmean` | float64 | `arc / dur` in m/s; the quantity the speed bins are defined on |
| `key` | str | file stem, `bball_XXXX` |

Files are numbered in draw order, so each block of 100 consecutive files is one speed bin.

| mean-speed bin (m/s) | files | count | mean arc length (m) | mean duration (s) | candidates in bin |
|---|---|---|---|---|---|
| 0.5 – 1.0 | `bball_0000` – `bball_0099` | 100 | 2.70 | 3.23 | 180 |
| 1.0 – 1.5 | `bball_0100` – `bball_0199` | 100 | 4.21 | 3.33 | 452 |
| 1.5 – 2.0 | `bball_0200` – `bball_0299` | 100 | 6.47 | 3.61 | 780 |
| 2.0 – 2.5 | `bball_0300` – `bball_0399` | 100 | 8.07 | 3.57 | 999 |
| 2.5 – 3.0 | `bball_0400` – `bball_0499` | 100 | 10.23 | 3.73 | 1,152 |
| 3.0 – 3.5 | `bball_0500` – `bball_0599` | 100 | 11.82 | 3.64 | 1,342 |
| 3.5 – 4.0 | `bball_0600` – `bball_0699` | 100 | 13.17 | 3.51 | 1,362 |
| 4.0 – 4.5 | `bball_0700` – `bball_0799` | 100 | 14.89 | 3.51 | 1,292 |
| 4.5 – 5.0 | `bball_0800` – `bball_0899` | 100 | 16.30 | 3.44 | 1,161 |
| 5.0 – 5.5 | `bball_0900` – `bball_0999` | 100 | 17.51 | 3.35 | 913 |
| 5.5 – 6.0 | `bball_1000` – `bball_1099` | 100 | 18.21 | 3.18 | 669 |
| 6.0 – 6.5 | `bball_1100` – `bball_1199` | 100 | 19.53 | 3.12 | 424 |
| 6.5 – 7.0 | `bball_1200` – `bball_1299` | 100 | 20.70 | 3.08 | 212 |
| all | | 1,300 | 12.60 | 3.41 | 10,938 |

Over the whole set `n` ranges from 75 to 125 vertices (`dur` 3.0 to 5.0 s), `arc` from 2.0 to
26.0 m and `vmean` from 0.60 to 6.99 m/s.


### Index into the basketball dataset

`trajectories/index.csv` gives the source of every trajectory in the Sports-Traj basketball
base dataset (`train.npz`, `test.npz`):

| column | meaning |
|---|---|
| `trajectory` | file stem, `bball_XXXX` |
| `split` | source file, `train` or `test` |
| `first_clip`, `last_clip` | range of consecutive 50-frame clips (0-based row indices of the source array) that were stitched into the sequence |
| `agent` | agent index within a frame (0-based) |
| `frames` | number of frames of the stitched sequence, equal to `n` |
| `length_m`, `mean_speed_mps` | `arc` and `vmean` of the trajectory file, rounded to 0.01 |

`prepare_basketball.py` stitches overlapping clips, despikes and smooths each path, applies
a quality gate, and draws 100 trajectories per speed bin; its constants are listed at the top
of the script.


### Regenerate and check

Download the Sports-Traj basketball base dataset (`train.npz`, `test.npz`) from the
[UniTraj repository](https://github.com/colorfulfuture/UniTraj-pytorch), for example into
`data/Sports-Traj/datasets/base_datasets/basketball/`. From the repository root:

```bash
# compare a fresh regeneration with the shipped files; writes nothing
python trajectory_tracking/prepare_basketball.py \
    --sports-traj data/Sports-Traj/datasets/base_datasets/basketball --check

# write a fresh copy (default: trajectory_tracking/trajectories_regenerated/)
python trajectory_tracking/prepare_basketball.py \
    --sports-traj data/Sports-Traj/datasets/base_datasets/basketball --out <dir>
```

`--check` reports how many of the 1,300 shipped files are reproduced bit-identically (every
array, including dtype), whether `index.csv` matches and, if any file differs, the largest
absolute deviation. With Python 3.8,
NumPy 1.21.1 and SciPy 1.10.1 it prints
`1300/1300 shipped trajectories reproduced bit-identically`. `--out` refuses to write into a
non-empty directory, so the shipped files cannot be overwritten. A run takes about 35 s.


### Source

The trajectories are derived from the basketball base dataset released with Sports-Traj /
UniTraj (Xu and Fu, ICLR 2025, https://github.com/colorfulfuture/UniTraj-pytorch), whose
base data is provided by Stats Perform. The files here contain only origin-shifted,
smoothed 2-D paths. We did not find a license for the base data. If distributing these
paths conflicts with its terms, please email the authors (addresses are in the paper) and we
will remove them. If you use them, please cite:

```bibtex
@inproceedings{xu2025sportstraj,
  title     = {Sports-Traj: A Unified Trajectory Generation Model for Multi-Agent Movement in Sports},
  author    = {Yi Xu and Yun Fu},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  year      = {2025},
  url       = {https://openreview.net/forum?id=9aTZf71uiD}
}
```
