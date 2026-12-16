# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Speed calibration v(d_s) of a single-goal policy (Sec. 3, "High-Level Planners").

The policy follows a 300 m straight with the goal a fixed lookahead d_s ahead, once per d_s. Its cruise speed
is the median planar root speed of an episode without the first 120 and the last 40 control steps, averaged
over the two recorded episodes. A quadratic v(d_s) = a2 d_s^2 + a1 d_s + a0 is fitted to the sweep; the top
cruise speed is the method's speed cap in trajectory tracking. Both go into experiments/methods.py, or, with
--save, into a calibration.json next to retrained weights (read by the --checkpoints option of the evaluators).

    <out>/ds<d_s>/*.npz      recordings of the two episodes at lookahead d_s

    python trajectory_tracking/calibrate.py solo --gpu 0
    python trajectory_tracking/calibrate.py solo --checkpoint runs/train/solo_seed42/Humanoid.pth --gpu 0
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import launch                                           # noqa: E402
from experiments.methods import METHODS                                  # noqa: E402

STRAIGHT_LENGTH = 300      # m
EPISODE_LENGTH = 600       # control steps
EPISODES = 2
SEED = 42
MIN_STEPS = 200            # shorter episodes are not used
SKIP_START, SKIP_END = 120, 40


def sweep_one(method, lookahead, out, gpu, checkpoint_path=None):
    """Record the episodes at one lookahead; returns the cruise speed (m/s), or nan without a usable episode."""
    run_dir = f"{out}/ds{lookahead:g}"
    for f in glob.glob(f"{run_dir}/*.npz"):
        os.remove(f)
    launch.rollout(method, run_dir, gpu, SEED, EPISODE_LENGTH,
                   [f"env.straight_length={STRAIGHT_LENGTH}", f"env.lookahead_min={lookahead}",
                    f"env.lookahead_max={lookahead}"],
                   tag=f"calib_ds{lookahead:g}", log_path=f"{run_dir}/rollout.log", timeout=1800,
                   checkpoint_path=checkpoint_path, episodes=EPISODES)
    cruise = []
    for f in sorted(glob.glob(f"{run_dir}/*.npz")):
        speed = np.linalg.norm(np.load(f, allow_pickle=True)["root_vel"][:, :2].astype(np.float64), axis=-1)
        if len(speed) > MIN_STEPS:
            cruise.append(float(np.median(speed[SKIP_START:-SKIP_END])))
    return float(np.mean(cruise)) if cruise else float("nan")


if __name__ == "__main__":
    single_goal = [m for m in METHODS if METHODS[m]["interface"] == "goal"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=single_goal)
    ap.add_argument("--lookaheads", nargs="+", type=float, default=[1, 2, 3, 4, 5, 6, 7], help="d_s values (m)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: runs/calibration/<method>")
    ap.add_argument("--checkpoint", default=None, help="policy to calibrate (default: checkpoints/<method>.pth)")
    ap.add_argument("--save", default=None, metavar="JSON",
                    help="also store the result in this file, e.g. <checkpoint dir>/calibration.json")
    a = ap.parse_args()
    out = os.path.abspath(a.out or f"runs/calibration/{a.method}")
    d_s = np.array(a.lookaheads, float)
    v = np.array([sweep_one(a.method, d, out, a.gpu, a.checkpoint) for d in a.lookaheads])
    for d, speed in zip(d_s, v):
        print(f"d_s = {d:g} m: cruise speed {speed:.3f} m/s")
    if np.isnan(v).any():
        raise SystemExit(f"no usable episode for some lookaheads (logs: {out}/ds*/rollout.log)")
    if len(v) < 3:
        raise SystemExit(0)                       # too few lookaheads for the quadratic fit
    a2, a1, a0 = (float(c) for c in np.polyfit(d_s, v, 2))
    residual = v - np.polyval([a2, a1, a0], d_s)
    r2 = 1.0 - float(np.sum(residual**2) / np.sum((v - v.mean()) ** 2))
    print(f"R^2 = {r2:.4f}; entries for \"{a.method}\" in experiments/methods.py:")
    print(f"    v_cap={float(v.max()):.2f},")
    print(f"    calibration=({a2!r}, {a1!r}, {a0!r}),")
    if a.save:
        stored = json.load(open(a.save)) if os.path.exists(a.save) else {}
        stored[a.method] = dict(v_cap=round(float(v.max()), 2), calibration=[a2, a1, a0])
        json.dump(stored, open(a.save, "w"), indent=1)
