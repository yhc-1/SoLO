# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Path following at matched commanded speed (Sec. 4.2).

Every method is commanded at the same speed V. Goal and window policies are
given the reference point that advances along the course at V; the PULSE
pipeline is given V as its speed command and steers by pure pursuit with a
4 m lookahead. All use the same Stanley off-path correction. One recording is
written per (method, course, V, seed):

    <out>/<method>/<course>_v<V>_s<seed>/*.npz

    python path_following/evaluate.py --methods solo pacer pulse --gpus 0 1 2
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import launch                                   # noqa: E402
from experiments.methods import METHODS                          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOOKAHEAD = 4
EPISODE_LENGTH = 3000
SCORED_KEYS = ["root_pos", "path_xy", "path_s", "path_total_len"]      # what path_following/score.py reads


def course_files(names):
    files = sorted(glob.glob(f"{HERE}/courses/geometry/*.npz") + glob.glob(f"{HERE}/courses/bezier/*.npz"))
    if names:
        files = [f for f in files if os.path.basename(f)[:-4] in names]
    return files


def overrides(method, course, speed):
    """Hydra overrides of one matched-speed rollout."""
    common = [f"env.course_file={course}", f"env.lookahead_min={LOOKAHEAD}", f"env.lookahead_max={LOOKAHEAD}",
              "env.stanley_gain=1.0"]
    if METHODS[method]["interface"] == "speed_command":      # the speed command is the interface itself
        return common + [f"env.cruise_speed={speed}"]
    return common + ["env.time_indexed=True", f"env.reference_speed={speed}"]


def run_one(method, course, speed, seed, out, gpu, checkpoints=None, compact=False):
    name = os.path.basename(course)[:-4]
    tag = f"{name}_v{speed}_s{seed}"
    run_dir = f"{out}/{method}/{tag}"
    if glob.glob(f"{run_dir}/*.npz"):
        return True
    launch.rollout(method, run_dir, gpu, seed, EPISODE_LENGTH, overrides(method, course, speed),
                   tag=f"pf_{method}_{tag}", log_path=f"{run_dir}/rollout.log", timeout=1800,
                   checkpoint_path=f"{checkpoints}/{method}.pth" if checkpoints else None)
    recordings = glob.glob(f"{run_dir}/*.npz")
    if compact:
        for f in recordings:
            episode = np.load(f, allow_pickle=True)
            np.savez_compressed(f, **{k: episode[k] for k in SCORED_KEYS})
    return bool(recordings)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["solo", "pacer", "pulse"], choices=list(METHODS))
    ap.add_argument("--courses", nargs="*", default=None, help="course names (default: all 50)")
    ap.add_argument("--speeds", nargs="+", type=float, default=[2.0, 3.0, 4.0, 5.0, 5.5])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    ap.add_argument("--gpus", nargs="+", type=int, default=[0])
    ap.add_argument("--jobs-per-gpu", type=int, default=3)
    ap.add_argument("--out", default="runs/path_following")
    ap.add_argument("--checkpoints", default=None,
                    help="directory holding <method>.pth (default: the released checkpoints/)")
    ap.add_argument("--compact", action="store_true",
                    help="keep only the arrays the scorer reads (root position and the course) in each recording")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    jobs = [(lambda gpu, m=m, c=c, v=v, s=s: run_one(m, c, v, s, out, gpu, a.checkpoints, a.compact))
            for m in a.methods for c in course_files(a.courses) for v in a.speeds for s in a.seeds]
    print(f"{len(jobs)} rollouts -> {out}", flush=True)
    failed = sum(not ok for ok in launch.run_jobs(jobs, a.gpus, a.jobs_per_gpu))
    print(f"finished, {failed} rollouts without a recording" + (" (see rollout.log in their folders)" if failed else ""))
    raise SystemExit(1 if failed else 0)
