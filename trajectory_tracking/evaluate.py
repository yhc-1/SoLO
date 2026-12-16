# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Timed trajectory tracking of the basketball trajectories (Sec. 4.3).

The reference prescribes vertex j at time j/30 s. An MPPI high level plans speed
against that schedule through each method's own interface, capped at the
method's realized top speed. A run is clean if every vertex is visited within
the corridor bound, the agent never leaves the corridor and it does not fall.
After a failed attempt the speed cap is lowered by 25 % (floor 1.2 m/s) in a
window around the failure point and, from the fourth attempt on, along the
whole trajectory up to that point (at most 6 attempts).

    <out>/seed<seed>/<method>/<trajectory>/*.npz      recording of the last attempt
    <out>/seed<seed>/<method>/attempts.jsonl          one line per attempt
    <out>/seed<seed>/<method>/results.jsonl           one line per trajectory

    python trajectory_tracking/evaluate.py --methods solo pacer pulse --seed 42 --gpus 0 1 2
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import launch                                           # noqa: E402
from experiments.methods import DEFAULT_CALIBRATION, METHODS, use_calibration_of      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BOUND = 1.0            # corridor bound B (m)
MAX_ATTEMPTS = 6
CAP_FLOOR = 1.2        # m/s


def corridor_check(run_dir, bound=BOUND):
    """Check the recorded run against the corridor.

    Returns (steps, end_reached, in_corridor, violation_arc, fall_arc, fell), or None without a recording.
    """
    files = sorted(glob.glob(f"{run_dir}/*.npz"))
    if not files:
        return None
    e = np.load(files[0], allow_pickle=True)
    pos = e["root_pos"][:, :2].astype(np.float64)
    path = e["path_xy"].astype(np.float64)
    s = e["path_s"].astype(np.float64)
    d = np.linalg.norm(path[:, None, :] - pos[None, :, :], axis=-1)      # (vertices, steps)
    covered = d.min(axis=1) <= bound                                     # every vertex visited
    excursion = d.min(axis=0)                                            # agent distance to the path
    inside = bool((excursion <= bound).all())
    if not covered.all():
        violation_arc = float(s[int(np.argmax(~covered))])
    elif not inside:
        violation_arc = float(s[int(np.argmin(d[:, int(np.argmax(excursion > bound))]))])
    else:
        violation_arc = -1.0
    end_reached = bool(d[-1].min() <= max(bound, 0.75))
    fell = bool(e["root_pos"][-1, 2] < 0.5)
    fall_arc = float(s[int(np.argmin(np.linalg.norm(path - pos[-1][None], axis=-1)))])
    return len(pos), end_reached, bool(covered.all()) and inside, violation_arc, fall_arc, fell


def overrides(method, traj_file, cap_file, seed=42):
    """Hydra overrides of one timed-tracking rollout."""
    m = METHODS[method]
    a2, a1, a0 = m.get("calibration", DEFAULT_CALIBRATION)
    args = [f"env.course_file={traj_file}", "env.timed_tracking=True", f"env.speed_cap={m['v_cap']}",
            f"env.speed_calibration=[{a2},{a1},{a0}]", f"env.mppi_seed={seed}"]
    if cap_file:
        args.append(f"env.speed_cap_file={cap_file}")
    return args


def track(method, traj_file, out, seed, gpu, max_attempts=MAX_ATTEMPTS, checkpoints=None):
    """Track one trajectory with the backoff protocol; returns the result record."""
    name = os.path.basename(traj_file)[:-4]
    ref = np.load(traj_file)
    arc, n = float(ref["arc"]), int(ref["n"])
    episode_length = int(max(n + 120, arc / CAP_FLOOR * 30 + 120))
    base = f"{out}/seed{seed}/{method}"
    run_dir, cap_file = f"{base}/{name}", f"{base}/speed_caps/{name}.npz"
    os.makedirs(os.path.dirname(cap_file), exist_ok=True)
    cap = None                                    # per-arc speed cap (s, v) after backoff
    result = dict(trajectory=name, attempts=max_attempts, clean=False, steps=None)
    for attempt in range(max_attempts):
        for f in glob.glob(f"{run_dir}/*.npz"):
            os.remove(f)
        launch.rollout(method, run_dir, gpu, seed, episode_length,
                       overrides(method, traj_file, cap_file if cap else None, seed),
                       tag=f"track_{name}", log_path=f"{base}/logs/{name}_attempt{attempt}.log", timeout=420,
                       checkpoint_path=f"{checkpoints}/{method}.pth" if checkpoints else None)
        check = corridor_check(run_dir)
        with open(f"{base}/attempts.jsonl", "a") as fh:
            fh.write(json.dumps(dict(trajectory=name, attempt=attempt,
                                     check=None if check is None else [float(x) for x in check])) + "\n")
        if check is None:
            continue
        steps, end_reached, in_corridor, violation_arc, fall_arc, fell = check
        result.update(attempts=attempt + 1, steps=steps)
        if end_reached and in_corridor and not fell:
            result["clean"] = True
            break
        trouble = violation_arc if not in_corridor else fall_arc
        if cap is None:
            s = np.linspace(0.0, arc, max(8, int(arc) + 1)).astype(np.float32)
            v = np.full(len(s), float(METHODS[method]["v_cap"]), np.float32)
        else:
            s, v = cap
        lower = (s >= trouble - 3.0) & (s <= trouble + 2.0)
        if not lower.any():
            lower = np.zeros(len(s), bool)
            lower[int(np.abs(s - trouble).argmin())] = True
        if attempt >= 3:
            lower = s <= trouble + 2.0
        v = v.copy()
        v[lower] = np.maximum(v[lower] * 0.75, CAP_FLOOR)
        cap = (s, v.astype(np.float32))
        np.savez(cap_file, s=cap[0], v=cap[1])
    with open(f"{base}/results.jsonl", "a") as fh:
        fh.write(json.dumps(result) + "\n")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["solo", "pacer", "pulse"], choices=list(METHODS))
    ap.add_argument("--trajectories", nargs="*", default=None, help="trajectory names (default: all 1,300)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpus", nargs="+", type=int, default=[0])
    ap.add_argument("--jobs-per-gpu", type=int, default=3)
    ap.add_argument("--out", default="runs/trajectory_tracking")
    ap.add_argument("--checkpoints", default=None,
                    help="directory holding <method>.pth and, for retrained single-goal policies, calibration.json "
                         "(default: the released checkpoints/)")
    a = ap.parse_args()
    if a.checkpoints:
        use_calibration_of(a.checkpoints)
    out = os.path.abspath(a.out)
    trajs = sorted(glob.glob(f"{HERE}/trajectories/bball_*.npz"))
    if a.trajectories:
        trajs = [t for t in trajs if os.path.basename(t)[:-4] in a.trajectories]
    done = set()
    for m in a.methods:
        f = f"{out}/seed{a.seed}/{m}/results.jsonl"
        if os.path.exists(f):
            done |= {(m, json.loads(l)["trajectory"]) for l in open(f)}
    jobs = [(lambda gpu, m=m, t=t: track(m, t, out, a.seed, gpu, checkpoints=a.checkpoints))
            for t in trajs for m in a.methods if (m, os.path.basename(t)[:-4]) not in done]
    print(f"{len(jobs)} trajectories x methods -> {out}/seed{a.seed}", flush=True)
    results = list(launch.run_jobs(jobs, a.gpus, a.jobs_per_gpu))
    unrecorded = sum(r["steps"] is None for r in results)
    print(f"finished, {sum(r['clean'] for r in results)}/{len(jobs)} clean"
          + (f", {unrecorded} without a recording (see logs/)" if unrecorded else ""))
    raise SystemExit(1 if unrecorded else 0)
