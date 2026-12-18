# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Race demo: every method runs a walled course at several commanded speeds; the fastest to the end wins.

The course is a corridor 2.5 m wide around a course of the path-following benchmark. One rollout is run per
(method, commanded speed). A scripted player steers at a point ahead on the centre line (0.6 s of travel at the
commanded speed, between 1.5 and 2.5 m, to 1 m further) and holds the commanded speed. All methods receive this
same direction and speed (see phc/env/tasks/drive.py). After a fall or a touch of a wall the humanoid restarts
at rest on the centre line, which costs RESTART_HOLD seconds.

    python demo/race.py --course bezier100_s1216 --gpus 0 1 2 --plot race.png

Recordings: <out>/<course>/<method>/v<speed>/*.npz, one per stretch between restarts.
"""
import argparse
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments import launch                                                   # noqa: E402
from experiments.methods import DEFAULT_CALIBRATION, METHODS                     # noqa: E402

FPS = 30                 # control steps per second
HALF_WIDTH = 1.25        # m, from the centre line to the walls
RESTART_HOLD = 2.0       # s added to the time of a run for every restart
RESTART_WINDOW = 8       # the restart point is searched on the last 8 m of centre line
SPEEDS = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]
COLORS = {"solo": "#d62728", "pacer": "#1f77b4", "pulse": "#2ca02c"}


def course_route(name):
    """Centre line of a benchmark course with a point every metre, moved to start at the origin heading +x."""
    files = glob.glob(os.path.join(ROOT, "path_following", "courses", "*", name + ".npz"))
    if not files:
        raise SystemExit(f"no course named {name} (see path_following/courses/index.csv)")
    xy = np.load(files[0])["ref_xy"].astype(np.float64)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    at = np.linspace(0.0, s[-1], int(round(s[-1])) + 1)
    xy = np.c_[np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])] - xy[0]
    a = -np.arctan2(xy[1, 1], xy[1, 0])
    route = np.c_[np.cos(a) * xy[:, 0] - np.sin(a) * xy[:, 1], np.sin(a) * xy[:, 0] + np.cos(a) * xy[:, 1]]
    return route, float(s[-1])


def run_one(method, course, speed, out, gpu, seed):
    """One rollout of `method` on the course at one commanded speed."""
    run_dir = f"{out}/{course}/{method}/v{speed:g}"
    if glob.glob(f"{run_dir}/*.npz"):
        return True
    os.makedirs(run_dir, exist_ok=True)
    route, length = course_route(course)
    steps = int((1.3 * length / 2.0 + 20.0) * FPS)                  # time budget of the run
    np.savez(f"{run_dir}/drive.npz", route=route, speed=speed, aim_radius=float(np.clip(0.6 * speed, 1.5, 2.5)),
             half_width=HALF_WIDTH, restart_window=RESTART_WINDOW, steps=steps)
    a2, a1, a0 = METHODS[method].get("calibration", DEFAULT_CALIBRATION)
    launch.rollout(method, run_dir, gpu, seed, steps + 10,
                   [f"env.drive_file={run_dir}/drive.npz", f"env.speed_calibration=[{a2},{a1},{a0}]"],
                   tag=f"race_{method}", log_path=f"{run_dir}/rollout.log", timeout=1800, episodes=200)
    return bool(glob.glob(f"{run_dir}/race_*.npz"))


def result(run_dir):
    """Time, restarts, whether the end was reached, and the track on the course of one run."""
    files = sorted(glob.glob(f"{run_dir}/race_*.npz"))
    if not files:
        return None
    points = len(np.load(f"{run_dir}/drive.npz")["route"]) - 1
    steps, track = 0, []
    for f in files:
        e = np.load(f, allow_pickle=True)
        steps += int(e["ep_len"])
        c, s = np.cos(float(e["drive_angle"][0])), np.sin(float(e["drive_angle"][0]))
        xy = e["root_pos"][:, :2].astype(np.float64)
        track.append(e["drive_offset"][0] + np.c_[c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]])
    restarts = len(files) - 1
    return dict(time=steps / FPS + RESTART_HOLD * restarts, restarts=restarts,
                finished=int(e["drive_point"][-1]) >= points, track=track)


def plot(route, results, path):
    """Top view: the walls of the course and the track of every run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tangent = np.gradient(route, axis=0)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]] / np.linalg.norm(tangent, axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 9))
    for side in (-1.0, 1.0):
        ax.plot(*(route + side * HALF_WIDTH * normal).T, color="0.3", lw=1.5)
    for (method, speed), r in results.items():
        for k, xy in enumerate(r["track"]):
            ax.plot(*xy.T, color=COLORS.get(method, "k"), lw=0.8, alpha=0.6,
                    label=METHODS[method]["label"] if k == 0 and speed == min(s for m, s in results if m == method) else None)
    ax.plot(*route[0], "ko", ms=6)
    ax.plot(*route[-1], "k*", ms=12)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--course", default="bezier100_s1216", help="a name of path_following/courses/index.csv")
    ap.add_argument("--methods", nargs="+", default=["solo", "pacer", "pulse"], choices=list(METHODS))
    ap.add_argument("--speeds", nargs="+", type=float, default=SPEEDS, help="commanded speeds (m/s)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpus", nargs="+", type=int, default=[0])
    ap.add_argument("--jobs-per-gpu", type=int, default=1)
    ap.add_argument("--out", default="runs/demo_race")
    ap.add_argument("--plot", default=None, help="write a top view of all runs to this file")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    runs = [(m, v) for m in a.methods for v in a.speeds]
    jobs = [(lambda gpu, m=m, v=v: run_one(m, a.course, v, out, gpu, a.seed)) for m, v in runs]
    print(f"{len(jobs)} rollouts -> {out}/{a.course}", flush=True)
    failed = sum(not ok for ok in launch.run_jobs(jobs, a.gpus, a.jobs_per_gpu, report_every=4))
    results = {(m, v): result(f"{out}/{a.course}/{m}/v{v:g}") for m, v in runs}
    results = {k: r for k, r in results.items() if r is not None}
    ranked = sorted(results.items(), key=lambda kr: (not kr[1]["finished"], kr[1]["time"]))
    print(f"\n{a.course}: time to the end, {RESTART_HOLD:g} s per restart included")
    print(f"{'rank':>4}  {'method':12s} {'speed':>8}  {'time':>8}  restarts")
    for rank, ((m, v), r) in enumerate(ranked, 1):
        time = f"{r['time']:6.1f} s" if r["finished"] else "  not finished"
        print(f"{rank:4d}  {METHODS[m]['label']:12s} {v:4g} m/s  {time:>8}  {r['restarts']:3d}")
    if a.plot:
        plot(course_route(a.course)[0], results, a.plot)
    raise SystemExit(1 if failed else 0)
