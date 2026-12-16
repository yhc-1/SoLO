# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Score the path-following recordings written by path_following/evaluate.py.

A run completes if it covers at least 90 % of the course arc length and does
not fall. Per method and commanded speed V the script reports the completion
rate and the mean cross-track error (CTE) of completing runs, both averaged
over evaluation seeds (Tables 1, 3 and 4), and draws the
CTE-vs-finish-time figure on the courses completed by all plotted methods.

    python path_following/score.py --methods solo pacer pulse
    python path_following/score.py --methods solo pacer pulse --pareto pareto.pdf
"""
import argparse
import glob
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.methods import METHODS      # noqa: E402

FPS = 30.0
ARC_COMPLETE = 0.9      # fraction of the course that must be covered
FALL_HEIGHT = 0.6       # pelvis height (m) at the last frame below which the run counts as a fall
RUN_NAME = re.compile(r"^(?P<course>.+)_v(?P<v>[0-9.]+)_s(?P<seed>\d+)$")


def project_to_path(pos, path, path_s, back=2.0, forward=4.0):
    """Arc length and distance of each position's projection onto the course.

    The projection of frame t is searched within [s(t-1) - back, s(t-1) + forward]
    so that self-crossing courses cannot be short-cut.
    """
    s, cte = np.zeros(len(pos)), np.zeros(len(pos))
    first = max(int(np.searchsorted(path_s, 10.0)), 2)
    d = np.linalg.norm(path[:first] - pos[0][None], axis=-1)
    i = int(np.argmin(d))
    s[0], cte[0] = path_s[i], d[i]
    for t in range(1, len(pos)):
        lo = int(np.searchsorted(path_s, s[t - 1] - back))
        hi = int(np.searchsorted(path_s, s[t - 1] + forward)) + 1
        d = np.linalg.norm(path[lo:hi] - pos[t][None], axis=-1)
        i = int(np.argmin(d))
        s[t], cte[t] = path_s[lo + i], d[i]
    return s, cte


def score_run(run_dir):
    """Metrics of one recorded run, or None if there is no recording."""
    files = sorted(glob.glob(f"{run_dir}/*.npz"))
    if not files:
        return None
    e = np.load(files[0], allow_pickle=True)
    pos = e["root_pos"][:, :2].astype(np.float64)
    total = float(e["path_total_len"])
    s, cte = project_to_path(pos, e["path_xy"], e["path_s"])
    arc_frac = float(np.max(s)) / max(total, 1e-9)
    height = float(e["root_pos"][-1, 2])
    reached = np.where(s >= ARC_COMPLETE * total)[0]
    return dict(arc_frac=arc_frac, cte=float(cte.mean()), end_height=height,
                complete=arc_frac >= ARC_COMPLETE and height >= FALL_HEIGHT,
                finish=float(reached[0]) / FPS if len(reached) else float("nan"))


def load(root, methods, seeds=None, workers=16):
    """Score every run of the given methods: {method: [(course, V, seed, metrics), ...]}."""
    index = []
    for m in methods:
        for d in sorted(glob.glob(f"{root}/{m}/*")):
            name = RUN_NAME.match(os.path.basename(d))
            if name and (seeds is None or int(name["seed"]) in seeds):
                index.append((m, name["course"], float(name["v"]), int(name["seed"]), d))
    with Pool(workers) as pool:
        scores = pool.map(score_run, [x[-1] for x in index], chunksize=16)
    runs = {m: [] for m in methods}
    for (m, course, v, seed, _), sc in zip(index, scores):
        if sc is not None:
            runs[m].append((course, v, seed, sc))
    return runs


def summary(runs):
    """Per speed: completion % and CTE of completing runs, each averaged over evaluation seeds.

    The standard deviation of the completion rate is the population standard deviation over seeds.
    """
    out = {}
    for v in sorted({r[1] for r in runs}):
        rv = [r for r in runs if r[1] == v]
        completion, cte = [], []
        for seed in sorted({r[2] for r in rv}):
            rs = [r[3] for r in rv if r[2] == seed]
            completion.append(100 * np.mean([x["complete"] for x in rs]))
            if any(x["complete"] for x in rs):
                cte.append(np.mean([x["cte"] for x in rs if x["complete"]]))
        out[v] = dict(completion=float(np.mean(completion)),
                      std=float(np.std(completion)) if len(completion) > 1 else None,
                      cte=float(np.mean(cte)) if cte else float("nan"), runs=len(rv), seeds=len(completion))
    return out


def pareto(runs, methods, out_file, speeds=(2.0, 3.0, 4.0, 5.0)):
    """CTE vs finish time per method and speed, averaged over the courses all methods complete."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_course = {}           # (method, V, course) -> (mean finish, mean CTE) over completing seeds
    for m in methods:
        for course, v, _, sc in runs[m]:
            if sc["complete"]:
                per_course.setdefault((m, v, course), []).append((sc["finish"], sc["cte"]))
    per_course = {k: np.mean(x, axis=0) for k, x in per_course.items()}
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    colors = ["#d62728", "#1f77b4", "#4e9a6c", "#9467bd", "#8c564b"]
    for m, color in zip(methods, colors):
        points = []
        for v in speeds:
            courses = {c for (mm, vv, c) in per_course if vv == v}
            common = [c for c in sorted(courses) if all((mm, v, c) in per_course for mm in methods)]
            if common:
                finish, cte = np.mean([per_course[(m, v, c)] for c in common], axis=0)
                points.append((finish, cte, v, len(common)))
                print(f"  {METHODS[m]['label']:18s} V={v:g}: finish {finish:5.1f} s  CTE {cte:.3f} m  ({len(common)} common courses)")
        if points:
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            ax.plot(xs, ys, "-o", color=color, lw=1.4, ms=6, mec="white", label=METHODS[m]["label"])
            for x, y, v, _ in points:
                ax.annotate(f"V={v:g}", (x, y), textcoords="offset points", xytext=(6, 5), fontsize=6.5, color=color)
    ax.set_xlabel("finish time (s)")
    ax.set_ylabel("mean cross-track error (m)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(out_file, bbox_inches="tight")
    print(f"wrote {out_file}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs/path_following")
    ap.add_argument("--methods", nargs="+", default=["solo", "pacer", "pulse"], choices=list(METHODS))
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="default: every seed found")
    ap.add_argument("--pareto", default=None, metavar="FILE", help="also draw the CTE-vs-finish-time figure")
    a = ap.parse_args()
    runs = load(a.root, a.methods, set(a.seeds) if a.seeds else None)
    print(f"{'method':20s} {'V':>4s} {'completion %':>14s} {'CTE (m)':>8s} {'runs':>5s} {'seeds':>5s}")
    for m in a.methods:
        for v, r in summary(runs[m]).items():
            comp = f"{r['completion']:5.1f}" + (f" +- {r['std']:.1f}" if r["std"] is not None else "       ")
            print(f"{METHODS[m]['label']:20s} {v:4g} {comp:>14s} {r['cte']:8.3f} {r['runs']:5d} {r['seeds']:5d}")
    if a.pareto:
        pareto(runs, a.methods, a.pareto)
