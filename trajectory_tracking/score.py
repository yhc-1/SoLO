# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Score the timed-tracking recordings written by trajectory_tracking/evaluate.py.

Per trajectory, from the recording of the last attempt:
  clean          every vertex visited within the corridor bound, the agent never
                 outside the corridor, no fall
  first attempt  clean without any backoff
  |dt|           per-vertex arrival-time error: vertex j is reached at the first
                 frame, not earlier than the arrival at vertex j-1, within the
                 bound of it; compared with its scheduled time j/30 s
  distance       distance between the agent and vertex j at the scheduled time
A trajectory without a recording counts as not clean. Errors are averaged over
the common success set (trajectories every listed method tracks cleanly). Rates
are reported as mean +- standard deviation over evaluation seeds (Table 2 and
Figure 9).

    python trajectory_tracking/score.py --methods solo pacer pulse --seeds 42 43 44 --plot clean_rate.pdf
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.methods import METHODS, use_calibration_of      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BOUND = 1.0
DT = 1.0 / 30.0
BIN = 0.5
TRAINING_RANGE = 5.5      # m/s; faster trajectories are beyond every method's training range


def score_recording(run_dir):
    """(clean, mean |dt| in s, mean distance error in m) of one recording, or None."""
    files = sorted(glob.glob(f"{run_dir}/*.npz"))
    if not files:
        return None
    e = np.load(files[0], allow_pickle=True)
    pos = e["root_pos"][:, :2].astype(np.float64)
    path = e["path_xy"].astype(np.float64)
    steps, vertices = len(pos), len(path)
    d = np.linalg.norm(path[:, None, :] - pos[None, :, :], axis=-1)      # (vertices, steps)
    within = d <= BOUND
    clean = bool(within.any(axis=1).all()) and bool((d.min(axis=0) <= BOUND).all()) \
        and not bool(e["root_pos"][-1, 2] < 0.5)
    dt = np.zeros(vertices)
    arrived = 0
    for j in range(vertices):
        w = within[j, arrived:]
        arrived = arrived + int(np.argmax(w)) if w.any() else steps - 1
        dt[j] = abs(arrived - j) * DT
    at_schedule = np.minimum(np.arange(vertices), steps - 1)
    dist = np.linalg.norm(pos[at_schedule] - path, axis=-1)
    return clean, float(dt.mean()), float(dist.mean())


def load(root, methods, seeds, workers=16):
    """{seed: {method: {trajectory: dict(clean, first, dt, dist, attempts, cap_reduction)}}}"""
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{HERE}/trajectories/bball_*.npz"))
    evaluated = set()
    for seed in seeds:
        for m in methods:
            if os.path.exists(f"{root}/seed{seed}/{m}/results.jsonl"):
                evaluated.update(json.loads(line)["trajectory"] for line in open(f"{root}/seed{seed}/{m}/results.jsonl"))
    if 0 < len(evaluated) < len(names):
        print(f"scored on the evaluated trajectories: {len(evaluated)} of {len(names)}\n")
        names = sorted(evaluated)
    out = {}
    with Pool(workers) as pool:
        for seed in seeds:
            out[seed] = {}
            for m in methods:
                base = f"{root}/seed{seed}/{m}"
                attempts = {}
                if os.path.exists(f"{base}/results.jsonl"):
                    for line in open(f"{base}/results.jsonl"):
                        r = json.loads(line)
                        attempts[r["trajectory"]] = r["attempts"]
                scores = pool.map(score_recording, [f"{base}/{n}" for n in names], chunksize=32)
                per = {}
                for n, sc in zip(names, scores):
                    clean, dt, dist = sc if sc else (False, float("nan"), float("nan"))
                    k = attempts.get(n)
                    reduction = None
                    cap_file = f"{base}/speed_caps/{n}.npz"
                    if clean and k and k > 1 and os.path.exists(cap_file):
                        reduction = 1.0 - float(np.mean(np.load(cap_file)["v"])) / METHODS[m]["v_cap"]
                    per[n] = dict(clean=clean, first=clean and k == 1, dt=dt, dist=dist, attempts=k,
                                  cap_reduction=reduction)
                out[seed][m] = per
    return out


def speed_bins():
    """{trajectory: lower edge of its 0.5 m/s mean-speed bin}"""
    return {os.path.basename(f)[:-4]: float(np.floor(float(np.load(f)["vmean"]) / BIN) * BIN)
            for f in glob.glob(f"{HERE}/trajectories/bball_*.npz")}


def mean_std(values, digits=1):
    v = np.asarray(values, float)
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{v.mean():.{digits}f} +- {v.std(ddof=1):.{digits}f}"


def report(data, methods, plot=None):
    seeds = sorted(data)
    scored = set(data[seeds[0]][methods[0]])
    bins_of = {n: b for n, b in speed_bins().items() if n in scored}
    all_bins = sorted(set(speed_bins().values()))
    bins = sorted(set(bins_of.values()))
    labels = [METHODS[m]["label"] for m in methods]
    width = max(len(x) for x in labels) + 2
    subsets = [(f"{all_bins[0]:g}-{TRAINING_RANGE:g} m/s", lambda b: b < TRAINING_RANGE),
               (f"{TRAINING_RANGE:g}-{all_bins[-1] + BIN:g} m/s", lambda b: b >= TRAINING_RANGE),
               ("all", lambda b: True)]
    subsets = [(name, select) for name, select in subsets if any(select(b) for b in bins)]

    def rate(seed, m, key, select):
        return 100 * np.mean([data[seed][m][n][key] for n in bins_of if select(bins_of[n])])

    print("clean rate (%), mean +- std over seeds", seeds)
    print(f"{'subset':14s} {'':{width}s} {'first attempt':>14s} {'final':>14s}")
    for name, select in subsets:
        for m, label in zip(methods, labels):
            print(f"{name:14s} {label:{width}s} {mean_std([rate(s, m, 'first', select) for s in seeds]):>14s} "
                  f"{mean_std([rate(s, m, 'clean', select) for s in seeds]):>14s}")
    print("\nbackoff, all speeds")
    for m, label in zip(methods, labels):
        att, red = [], []
        for s in seeds:
            clean = [r for r in data[s][m].values() if r["clean"] and r["attempts"]]
            backed = [r["cap_reduction"] for r in clean if r["cap_reduction"] is not None]
            if clean:
                att.append(np.mean([r["attempts"] for r in clean]))
            if backed:
                red.append(100 * np.mean(backed))
        if att:
            print(f"  {label:{width}s} attempts of clean runs {mean_std(att, 2)}   "
                  f"speed-cap reduction of backed-off runs (%) {mean_std(red) if red else 'n/a'}")
    if len(methods) > 1:
        print("\nerrors on the common success set, mean over seeds")
        dt, dist, size = {m: [] for m in methods}, {m: [] for m in methods}, []
        for s in seeds:
            common = [n for n in bins_of if all(data[s][m][n]["clean"] for m in methods)]
            size.append(len(common))
            for m in methods if common else []:
                dt[m].append(np.mean([data[s][m][n]["dt"] for n in common]))
                dist[m].append(np.mean([data[s][m][n]["dist"] for n in common]))
        for m, label in zip(methods, labels):
            if dt[m]:
                print(f"  {label:{width}s} |dt| {np.mean(dt[m]):.2f} s   distance {np.mean(dist[m]):.2f} m")
        print(f"  common set size per seed: {size} (mean {np.mean(size):.0f})")
    print("\nfinal / first-attempt clean rate (%) per speed bin, mean over seeds")
    per_bin = {m: [] for m in methods}
    for b in bins:
        cells = []
        for m in methods:
            final = np.mean([rate(s, m, "clean", lambda x: x == b) for s in seeds])
            first = np.mean([rate(s, m, "first", lambda x: x == b) for s in seeds])
            per_bin[m].append((final, first))
            cells.append(f"{final:5.1f} /{first:5.1f}")
        print(f"  {b:3.1f}-{b + BIN:3.1f}  " + "   ".join(cells))
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        centers = [b + BIN / 2 for b in bins]
        for m, label, color in zip(methods, labels, ["#d62728", "#1f77b4", "#4e9a6c", "#9467bd", "#8c564b"]):
            ax.plot(centers, [x[0] for x in per_bin[m]], "-o", color=color, ms=3.5, lw=1.4, label=label)
            ax.plot(centers, [x[1] for x in per_bin[m]], "--", color=color, lw=1.0)
        ax.axvspan(TRAINING_RANGE, bins[-1] + BIN, color="0.9", zorder=0)
        ax.set_xlabel("trajectory mean speed (m/s)")
        ax.set_ylabel("clean rate (%)")
        ax.set_xlim(bins[0], bins[-1] + BIN)
        ax.set_ylim(0, 102)
        ax.legend(fontsize=7)
        fig.savefig(plot, bbox_inches="tight")
        print(f"wrote {plot}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs/trajectory_tracking")
    ap.add_argument("--methods", nargs="+", default=["solo", "pacer", "pulse"], choices=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--plot", default=None, metavar="FILE", help="draw the clean rate per speed bin")
    ap.add_argument("--checkpoints", default=None,
                    help="directory of the evaluated weights if not the released ones (for its calibration.json)")
    a = ap.parse_args()
    if a.checkpoints:
        use_calibration_of(a.checkpoints)
    report(load(a.root, a.methods, a.seeds), a.methods, a.plot)
