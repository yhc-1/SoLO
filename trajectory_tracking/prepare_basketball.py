# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Prepare the timed trajectory-tracking benchmark: 1,300 speed-balanced
trajectories from the Sports-Traj basketball dataset.

Overlapping 50-frame clips are stitched into continuous sequences, the court
paths are despiked, smoothed and quality-gated, and 100 trajectories are drawn
per 0.5 m/s mean-speed bin from 0.5 to 7.0 m/s. The source of every trajectory
(split, clip range, agent), its length and its mean speed are written to index.csv.

    python trajectory_tracking/prepare_basketball.py --sports-traj <dir> [--out <dir>]
    python trajectory_tracking/prepare_basketball.py --sports-traj <dir> --check
"""
import argparse
import collections
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
SHIPPED = HERE / "trajectories"

FPS = 25.0
CLIP_LEN = 50            # frames per source clip
N_AGENTS = 11            # agents per frame, (x, y) in feet
N_USED = 10              # agents read as candidates
FEET_TO_M = 0.3048

STITCH_TOL = 0.3         # mean abs overlap error (ft) below which two clips are continuous
MIN_FRAMES = 75          # shortest stitched sequence kept (3 s)
MIN_RAW_ARC = 1.0        # m, agents that barely move are skipped before cleaning
SPIKE_STEP = 9.0 / FPS   # m per frame; faster steps are treated as tracking spikes
DESPIKE_PASSES = 6
SMOOTH_SIGMA = 1.0       # frames
MAX_PEAK_SPEED = 11.0    # m/s, quality gate on the cleaned path
MIN_ARC = 2.0            # m, on the cleaned path

BIN_WIDTH = 0.5          # m/s
V_MIN, V_MAX = 0.5, 7.0  # mean-speed range [V_MIN, V_MAX)
PER_BIN = 100
POOL_SIZE = 300          # longest candidates per bin that the draw is made from
SEED = 42


def best_overlap(a, b):
    """Smallest mean abs error between the tail of clip a and the head of clip b,
    and the number of frames by which b is shifted forward."""
    errors = [np.abs(a[s:] - b[:CLIP_LEN - s]).mean() for s in range(1, CLIP_LEN)]
    i = int(np.argmin(errors))
    return errors[i], i + 1


def stitched_sequences(clips):
    """Join runs of consecutive overlapping clips into continuous sequences;
    yields (first clip, last clip, frames)."""
    first, parts = 0, [clips[0]]
    for i in range(1, len(clips)):
        error, shift = best_overlap(clips[i - 1], clips[i])
        if error < STITCH_TOL:
            parts.append(clips[i][CLIP_LEN - shift:])
            continue
        if len(parts) >= 2:
            yield first, i - 1, np.concatenate(parts, 0)
        first, parts = i, [clips[i]]
    if len(parts) >= 2:
        yield first, len(clips) - 1, np.concatenate(parts, 0)


def arc_length(xy):
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def clean(path):
    """Despike and smooth one path; returns (cleaned path, passes quality gate)."""
    xy = np.array(path, dtype=np.float64)
    frames = np.arange(len(xy))
    for _ in range(DESPIKE_PASSES):
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        spike = np.zeros(len(xy), bool)
        spike[1:] = step > SPIKE_STEP
        if not spike.any():
            break
        spike[0] = spike[-1] = False
        good = np.where(~spike)[0]
        xy[:, 0] = np.interp(frames, good, xy[good, 0])
        xy[:, 1] = np.interp(frames, good, xy[good, 1])
    xy[:, 0] = gaussian_filter1d(xy[:, 0], SMOOTH_SIGMA)
    xy[:, 1] = gaussian_filter1d(xy[:, 1], SMOOTH_SIGMA)
    xy = xy - xy[0]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return xy, step.max() * FPS < MAX_PEAK_SPEED


def candidates(clips, split):
    """Cleaned paths (mean speed, float32 xy, source) that pass the quality gate."""
    out = []
    for first, last, seq in stitched_sequences(clips):
        if len(seq) < MIN_FRAMES:
            continue
        agents = seq.reshape(len(seq), N_AGENTS, 2)[:, :N_USED, :] * FEET_TO_M
        for a in range(N_USED):
            raw = agents[:, a, :] - agents[0, a, :]
            if arc_length(raw) < MIN_RAW_ARC:
                continue
            xy, ok = clean(raw)
            if not ok:
                continue
            arc = arc_length(xy)
            v = arc / (len(xy) / FPS)
            if arc < MIN_ARC or v < V_MIN or v >= V_MAX:
                continue
            out.append((v, xy.astype(np.float32), (split, first, last, a)))
    return out


def select(cands):
    """Draw PER_BIN trajectories per mean-speed bin from the longest candidates."""
    bins = collections.defaultdict(list)
    for v, xy, source in cands:
        bins[int(v / BIN_WIDTH)].append((xy, source))
    short = {b * BIN_WIDTH: len(pool) for b, pool in bins.items() if len(pool) < PER_BIN}
    if short:
        sys.exit(f"fewer than {PER_BIN} candidates in speed bins {short}")
    rng = np.random.default_rng(SEED)
    selected = []
    for b in sorted(bins):
        pool = sorted(bins[b], key=lambda c: -len(c[0]))[:POOL_SIZE]
        selected += [pool[i] for i in rng.choice(len(pool), PER_BIN, replace=False)]
    return selected


def record(i, xy):
    arc = arc_length(xy)
    dur = len(xy) / FPS
    return dict(ref_xy=xy, arc=arc, dur=dur, vmean=arc / dur, n=len(xy), key=f"bball_{i:04d}")


def build(sports_traj):
    cands = []
    for split in ("train", "test"):
        clips = np.load(sports_traj / f"{split}.npz")["data"]
        print(f"{split}: scanning {len(clips)} clips")
        cands += candidates(clips, split)
    print(f"{len(cands)} candidates pass the quality gate")
    selected = select(cands)
    records = [record(i, xy) for i, (xy, _) in enumerate(selected)]
    return records, index_text(selected, records)


def index_text(selected, records):
    """index.csv: the source, length and mean speed of every trajectory."""
    lines = ["trajectory,split,first_clip,last_clip,agent,frames,length_m,mean_speed_mps"]
    lines += [f"bball_{i:04d},{split},{first},{last},{agent},{len(xy)},{float(rec['arc']):.2f},{float(rec['vmean']):.2f}"
              for i, ((xy, (split, first, last, agent)), rec) in enumerate(zip(selected, records))]
    return "\n".join(lines) + "\n"


def save(records, index, out):
    out.mkdir(parents=True, exist_ok=True)
    for rec in records:
        np.savez(out / f"{rec['key']}.npz", **rec)
    (out / "index.csv").write_text(index)
    print(f"wrote {len(records)} trajectories and index.csv to {out}")


def check(records, index):
    """Compare regenerated trajectories with the shipped ones, array by array."""
    identical, reshaped, deviation = 0, 0, 0.0
    for rec in records:
        ref = np.load(SHIPPED / f"{rec['key']}.npz")
        new = {k: np.asarray(v) for k, v in rec.items()}
        if set(ref.files) == set(new) and all(
                new[k].dtype == ref[k].dtype and np.array_equal(new[k], ref[k]) for k in new):
            identical += 1
        elif new["ref_xy"].shape != ref["ref_xy"].shape:
            reshaped += 1
        else:
            deviation = max(deviation, float(np.abs(new["ref_xy"] - ref["ref_xy"]).max()),
                            *(abs(float(new[k]) - float(ref[k])) for k in ("arc", "dur", "vmean")))
    shipped = len(list(SHIPPED.glob("bball_*.npz")))
    print(f"{identical}/{shipped} shipped trajectories reproduced bit-identically "
          f"({len(records)} regenerated)")
    same_index = (SHIPPED / "index.csv").exists() and (SHIPPED / "index.csv").read_text() == index
    print(f"index.csv {'matches' if same_index else 'differs'}")
    if identical == shipped == len(records) and same_index:
        return 0
    print(f"{reshaped} differ in length; max abs deviation among the rest: {deviation:.3g}")
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sports-traj", type=Path, required=True,
                    help="Sports-Traj basketball directory holding train.npz and test.npz")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, default=HERE / "trajectories_regenerated",
                      help="output directory, must be empty or absent "
                           "(default: trajectories_regenerated/ next to this script)")
    mode.add_argument("--check", action="store_true",
                      help="write nothing; compare the regenerated set with trajectories/")
    args = ap.parse_args()
    if not args.check and args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; choose another --out")
    records, index = build(args.sports_traj)
    if args.check:
        sys.exit(check(records, index))
    save(records, index, args.out)


if __name__ == "__main__":
    main()
