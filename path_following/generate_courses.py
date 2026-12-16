# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Generate the 50-course path-following bench.

geometry: 25 closed-form shapes at 10 m scale (polygons, stars, sinusoidal
          rings, reentrant polygons, stairs, circles, a rose and a straight).
bezier:   25 seeded random-heading-walk courses mixing tight kinks with
          3-7 m sweeps.

Every course is a polyline `ref_xy` (N, 2) in metres starting at the origin.

    python path_following/generate_courses.py --out <dir>
    python path_following/generate_courses.py --check
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHIPPED = os.path.join(HERE, "courses")

STEP = 0.1            # vertex spacing of the sampled geometry shapes (m)
BASE_RADIUS = 8.0     # circumradius at which the polygon family is built (m)
BENCH_RADIUS = 10.0   # circumradius of the polygon family in the bench (m)

N_BEZIER = 25
BEZIER_SAMPLES = 100  # vertices per heading-walk segment
TOLERANCE = 1e-9      # largest deviation from the shipped courses accepted by --check (m)


# --------------------------------------------------------------- polylines

def segment_lengths(xy):
    return np.linalg.norm(np.diff(xy, axis=0), axis=1)


def cumulative_arc(xy):
    return np.concatenate([[0.0], np.cumsum(segment_lengths(xy))])


def sample_at(xy, grid):
    """Points of the polyline `xy` at the arc-length positions `grid`."""
    s = cumulative_arc(xy)
    return np.stack([np.interp(grid, s, xy[:, 0]),
                     np.interp(grid, s, xy[:, 1])], axis=-1)


def resample(xy):
    """Vertices every STEP metres of arc; the last one is clamped to the end."""
    n = int(round(cumulative_arc(xy)[-1] / STEP)) + 1
    return sample_at(xy, STEP * np.arange(n))


def canonical(xy, k=1):
    """Start at the origin with the chord xy[0] -> xy[k] pointing along +x."""
    x, y = (xy - xy[0]).T
    heading = np.arctan2(y[k], x[k])
    c, s = np.cos(-heading), np.sin(-heading)
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


# ------------------------------------------------------- geometry: curves

def circle(radius):
    """One lap, sampled in closed form."""
    s = STEP * np.arange(int(round(2 * np.pi * radius / STEP)) + 1)
    return radius * np.stack([np.sin(s / radius), 1 - np.cos(s / radius)], axis=-1)


def stadium(length, radius):
    """Two straights of `length` joined by semicircles of `radius` (one lap)."""
    n = int(np.ceil(np.pi * radius / 0.02)) + 1
    right = np.linspace(-np.pi / 2, np.pi / 2, n)
    left = np.linspace(np.pi / 2, 3 * np.pi / 2, n)
    return resample(np.concatenate([
        [[0.0, 0.0]],
        np.stack([length + radius * np.cos(right), radius + radius * np.sin(right)], axis=-1),
        np.stack([radius * np.cos(left), radius + radius * np.sin(left)], axis=-1),
    ]))


def closed_curve(x, y):
    """Closed parametric curve, heading taken from its first five segments."""
    return resample(canonical(np.stack([x, y], axis=-1), k=5))


def ellipse(a, b):
    t = np.linspace(0, 2 * np.pi, 4801)
    return closed_curve(a * np.cos(t), b * np.sin(t))


def figure_eight(a):
    """Lemniscate of Bernoulli with foci at +/- a."""
    t = np.linspace(0, 2 * np.pi, 4001)
    r = a * np.sqrt(2) * np.cos(t) / (1 + np.sin(t) ** 2)
    return closed_curve(r, r * np.sin(t))


def rose(a, petals):
    t = np.linspace(0, 2 * np.pi, 4001)
    r = a * np.cos(petals * t)
    return closed_curve(r * np.cos(t), r * np.sin(t))


def sine_ring(radius, amplitude, lobes):
    t = np.linspace(0, 2 * np.pi, 4001)
    r = radius + amplitude * np.sin(lobes * t)
    return closed_curve(r * np.cos(t), r * np.sin(t))


def sine_chirp(length, amp0, amp1, wavelength0, wavelength1):
    """Sine wave whose amplitude and wavelength vary linearly along x."""
    x = np.linspace(0, length, int(round(length / 0.02)) + 1)
    u = x / length
    k = 2 * np.pi / (wavelength0 + (wavelength1 - wavelength0) * u)
    phase = np.concatenate([[0.0], np.cumsum(0.5 * (k[:-1] + k[1:]) * np.diff(x))])
    return resample(np.stack([x, (amp0 + (amp1 - amp0) * u) * np.sin(phase)], axis=-1))


# ----------------------------------------------------- geometry: polygons

def rectangle(width, height):
    return resample(np.array([[0, 0], [width, 0], [width, height], [0, height], [0, 0]], float))


def stairs(steps, tread, riser):
    i = np.arange(steps + 1)
    corners = np.stack([np.repeat(i, 2)[1:] * tread, np.repeat(i, 2)[:-1] * riser], axis=-1)
    return resample(corners.astype(float))


def ring_vertices(n, skip=1):
    """Closed regular polygon (skip=1) or star polygon {n/skip}, counter-clockwise."""
    a = np.pi / 2 + 2 * np.pi * skip * np.arange(n + 1) / n
    return BASE_RADIUS * np.stack([np.cos(a), np.sin(a)], axis=-1)


def polygon(n, skip=1):
    return resample(canonical(ring_vertices(n, skip)))


def unit(v):
    return v / np.linalg.norm(v)


def rounded_star(n, skip, fillet, segments=24):
    """Star polygon whose tips are replaced by tangent arcs of radius `fillet`."""
    v = ring_vertices(n, skip)[:-1]
    arcs = []
    for i in range(n):
        to_prev, to_next = unit(v[i - 1] - v[i]), unit(v[(i + 1) % n] - v[i])
        half = 0.5 * np.arccos(to_prev @ to_next)
        centre = v[i] + unit(to_prev + to_next) * fillet / np.sin(half)
        start = v[i] + to_prev * fillet / np.tan(half) - centre
        end = v[i] + to_next * fillet / np.tan(half) - centre
        a0 = np.arctan2(start[1], start[0])
        sweep = (np.arctan2(end[1], end[0]) - a0 + np.pi) % (2 * np.pi) - np.pi
        a = a0 + sweep * np.linspace(0, 1, segments + 1)
        arcs.append(centre + fillet * np.stack([np.cos(a), np.sin(a)], axis=-1))
    return resample(canonical(np.concatenate([arcs[0][-1:]] + arcs[1:] + arcs[:1])))


def reentrant(n, bulge, vertices_per_side=80):
    """Polygon whose sides are quadratic Bezier arcs pulled toward the centre."""
    v = ring_vertices(n)
    sides = []
    for i in range(n):
        mid = 0.5 * (v[i] + v[i + 1])
        control = mid - bulge * unit(mid)
        t = np.linspace(0, 1, vertices_per_side, endpoint=(i == n - 1))[:, None]
        sides.append((1 - t) ** 2 * v[i] + 2 * (1 - t) * t * control + t ** 2 * v[i + 1])
    return resample(canonical(np.concatenate(sides)))


def single(xy):
    """Round the sampled vertices to single precision, first vertex at the origin."""
    xy = xy.astype(np.float32).astype(float)
    return xy - xy[0]


def geometry_courses():
    straight = np.stack([np.linspace(0, 200, 400), np.zeros(400)], axis=-1)
    fixed = {
        "circle_r10": circle(10.0),
        "ellipse_a12_b5": ellipse(12.0, 5.0),
        "fig8_r10": figure_eight(10.0),
        "hairpin_l16_r2p5": stadium(16.0, 2.5),
        "rect20x10": rectangle(20.0, 10.0),
        "rose3_a10": rose(10.0, 3),
        "sinechirp_a0p5_a4_L120": sine_chirp(120.0, 0.5, 4.0, 30.0, 6.0),
        "sinring_r10_a2_n6": sine_ring(10.0, 2.0, 6),
        "sinring_r10_a3_n8": sine_ring(10.0, 3.0, 8),
        "stadium_l20_r5": stadium(20.0, 5.0),
        "stair5_t3_r1p5": stairs(5, 3.0, 1.5),
        "stair9_t4_r2": stairs(9, 4.0, 2.0),
    }
    # Built at BASE_RADIUS and scaled to BENCH_RADIUS after sampling: the fillet
    # (f) and bulge (b) values in these names are the ones before scaling.
    scaled = {
        "tri3_r10": polygon(3),
        "hex6_r10": polygon(6),
        "star5_r10": polygon(5, skip=2),
        "star8_r10": polygon(8, skip=3),
        "star5_r10_f1": rounded_star(5, 2, fillet=1.0),
        "star8_r10_f1": rounded_star(8, 3, fillet=1.0),
        "tri_reent_r10_b3": reentrant(3, bulge=3.0),
        "tri_reent_r10_b5": reentrant(3, bulge=5.0),
        "pent_reent_r10_b3": reentrant(5, bulge=3.0),
        "pent_reent_r10_b5": reentrant(5, bulge=5.0),
        "hex_reent_r10_b3": reentrant(6, bulge=3.0),
        "oct_reent_r10_b3": reentrant(8, bulge=3.0),
    }
    paths = {"pureD": straight}
    paths.update({k: single(xy) for k, xy in fixed.items()})
    paths.update({k: single(xy) * (BENCH_RADIUS / BASE_RADIUS) for k, xy in scaled.items()})
    return {k: dict(ref_xy=xy.astype(np.float32), arc=segment_lengths(xy).sum(), key=k)
            for k, xy in paths.items()}


# ------------------------------------------------------------------ bezier

def heading_walk(seed):
    """One random-heading-walk course; all of its parameters come from `seed`.

    The course is split into 4-8 blocks. A tight block draws per-segment turns
    from U(-m, m) with m ~ U(75, 90) deg; a sweeping block turns one way at
    U(10, 25) deg per segment (+/- 10 deg noise), i.e. an arc of ~3-7 m radius.
    """
    rng = np.random.default_rng(seed)
    total = float(rng.uniform(100.0, 250.0))
    n_turns = max(8, int(round(total / float(rng.uniform(1.0, 1.5)))))
    seg_len = total / n_turns

    n_blocks = int(rng.integers(4, 9))
    cuts = np.sort(rng.choice(np.arange(1, n_turns), size=n_blocks - 1, replace=False))
    bounds = np.concatenate([[0], cuts, [n_turns]])
    sizes = np.diff(bounds)

    # Mark blocks tight in random order until the target tight fraction is met.
    tight_target = float(rng.uniform(0.35, 0.65))
    order = rng.permutation(n_blocks)
    tight = np.zeros(n_blocks, dtype=bool)
    n_marked = 0
    for b in order:
        if n_marked / n_turns < tight_target:
            tight[b] = True
            n_marked += int(sizes[b])
    if tight.all():
        tight[order[-1]] = False

    turns = np.zeros(n_turns, dtype=np.float32)
    n_tight = 0
    for b in range(n_blocks):
        size = int(sizes[b])
        if tight[b]:
            max_turn = math.radians(float(rng.uniform(75.0, 90.0)))
            window = int(rng.integers(2, 4))
            n_tight += size
            block = rng.uniform(-max_turn, max_turn, size=size).astype(np.float32)
        else:
            bias = math.radians(float(rng.uniform(10.0, 25.0)))
            bias *= 1.0 if rng.random() < 0.5 else -1.0
            noise = math.radians(10.0)
            window = int(rng.integers(4, 7))
            block = (bias + rng.uniform(-noise, noise, size=size)).astype(np.float32)
        if size > 1:
            kernel = np.ones(min(window, size), dtype=np.float32) / min(window, size)
            block = np.convolve(block, kernel, mode="same").astype(np.float32)
        turns[bounds[b]:bounds[b + 1]] = block

    # Spread each turn evenly over its segment and integrate the heading.
    heading = np.cumsum(np.repeat(turns, BEZIER_SAMPLES).astype(np.float32) / BEZIER_SAMPLES).astype(np.float32)
    step = seg_len / BEZIER_SAMPLES
    x = np.concatenate([[0.0], np.cumsum(step * np.cos(heading))]).astype(np.float32)
    y = np.concatenate([[0.0], np.cumsum(step * np.sin(heading))]).astype(np.float32)
    xy = np.stack([x, y], axis=-1)
    arc = float(segment_lengths(xy).sum())
    return dict(ref_xy=xy, arc=arc, n=len(xy), key=f"bezier100_s{seed}", seed=seed,
                total=total, seg_len=seg_len, num_turns=n_turns, n_blocks=n_blocks,
                tight_frac=n_tight / n_turns)


def crosses_itself(xy, step=0.2, skip=3):
    """Seed screen on the path resampled every `step` m.

    Each segment p[i] -> p[i+1] is tested against every later segment mirrored
    about its start point, p[j] -> 2 p[j] - p[j+1]. On a smooth path that is the
    preceding segment extended, so self-crossings are caught except where the
    path bends sharply at the crossing.
    """
    q = sample_at(xy, np.arange(0.0, cumulative_arc(xy)[-1], step))
    p, d = q[:-1], q[1:] - q[:-1]
    for i in range(len(p) - skip - 1):
        j = np.arange(i + skip + 1, len(p))
        denom = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0]
        diff = p[j] - p[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (diff[:, 0] * d[j, 1] - diff[:, 1] * d[j, 0]) / denom
            u = -(diff[:, 0] * d[i, 1] - diff[:, 1] * d[i, 0]) / denom
        if ((np.abs(denom) > 1e-12) & (t > 0) & (t < 1) & (u > 0) & (u < 1)).any():
            return True
    return False


def bezier_courses():
    """The first N_BEZIER seeds, counting up from 0, that pass the seed screen."""
    courses = {}
    seed = 0
    while len(courses) < N_BEZIER:
        course = heading_walk(seed)
        if not crosses_itself(course["ref_xy"]):
            courses[course["key"]] = course
        seed += 1
    return courses


# --------------------------------------------------------------------- CLI

def index_text(bench):
    """index.csv: name, family and length of every course."""
    lines = ["course,family,length_m"]
    lines += [f"{name},{family},{float(course['arc']):.1f}"
              for family, courses in bench.items() for name, course in sorted(courses.items())]
    return "\n".join(lines) + "\n"


def write(bench, out):
    for family, courses in bench.items():
        os.makedirs(os.path.join(out, family), exist_ok=True)
        for name, course in courses.items():
            np.savez(os.path.join(out, family, f"{name}.npz"), **course)
    with open(os.path.join(out, "index.csv"), "w") as f:
        f.write(index_text(bench))
    print(f"wrote {sum(len(c) for c in bench.values())} courses to {out}")


def check(bench):
    """Compare the regenerated courses with the shipped ones.

    Prints, per course, the largest vertex deviation and the arc-length
    difference; returns True if every course is within TOLERANCE.
    """
    ok = True
    print(f"{'course':26s} {'family':9s} {'N':>6s} {'max |dxy| (m)':>14s} {'d arc (m)':>11s}")
    for family, courses in bench.items():
        shipped = {f[:-4] for f in os.listdir(os.path.join(SHIPPED, family))}
        ok &= shipped == set(courses)
        for name in sorted(shipped & set(courses)):
            ref = np.load(os.path.join(SHIPPED, family, f"{name}.npz"))
            xy = courses[name]["ref_xy"]
            if xy.shape != ref["ref_xy"].shape:
                print(f"{name:26s} {family:9s} vertex count {len(xy)} != {len(ref['ref_xy'])}")
                ok = False
                continue
            dev = np.abs(xy.astype(float) - ref["ref_xy"].astype(float)).max()
            d_arc = courses[name]["arc"] - float(ref["arc"])
            ok &= dev < TOLERANCE
            print(f"{name:26s} {family:9s} {len(xy):6d} {dev:14.1e} {d_arc:11.1e}")
    print(f"all courses within {TOLERANCE:g} m" if ok else "MISMATCH")
    return ok


def preview(bench, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    courses = [c for family in bench.values() for c in family.values()]
    fig, axes = plt.subplots(5, 10, figsize=(25, 12.5))
    for ax, course in zip(axes.flat, courses):
        xy = course["ref_xy"]
        ax.plot(xy[:, 0], xy[:, 1], "-", color="0.25", lw=1.0)
        ax.plot(0, 0, "^", color="tab:green", ms=5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{course['key']}  ({course['arc']:.0f} m)", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "regenerated"),
                    help="output folder (default: path_following/regenerated)")
    ap.add_argument("--check", action="store_true",
                    help="compare against path_following/courses instead of writing")
    ap.add_argument("--preview", metavar="FILE", help="also save a gallery image of the 50 courses")
    args = ap.parse_args()

    bench = {"geometry": geometry_courses(), "bezier": bezier_courses()}
    if args.preview:
        preview(bench, args.preview)
    if args.check:
        sys.exit(0 if check(bench) else 1)
    write(bench, args.out)


if __name__ == "__main__":
    main()
