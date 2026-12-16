# Path-following benchmark: 50 courses

The path-following experiments (Sec. 4.2 of the paper) are run on a 50-course bench:

- **geometry** — 25 closed-form shapes at 10 m scale: polygons, stars, sinusoidal rings,
  reentrant polygons, stairs, circles, a rose, and a straight.
- **bezier** — 25 seeded random-heading-walk courses mixing tight kinks with 3–7 m sweeps.

```
path_following/
  courses/geometry/*.npz   25 courses
  courses/bezier/*.npz     25 courses
  courses/index.csv        name, family and length (m) of every course
  generate_courses.py      regenerates all 50 from scratch (numpy only)
  evaluate.py              matched-speed rollouts of any method on the courses
  score.py                 completion, cross-track error, CTE-vs-finish-time figure
```

## Protocol

All interfaces are commanded at the same fixed speed *V*. Goal and window policies receive
the reference point that advances along the course at *V* (as their single goal, or as the
start of their waypoint window); the PULSE pipeline receives *V* as its speed command and
steers by pure pursuit with a 4 m lookahead. The same Stanley off-path correction is applied
to all. Speeds *V* ∈ {2, 3, 4, 5, 5.5} m/s, 10 evaluation seeds
(42-51) per course. A run **completes** if it covers at least 90 % of the course arc length
without falling; the cross-track error (CTE) is averaged over completing runs.

```bash
# 3 methods x 50 courses x 5 speeds x 10 seeds = 7,500 rollouts (resumable)
python path_following/evaluate.py --methods solo pacer pulse --gpus 0 1 2
# Table 1 and the CTE-vs-finish-time figure
python path_following/score.py --methods solo pacer pulse --pareto pareto.pdf
```

`evaluate.py` writes one recording per rollout to
`runs/path_following/<method>/<course>_v<V>_s<seed>/`. A rollout takes about one minute,
most of it simulator start-up. `--compact` keeps only the arrays the scorer needs (root
position and the course), which reduces a recording from about 2.5 MB to a few tens of kB.

The files in `path_following/courses/` are the ones every path-following number in the paper
was computed on.

## File format

Each course is one `.npz`:

| key | type | meaning |
|---|---|---|
| `ref_xy` | float32 `(N, 2)` | path vertices in metres; the first vertex is the origin |
| `arc` | float64 | arc length of the polyline (m) |
| `key` | str | course name (same as the file stem) |

Bezier files also store the parameters drawn from the seed: `seed`, `n` (= N), `total`
(target length, m), `num_turns` and `seg_len` (number and length of heading-walk segments),
`n_blocks`, and `tight_frac` (fraction of segments in tight blocks).

Vertex spacing is 0.1 m for the geometry shapes (0.125 m for the polygon family, see below;
0.5 m for the straight) and `seg_len / 100`, about 1–1.5 cm, for the bezier courses.
Closed shapes are one lap and end within one vertex spacing of the start.

```python
import numpy as np
course = np.load("path_following/courses/geometry/star5_r10.npz")
xy, arc = course["ref_xy"], float(course["arc"])
```

## Regenerating

```bash
python path_following/generate_courses.py --check                 # compare with courses/
python path_following/generate_courses.py --out <dir>             # write <dir>/{geometry,bezier}/*.npz and index.csv
python path_following/generate_courses.py --out <dir> --preview gallery.png   # needs matplotlib
```

Without `--out` the courses are written to `path_following/regenerated/`; `courses/` is
only overwritten if `--out` points at it. `--check` writes nothing, prints the largest vertex
deviation and the arc-length difference for every course, and exits non-zero if any course
deviates by more than 1e-9 m. A full run takes about 15 s.

### How closely regeneration matches the shipped files

| | courses | `ref_xy` |
|---|---|---|
| bezier | 25 / 25 | bit-identical (metadata identical too) |
| geometry: straight, circle, ellipse, figure-8, rose, sine rings, sine chirp, stadium, hairpin, rectangle, stairs | 13 / 25 | bit-identical |
| geometry: polygon family (`tri3`, `hex6`, `star5`, `star8`, `star*_f1`, `*_reent_*`) | 12 / 25 | within 7e-13 m |

For the polygon family every vertex count matches and all coordinates are bit-identical
except those that are zero up to rounding: the y coordinate along the first straight side
and the closing vertex (1–3 values per reentrant polygon, 80–150 values for the others).
The shipped files hold floating-point residue of 1e-17 to 1e-13 m there, which this script
does not reproduce digit for digit. Per-course maximum deviation:

| course | max deviation (m) | | course | max deviation (m) |
|---|---|---|---|---|
| `hex6_r10` | 6.7e-13 | | `hex_reent_r10_b3` | 2.2e-15 |
| `tri3_r10` | 1.6e-14 | | `oct_reent_r10_b3` | 2.2e-15 |
| `star8_r10` | 1.0e-14 | | `pent_reent_r10_b5` | 2.4e-15 |
| `star5_r10` | 8.9e-15 | | `pent_reent_r10_b3` | 1.8e-16 |
| `star8_r10_f1` | 4.1e-15 | | `tri_reent_r10_b5` | 1.2e-16 |
| `star5_r10_f1` | 3.0e-15 | | `tri_reent_r10_b3` | 3.6e-17 |

Arc lengths agree to better than 1e-12 m for all 50 courses.

## Geometry courses

All shapes start at the origin heading +x (the sine chirp starts 6° above +x).

| name | arc (m) | description |
|---|---|---|
| `pureD` | 200.0 | straight line |
| `circle_r10` | 62.8 | circle, radius 10 m |
| `ellipse_a12_b5` | 55.7 | ellipse, semi-axes 12 m and 5 m, started at the end of the long axis |
| `fig8_r10` | 74.2 | figure-8 (lemniscate of Bernoulli, foci at ±10 m; 28.3 m long) |
| `stadium_l20_r5` | 71.4 | two 20 m straights joined by semicircles of radius 5 m |
| `hairpin_l16_r2p5` | 47.7 | two 16 m straights joined by U-turns of radius 2.5 m |
| `rect20x10` | 60.0 | 20 m × 10 m rectangle |
| `rose3_a10` | 133.6 | three-petal rose r = 10 cos 3θ, traced twice |
| `sinring_r10_a2_n6` | 81.6 | sinusoidal ring r = 10 + 2 sin 6θ |
| `sinring_r10_a3_n8` | 119.1 | sinusoidal ring r = 10 + 3 sin 8θ |
| `sinechirp_a0p5_a4_L120` | 162.2 | sine wave over 120 m; amplitude grows 0.5 → 4 m, wavelength shrinks 30 → 6 m |
| `stair5_t3_r1p5` | 22.5 | 5 right-angle steps, tread 3 m, riser 1.5 m |
| `stair9_t4_r2` | 54.0 | 9 right-angle steps, tread 4 m, riser 2 m |
| `tri3_r10` | 51.9 | equilateral triangle, circumradius 10 m |
| `hex6_r10` | 60.0 | regular hexagon, circumradius 10 m |
| `star5_r10` | 94.8 | pentagram {5/2}, circumradius 10 m, 36° tips |
| `star8_r10` | 147.5 | octagram {8/3}, circumradius 10 m, 45° tips |
| `star5_r10_f1` | 72.3 | pentagram with tips rounded by arcs of radius 1.25 m |
| `star8_r10_f1` | 123.1 | octagram with tips rounded by arcs of radius 1.25 m |
| `tri_reent_r10_b3` | 53.3 | reentrant triangle: sides bowed 1.875 m toward the centre |
| `tri_reent_r10_b5` | 56.0 | reentrant triangle: sides bowed 3.125 m toward the centre |
| `pent_reent_r10_b3` | 62.3 | reentrant pentagon: sides bowed 1.875 m toward the centre |
| `pent_reent_r10_b5` | 68.2 | reentrant pentagon: sides bowed 3.125 m toward the centre |
| `hex_reent_r10_b3` | 65.1 | reentrant hexagon: sides bowed 1.875 m toward the centre |
| `oct_reent_r10_b3` | 69.7 | reentrant octagon: sides bowed 1.875 m toward the centre |

The polygon family (last 12 rows) is built at circumradius 8 m, sampled every 0.1 m, and
scaled by 1.25 to circumradius 10 m, which is why its vertex spacing is 0.125 m. The `f1`,
`b3` and `b5` suffixes are the fillet radius and the Bezier control-point offset before
scaling (1.25 m, 3.75 m and 6.25 m in the bench). Each reentrant side is a quadratic Bezier
arc between two polygon vertices, so its mid-point sags by half the control-point offset.

## Bezier courses

Each course is a heading walk whose parameters all come from its seed: a target length drawn
from U(100, 250) m, split into segments of 1.0–1.5 m, and grouped into 4–8 blocks. A *tight*
block draws each segment's turn from U(−m, m) with m ~ U(75°, 90°); a *sweeping* block turns
one way at U(10°, 25°) per segment with ±10° noise, giving arcs of roughly 3–7 m radius.
Turns are smoothed within a block and spread evenly over the 100 vertices of a segment.

The 25 seeds are the first 25, counting up from 0, that pass a self-crossing screen.

| name | arc (m) | segments × length (m) | blocks | tight segments |
|---|---|---|---|---|
| `bezier100_s127` | 109.4 | 99 × 1.10 | 6 | 71% |
| `bezier100_s192` | 198.9 | 153 × 1.30 | 6 | 92% |
| `bezier100_s364` | 108.2 | 80 × 1.35 | 8 | 66% |
| `bezier100_s366` | 121.5 | 93 × 1.31 | 6 | 96% |
| `bezier100_s391` | 100.7 | 69 × 1.46 | 6 | 84% |
| `bezier100_s413` | 106.9 | 86 × 1.24 | 8 | 57% |
| `bezier100_s484` | 108.4 | 74 × 1.47 | 7 | 70% |
| `bezier100_s588` | 249.8 | 167 × 1.50 | 6 | 78% |
| `bezier100_s619` | 121.4 | 97 × 1.25 | 7 | 74% |
| `bezier100_s677` | 104.3 | 78 × 1.34 | 6 | 72% |
| `bezier100_s733` | 107.6 | 77 × 1.40 | 7 | 66% |
| `bezier100_s798` | 147.1 | 113 × 1.30 | 5 | 68% |
| `bezier100_s859` | 111.7 | 81 × 1.38 | 6 | 65% |
| `bezier100_s1099` | 108.7 | 85 × 1.28 | 8 | 41% |
| `bezier100_s1142` | 107.1 | 98 × 1.09 | 7 | 62% |
| `bezier100_s1216` | 112.7 | 79 × 1.43 | 5 | 89% |
| `bezier100_s1259` | 100.7 | 72 × 1.40 | 6 | 79% |
| `bezier100_s1434` | 106.7 | 71 × 1.50 | 4 | 73% |
| `bezier100_s1509` | 129.1 | 97 × 1.33 | 6 | 62% |
| `bezier100_s1517` | 136.2 | 103 × 1.32 | 8 | 57% |
| `bezier100_s1528` | 117.1 | 80 × 1.46 | 7 | 62% |
| `bezier100_s1591` | 125.2 | 89 × 1.41 | 4 | 99% |
| `bezier100_s1612` | 100.8 | 70 × 1.44 | 7 | 57% |
| `bezier100_s1622` | 102.2 | 73 × 1.40 | 4 | 68% |
| `bezier100_s1758` | 106.6 | 72 × 1.48 | 4 | 50% |
