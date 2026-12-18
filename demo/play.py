# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Drive demo: command the humanoid like a game character, with any of the three methods.

    python demo/play.py solo                                   # keyboard, in the viewer window
    python demo/play.py solo --keys demo/abrupt.keys           # a timed key script, headless and recorded

Keys:

    W / S        commanded speed up / down by 1 m/s (1.5 to 5 m/s)
    A / D        turn the commanded direction 90 degrees left / right
    Q / E        turn it 45 degrees left / right
    left SHIFT   sprint (5 m/s) on / off
    TAB          camera behind the humanoid / at its head (viewer only)

Every method receives the same commanded direction and speed (see phc/env/tasks/drive.py). After a fall the
humanoid restarts at rest at the origin, facing +x, and the commanded direction starts again from there.

A key script is a text file with one `<time in s> <key>` per line, a line `start_speed <m/s>` and a line
`end <time in s>`. Its rollout is recorded to <out>/*.npz, one file per stretch between falls.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments import launch                                                   # noqa: E402
from experiments.methods import DEFAULT_CALIBRATION, METHODS                     # noqa: E402

FPS = 30                 # control steps per second
LIVE_STEPS = 10 ** 7     # control steps of an episode in the viewer: it ends on a fall only


def key_script(path):
    """Start speed, number of control steps, and the control step and name of every key press."""
    start, end, presses = 2.0, None, []
    for line in open(path):
        words = line.split("#")[0].split()
        if not words:
            continue
        if words[0] == "start_speed":
            start = float(words[1])
        elif words[0] == "end":
            end = float(words[1])
        else:
            presses.append((int(round(float(words[0]) * FPS)), words[1].upper()))
    if end is None:
        end = max(step for step, _ in presses) / FPS + 3.0
    return start, int(end * FPS), presses


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=list(METHODS))
    ap.add_argument("--keys", default=None, help="a key script; without it the keyboard is read in the viewer")
    ap.add_argument("--start-speed", type=float, default=2.0, help="commanded speed at the start (m/s), keyboard only")
    ap.add_argument("--out", default=None, help="default: runs/demo_play/<method>")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = os.path.abspath(a.out or f"runs/demo_play/{a.method}")
    os.makedirs(out, exist_ok=True)
    live = a.keys is None
    start, steps, presses = (a.start_speed, 0, []) if live else key_script(a.keys)
    np.savez(f"{out}/drive.npz", keyboard=live, start_speed=start, steps=steps,
             key_step=np.array([s for s, _ in presses], np.int64), key=np.array([k for _, k in presses], dtype="<U16"))
    a2, a1, a0 = METHODS[a.method].get("calibration", DEFAULT_CALIBRATION)
    if live:
        print(__doc__.split("Keys:")[1].split("Every method")[0])
    ok = launch.rollout(a.method, out, a.gpu, a.seed, LIVE_STEPS if live else steps + 10,
                        [f"env.drive_file={out}/drive.npz", f"env.speed_calibration=[{a2},{a1},{a0}]"],
                        tag=f"play_{a.method}", log_path=None if live else f"{out}/rollout.log",
                        episodes=10 ** 6, headless=not live)
    print("done" if ok else "failed", out)
