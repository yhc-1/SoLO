# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Train one of the methods of the paper.

    python train.py solo --seed 42 --gpu 0          # -> runs/train/solo_seed42/Humanoid.pth
"""
import argparse

from experiments import launch
from experiments.methods import METHODS

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=list(METHODS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="default: the budget used in the paper")
    ap.add_argument("--num-envs", type=int, default=None, help="default: the number used in the paper")
    ap.add_argument("--out", default=None, help="default: runs/train/<method>_seed<seed>")
    a = ap.parse_args()
    out = a.out or f"runs/train/{a.method}_seed{a.seed}"
    ok = launch.train(a.method, out, a.gpu, a.seed, a.epochs, a.num_envs)
    print(f"{'done' if ok else 'FAILED'}: {out}/Humanoid.pth (log: {out}/train.log)")
    raise SystemExit(0 if ok else 1)
