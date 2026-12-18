# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Builds and runs the simulator commands behind training and evaluation."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from experiments.methods import INTERFACES, LIBRARY_BASE, METHODS, MOTION_FILE, checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _abs(path):
    return os.path.join(ROOT, path)


def _run(args, gpu, log_path, timeout=None):
    """Run phc/run_hydra.py with the given overrides on one GPU; return True on success.

    The output goes to `log_path`, or to the terminal when it is None.
    """
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HYDRA_FULL_ERROR="1", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-u", "phc/run_hydra.py"] + args
    if log_path is None:
        return subprocess.run(cmd, cwd=ROOT, env=env).returncode == 0
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as log:
        try:
            return subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=timeout).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def rollout(method, out_dir, gpu, seed, episode_length, extra, tag, log_path, timeout=None, checkpoint_path=None,
            episodes=1, headless=True):
    """Deterministic evaluation episodes of `method`, each recorded to `out_dir`/`tag`_ep<k>.npz.

    `checkpoint_path` defaults to the released checkpoints/<method>.pth. `headless=False` opens the viewer.
    """
    m = METHODS[method]
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    checkpoint_path = os.path.abspath(checkpoint_path) if checkpoint_path else _abs(checkpoint(method))
    args = [f"exp_name={tag}", f"output_path={out_dir}/hydra", f"checkpoint={checkpoint_path}", "no_log=True",
            f"env={INTERFACES[m['interface']]}", f"env.episode_length={episode_length}",
            f"env.motion_file={_abs(MOTION_FILE)}", f"env.library_dir={_abs(LIBRARY_BASE)}",
            f"env.record_dir={out_dir}", f"env.record_label={tag}",
            "test=True", f"headless={headless}", f"seed={seed}",
            f"learning.params.config.player.games_num={episodes}",
            "+learning.params.config.player.determenistic=True",
            f"hydra.run.dir={out_dir}/hydra", *extra]
    return _run(args, gpu, log_path, timeout)


def train(method, out_dir, gpu, seed, epochs=None, num_envs=None):
    """Train `method` with the recipe of the paper; the checkpoint is `out_dir`/Humanoid.pth."""
    recipe = METHODS[method]["train"]
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    epochs = epochs or recipe.get("epochs", 1500)
    num_envs = num_envs or recipe.get("num_envs", 1024)
    args = [f"exp_name={method}_seed{seed}", f"output_path={out_dir}", "no_log=True",
            f"learning={recipe.get('learning', 'ppo_mid_level')}", f"env={recipe['env']}", *recipe.get("args", []),
            f"env.num_envs={num_envs}", f"env.motion_file={_abs(MOTION_FILE)}"]
    if recipe["library"]:
        args.append(f"env.library_dir={_abs(recipe['library'])}")
    args += [f"learning.params.config.max_epochs={epochs}", "learning.params.config.save_frequency=10",
             "headless=True", f"seed={seed}", f"hydra.run.dir={out_dir}/hydra"]
    return _run(args, gpu, f"{out_dir}/train.log")


def run_jobs(jobs, gpus, jobs_per_gpu, report_every=20):
    """Run callables job(gpu) -> result on a pool of GPU slots; yield results as they finish."""
    slots = [g for g in gpus for _ in range(jobs_per_gpu)]

    def work(item):
        k, job = item
        return job(slots[k % len(slots)])

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        for n, result in enumerate(pool.map(work, list(enumerate(jobs))), 1):
            if n % report_every == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} done", flush=True)
            yield result
