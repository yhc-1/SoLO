# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""The methods compared in the paper: interface, checkpoint, training recipe.

The configuration files under phc/data/cfg/env hold the full recipes; the entries below state what differs
between the methods.
"""

MOTION_FILE = "sample_data/amass_isaac_simple_run_upright_slim.pkl"
LIBRARY = "libraries/reference_states"            # SoLO reference-state library
LIBRARY_BASE = "libraries/reference_states_base"  # single-speed specialists only

# Evaluation environment of each interface.
INTERFACES = {
    "goal": "env_path_follow",                         # single lookahead goal
    "window": "env_path_follow_window",                # window of timed waypoints
    "speed_command": "env_path_follow_speed_command",  # PULSE pipeline: pure pursuit over the (v, omega) low level
}

# name -> interface:   key of INTERFACES
#         train:       env (training configuration), library and, if not the default, the learning configuration
#                      and the budget (epochs, num_envs)
#         v_cap:       realized top speed, the planner's speed cap in trajectory tracking
#         calibration: fitted v(d_s) = a2 d_s^2 + a1 d_s + a0 (single-goal policy; trajectory_tracking/calibrate.py)
METHODS = {
    "solo": dict(
        label="SoLO (ours)", interface="goal", v_cap=5.75,
        calibration=(-0.05909690383907746, 1.1502939820127638, 0.5971036744443181),
        train=dict(env="env_goal_reach", library=LIBRARY)),
    "pacer": dict(
        label="PACER", interface="window", v_cap=5.5,
        train=dict(env="env_traj_window_pacer", library=LIBRARY_BASE)),
    "pulse": dict(
        label="PULSE", interface="speed_command", v_cap=5.0,
        train=dict(env="env_speed_command", library=None, learning="ppo_speed_command", epochs=5000, num_envs=4096)),
}

MAIN = ["solo", "pacer", "pulse"]
# calibration used by the planner when a method has none of its own
DEFAULT_CALIBRATION = (-0.110, 1.544, 0.269)


def checkpoint(method):
    return f"checkpoints/{method}.pth"


def use_calibration_of(checkpoint_dir):
    """Apply <checkpoint_dir>/calibration.json (written by trajectory_tracking/calibrate.py --save), if present.

    It replaces `v_cap` and `calibration` of the listed methods, so that retrained policies are planned with their
    own measured values.
    """
    import json
    import os
    path = os.path.join(checkpoint_dir, "calibration.json")
    if os.path.exists(path):
        for method, values in json.load(open(path)).items():
            METHODS[method].update(v_cap=float(values["v_cap"]), calibration=tuple(values["calibration"]))
