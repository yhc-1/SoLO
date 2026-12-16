# Copyright (c) 2018-2023, NVIDIA Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from phc.env.tasks.vec_task_wrappers import VecTaskPythonWrapper
from phc.env.tasks.humanoid_speed_command import HumanoidSpeedCommand
from phc.env.tasks.humanoid_goal_reach import HumanoidGoalReach
from phc.env.tasks.humanoid_traj_window import HumanoidTrajWindow
from phc.env.tasks.humanoid_path_follow import HumanoidPathFollow
from phc.env.tasks.humanoid_path_follow_window import HumanoidPathFollowWindow
from phc.env.tasks.humanoid_path_follow_speed_command import HumanoidPathFollowSpeedCommand

from isaacgym import rlgpu

import json
import numpy as np

TASK_REGISTRY = {
    "HumanoidSpeedCommand": HumanoidSpeedCommand,
    "HumanoidGoalReach": HumanoidGoalReach,
    "HumanoidTrajWindow": HumanoidTrajWindow,
    "HumanoidPathFollow": HumanoidPathFollow,
    "HumanoidPathFollowWindow": HumanoidPathFollowWindow,
    "HumanoidPathFollowSpeedCommand": HumanoidPathFollowSpeedCommand,
}


def warn_task_name():
    raise Exception("Unrecognized task!\nTask should be one of: [BallBalance, Cartpole, CartpoleYUp, Ant, Humanoid, Anymal, FrankaCabinet, Quadcopter, ShadowHand, ShadowHandLSTM, ShadowHandFFOpenAI, ShadowHandFFOpenAITest, ShadowHandOpenAI, ShadowHandOpenAITest, Ingenuity]")


def parse_task(args, cfg, cfg_train, sim_params):

    # create native task and pass custom config
    device_id = args.device_id
    rl_device = args.rl_device

    cfg["seed"] = cfg_train['params'].get("seed", -1)
    cfg_task = cfg["env"]
    cfg_task["seed"] = cfg["seed"]

    task_cls = TASK_REGISTRY.get(args.task)
    if task_cls is None:
        raise NameError("Unknown task %r. Known tasks: %s" % (args.task, list(TASK_REGISTRY.keys())))
    task = task_cls(cfg=cfg, sim_params=sim_params, physics_engine=args.physics_engine, device_type=args.device, device_id=device_id, headless=args.headless)
    clip_observations = cfg_train['params'].get("clip_observations", np.inf)
    task.clip_observations = clip_observations  # same value wrapper uses, so task can match main-policy obs (e.g. frozen low-level)
    env = VecTaskPythonWrapper(task, rl_device, clip_observations)

    return task, env
