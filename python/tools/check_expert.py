"""Run the scripted expert from home and report success, clearance, joint ranges and time. A check for tuning config/expert.yaml.

    OA_UPPERBODY_SW=... python tools/check_expert.py --split train --count 100
    ... --limits openarm_left_joint1=-75,75 --limits openarm_left_joint6=-40,40     (degrees; try tighter joint limits)
    ... --grasp-height 0.025                                          (m above the product's centre)

Always includes the corners of the scenario region. Never runs on the test split. Clearance is the smallest distance between the left
arm (hand included) and the shelf, floor, tote or right arm, sampled at the control rate until the gripper closes.
"""

import argparse
import itertools
import math
import multiprocessing
from collections import Counter
from dataclasses import replace

import numpy as np

from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.backends.mujoco_ik import MujocoIk
from oa_embodied_ai.gym.backends.mujoco_temp import TempMujocoBackend
from oa_embodied_ai.gym.expert import ScriptedExpert, load_expert_config
from oa_embodied_ai.gym.rollout import run_episode
from oa_embodied_ai.gym.scenarios import load_sampler, load_scenarios, sample_scenarios, scenario_path
from oa_embodied_ai.gym.task import evaluate_episode, load_task

TASK = load_task(PICK_LIFT)

CLEARANCE_CAP_M = 0.10


class Clearance:
    def __init__(self, backend):
        self.mj, self.m, self.d = backend._mj, backend.model, backend.data
        self.names = [self.m.body(int(b)).name for b in self.m.geom_bodyid]
        solid = [g for g in range(self.m.ngeom) if self.m.geom_contype[g] or self.m.geom_conaffinity[g]]
        self.arm = [g for g in solid if self.names[g].startswith("openarm_left_")]
        self.rest = [g for g in solid if self.names[g] in ("world", "tote") or self.names[g].startswith("openarm_right_")]

    def __call__(self):
        best, radius, centre = (CLEARANCE_CAP_M, "", ""), self.m.geom_rbound, self.d.geom_xpos
        for a, g in itertools.product(self.arm, self.rest):
            # A plane has no bounding radius (0): always measure it.
            if radius[g] > 0 and math.dist(centre[a], centre[g]) > radius[a] + radius[g] + best[0]:
                continue
            distance = self.mj.mj_geomDistance(self.m, self.d, a, g, best[0], None)
            if distance < best[0]:
                best = (distance, self.names[a], self.names[g])
        return best


def start_worker(config):
    global backend, expert, clearance
    backend = TempMujocoBackend()
    backend._render = lambda name, height, width: None   # no images needed, and they take most of the time
    expert, clearance = ScriptedExpert(backend.layout, MujocoIk(backend), config), Clearance(backend)


def run(scenario):
    nearest = [(math.inf, "", "")]

    def watch(observation, action):
        if "close" in expert.phases and expert._step <= expert.phases.index("close"):
            nearest[0] = min(nearest[0], clearance())

    episode = run_episode(backend, expert, scenario, TASK, on_step=watch)
    outcome = evaluate_episode(episode.records, backend.layout, TASK)
    arm = np.degrees([r.action[:7] for r in episode.records])
    return {"id": scenario.id, "result": outcome.failure or "success", "plan_error": expert.plan_error, "nearest": nearest[0],
            "time": episode.records[-1].time_s, "clipped": sum(r.clipped for r in episode.records),
            "low": arm.min(0), "high": arm.max(0)}


def corners():
    cfg = load_sampler()
    x, y, z = cfg.nominal_position
    return [replace(sample_scenarios("train", 1)[0], id=f"corner dx {dx:+.3f} dy {dy:+.3f} yaw {yaw:+.2f}",
                    objects={cfg.body: (x + dx, y + dy, z, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))})
            for dx, dy, yaw in itertools.product(cfg.x_offset, cfg.y_offset, cfg.yaw)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--limits", action="append", default=[], metavar="JOINT=LOW,HIGH")
    parser.add_argument("--grasp-height", type=float)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    config = load_expert_config()
    limits = {name: [float(v) for v in values.split(",")] for name, values in (item.split("=") for item in args.limits)}
    config = replace(config, joint_limits_deg={**config.joint_limits_deg, **limits})
    if args.grasp_height is not None:
        x, y, z = config.via_position   # the via pose stays level with the grasp
        config = replace(config, grasp_above_centre_m=args.grasp_height,
                         via_position=(x, y, z + args.grasp_height - config.grasp_above_centre_m))
    groups = {"corners": corners(), args.split: load_scenarios(scenario_path(TASK.name, args.split)).scenarios[:args.count]}
    with multiprocessing.get_context("spawn").Pool(args.workers, start_worker, (config,)) as pool:
        for name, scenarios in groups.items():
            rows = pool.map(run, scenarios, chunksize=1)
            for row in rows:
                if row["result"] != "success":
                    print(f"   {row['id']}: {row['result']} {row['plan_error'] or ''}")
            distance, arm, other = min(row["nearest"] for row in rows)
            print(f"{name}: {dict(Counter(row['result'] for row in rows))} of {len(rows)}; closest {distance * 1000:.1f} mm ({arm}, {other}); "
                  f"longest {max(row['time'] for row in rows):.1f} s; clipped actions {sum(row['clipped'] for row in rows)}")
            low, high = np.min([row["low"] for row in rows], axis=0), np.max([row["high"] for row in rows], axis=0)
            print("   commanded, degrees:", ", ".join(f"j{k + 1} {a:.1f}..{b:.1f}" for k, (a, b) in enumerate(zip(low, high))))


if __name__ == "__main__":
    main()
