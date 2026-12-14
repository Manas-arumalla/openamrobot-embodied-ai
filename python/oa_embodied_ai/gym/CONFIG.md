# Gym config: where every value comes from, and why

The [README](README.md#2-config-files) lists the config files. This page explains the rules behind them, how they compare with other
robot-learning frameworks, and what is particular to ours.

## The rules

1. **Facts are read, never copied.** A fact about the robot or the scene (joint names, limits, cameras, finger bodies, which body is
   the product) is read from where it is defined: the robot model, the robot's controller file, the scene model or the file the scene
   is built from. Each config file lists, under `reads:`, every fact the Gym reads, the file it comes from and the rule. A test checks
   that the list and the loaders match. A copy would drift the next time the robot changes, and nothing would say so.
2. **Choices are written down with an owner and a basis.** A value that is ours to pick (the action rate, the image size, the
   start region of the product, a tolerance) sits under `choices:`, with `owner` (who sets it) and `basis` (decided, chosen,
   measured or estimated, and how). A choice without either is refused.
3. **The pin says what was read.** `robot.yaml` names the upperbody-sw repository, commit and patches the robot is built from, and the
   hash of the generated model. Source files are read as they are at that commit (`git show`), whatever the checkout has checked out;
   the built model is checked against its hash.
4. **Each value lives with what it depends on.** Robot facts and robot choices in `robots/<robot>/robot.yaml`; scene facts and choices
   that depend on the scene in `scenes/<scene>.yaml`; rules in `tasks/<task>/`. A value that depends on robot and scene together (the
   shelf collision probe, the joint-limit tolerance measured on this model) goes with the scene, which names its robot.
5. **The task speaks in roles.** `task.yaml` names no body: its rules say `product`, `fingers`, `left_fingers`, `world`,
   `floor_contacts`. `load_task()` binds each role to bodies of the task's scene and robot. The same rules then hold for another
   scene or robot.
6. **The backend owns its observation and action spaces.** The Gym spec gives them to AG02. A backend passes its own rate, controllers
   and image size to `load_joint_layout()` and `load_camera_map()`; `robot.yaml` holds the defaults. Robot facts cannot be passed: they
   come with the robot. Everything else in the Gym reads the spaces from the backend (`backend.layout`, `backend.cameras`).
7. **A run records what it used.** The run manifest records every resolved value, which choices were passed and which were defaults,
   and the stand-ins in force. Judging or reproducing a run needs the manifest, not the checkout.

## How a run resolves its values

| Value | Kind | Where it comes from | Used by |
|---|---|---|---|
| Joints: names, limits, order | Fact | Robot model (actuator order), joints of the policy's controllers in `arm_controllers.yaml` | Backend, policy, joint-limit check |
| Cameras: names, field of view | Fact | Robot model | Backend, policy |
| Finger bodies of each hand | Fact | Robot model: the body of each gripper controller's joint and of the joint that mimics it | Grasp check |
| Robot root body | Fact | Robot model | Which bodies are robot, which environment |
| Product | Fact | The scene's source, `store.yaml` (`product.name`) | Task's `product` role |
| Environment bodies, world body | Fact | Scene model: bodies neither under the robot's root nor under the product | Collision and support checks |
| Product start position | Fact | Scene model, initial state | Scenario files |
| MuJoCo version, dependency revisions | Fact | upperbody-sw `simulation/requirements.txt`, `upstream_pins.yaml` | Backend version check, licences |
| Action rate, image size, policy controllers | Choice, AG02 | Passed by the backend, else `robot.yaml` | Backend, recording, policy |
| Bodies allowed on the floor | Choice, robot team | `robot.yaml` (no robot source states it yet) | Collision check |
| Collision probe, joint-limit tolerance | Choice, AG00 | `scene.yaml` | Conformance, joint-limit check |
| Start region, success thresholds, allowed contacts, instruction | Choice, AG00 | `task.yaml` | Scenario files, success check, policy |
| Pass mark | Gym spec | `gate.yaml`, citing the spec | Gate |

Everything is read once per process: loading a model takes about 0.15 s, reading a file at the pinned commit about 0.04 s. Nothing
is read during a step.

## What other frameworks do

The rules above are the common pattern; we did not invent them.

| Pattern | How others do it |
|---|---|
| Robot facts come from the robot's asset, found by name, not listed by hand | [Isaac Lab](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_assets/isaaclab_assets/robots/franka.py) selects joints by pattern (`joint_names_expr=["panda_joint[1-4]"]`) and bodies with `SceneEntityCfg("robot", body_names=...)`; joint limits are read from the simulator's view of the asset. |
| The grasp check belongs to the robot; the task passes the object | [ManiSkill3](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/pick_cube.py): `self.agent.is_grasping(self.cube)`, implemented in the [Panda agent](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/agents/robots/panda/panda.py) with its finger links. [robosuite](https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/environments/manipulation/lift.py): `_check_grasp(gripper=self.robots[0].gripper, object_geoms=self.cube)`, with the finger pads named by the gripper model (`important_geoms`). |
| The start variation belongs to the task | ManiSkill3 samples poses in the task's `_initialize_episode`; robosuite's Lift builds its own `UniformRandomSampler(x_range=..., y_range=...)`; [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/__init__.py) fixes initial states per task and places objects in regions with ranges in each task's BDDL file; Isaac Lab sets `reset_root_state_uniform(pose_range=...)` in the task's events. |
| Robot, scene and task are separate and composed when the environment is built | [Isaac Lab Arena](https://isaac-sim.github.io/IsaacLab-Arena/release/0.2.1/pages/concepts/concept_overview.html): "three independent sub-pieces: Scene, Embodiment, and Task"; "swap the Franka for a G1, or the kitchen for a warehouse, with no changes to the task". |
| Files hold defaults; the user overrides choices when building the environment | ManiSkill3 [`gym.make(..., robot_uids=, control_mode=, sensor_configs=dict(width=, height=), sim_config=)`](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/envs/sapien_env.py); robosuite `control_freq`, `camera_heights`, `camera_widths`; Isaac Lab [Hydra](https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/features/hydra.rst) `env.<path>=<value>`; [LeRobot](https://github.com/huggingface/lerobot/blob/main/src/lerobot/envs/configs.py) `EnvConfig` with `fps`, overridden as `--env.<field>`. |
| A dataset records the rate it was recorded at | LeRobot datasets record `fps` in `meta/info.json` ([dataset v3](https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx)). |
| Mapping robot joints to a policy's inputs is a separate, written step | [GR00T](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/finetune_new_embodiment.md): a new embodiment needs a `ModalityConfig` and the index ranges in the dataset's `meta/modality.json`. Ours is C9's adapter profile, applied by the exporter. |

Sources checked on 9 Dec 2026, on each project's main branch.

## What is particular to ours

1. **The robot is another team's build, not an asset we ship.** The frameworks above ship their robot assets inside the package, so
   the asset and the code move together. Our robot model is generated by openamr-upperbody-sw from xacro, and changes through
   pull requests (#169, #109) before they merge. So we pin a commit with patches, read its source files at that commit with the
   patches applied, and check the generated model by hash. Reading instead of copying matters more here than for them: the robot
   changes under us.
2. **The scene is built with the robot inside it.** upperbody-sw composes the scene around the generated robot, so a scene cannot
   exist without its robot. The scene therefore has no pin of its own, and "environment" is read as everything that is not under the
   robot's root body.
3. **Several teams own the values.** In a framework one team owns all the config. Here the Gym spec gives the spaces to AG02, the
   robot team owns robot behaviour that no file states yet, AG00 owns the tasks and the checks. So each choice names its owner, and the
   owner can set it without editing another team's code.
4. **The output format is someone else's contract.** Datasets go out in C9's format (LeRobot v3.0), whose joint and camera names and
   units differ from the robot's (`left_joint_1.pos` in degrees against `openarm_left_joint1` in radians). The Gym uses the robot's
   names and radians throughout, as the Gym spec requires, and C9's names appear only in the exporter, like GR00T's modality mapping.
5. **The simulator will change.** MuJoCo now, Isaac Lab from January. Because facts are read from the robot and scene, roles are bound
   from them and one `task.py` judges, the same task files hold for both backends.
6. **Every value can be traced.** Facts name their source and rule, choices their owner and basis, runs the values they used. The
   frameworks above record what a run used (LeRobot's `info.json`, ManiSkill's trajectory metadata), but not why a value is what it is.
   We need that because results are reviewed as development evidence and several values are still provisional.

## Costs

- **The checkout is needed.** Reading facts needs the upperbody-sw checkout with the pinned commit and the built robot and scene.
  Without it, the tests that need them skip (most of the Gym's tests). How CI gets the robot is not settled.
- **One fact has no source yet.** Which robot bodies may touch the floor is written down by us until the robot team states it.
- **Git and MuJoCo are needed to load a task**, because roles are bound from the models. Judging a finished run needs only its manifest.
