# Virtual AI Gym foundations (RC2-AG00)

The Gym tests a policy on a task, in simulation. Three things are chosen by name, each with its own config:

- **Robot:** `config/robots/<name>/robot.yaml`: the model pin. Joints and cameras are read from the pinned model. Now `bp000`.
- **Scene:** `config/scenes/<name>.yaml`: the model pin of the world around the robot. It names the robot it was composed with. Now
  `grocery`.
- **Task:** `config/tasks/<name>/`: rules, instruction, pass mark and scenarios. It names the scene it runs in, and so the robot. Now
  `grocery-pick-lift`: grasp a product on the shelf and lift it (Use Case 1), judged by the **grasp-and-lift checks** in `task.py`,
  which other tasks can reuse.

The Gym is built on two ideas:

1. **What will change is swappable.** The **simulator** and the **policy** plug in through **small interfaces**; the **robot**, the
   **scene** and the **task** are **chosen by name**. Every combination is judged by the same rules on the same episodes. The robot and scene swaps are not wired
   through yet: see [Swapping the robot or the scene](#swapping-the-robot-or-the-scene).
2. **Every value has one source.** Facts about the robot and the scene are read from the pinned robot and scene, never copied; our
   choices are written down with an owner and a basis; a run records what it used. Why, and how other frameworks do it:
   [CONFIG.md](CONFIG.md).

## 1. Swappable simulator, policy, robot, scene and task

The simulator and the policy will both change: MuJoCo now and Isaac Lab later, a scripted expert now and a trained ACT policy later.
Each plugs in through a small interface in `interfaces.py`, so a swap does not touch the rest.

```
 Simulator (Backend)                                       Policy
 temporary MuJoCo      ── images, joint values ──>         scripted expert
 later AG02, Isaac Lab <── 16 joint targets ─────          later trained ACT
        │
        │ contacts, joint values, each object's pose and lowest point
        v
 task.py decides: success or failure  ──>  evaluation/gate.py: PASS, FAIL or INCOMPLETE
```

`rollout.py` runs this loop for one episode.

### Swapping the simulator

A simulator implements `Backend`: place the scenario's objects, apply an action, and report what happened. It knows nothing about the
task; `task.py` judges success from what it reports. In short:

- `reset(scenario)` puts each body in `scenario.objects` (body name -> pose) at its pose. Other bodies keep the scene's pose. It
  samples nothing itself.
- `step(action)` applies 16 joint targets for one 30 Hz step and raises `SimulationError` if the simulation diverges.
- `contacts()` lists the bodies touching at the end of the step, by name; the grasp and support checks use it.
  `contacts_since_last_step()` lists every pair that touched at any physics step since the last `step()`, so a touch shorter
  than one control step is not missed; prohibited collisions use it.
- `task_state()` gives a `BodyState` (pose and lowest point, world z) for every body in `scenario.objects`, now and at reset.
- `Observation.privileged` holds the same bodies' poses under their names, plus `eef_pose_left` and `eef_pose_right`.
- `describe()` says what ran and from where: `stand_in` (bool) with `stand_in_reason`, `keyframe` (must be the task's
  `start_keyframe`), `expansion_sha256`, `model_sha256` and `upperbody_sw` (the commit and patches). A verdict without them is
  INCOMPLETE. Optional `camera_extrinsics` give each camera in the robot's root body.

Before it is used, it must pass the shared checks:

```python
from oa_embodied_ai.gym.conformance import check_backend
from oa_embodied_ai.gym.task import load_task
assert not check_backend(lambda: MyBackend(), task=load_task("grocery-pick-lift"))
```

They check image and state shapes, timing, that every scenario object is placed and reported, and repeatability, on the given task's
scenarios, plus what the task's success checks require at reset (for grasp and lift: the product rests on the shelf or tote). They also move every joint to see that the right arm,
hand and wrist image respond, and drive a hand into the shelf to see that the collision is reported. They do not show that two
simulators have the same physics, so re-check the expert after every swap.

**Backend contract.** AG02 builds on this interface: the `Backend` methods; `Scenario`, `Observation`, `TaskState`, `BodyState` and
`Contact`; the shared configs (`scenes/grocery.yaml` with `robots/bp000/robot.yaml`, read through `load_scene()`; the joint layout and camera map, read through `load_joint_layout()` and `load_camera_map()`; `conventions.yaml`); and `check_backend(..., task=...)`.
It only grows, by fields with defaults; nothing is renamed or removed without the backend owners. `tests/test_gym_contract.py` pins it.
The backend sets its observation and action spaces (`self.layout`, `self.cameras`): the loaders take its choices of rate, controllers
and image size as arguments, and everything else in the Gym reads them from the backend. A backend holds no task, and never sets `Observation.instruction`: the episode loop adds it for the policy. `BodyState` covers rigid
bodies; a task with a drawer or door would add joint state as a new optional field.

Until AG02 is ready, the temporary MuJoCo backend stands in, so the expert and the evaluator do not have
to wait.

### Swapping the policy

A policy implements `Policy`: it receives an observation and returns 16 joint targets. The expert and ACT run through the same loop,
with one difference: the expert may read the true product pose from the simulator (`Observation.privileged`). A real robot does not
have that pose, so it is hidden from every policy that does not set `uses_privileged = True`, and it is never recorded as a policy
input. Policies don't get the scenario's seed either, because the pose can be computed from it.

### Swapping the robot or the scene

A task names its scene, and the scene names its robot, so the task fixes what an episode runs on. Scenario files from v3 on record the
scene and robot they were made for, and a set made for another is refused. A new scene is a new `scenes/<name>.yaml`; a new robot is a
new `robots/<name>/` folder. Not wired through yet (internal, no effect on the `Backend` contract):

- The temporary MuJoCo backend always loads the default scene, and `bp000`'s joint layout and cameras. It does not read the task's scene.
- Only the 16-joint layout is tested.
- The robot is not chosen apart from the scene: the scene names its robot, and `model_sha256` is the scene composed with that robot,
  so another robot needs another scene file. Planned in #19: the robot and the scene are chosen separately and composed when loaded,
  as in Isaac Lab Arena, ManiSkill and robosuite (upperbody-sw's `compose_mujoco.py` already takes the robot as `--robot`), with one
  model hash per scene and robot pair.
- Values that depend on the robot are not yet keyed by robot: the task's `start_keyframe` (`L1000_home`: lift at stop L1000, arms at
  home) and the scene's `collision_probe` (a `bp000` joint) hold for `bp000` only.

The task itself names no body: its rules are in roles (product, fingers, world), bound to the scene's and robot's bodies when it is
loaded. So a task moves to another scene by changing its `scene:` once the backend loads the task's scene.

### Adding a task

`grocery-pick-lift` is the only task so far. Tasks are meant to live side by side, each loaded by name, so that
one person can work on task A and another on task B, and one policy can also be trained on several. The Gym keeps what every task
shares apart from what is specific to one:

| Part | Shared by every task | Specific to the task (now: `grocery-pick-lift`) |
|---|---|---|
| Simulator interface | `Backend`: places and measures any named bodies (`Scenario.objects`, `TaskState`, `BodyState`) | — |
| Episode loop and judging | `rollout.py`, `splits.py`, `gate.py` (the pass mark), `evaluation/gate.py` (the verdict); in `task.py`: collision rules, joint-limit check, time limit, outcome records | The success checks it uses (now the grasp-and-lift checks in `task.py`). `tasks/<name>/task.yaml`, with its `instruction` and `scene`; `tasks/<name>/gate.yaml` |
| Robot and scene | `conventions.yaml`. A robot folder and a scene file are shared by every task that names them | The scene it names, and through it the robot (now `grocery` with `bp000`) |
| Episodes | Scenario file format, seed ranges | `tasks/<name>/scenarios/*.json`; the start region in its `task.yaml` |
| Backend checks | Shapes, timing, placement of every scenario body, repeatability (`conformance.py`) | `task.reset_problems`: the object rests on the environment at reset; the shelf collision probe (optional, in the scene's `scene.yaml`) |
| Demonstrations | `Policy` | `expert.py`, `expert.yaml` |

- **A new task:** its own folder `config/tasks/<name>/` (task.yaml, gate.yaml, scenarios/). If the grasp-and-lift checks don't fit
  it, it also needs its own success checks and its own expert. The simulator interface and the backends do not change. A task in
  another scene or with another robot: see [Swapping the robot or the scene](#swapping-the-robot-or-the-scene).
- **Not done yet (internal, no effect on backends):** the grasp-and-lift checks and failure categories are still inside `task.py`,
  so until they move into a module of their own, new success checks mean editing `task.py`. The v2 scenario files don't record
  their scene; the manifest lists that as a stand-in.

### What stays fixed, so that results can be compared

- **One judge.** Simulators only measure; `task.py` decides. Otherwise 80 % in MuJoCo and 80 % in Isaac Lab could mean different things.
- **The same episodes.** Every policy starts from the same saved scenarios. [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
  also evaluates from a fixed set of initial states.
- **A separate test set.** Train, val and test use seed ranges that cannot overlap. Val is for choosing checkpoints, test for the final
  report only.

### Why not `gymnasium.Env`?

It would also have worked, since `step()` could call `task.py`. But the tools we plan to use each expect a different kind of Gymnasium
environment:

| Tool | Resets | Steps |
|---|---|---|
| [`lerobot-eval`](https://github.com/huggingface/lerobot/blob/v0.6.1/docs/source/envhub.mdx) (0.6.1) | Never by itself | One action per environment |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab/isaaclab/envs/manager_based_rl_env.py) (3.0) | Finished environments, inside the same `step()` | One action per environment, in GPU batches |
| [RLinf](https://rlinf.readthedocs.io/en/latest/rst_source/extending/new_env.html) (0.4) | Several environments from one shared start state | Batches of action chunks |

Whichever one the core copied, the others would still need an adapter. So the core holds only what must be the same everywhere
(scenarios, checks, joint and camera names), and each tool gets a thin adapter. The one for `lerobot-eval` is planned.

### Why not an existing cross-simulator framework?

[RoboVerse MetaSim](https://github.com/RoboVerseOrg/RoboVerse) also runs one task on several simulators. Its 1.0 came out on 28 November
2026, too close to rc.2 to build on. It can be tried in January as another `Backend`.

## 2. Config files

Every value the Gym uses is one of three kinds, and each config file says which:

- **Read** from the pinned robot or scene, never copied: each file's `reads:` lists every fact the Gym reads, the file it comes from
  and the rule. Values are read once when a run starts and recorded in the run manifest.
- **Ours**, under `choices:`, each with its `owner` (who sets it) and its `basis` (decided, chosen, measured or estimated). A value
  owned by a backend's author is a default the backend can replace by passing its own.
- **The pin** itself: which repository, commit, patches and model hashes.

Why the config is built this way, and how other frameworks do it: [CONFIG.md](CONFIG.md). The rows follow the order of a run. Run
the tests after any change.

| File | What it holds | How it is applied | If you change it | Status |
|---|---|---|---|---|
| `robots/<robot>/robot.yaml` (now `bp000`) | **Pin:** the upperbody-sw repository, commit and patches the robot model is built from, and the model's expansion hash. **Reads:** joints (those of the policy's controllers in the robot's controller file, in the model's actuator order, with the model's names and limits), cameras, finger bodies (each gripper controller's joint and its mimic), root body. Source files are read at the pinned commit (`git show`): the controller file, `upstream_pins.yaml` (licence revisions). **Ours:** each choice names its owner. The observation and action spaces are AG02's (Gym spec): the controllers the policy drives, 30 Hz and 640x480 are defaults proposed by AG00, and a backend passes its own (`load_joint_layout(rate_hz=..., policy_controllers=...)`, `load_camera_map(width=..., height=...)`); robot facts cannot be passed. The bodies allowed on the floor are the robot team's to confirm | **Load:** `load_joint_layout()`, `load_camera_map()`, `load_robot_bodies()`; the layout's and camera map's `source`, recorded in the run manifest, says which choices were passed and which are defaults. **Each step:** the action is clipped to the limits, converted to simulator values and applied for 1/30 s; each camera is rendered under `observation.images.<camera name>` | Pin: rebuild, re-check the expert, record and train again. Choices: record and train again | Stand-in: upperbody-sw main with #169, #109 and its lock entries as patches; arms only, 30 Hz and 640x480 proposed, for AG02 to confirm; camera values from the model, not calibration |
| `scenes/<scene>.yaml` (now `grocery`) | Built from its robot's pin; no pin of its own. **Pin:** the scene file and its hash (`model_sha256`, built on Linux; `same_pin_builds` lists a build of the same pin on another OS that differs, with why; none at this pin), the MuJoCo version (read from upperbody-sw `simulation/requirements.txt`). **Reads:** the product (named in the scene's source, `store.yaml`), the environment bodies (neither robot nor product), the world body, the product's start position. **Ours:** the shelf collision probe, the joint-limit tolerance (measured MuJoCo overshoot) | **Load:** `load_scene()`, `load_scene_bodies()`; the backend opens this scene and stops if the scene or robot file differs from the pinned one (mesh files are not checked). **Before any run:** the product's start position is used to write the scenario files | Pin: rebuild, update `model_sha256`, re-check the expert | Stand-in: the scene is ub #169, a patch of the robot pin |
| `tasks/<name>/scenarios/*.json` | Every policy is tested on the same episodes | **Reset:** the backend puts each body in a row's `objects` at its pose (v2 rows hold only the product, as `object_pose`) | Never edit: write a new version with `tools/write_scenarios.py` | v2: 1,500 train (AG04 needs 1,000 accepted episodes), 50 val, 100 test. Don't use v1: its start ranges were so small that a fixed arm path passed the gate |
| `tasks/<name>/task.yaml` | **Ours, all of it:** the rules, the same for the expert and the trained policy, loaded by name (`load_task("grocery-pick-lift")`). Its `instruction` says the task in one sentence: the policy gets it, and datasets record it as C9's `task.instruction` (our wording; ACT does not read it, and rewording later revises dataset metadata only). Its `scene` names the scene it runs in. The rules name no body: they use roles (`product`, `fingers`, `left_fingers`, `right_fingers`, `world`, `environment`, `floor_contacts`), bound to the scene's and robot's bodies by `load_task()`. Its `choices` hold the product's start region (offsets from the scene's product start; estimated) and the success values, each with its basis: 3 cm lift (robosuite Lift uses 4 cm at the centre), 1 s hold (longer than the longest hold before a drop in the blind control, 0.6 s), 20 s limit (twice the expert's 10 s) | **Before any run:** the start region is used to write the scenario files. **Each step:** `task.py` ends the episode on success (held 3 cm up for 1 s, touching only the hand), a prohibited collision or a joint-limit violation; the time limit is 20 s | Rules: evaluate again. Start region: write new scenario files | Success values measured; collision rules proposed; start region estimated |
| `tasks/<name>/gate.yaml` | The pass mark of the task, set before the result is known (`load_gate("grocery-pick-lift")`) | **After all episodes:** `evaluation/gate.py` gives PASS, FAIL or INCOMPLETE, with a Wilson 95 % interval. It needs every test scenario exactly once: 100 episodes, at least 80 % success, no prohibited collision, no joint-limit violation | Judge the results again | From the Gym spec (`09_VIRTUAL_AI_GYM.md`) |
| `conventions.yaml` | One set of units, quaternion order and frames for every simulator | **Not a switch:** it is a written rule, and each backend converts its own values to match | Change the code as well; editing the file converts nothing | Fixed |
| `expert.yaml` | **Ours (AG03):** the scripted expert's settings, each under `choices` with its basis: arm, via pose, grasp height, grasp depth, timing, joint limits, IK tolerance | **First step:** the expert plans its path with them | Run `tools/check_expert.py`, then `tools/expert_table.py` on val, then record again | Tuned on the single-hull fingers; re-check after ub #111. The 3 degree margin on joints 2 and 6 is a placeholder until measured on the real arm |

A stand-in is a value we chose until the real one arrives. `manifest.py` records the settings of a run and lists its stand-ins.

## Limits and open work

### By design

- One robot (`bp000`), one scene (`grocery`) and one task (`grocery-pick-lift`) so far, with one set of success checks, grasp and
  lift; see [Swapping the robot or the scene](#swapping-the-robot-or-the-scene) and [Adding a task](#adding-a-task).
- Simulation only. It tests the policy, not the ROS policy runner or the real robot. Results are development evidence (L1 and L2),
  never physical, safety or release acceptance.
- Not for reinforcement learning: there is no reward, and one environment runs at a time. Adding it would need a reward computed
  next to the task's success checks, a Gymnasium-style adapter (`terminated` for success or failure, `truncated` for the time
  limit) and many environments at once, best on a GPU backend such as Isaac Lab or MJX.
- The scripted expert uses the left arm only and reads the true product pose (`privileged`). It plans once and does not react if
  the product moves.
- The start region is what the left arm can reach without the lift, not the whole tote.

### Reading results

- A fixed arm path that never looks at the product still succeeds on 32 of 50 val scenarios. Compare a policy with that, not with
  zero (`tools/check_mujoco_temp.py` measures it; it runs on val only).
- If the simulation breaks down, `run_episode` raises `SimulationError`. That episode is invalid, neither a success nor a failure,
  and the gate stays INCOMPLETE.

### Known issues

- Scene hash per OS: at this pin, macOS arm64 and Linux amd64 builds give the same `model_sha256` and byte-identical model and
  mesh files, so the scene lists no `same_pin_builds`. This is not guaranteed for later pins: the upperbody-sw generator computes
  rotations with `math.sin` and `math.cos` (`urdf_model.py`), whose last bit can differ between the two C maths libraries, as
  `tan` and `atan` did for the base camera at an earlier pin (openamr-upperbody-sw #166). Rebuild on both after a re-pin.
- `test_conforms_on_two_scenarios` failed about one run in three or four up to 9 Dec: with two MuJoCo backends open at the same
  time, the head image at the first step sometimes differed. Not reproduced on 11 Dec: 0 of 10 runs of the test, 0 of 8 of its module,
  0 of 60 pixel-by-pixel comparisons of two backends. If it fails again, record the number of differing pixels and the largest value.

### Stand-ins until other work lands

- The temporary MuJoCo backend, until AG02 replaces it.
- The robot pin is openamr-upperbody-sw main with three patches: the grocery scene (#169, open), the wrist camera poses (#109,
  draft) and their lock entries (proposed for #109). Each patch is dropped from the pin once it merges.
- The wrist camera poses: the robot pin includes openamr-upperbody-sw #109 (draft), the values AG02 also uses, provisional until the
  datum owners decide. At the grasp the product is closer than the scene's 4 cm near plane, so part of it is cut from the wrist image.
- Camera values come from the simulation model, labelled `sim-model` as the Gym spec requires, until calibrated values exist. The
  head and wrist cameras' field of view (45 degrees) is a placeholder: the robot description states it unknown until a datasheet is
  filed. The base camera's is its datasheet's, 68 degrees vertical for a 16:10 sensor; the Gym renders it at 640x480, which gives
  83.9 degrees horizontal instead of the sensor's 94 (embodied-ai #24, D5).

- Recorded datasets follow C9 v1, which is Proposed (openamrobot-interfaces, the commit CI pins). `c9_writer.py` converts joint values
  from radians to degrees with one scale per joint, as the C9 converter (#6) does; signs and zero offsets are not checked against the
  real arm, so the right gripper opens to negative degrees, as in the model.

### In progress

- C10 on recorded Gym data: the checker (#5) rejects nothing, but without a reviewed C10 policy most checks report NOT_VERIFIED,
  and C11 trains only when every check but `C10_REAL_EPISODE` passes.

## Reference

### Modules

| Module | Content |
|---|---|
| `interfaces.py` | `Backend` and `Policy` interfaces; `Observation`, `Contact`, `TaskState`, `BodyState`, `StepRecord` |
| `spec.py` | Joint layout (order, radians, limits, gripper sign) and camera map, read from the pinned robot model and controller file; the robot's and scene's bodies (`load_robot_bodies`, `load_scene_bodies`); files of the pinned repository at its commit (`pinned_text`) |
| `task.py` | Loads a task by name and binds its roles to the scene's and robot's bodies (`load_task`); the outcome checks: success (the grasp-and-lift checks: lifted and held), prohibited collisions, joint-limit violations |
| `scenarios.py` | Scenarios: the start pose of each named object; deterministic sampling and versioned scenario files, which from v3 record their scene |
| `splits.py` | Train, val and test seeds, disjoint by construction. Val is for tuning and picking checkpoints, test for the final report |
| `gate.py` | The evaluation gate of a task (`load_gate`) and the provenance check that `check_backend` and the verdict share. The verdict (PASS, FAIL or INCOMPLETE) is in `evaluation/gate.py`, which the gym never imports |
| `manifest.py` | `load_scene()`, which reads a scene and the robot pin it is built from as one; the run manifest, including the list of stand-ins in use |
| `rollout.py` | One episode of a policy on a backend; ends at success, failure or the time limit |
| `recording.py` | What a recorded step may contain (never `privileged`) |
| `c9_writer.py` | Writes episodes as a C9 dataset while they run: LeRobot 0.6.1 frames under C9 names (`left_joint_1.pos` in degrees, `observation.images.head`) and one C9 sidecar per episode, checked against the C9 schema. A rejected episode is left out and listed with its reason in `meta/openamrobot/rejected.json`. The only module that uses C9 names; imports LeRobot only when a writer is opened. Also writes the bytes behind every hash a sidecar declares (`meta/openamrobot/artifacts/`, listed in `artifacts.json`) and the dataset identity in `meta/info.json` |
| `c10_policy.py` | Builds the policy C10 (#5 `oa-c10-check`) checks a Gym dataset against: bounds, profile, identity, artifacts and release pin read from the dataset; values from `config/c10/<source>.yaml` and the task's `max_still_s`. A value chosen for one experiment is passed with a reason and recorded in the policy; the files are not edited for it. `approved: true` is only C10's input flag: the policy says its values are not reviewed |
| `conformance.py` | Checks every backend must pass |
| `fake.py` | In-memory backend for tests, no simulator |
| `backends/mujoco_temp.py` | Temporary MuJoCo backend, until AG02 replaces it |
| `expert.py` | Scripted expert (RC2-AG03). No simulator imports: the inverse kinematics is passed in. Finds its arm and gripper by the robot's names: the gripper joint from the controller file (`gripper_joints()` in `spec.py`) |
| `backends/mujoco_ik.py` | Inverse kinematics of one arm on a MuJoCo model, for the expert |

### Conventions

Radians inside the Gym. Degrees only in the LeRobot exporter. A gripper is closed at 0 and open at its own
far limit: +0.7854 left, -0.7854 right.
Quaternions are wxyz. Poses are in the world frame, z up.

### Isaac Lab mapping

| AG00 | Isaac Lab 3.0 counterpart |
|---|---|
| Scenario | Reset event term (each object's pose taken from the scenario) |
| Success / fail | Custom termination term(s) |
| Prohibited collision | `ContactSensor` with filtered partners → `illegal_contact` |
| Joint-limit violation | `joint_pos_out_of_limit` termination |
| Observation | Observation terms (`image_rgb`, `joint_pos`) |
| Action | `JointPositionActionCfg(use_default_offset=False)` |
| Conventions | Quaternions xyzw vs our wxyz; camera convention `ros`, the same as ours |

### Tests

```bash
pip install -e "python[test]"
pytest python/tests -k gym
```

Most Gym tests need the pinned robot: they run when MuJoCo is installed (`pip install -e "python[test,mujoco]"`; only the version
upperbody-sw pins is accepted, now 4.0.1), the upperbody-sw checkout holds the pinned commit, and the robot and scene are built in it.
The checkout is found next to this repository or through `OA_UPPERBODY_SW`. Without them those tests skip, and each skip names the
tracking issue (`tests/_robot.py`). Set `OA_GYM_REQUIRE_ROBOT=1` in a job that has the robot: a missing robot then fails the run
instead of skipping. `tools/check_mujoco_temp.py` (also needs Pillow) renders the cameras, measures joint-limit
overshoot and runs the blind control. `tools/check_expert.py` runs the expert and reports success, clearance and joint ranges.
`tools/expert_table.py` writes the expert's success table, with a replay and a hold-still control and a manifest.
`tools/record_expert.py` records expert episodes as a C9 dataset; it needs `pip install -e "python[mujoco,lerobot]"` (Python 3.12 or
later) and openamrobot-interfaces at the commit CI pins, found through `OA_INTERFACES_ROOT`. `--render fast` turns off shadows,
reflections and the skybox of the temporary backend (`RENDER_MODES` in `backends/mujoco_temp.py`); record and evaluate with the
same setting. `--backend MODULE:CLASS` records on another MuJoCo backend, with `--backend-arg NAME=JSON` for its arguments (AG02's
backend: `allow_unlocked=true` while the pin is not in the lock); the robot-configuration bytes are read from the pinned files and
must match the backend's `model_sha256`.
`tools/c10_policy.py --dataset <dataset> --out policy.json` writes that dataset's C10 policy; then run #5's `oa-c10-check --dataset-path <dataset> --policy policy.json --c9-schema <interfaces>/schemas/json/c9-lerobot-dataset.schema.json --report report.json`. This is a dummy run: the values are not reviewed, and several are read from the dataset under check. Camera calibration is NOT_VERIFIED unless the dataset was recorded with `--dummy-calibration`, which writes a placeholder residual (not a measurement; not for AG04 or a release). `tools/c11_inputs.py --dataset <dataset> --policy policy.json --manifest manifest.json --config training.yaml` writes C11's input manifest and #5's default training config for that dataset; then run #5's `oa-c11-train --dataset-path <dataset> --policy policy.json --input-manifest manifest.json --config training.yaml --output-dir <fresh folder> --smoke-test --allow-synthetic-eval`. The script needs #5's `oa_embodied_ai.training`, so it runs in #5's environment without `PYTHONPATH` (both PRs install `oa_embodied_ai`), and CI does not run it. C11 trains on Gym data only through `--allow-synthetic-eval`, which excuses `C10_REAL_EPISODE` and nothing else: without `--dummy-calibration` it stops on `C10_CALIBRATION`.
`tools/evaluate.py` runs the closed-loop evaluator (`evaluation/closed_loop.py`) on a task's val or test set.

**Build and check the pinned scene.** In the upperbody-sw checkout, run the `build` steps of `config/robots/bp000/robot.yaml`, then
those of `config/scenes/grocery.yaml` (`load_scene()["build"]` lists both in order). Then, in `python/`:

```bash
python tools/check_scene_build.py
```

It needs no MuJoCo. It prints a fingerprint of the scene file, the robot file and the mesh list, the build's `model_sha256`, and
whether it is accepted: as the pin (Linux) or as a documented build of the same pin on another OS (`same_pin_builds`). It exits 1
otherwise. To compare two machines, compare the three fingerprint lines.
