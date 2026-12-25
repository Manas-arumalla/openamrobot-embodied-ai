# evaluation

C14 evaluation (RC2-AG07). Results reference the dataset release (`dataset_id`, `sha256`) and the model weights sha256; neither
datasets nor weights are stored in Git.

## Built: closed-loop evaluation on stored scenarios

The one evaluator for policies in simulation. It runs any `Policy` on a stored Gym scenario set, judges every episode with the
Gym's own checks (`gym/task.py`), and gives the gate verdict.

| Module | Content |
|---|---|
| `closed_loop.py` | `evaluate(backend, make_policy, scenario_set, task, layout, gate, label, policy_rate_hz=None, trained_on=None)` returns a `Report`; `Report.write(folder)` writes `report.json` and `episodes.csv` |
| `trained_policy.py` | A policy trained on a C9 dataset, in the Gym: `read_dataset(path)` and `check_trained_on` (the dataset against the backend), `C9Policy` (a `Policy` around a `C9Actor`), `gym_action` (C9 degrees back to the layout's radians) |
| `machine.py` | `machine_details()`: the machine an evaluation ran on, for the manifest |
| `gate.py` | `judge`: PASS, FAIL or INCOMPLETE against the task's gate (`gym/config/tasks/<name>/gate.yaml`, read by `gym.gate.load_gate`), and `wilson_interval` for the success rate |

- **One episode per scenario, in file order**, through `gym.rollout.run_episode`. `make_policy` is called once per episode.
- **The report** gives the success count and rate with a Wilson 95 % interval, failure categories, prohibited collisions and
  joint-limit violations (totals and the scenarios they occurred in), invalid episodes with their messages, clipped actions, the
  verdict with its reasons, and the run manifest (`gym/manifest.py`) with the policy's settings. A test-set report is labelled
  `in-distribution held-out`: every split comes from the same scenario sampler.
- **Invalid episodes:** if the simulation breaks down (`SimulationError`), the episode is reported as invalid, never as a success or a
  failure, and the verdict stays INCOMPLETE.
- **PASS or FAIL** needs every scenario of a test set of at least 100, and a backend whose `describe()` says which robot and scene
  ran (`expansion_sha256`, `model_sha256`, `upperbody_sw.commit`; the same check as `gym.conformance.check_backend`). Val and
  partial runs are always INCOMPLETE.
- **Refused before any episode runs:** a scenario set of another task, or made in another scene than the task's, and a policy
  trained at another rate than the backend steps at (`policy_rate_hz`, e.g. `fps` in a LeRobot dataset's `info.json`). With
  `trained_on` (the policy's dataset), also a dataset whose policy features differ from what this backend records
  (`gym/c9_writer.py`): image keys and shapes, joint names and order, units (from the C9 source profile; a dataset without one is
  refused), rate, or a feature this backend does not give. Also a dataset recorded on the split being evaluated: a dataset the
  Gym recorded lists its scenario sets and their splits in `meta/openamrobot/gym_manifest.json`, and the splits' seeds are
  disjoint (`gym/splits.py`); one that does not record the splits is refused. The error lists every difference.
- **A policy trained on another model** (the dataset's `model_sha256` is not the backend's) runs; the manifest's `trained_on` says
  which dataset, its `info.json` hash and `same_model_as_backend`.
- **No simulator or learning framework is imported here.** The backend and the policy are passed in. The evaluator renders whatever
  the backend renders, because ACT uses images.
- **The machine is in the report:** `tools/evaluate.py` writes the manifest's `machine` (`machine.py`): OS, processor, Python, PyTorch,
  NumPy and MuJoCo versions, the CUDA device if PyTorch used one, and the graphics card and driver that drew the images. If reading
  them fails, `machine` is null, `machine_error` says why, and the report is still written. The same
  checkpoint gave 46, 47 and 49 of 50 on three machines (#24), so compare results only with this next to them.
- **Imports go one way:** `training` -> `evaluation` -> `gym`. The gym never imports this package.
- **Run it:** `tools/evaluate.py --task NAME --policy expert|hold --split val|test --out DIR` (needs MuJoCo; the task defaults to
  `grocery-pick-lift`). Build and debug on val; the test set is run once per policy, at the end, and needs `--final`.
- **A test run leaves a trace from its start.** Before the first test episode the tool writes `<out>/started.json`: label, checkpoint
  sha256 (none for the expert and holding still), scenario set, backend, commit, start time and command. The report's manifest
  repeats it as `test_run_started`. The tool will not start a test run in a folder that has `report.json` or `started.json`, so a
  run that stopped before its report cannot be started again there unnoticed. Post the command and the folder on the tracking
  issue before a test run, because another `--out` is not caught.
  `--backend MODULE:CLASS` with `--backend-arg NAME=JSON` runs on another backend (default the temporary one). The expert and
  holding still run with rendering off on a backend that renders through `_render`, as `tools/expert_table.py` does.
- **Videos:** `--videos N` (default 10, LeRobot's own evaluator's default for `max_episodes_rendered`) writes the first N
  episodes as one MP4 per camera, `<out>/videos/<scenario>/<camera>.mp4`, encoded as LeRobot writes video (libx264, yuv420p, at the
  policy rate) as the frames come. For the expert and holding still, rendering is on for those episodes only; the manifest's
  `videos` lists them. Needs PyAV (`av`, installed with the `lerobot` extra).

**A trained policy** plugs in by its loader: `--policy MODULE:FACTORY --policy-arg NAME=JSON ... --trained-on DATASET`. The loader
returns a `C9Actor`: `reset(seed)` and `act(frame)`, where `frame` holds the C9 image keys (uint8 height x width x 3), `observation.state`
(16 values, C9 order, degrees) and `task`, and the action is 16 values in C9 order, in degrees, as its dataset stores them.
`C9Policy` does the mapping to and from the Gym's names and radians, so the loader holds only what belongs to the checkpoint:
image preprocessing, normalization, action chunks or temporal ensembling. Its `settings` attribute (checkpoint and hash, chunk
execution) goes into the manifest. For a test run, `settings` must give `checkpoint_sha256`, the checkpoint's sha256 as 64 lowercase
hex digits (as `training/cli.py` writes it), with or without `sha256:`; without it the run is refused before any episode, so a test report always names the weights it tested. As LeRobot does: a policy's features come from its dataset's `info.json`, and the environment's
observation is mapped to them before the policy sees it. The loader lives with the training code (`training/`), not here.

## Planned

- C14 offline evaluation on held-out dataset releases.
