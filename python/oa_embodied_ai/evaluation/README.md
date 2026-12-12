# evaluation

C14 evaluation (RC2-AG07). Results reference the dataset release (`dataset_id`, `sha256`) and the model weights sha256; neither
datasets nor weights are stored in Git.

## Built: closed-loop evaluation on stored scenarios

The one evaluator for policies in simulation. It runs any `Policy` on a stored Gym scenario set, judges every episode with the
Gym's own checks (`gym/task.py`), and gives the gate verdict.

| Module | Content |
|---|---|
| `closed_loop.py` | `evaluate(backend, make_policy, scenario_set, task, layout, gate, label, policy_rate_hz=None)` returns a `Report`; `Report.write(folder)` writes `report.json` and `episodes.csv` |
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
  trained at another rate than the backend steps at (`policy_rate_hz`, e.g. `fps` in a LeRobot dataset's `info.json`).
- **No simulator or learning framework is imported here.** The backend and the policy are passed in. The evaluator renders whatever
  the backend renders, because ACT uses images.
- **Imports go one way:** `training` -> `evaluation` -> `gym`. The gym never imports this package.
- **Run it:** `tools/evaluate.py --task NAME --policy expert|hold --split val|test --out DIR` (needs MuJoCo; the task defaults to
  `grocery-pick-lift`). Build and debug on val; the test
  set is run once per policy, at the end, and needs `--final`.

A trained policy (the ACT checkpoint) is wrapped as a `Policy` in `training/`, not here: temporal ensembling, units and the
checkpoint's settings belong to it. It then calls `evaluate` like any other policy.

## Planned

- C14 offline evaluation on held-out dataset releases.
