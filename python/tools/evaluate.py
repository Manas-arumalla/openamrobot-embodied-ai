"""Closed-loop evaluation of a policy on stored scenarios (RC2-AG07). Needs MuJoCo. Writes report.json and episodes.csv.

    PYTHONPATH=. python tools/evaluate.py --task grocery-pick-lift --policy expert --split val --out ../outputs/eval_expert_val
    PYTHONPATH=. python tools/evaluate.py --task grocery-pick-lift --policy expert --split test --final --out ../outputs/eval_expert_test

A trained policy is plugged in by its loader, MODULE:FACTORY, called with the --policy-arg values; it returns a C9Actor
(evaluation/trained_policy.py), which acts in C9's names and degrees. --trained-on names the dataset it was trained on: the run is
refused if that dataset's cameras, joints, units or rate differ from the backend's.

    PYTHONPATH=. python tools/evaluate.py --policy my_loader:load_act --policy-arg checkpoint='"ckpt.pt"' \
        --trained-on ../outputs/ag04 --split val --out ../outputs/eval_act_val

Any Backend will do (--backend MODULE:CLASS, with --backend-arg NAME=JSON; default the temporary one), e.g. AG02's.

Build and debug on val. The test set is run once per policy, at the end: it needs --final, runs all of it, and won't run in a folder
that has a report or a start file. Before its first episode it writes the start file, <out>/started.json (label, checkpoint sha256,
start time, commit), so a run that stops before its report still leaves a trace. With a trained policy the test run starts only if
the loader's `settings` give the checkpoint's sha256 as `checkpoint_sha256`: 64 lowercase hex digits, as the training code
writes it (training/cli.py), with or without a "sha256:" prefix. The expert and holding still use no images, so on a backend that renders through `_render` (the temporary one, AG02's)
rendering is turned off for them, as in tools/expert_table.py; a trained policy gets every camera. Exits with 0 whatever the verdict: a FAIL is a result.

--videos N (default 10) writes the first N episodes as video, one MP4 per camera, to <out>/videos/<scenario>/<camera>.mp4, as LeRobot's
own evaluator does (scripts/lerobot_eval.py renders its first `max_episodes_rendered` episodes, 10 by default). For the expert and
holding still, rendering is turned on for those episodes only. Needs PyAV (`av`, which the `lerobot` extra installs).
"""

import argparse
import importlib
import json
import pathlib
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np

from oa_embodied_ai.evaluation.closed_loop import evaluate
from oa_embodied_ai.evaluation.machine import machine_details
from oa_embodied_ai.evaluation.trained_policy import C9Policy, read_dataset
from oa_embodied_ai.gym.backends.mujoco_temp import RENDER_MODES
from oa_embodied_ai.gym.backends.mujoco_ik import MujocoIk
from oa_embodied_ai.gym.expert import ScriptedExpert, load_expert_config
from oa_embodied_ai.gym.gate import load_gate
from oa_embodied_ai.gym.manifest import embodied_ai_commit, load_scene
from oa_embodied_ai.gym.scenarios import load_scenarios, scenario_path
from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.task import load_task
from tools.expert_table import HoldStill, open_backend   # open_backend turns rendering off, if it can
from tools.record_expert import DEFAULT_BACKEND, make_backend

SCRIPTED = ("expert", "hold")
VIDEOS = 10   # LeRobot 0.6.1's default number of rendered evaluation episodes (scripts/lerobot_eval.py, max_episodes_rendered)
STARTED = "started.json"   # written before a test run's first episode
CHECKPOINT_SHA256 = "checkpoint_sha256"   # the key in a loader's settings that names the weights; the training code's name for it


class VideoEpisodes:
    """The first `count` episodes as video: each camera's frames are encoded as they come, one MP4 per camera, so no episode is held in
    memory. The encoder settings are LeRobot's (`lerobot.utils.io_utils.write_video`: libx264, yuv420p, at the policy rate), so the
    videos play like the recorded dataset's. The frames are the observations the policy acted on, as in a recorded dataset.
    `rendering(on)`, if given, switches the backend's rendering, for a backend that runs with it off."""

    def __init__(self, folder: pathlib.Path, count: int, fps: float, rendering=None):
        import av   # only when videos are asked for
        self.av, self.folder, self.remaining, self.fps, self.rendering = av, folder, count, fps, rendering
        self.current, self.streams, self.written = None, {}, []

    def on_step_for(self, scenario):
        if self.remaining <= 0:
            if self.rendering is not None:
                self.rendering(False)
            return None
        self.remaining -= 1
        if self.rendering is not None:
            self.rendering(True)
        self.current, self.frames = scenario.id, 0
        return self._keep

    def _keep(self, observation, action):
        for key, image in observation.images.items():
            if image is None:
                raise RuntimeError(f"{self.current}: no image for {key}; the backend did not render")
            image = np.asarray(image, dtype=np.uint8)
            if key not in self.streams:
                path = self.folder / "videos" / self.current / f"{key.rsplit('.', 1)[-1]}.mp4"
                path.parent.mkdir(parents=True, exist_ok=True)
                container = self.av.open(str(path), mode="w")
                stream = container.add_stream("libx264", rate=round(self.fps))
                stream.height, stream.width = image.shape[0] // 2 * 2, image.shape[1] // 2 * 2   # yuv420p needs even sizes
                stream.pix_fmt = "yuv420p"
                self.streams[key] = (container, stream, path)
            container, stream, _ = self.streams[key]
            frame = self.av.VideoFrame.from_ndarray(np.ascontiguousarray(image[:stream.height, :stream.width]), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        self.frames += 1

    def finish(self, row):
        """Close the episode's videos once it has ended (also after a simulation error: the video shows what happened)."""
        if self.current != row.scenario:
            return
        for container, stream, _ in self.streams.values():
            for packet in stream.encode():
                container.mux(packet)
            container.close()
        self.written.append({"scenario": row.scenario, "frames": self.frames,
                             "files": sorted(str(path.relative_to(self.folder)) for _, _, path in self.streams.values())})
        self.current, self.streams = None, {}


def keyword_arguments(items, parser, flag):
    arguments = {}
    for item in items:
        name, sep, value = item.partition("=")
        try:
            if not sep:
                raise ValueError("no '='")
            arguments[name] = json.loads(value)
        except ValueError as error:
            parser.error(f"{flag} {item!r}: expected NAME=JSON ({error})")
    return arguments


def policy_for(name, backend, task, arguments=None):
    """(make_policy, settings, stand-ins) for a policy name, or for MODULE:FACTORY, a loader that returns a C9Actor."""
    if name == "expert":
        config, ik = load_expert_config(), MujocoIk(backend)
        return (lambda: ScriptedExpert(backend.layout, ik, config, object_body=task.object_body), asdict(config),
                [f"expert: {config.stand_in}"] if config.stand_in else [])
    if name == "hold":
        return lambda: HoldStill(backend.layout), {"action": "the first measured state, clipped to the limits"}, []
    module, _, factory = name.partition(":")
    actor = getattr(importlib.import_module(module), factory)(**(arguments or {}))
    settings = {"loader": name, "arguments": dict(arguments or {}), **dict(getattr(actor, "settings", {}))}
    return lambda: C9Policy(actor, backend.layout, backend.cameras, task.instruction), settings, []


def checkpoint_sha256(settings):
    """The checkpoint's sha256 in a loader's settings: 64 lowercase hex digits (hashlib's hexdigest, as training/cli.py writes it),
    with or without a "sha256:" prefix. None if it is missing or not in that form."""
    value = settings.get(CHECKPOINT_SHA256)
    return value if isinstance(value, str) and re.fullmatch(r"(sha256:)?[0-9a-f]{64}", value) else None


def start_test_run(out, record):
    """Write the start file before the first test episode. It is created, never replaced: if one is there, this raises."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / STARTED, "x") as file:
        json.dump(record, file, indent=2)
        file.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default=PICK_LIFT, help=f"the task, by its folder name under gym/config/tasks (default {PICK_LIFT})")
    parser.add_argument("--policy", required=True, help="expert, hold, or MODULE:FACTORY, a trained policy's loader")
    parser.add_argument("--policy-arg", action="append", default=[], metavar="NAME=JSON", help="a keyword argument for the loader")
    parser.add_argument("--trained-on", type=pathlib.Path, help="the dataset the trained policy was trained on (needed for a loader)")
    parser.add_argument("--label", help="the policy's name in the report (default --policy)")
    parser.add_argument("--backend", help=f"MODULE:CLASS of the Backend (default {DEFAULT_BACKEND})")
    parser.add_argument("--backend-arg", action="append", default=[], metavar="NAME=JSON",
                        help="a keyword argument for the backend, e.g. allow_unlocked=true")
    parser.add_argument("--render", choices=sorted(RENDER_MODES), help="the temporary backend's render mode; default the model's")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="folder for report.json and episodes.csv")
    parser.add_argument("--count", type=int, help="only the first COUNT val scenarios (a quick run; the verdict is INCOMPLETE)")
    parser.add_argument("--videos", type=int, default=VIDEOS, metavar="N",
                        help=f"write the first N episodes as video, one MP4 per camera (default {VIDEOS}, as LeRobot's evaluator; 0 for none)")
    parser.add_argument("--final", action="store_true", help="needed for --split test: this is the one run on the test set")
    args = parser.parse_args(argv)
    if args.split == "test":
        if not args.final:
            parser.error("--split test needs --final: the test set is run once, at the end")
        if args.count is not None:
            parser.error("--count is for val only: the gate needs every test scenario")
        if (args.out / "report.json").exists():
            parser.error(f"{args.out / 'report.json'} exists: the test set is run once; ask before running it again")
        if (args.out / STARTED).exists():
            parser.error(f"{args.out / STARTED} exists: a test run started here; the test set is run once; ask before running it again")
    if args.count is not None and args.count < 1:
        parser.error("--count must be at least 1")
    if args.videos < 0:
        parser.error("--videos must be 0 or more")
    scripted = args.policy in SCRIPTED
    if not scripted and ":" not in args.policy:
        parser.error(f"--policy must be one of {SCRIPTED} or MODULE:FACTORY, not {args.policy!r}")
    if scripted and (args.trained_on or args.policy_arg):
        parser.error("--trained-on and --policy-arg are for a trained policy's loader")
    if not scripted and args.trained_on is None:
        parser.error("a trained policy needs --trained-on: its dataset is checked against the backend")
    policy_args = keyword_arguments(args.policy_arg, parser, "--policy-arg")
    backend_args = keyword_arguments(args.backend_arg, parser, "--backend-arg")

    task, gate = load_task(args.task), load_gate(args.task)
    scenario_set = load_scenarios(scenario_path(task.name, args.split), scene=load_scene(task.scene))   # refuses a set from another scene
    if scripted and args.render is not None:
        parser.error("--render is for a trained policy: the expert and holding still run with rendering off")
    if scripted:   # they use no images, which take most of the time
        backend = open_backend(args.backend or DEFAULT_BACKEND, backend_args)
        images_rendered = not hasattr(backend, "_render")   # open_backend replaced it, if the backend has one
    else:
        backend, images_rendered = make_backend(args.backend or DEFAULT_BACKEND, args.render, backend_args), True
    trained = None if scripted else read_dataset(args.trained_on)
    make_policy, settings, stand_ins = policy_for(args.policy, backend, task, policy_args)
    weights = None if scripted else checkpoint_sha256(settings)
    if args.split == "test" and not scripted and weights is None:
        backend.close()
        parser.error(f"a test run with a trained policy needs its loader's settings to give {CHECKPOINT_SHA256!r} "
                     f"(64 lowercase hex digits, with or without \"sha256:\"), so that the report names the weights it tested; got "
                     f"{settings.get(CHECKPOINT_SHA256)!r}")
    scenarios = scenario_set.scenarios[:args.count]
    started = time.monotonic()

    rendering = None
    if scripted and not images_rendered:   # open_backend replaced the backend's _render with a no-op; the video episodes need it back
        def rendering(on):
            if on:
                backend.__dict__.pop("_render", None)
            else:
                backend._render = lambda name, height, width: None
    videos = VideoEpisodes(args.out, args.videos, backend.layout.rate_hz, rendering) if args.videos else None

    def progress(row):
        if videos is not None:
            videos.finish(row)
        result = "invalid" if row.outcome is None else ("success" if row.outcome.success else row.outcome.failure)
        print(f"{row.scenario}: {result}  ({time.monotonic() - started:.0f} s)", file=sys.stderr, flush=True)

    label = args.label or args.policy
    started_record = None
    if args.split == "test":
        started_record = {"label": label, "policy": args.policy, "checkpoint_sha256": weights,
                          "scenario_set": scenario_set.name,
                          "scenarios": len(scenarios), "backend": args.backend or DEFAULT_BACKEND,
                          "embodied_ai_commit": embodied_ai_commit(),
                          "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "command": list(sys.argv[1:] if argv is None else argv)}
        start_test_run(args.out, started_record)
    report = evaluate(backend, make_policy, scenario_set, task, backend.layout, gate, label, policy_settings=settings,
                      extra_stand_ins=stand_ins, scenarios=scenarios, on_episode=progress, trained_on=trained,
                      on_step_for=None if videos is None else videos.on_step_for)
    try:   # before backend.close(): it reads the renderer the episodes used
        report.manifest["machine"] = machine_details()
    except Exception as error:   # the episodes are done and a test run cannot be repeated: the report is written all the same
        report.manifest["machine"], report.manifest["machine_error"] = None, f"{type(error).__name__}: {error}"
    report.manifest["images_rendered"] = images_rendered
    report.manifest["test_run_started"] = started_record
    report.manifest["render"] = args.render
    report.manifest["videos"] = None if videos is None else {
        "episodes": videos.written, "fps": backend.layout.rate_hz, "encoder": "libx264, yuv420p (as lerobot.utils.io_utils.write_video)",
        "rendered_for_videos_only": rendering is not None}
    backend.close()
    report.write(args.out)
    summary = report.summary()
    low, high = summary["success_interval_95"]
    print(f"{label} on {summary['scenario_set']} ({summary['distribution']}): {summary['successes']}/{summary['episodes']} "
          f"succeeded, 95 % Wilson [{low:.3f}, {high:.3f}]; failures {summary['failures']}; "
          f"collisions {summary['prohibited_collisions']['total']}, limit violations {summary['joint_limit_violations']['total']}, "
          f"invalid {len(summary['invalid'])}")
    print(f"verdict: {summary['verdict']}" + (f" ({'; '.join(summary['reasons'])})" if summary["reasons"] else ""))
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
