"""tools/c11_inputs.py: its fixed values match the writer's, and outside PR #5's environment it stops with a clear message.

The script itself runs only in #5's environment (it needs #5's `oa_embodied_ai.training`), so its output is checked by
How to reproduce step 7, not here."""

import importlib.util
import os
import pathlib
import subprocess
import sys

from oa_embodied_ai.gym import c9_writer as c9

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tools" / "c11_inputs.py"


def _script():
    spec = importlib.util.spec_from_file_location("c11_inputs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_values_match_the_writer():
    script = _script()
    assert script.PROFILE == c9.FEATURE_PROFILE
    assert script.SIDECAR_DIR == c9.SIDECAR_DIR


def test_without_pr5_it_stops_and_says_where_to_run_it(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    args = ["--dataset", str(tmp_path), "--policy", str(tmp_path / "p.json"), "--manifest", str(tmp_path / "m.json"),
            "--config", str(tmp_path / "c.yaml")]
    result = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env)
    assert result.returncode != 0
    assert "needs PR #5's oa_embodied_ai.training" in result.stderr
    assert not (tmp_path / "m.json").exists()
