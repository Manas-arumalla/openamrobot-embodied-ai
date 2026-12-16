"""Write C11's input manifest and training config for a Gym dataset, for a C11 smoke run (PR #5's `oa-c11-train`).

Run it in PR #5's environment (`pip install -e "python[native,training]"` in #5's checkout), from this PR's `python/`, without
PYTHONPATH: both PRs install `oa_embodied_ai`, and this script needs #5's `oa_embodied_ai.training`.

    python tools/c11_inputs.py --dataset <dataset> --policy <policy.json> --manifest <manifest.json> --config <training.yaml>
    oa-c11-train --dataset-path <dataset> --policy <policy.json> --input-manifest <manifest.json> --config <training.yaml> \\
        --output-dir <fresh folder> --smoke-test --allow-synthetic-eval

The policy is the one `tools/c10_policy.py` wrote for the same dataset. The manifest fields are those #5's training README lists;
the file hashes come from #5's own `inventory()`, so C11 compares the dataset against exactly what it hashes itself. The config is
#5's default for the profile. A software test only: the manifest says so, and C11 keeps the result NOT_VERIFIED_PHYSICAL.
"""

import argparse
import json
import pathlib
import sys

# The profile of the 16-value state and action features, as `c9_writer.FEATURE_PROFILE` writes it (this script cannot import
# this PR's package in #5's environment; a test keeps the two equal). C11 loads only datasets whose sidecars carry it.
PROFILE = "lerobot-v0.6.1-bi-openarm-position"
# Gym data is simulated; C9's `data_origin` for it, and the origin C11's `--allow-synthetic-eval` requires.
DATA_ORIGIN = "synthetic"
SIDECAR_DIR = "meta/openamrobot/episodes"   # c9_writer.SIDECAR_DIR
EVIDENCE = ("Gym expert episodes recorded in simulation (RC2-AG03); C11 software test only, not recording or production "
            "evidence")


def _training_helpers():
    try:
        from oa_embodied_ai.training.config import get_profile_config, save_config
        from oa_embodied_ai.training.inputs import file_sha256, inventory
    except ImportError as error:
        sys.exit(f"needs PR #5's oa_embodied_ai.training ({error}): run this in #5's environment, without PYTHONPATH "
                 "(How to reproduce, step 6)")
    return get_profile_config, save_config, file_sha256, inventory


def _outside(path: pathlib.Path, dataset: pathlib.Path) -> None:
    if path.resolve().is_relative_to(dataset.resolve()):
        sys.exit(f"{path} is inside the dataset; C11 hashes every file in it, so write the manifest and config elsewhere")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--policy", type=pathlib.Path, required=True, help="the dataset's C10 policy (tools/c10_policy.py)")
    parser.add_argument("--manifest", type=pathlib.Path, required=True, help="where to write the input manifest")
    parser.add_argument("--config", type=pathlib.Path, required=True, help="where to write the training config")
    args = parser.parse_args()
    get_profile_config, save_config, file_sha256, inventory = _training_helpers()
    for path in (args.manifest, args.config):
        _outside(path, args.dataset)

    info = json.loads((args.dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    identity = json.loads(args.policy.read_text(encoding="utf-8"))["native_identity"]
    episodes = list(range(info["total_episodes"]))
    for index in episodes:
        sidecar = json.loads((args.dataset / SIDECAR_DIR / f"episode-{index:06d}.json").read_text(encoding="utf-8"))
        origin = sidecar["openamrobot"]["provenance"]["data_origin"]
        if origin != DATA_ORIGIN:
            sys.exit(f"episode {index} says data_origin {origin!r}, not {DATA_ORIGIN!r}: not Gym data")

    manifest = {
        "manifest_version": 1,
        "dataset_id": identity["dataset_id"],
        "dataset_revision": identity["dataset_revision"],
        "episode_indices": episodes,
        "profile": PROFILE,
        "data_origin": DATA_ORIGIN,
        "evidence": EVIDENCE,
        "policy_sha256": file_sha256(args.policy),
        "files_sha256": inventory(args.dataset),
    }
    args.manifest.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    save_config(get_profile_config(PROFILE), args.config)
    print(f"{args.manifest}: {len(episodes)} episodes, {len(manifest['files_sha256'])} files; {args.config}: {PROFILE}")


if __name__ == "__main__":
    main()
