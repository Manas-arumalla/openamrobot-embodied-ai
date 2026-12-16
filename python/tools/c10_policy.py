"""Write the C10 policy for a Gym dataset (gym/c10_policy.py), then check the dataset with #5's checker:

    PYTHONPATH=. python tools/c10_policy.py --dataset <dataset> --out policy.json [--choose max_still_s=2.5 --reason "..." --by NAME]
    oa-c10-check --dataset-path <dataset> --policy policy.json --report report.json

Defaults come from gym/config/c10/<source>.yaml and the task's task.yaml. A value chosen for this experiment needs a reason; the
policy records it. The files are not edited for an experiment.
"""

import argparse
import json
import pathlib

from oa_embodied_ai.gym.c10_policy import DEFAULT_SOURCE, build_policy, chosen_values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="a file in gym/config/c10/, without .yaml")
    parser.add_argument("--choose", action="append", default=[], metavar="NAME=VALUE", help="a value for this experiment (JSON)")
    parser.add_argument("--reason", default="", help="why the chosen values; required with --choose")
    parser.add_argument("--by", default="", help="who chose them")
    parser.add_argument("--label", default="gym-dummy-run", help="what this run is, recorded in the policy id")
    args = parser.parse_args()
    policy = build_policy(args.dataset, source=args.source, chosen=chosen_values(args.choose), reason=args.reason, by=args.by,
                          label=args.label)
    args.out.write_text(json.dumps(policy, indent=1) + "\n", encoding="utf-8")
    print(f"{args.out}: {policy['id']}")
    for key, entry in policy["openamrobot_values"].items():
        print(f"  {key} = {json.dumps(entry['value'])} ({entry['from']})")


if __name__ == "__main__":
    main()
