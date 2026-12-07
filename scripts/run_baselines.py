"""Run the non-RL baseline controllers (fixed-time, max-pressure, actuated, random) and save a results table.

Examples::

    # quick test: 20 simulated minutes, one seed
    python scripts/run_baselines.py --scenario ingolstadt1 --seeds 0 --minutes 20

    # full run for the report: 1 simulated hour, 5 seeds
    python scripts/run_baselines.py --scenario ingolstadt1 --seeds 0 1 2 3 4

    # a corridor with 7 traffic lights
    python scripts/run_baselines.py --scenario ingolstadt7 --seeds 0 1 2 3 4

Output: one row per (controller, seed) in ``results/baselines_<scenario>.csv``
and a mean / standard deviation table printed on screen.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

from signalmind.baselines import POLICIES  # noqa: E402
from signalmind.evaluate import evaluate_controller  # noqa: E402


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Run fixed-time, max-pressure, actuated and random baselines.")
    p.add_argument("--config", default="configs/env_default.yaml", help="environment config (YAML)")
    p.add_argument("--scenario", default=None, help="override the scenario in the config")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="one run per seed")
    p.add_argument("--minutes", type=int, default=None, help="shorten the episode for quick tests")
    p.add_argument(
        "--controllers", nargs="+", default=["fixed_time", "max_pressure", "actuated", "actuated_30", "random"],
        choices=["fixed_time", "max_pressure", "actuated", "actuated_30", "random"],
    )
    p.add_argument("--out", default=None, help="output CSV (default: results/baselines_<scenario>.csv)")
    return p.parse_args()


def main():
    """Run every requested controller on every seed and save the results."""
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.scenario:
        cfg["scenario"] = args.scenario
    if args.minutes:
        cfg["num_seconds"] = args.minutes * 60

    rows = []
    for controller in args.controllers:
        policy = POLICIES.get(controller)
        act_fn = (lambda env, obs, f=policy: f(env)) if policy else None
        for seed in args.seeds:
            metrics = evaluate_controller(cfg, controller, seed, act_fn)
            rows.append(metrics)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in metrics.items()})

    df = pd.DataFrame(rows)
    out = args.out or f"results/baselines_{cfg['scenario']}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)

    summary = df.drop(columns=["seed", "scenario"]).groupby("controller").agg(["mean", "std"]).round(2)
    pd.set_option("display.width", 200)
    print("\nMean and standard deviation over seeds:\n")
    print(summary.T)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
