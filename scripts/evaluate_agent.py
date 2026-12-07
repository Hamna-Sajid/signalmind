"""Score trained agents with the same metric code as the baselines.

Every saved model in ``results/<run_name>/seed*/model.zip`` is run on the
evaluation seeds of the config (seeds never used for training) through
``signalmind.evaluate.evaluate_controller``, so the numbers are directly
comparable with ``scripts/run_baselines.py``. Configs with a ``multiagent``
block (shared policies from ``scripts/train_multi.py``) are evaluated with the
same observation padding and action mapping that was used in training.

Examples::

    # evaluate all training seeds of a run on the config's eval_seeds
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt1.yaml

    # also run fixed-time and max-pressure on the same seeds for a fair table
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt1.yaml --baselines

    # a single model file
    python scripts/evaluate_agent.py --config configs/dqn_ingolstadt1.yaml \
        --model results/dqn_ingolstadt1/seed0/model.zip --seeds 100 101

    # experiment E8: a policy trained on Ingolstadt, tested on Cologne
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt7_transfer.yaml \
        --scenario cologne8 --checkpoint best --baselines

Output: ``results/<run_name>/eval[_<scenario>][_best].csv`` with one row per
(model, eval seed) and a mean / standard deviation table printed on screen.
"""

import argparse
import glob
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Evaluate trained PPO/DQN models on unseen seeds.")
    p.add_argument("--config", required=True, help="experiment config used for training (YAML)")
    p.add_argument("--model", default=None, help="one model.zip (default: every seed of the run)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="override the config's eval_seeds")
    p.add_argument("--minutes", type=int, default=None, help="shorten each episode (quick tests)")
    p.add_argument("--run-name", default=None, help="override the run folder name")
    p.add_argument("--scenario", default=None,
                   help="test on another scenario than the one trained on (experiment E8)")
    p.add_argument("--checkpoint", choices=["final", "best"], default="final",
                   help="model.zip (end of training) or best_model.zip (best on the validation seed)")
    p.add_argument("--baselines", action="store_true", help="also run the baseline controllers")
    p.add_argument("--baselines-only", action="store_true", help="run only the baselines (no trained models)")
    p.add_argument("--controllers", nargs="+", default=["fixed_time", "max_pressure"],
                   help="baseline controllers to run with --baselines (names from signalmind.baselines)")
    p.add_argument("--out", default=None, help="output CSV (default: results/<run_name>/eval.csv)")
    return p.parse_args()


def find_models(cfg: dict, model: str | None, checkpoint: str = "final") -> list[tuple[int | None, str]]:
    """List the model files to evaluate.

    Args:
        cfg: Experiment config with ``run_name``.
        model: An explicit model path, or ``None`` to use every seed of the run.
        checkpoint: ``"final"`` for ``model.zip`` or ``"best"`` for ``best_model.zip``.

    Returns:
        list: ``(train_seed, path)`` pairs. ``train_seed`` is ``None`` if it cannot be read
        from the folder name.
    """
    name = "best_model.zip" if checkpoint == "best" else "model.zip"
    paths = [model] if model else sorted(glob.glob(os.path.join("results", cfg["run_name"], "seed*", name)))
    pairs = []
    for path in paths:
        match = re.search(r"seed(\d+)", path.replace("\\", "/"))
        pairs.append((int(match.group(1)) if match else None, path))
    return pairs


def main():
    """Evaluate every model (and optionally the baselines) on every evaluation seed."""
    import pandas as pd

    from signalmind.baselines import POLICIES
    from signalmind.evaluate import evaluate_controller
    from signalmind.multiagent import make_shared_act_fn
    from signalmind.training import load_config, load_model, make_act_fn

    args = parse_args()
    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.minutes:
        cfg["num_seconds"] = args.minutes * 60
    trained_on = cfg["scenario"]
    if args.scenario:
        cfg["scenario"] = args.scenario
    seeds = args.seeds or cfg.get("eval_seeds", [100, 101, 102, 103, 104])
    algo = cfg.get("algo", "ppo")

    models = [] if args.baselines_only else find_models(cfg, args.model, args.checkpoint)
    if not models and not args.baselines_only:
        sys.exit(f"No {args.checkpoint} models found in results/{cfg['run_name']}/seed*/ - train first.")

    rows = []
    for train_seed, path in models:
        model = load_model(path, algo)
        if "multiagent" in cfg:
            act_fn = make_shared_act_fn(model, cfg["multiagent"])
        else:
            act_fn = make_act_fn(model)
        for seed in seeds:
            m = evaluate_controller(cfg, algo, seed, act_fn)
            m["train_seed"] = train_seed
            m["trained_on"] = trained_on
            m["checkpoint"] = args.checkpoint
            rows.append(m)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()})

    if args.baselines or args.baselines_only:
        for controller in args.controllers:
            policy = POLICIES.get(controller)
            act_fn = (lambda env, obs, f=policy: f(env)) if policy else None
            for seed in seeds:
                m = evaluate_controller(cfg, controller, seed, act_fn)
                rows.append(m)
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()})

    df = pd.DataFrame(rows)
    suffix = ("" if not args.scenario else f"_{args.scenario}") + ("" if args.checkpoint == "final" else "_best")
    out = args.out or os.path.join("results", cfg["run_name"], f"eval{suffix}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)

    drop = [c for c in ("seed", "scenario", "train_seed", "trained_on", "checkpoint") if c in df.columns]
    summary = df.drop(columns=drop).groupby("controller").agg(["mean", "std"]).round(2)
    pd.set_option("display.width", 200)
    print(f"\nMean and standard deviation over {len(models)} model(s) x {len(seeds)} eval seed(s):\n")
    print(summary.T)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
