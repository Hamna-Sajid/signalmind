"""Train a PPO or DQN agent on a single-junction scenario.

Examples::

    # quick check that everything runs (about 2 simulated episodes)
    python scripts/train.py --config configs/ppo_ingolstadt1.yaml --seed 0 --timesteps 1500

    # one full run
    python scripts/train.py --config configs/ppo_ingolstadt1.yaml --seed 0

    # all training seeds listed in the config, using libsumo for speed
    python scripts/train.py --config configs/dqn_ingolstadt1.yaml --all-seeds --libsumo

Output per seed, in ``results/<run_name>/seed<k>/``: ``model.zip``,
``episodes.csv`` (one row per training episode), ``config.yaml`` and
TensorBoard logs in ``tb/`` (plus ``best_model.zip`` and ``validation.csv``
if the config has a ``validation`` block). View the logs with::

    tensorboard --logdir results/<run_name>
"""

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Train PPO or DQN with Stable-Baselines3.")
    p.add_argument("--config", required=True, help="experiment config (YAML)")
    p.add_argument("--seed", type=int, default=0, help="training seed (SUMO and network weights)")
    p.add_argument("--all-seeds", action="store_true", help="train once for every seed in train_seeds")
    p.add_argument("--timesteps", type=int, default=None, help="override the config's timesteps")
    p.add_argument("--minutes", type=int, default=None, help="shorten each episode (quick tests)")
    p.add_argument("--run-name", default=None, help="override the output folder name")
    p.add_argument("--libsumo", action="store_true", help="use libsumo: faster, but no GUI")
    return p.parse_args()


def train_one(cfg: dict, seed: int) -> str:
    """Train one model on one seed and save it.

    Args:
        cfg: Experiment config (environment blocks plus ``algo``, ``timesteps``, ``hyperparams``).
        seed: Training seed. Used for SUMO's random numbers and the network weights.

    Returns:
        str: Path of the saved ``model.zip``.
    """
    import yaml
    from stable_baselines3.common.monitor import Monitor

    from signalmind.env import make_single_env
    from signalmind.training import build_model, make_act_fn, make_callbacks, run_dir

    out = run_dir(cfg, seed)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(dict(cfg, seed=seed), f, sort_keys=False)

    env = Monitor(make_single_env(cfg, seed=seed))
    model = build_model(cfg, env, seed, tensorboard_log=os.path.join(out, "tb"))

    start = time.time()
    print(f"[{cfg['run_name']} seed {seed}] training {cfg['algo']} for {cfg['timesteps']} steps ...")
    model.learn(
        total_timesteps=int(cfg["timesteps"]),
        callback=make_callbacks(cfg, out, make_act_fn),
        tb_log_name=cfg["algo"],
    )
    path = os.path.join(out, "model.zip")
    model.save(path)
    env.close()
    print(f"[{cfg['run_name']} seed {seed}] done in {time.time() - start:.0f} s, saved {path}")
    return path


def main():
    """Load the config, apply command-line overrides and train every requested seed."""
    args = parse_args()
    if args.libsumo:  # must be set before sumo_rl is imported
        os.environ["LIBSUMO_AS_TRACI"] = "1"

    from signalmind.training import load_config

    cfg = load_config(args.config)
    if args.timesteps:
        cfg["timesteps"] = args.timesteps
    if args.minutes:
        cfg["num_seconds"] = args.minutes * 60
    if args.run_name:
        cfg["run_name"] = args.run_name

    seeds = cfg.get("train_seeds", [0]) if args.all_seeds else [args.seed]
    for seed in seeds:
        train_one(cfg, seed)


if __name__ == "__main__":
    main()
