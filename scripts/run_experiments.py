"""Run the experiments E3, E4, E6, E7 and E9: train, evaluate and summarise.

Every experiment is a set of **variants** (trained models) tested under a set of
**conditions** (settings applied only when evaluating, such as extra demand or
broken sensors):

====  ======================================  ===============================  ================================
Exp.  Question                                Variants (trained on            Test conditions
                                              ingolstadt1, PPO)
====  ======================================  ===============================  ================================
E3    How much does route awareness help?     forecast none / learned /       normal traffic
                                              oracle
E4    What do the reward terms change?        wait only, full reward, full    normal traffic
                                              minus one term each
E6    Where does RL help and where fail?      PPO and DQN of E1/E2            demand x0.5, x1, x1.5, x2
E7    Is the policy robust?                   PPO of E1, PPO trained with     normal, sensor dropout 10/30 %,
                                              stress ("robust")               violators, blockages,
                                                                              two-wheelers, all together
E9    Are emergency vehicles let through?     PPO of E1, PPO trained with an  30 emergency vehicles per hour
                                              emergency penalty
====  ======================================  ===============================  ================================

Variants marked "reuse" are the models already trained for E1/E2
(``results/ppo_ingolstadt1``, ``results/dqn_ingolstadt1``); the others are
trained here with the base config plus the variant's changes. The baselines
(fixed time, actuated with 30 s max green, max-pressure) are run under every
condition of E6, E7 and E9. Note that sensor dropout only affects what the RL
agents observe; the baselines read the true state.

The script is resumable: a model or evaluation whose output already exists is
skipped (``--force`` redoes evaluations), and so is a training run whose folder
was written to in the last few minutes, because another process is still
training it. So the script can be stopped and started again with a different
``--jobs`` while earlier training processes finish on their own. Jobs run in parallel, each in its own
process with a log in ``results/logs/experiments/``. The learned forecast (E3)
needs ``results/forecaster/ingolstadt1.json``; if it is missing it is made first
with ``collect_turn_data.py`` and ``train_forecaster.py``.

Examples::

    python scripts/run_experiments.py --list
    python scripts/run_experiments.py --exp E3 E4 --stage train --jobs 12
    python scripts/run_experiments.py --exp E6 E7 E9 --stage eval
    python scripts/run_experiments.py --exp all --stage summary
    # a quick end-to-end check that writes to separate "smoke_" folders
    python scripts/run_experiments.py --exp E9 --prefix smoke_ --seeds 0 --eval-seeds 100 \\
        --timesteps 1000 --minutes 3

Output:

* models: ``results/<prefix><run>/seed<k>/``
* evaluations: ``results/<prefix>experiments/<exp>/<variant>__<condition>.csv``
  (``baselines__<condition>.csv`` for the baselines)
* summaries: ``results/<prefix>experiments/<exp>_summary.csv`` and
  ``docs/figures/<prefix><exp>_summary.md`` (mean ± std over models and seeds)
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

PY = sys.executable
#: Baseline controllers run under each condition (names from ``signalmind.baselines``).
BASELINES = ["fixed_time", "actuated_30", "max_pressure"]
#: Metrics shown in the summary tables.
#: A seed folder written to within this many minutes is treated as still being trained elsewhere.
BUSY_MINUTES = 10
METRICS = ["mean_delay", "mean_wait", "max_wait", "mean_queue", "arrived",
           "emergency_travel_time", "emergency_delay"]

PPO_I1 = "configs/ppo_ingolstadt1.yaml"
DQN_I1 = "configs/dqn_ingolstadt1.yaml"
#: Reward with every term on (E4). Starting weights: the wait term changes by about 0.1-1 per decision.
FULL_REWARD = {"wait": 1.0, "pressure": 0.1, "switch": 0.05, "fair": 0.2, "spill": 0.1}
NORMAL = {"normal": {}}
#: Every stress condition of E7 at once.
ALL_STRESS = {"observation": {"sensor_dropout": 0.1},
              "stress": {"violator_share": 0.1, "blockages_per_hour": 30,
                         "motorcycle_share": 0.2, "rickshaw_share": 0.1}}


def _without(term: str) -> dict:
    """Full reward with one term switched off.

    Args:
        term: Reward weight to set to 0.

    Returns:
        dict: Config changes for the variant.
    """
    return {"reward": {**FULL_REWARD, term: 0.0}}


#: Experiment definitions. A variant is ``{"config": base, "changes": {...}, "train": bool}``.
EXPERIMENTS: dict[str, dict] = {
    "E3": {
        "question": "No vs learned vs oracle route forecast",
        "variants": {
            "none": {"config": PPO_I1, "train": False},
            "learned": {"config": PPO_I1, "changes": {"observation": {"forecast": "learned"}}},
            "oracle": {"config": PPO_I1, "changes": {"observation": {"forecast": "oracle"}}},
        },
        "conditions": NORMAL,
        "baselines": False,
    },
    "E4": {
        "question": "Reward ablation",
        "variants": {
            "wait_only": {"config": PPO_I1, "train": False},
            "full": {"config": PPO_I1, "changes": {"reward": FULL_REWARD}},
            "no_pressure": {"config": PPO_I1, "changes": _without("pressure")},
            "no_switch": {"config": PPO_I1, "changes": _without("switch")},
            "no_fair": {"config": PPO_I1, "changes": _without("fair")},
            "no_spill": {"config": PPO_I1, "changes": _without("spill")},
        },
        "conditions": NORMAL,
        "baselines": False,
    },
    "E6": {
        "question": "Off-peak, normal, peak and oversaturated demand",
        "variants": {
            "ppo": {"config": PPO_I1, "train": False},
            "dqn": {"config": DQN_I1, "train": False},
        },
        "conditions": {f"demand_{s:g}": {"stress": {"demand_scale": s}} for s in (0.5, 1.0, 1.5, 2.0)},
        "baselines": True,
    },
    "E7": {
        "question": "Robustness to sensor failures, violators, blockages and mixed traffic",
        "variants": {
            "ppo": {"config": PPO_I1, "train": False},
            "robust": {"config": PPO_I1, "changes": {
                "observation": {"sensor_dropout": 0.1},
                "stress": {"violator_share": 0.05, "blockages_per_hour": 20, "motorcycle_share": 0.15}}},
        },
        "conditions": {
            "normal": {},
            "dropout_0.1": {"observation": {"sensor_dropout": 0.1}},
            "dropout_0.3": {"observation": {"sensor_dropout": 0.3}},
            "violators_0.1": {"stress": {"violator_share": 0.1}},
            "blockages_30": {"stress": {"blockages_per_hour": 30}},
            "two_wheelers_0.3": {"stress": {"motorcycle_share": 0.2, "rickshaw_share": 0.1}},
            "all": ALL_STRESS,
        },
        "baselines": True,
    },
    "E9": {
        "question": "Emergency vehicles",
        "variants": {
            "ppo": {"config": PPO_I1, "train": False},
            "emergency_aware": {"config": PPO_I1, "changes": {
                "stress": {"emergency_per_hour": 30}, "reward": {"emergency": 1.0}}},
        },
        "conditions": {"emergency_30": {"stress": {"emergency_per_hour": 30}}},
        "baselines": True,
    },
}


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Train, evaluate and summarise experiments E3, E4, E6, E7 and E9.")
    p.add_argument("--exp", nargs="+", default=["all"], help="experiments to run (E3 E4 E6 E7 E9 or all)")
    p.add_argument("--stage", choices=["train", "eval", "summary", "all"], default="all")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="parallel processes")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="training seeds (default: config)")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=None, help="evaluation seeds (default: config)")
    p.add_argument("--checkpoint", choices=["final", "best"], default="final", help="model file to evaluate")
    p.add_argument("--timesteps", type=int, default=None, help="override training length (quick tests)")
    p.add_argument("--minutes", type=int, default=None, help="shorten every episode (quick tests)")
    p.add_argument("--prefix", default="", help="prefix for all output folders, e.g. smoke_ for a test run")
    p.add_argument("--force", action="store_true", help="redo evaluations whose output exists")
    p.add_argument("--dry-run", action="store_true", help="print the jobs without running them")
    p.add_argument("--list", action="store_true", help="describe the experiments and exit")
    return p.parse_args()


def deep_merge(base: dict, changes: dict) -> dict:
    """Return ``base`` updated with ``changes``, merging nested dictionaries.

    Args:
        base: Original config.
        changes: Values to set; nested dictionaries are merged key by key.

    Returns:
        dict: A new dictionary (the inputs are not modified).
    """
    out = copy.deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def test_config(cfg: dict, condition: dict) -> dict:
    """Build the config for testing a model under one condition.

    Stress and sensor dropout used during training belong to the training run, not
    to the test: they are removed first, so every model meets exactly the
    conditions named by the test.

    Args:
        cfg: Config the model was trained with.
        condition: Changes that define the test condition.

    Returns:
        dict: A new config for the evaluation.
    """
    clean = copy.deepcopy(cfg)
    clean.pop("stress", None)
    clean.setdefault("observation", {})["sensor_dropout"] = 0.0
    return deep_merge(clean, condition)


def load_yaml(path: str) -> dict:
    """Read a YAML config and give it a ``run_name`` (the file name) if it has none.

    Args:
        path: Config file.

    Returns:
        dict: The config.
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("run_name", Path(path).stem)
    return cfg


def variant_config(exp: str, name: str, spec: dict, prefix: str = "") -> dict:
    """Build the training config of one variant.

    Args:
        exp: Experiment ID, e.g. ``"E3"``.
        name: Variant name.
        spec: Variant definition from :data:`EXPERIMENTS`.
        prefix: Output folder prefix.

    Returns:
        dict: The config; its ``run_name`` is the existing run for reused variants,
        otherwise ``<prefix><exp>_<variant>``.
    """
    cfg = deep_merge(load_yaml(spec["config"]), spec.get("changes", {}))
    cfg["run_name"] = prefix + (cfg["run_name"] if not spec.get("train", True) else f"{exp.lower()}_{name}")
    return cfg


def needs_training(spec: dict, prefix: str) -> bool:
    """Tell whether a variant has to be trained.

    Reused variants are trained too in a prefixed test run, which has no E1/E2 models.

    Args:
        spec: Variant definition.
        prefix: Output folder prefix.

    Returns:
        bool: True if the variant is trained by this script.
    """
    return spec.get("train", True) or bool(prefix)


def write_config(cfg: dict, name: str, prefix: str) -> str:
    """Save a generated config so that every job can be repeated by hand.

    Args:
        cfg: The config.
        name: File name without extension.
        prefix: Output folder prefix.

    Returns:
        str: Path of the YAML file.
    """
    folder = os.path.join("results", f"{prefix}experiments", "configs")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def busy(seed_dir: str, minutes: float = BUSY_MINUTES) -> bool:
    """Tell whether another process is still training into a seed folder.

    Args:
        seed_dir: Folder such as ``results/e3_learned/seed0``.
        minutes: How recent the last write must be.

    Returns:
        bool: True if the folder has no final model yet but a file in it changed recently.
    """
    if not os.path.isdir(seed_dir) or os.path.exists(os.path.join(seed_dir, "model.zip")):
        return False
    newest = max((os.path.getmtime(os.path.join(root, f)) for root, _dirs, files in os.walk(seed_dir)
                  for f in files), default=0.0)
    return time.time() - newest < minutes * 60


def plan(exps: list[str], args) -> tuple[list[tuple], list[tuple]]:
    """List the training and evaluation jobs that still have to run.

    Args:
        exps: Experiment IDs.
        args: Command-line options.

    Returns:
        tuple: ``(train_jobs, eval_jobs)``; each job is ``(name, command, output)``.
    """
    train_jobs, eval_jobs, seen = [], [], set()
    extra = (["--minutes", str(args.minutes)] if args.minutes else [])
    eval_extra = extra + (["--seeds", *map(str, args.eval_seeds)] if args.eval_seeds else [])
    for exp in exps:
        e = EXPERIMENTS[exp]
        out_dir = os.path.join("results", f"{args.prefix}experiments", exp)
        for vname, spec in e["variants"].items():
            cfg = variant_config(exp, vname, spec, args.prefix)
            cfg_path = write_config(cfg, cfg["run_name"], args.prefix)
            script = "scripts/train_multi.py" if "multiagent" in cfg else "scripts/train.py"
            if needs_training(spec, args.prefix):
                for seed in args.seeds or cfg.get("train_seeds", [0, 1, 2, 3, 4]):
                    model = os.path.join("results", cfg["run_name"], f"seed{seed}", "model.zip")
                    if os.path.exists(model) or (cfg["run_name"], seed) in seen or busy(os.path.dirname(model)):
                        continue
                    seen.add((cfg["run_name"], seed))
                    cmd = [PY, script, "--config", cfg_path, "--seed", str(seed), *extra]
                    if args.timesteps:
                        cmd += ["--timesteps", str(args.timesteps)]
                    train_jobs.append((f"train_{cfg['run_name']}_s{seed}", cmd, model))
            for cname, cchanges in e["conditions"].items():
                out = os.path.join(out_dir, f"{vname}__{cname}.csv")
                if os.path.exists(out) and not args.force:
                    continue
                eval_cfg = write_config(test_config(cfg, cchanges), f"{exp}_{vname}__{cname}", args.prefix)
                cmd = [PY, "scripts/evaluate_agent.py", "--config", eval_cfg, "--checkpoint", args.checkpoint,
                       "--out", out, *eval_extra]
                eval_jobs.append((f"eval_{exp}_{vname}__{cname}", cmd, out))
        if e["baselines"]:
            base_cfg = load_yaml(PPO_I1)
            for cname, cchanges in e["conditions"].items():
                out = os.path.join(out_dir, f"baselines__{cname}.csv")
                if os.path.exists(out) and not args.force:
                    continue
                eval_cfg = write_config(test_config(base_cfg, cchanges), f"{exp}_baselines__{cname}", args.prefix)
                cmd = [PY, "scripts/evaluate_agent.py", "--config", eval_cfg, "--baselines-only",
                       "--controllers", *BASELINES, "--out", out, *eval_extra]
                eval_jobs.append((f"eval_{exp}_baselines__{cname}", cmd, out))
    return train_jobs, eval_jobs


def run_jobs(jobs: list[tuple], n_jobs: int, prefix: str) -> int:
    """Run jobs in parallel, each in its own process with its own log file.

    Args:
        jobs: ``(name, command, output)`` tuples.
        n_jobs: Number of processes at the same time.
        prefix: Output folder prefix (for the log folder).

    Returns:
        int: Number of failed jobs.
    """
    log_dir = os.path.join("results", "logs", f"{prefix}experiments")
    os.makedirs(log_dir, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}

    def one(job):
        """Run one job and report how it went."""
        name, cmd, _out = job
        start = time.time()
        with open(os.path.join(log_dir, f"{name}.log"), "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        print(f"{time.strftime('%H:%M:%S')} {'ok  ' if code == 0 else 'FAIL'} {name} "
              f"({(time.time() - start) / 60:.1f} min)", flush=True)
        return code

    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        return sum(code != 0 for code in pool.map(one, jobs))


def ensure_forecaster(exps: list[str], args) -> None:
    """Make the turn-ratio model if a variant uses the learned forecast and it is missing.

    Args:
        exps: Experiment IDs.
        args: Command-line options.
    """
    for exp in exps:
        for spec in EXPERIMENTS[exp]["variants"].values():
            cfg = variant_config(exp, "x", spec)
            obs = cfg.get("observation", {})
            if obs.get("forecast") != "learned":
                continue
            path = obs.get("forecast_model", "results/forecaster/{scenario}.json").format(scenario=cfg["scenario"])
            if os.path.exists(path) or args.dry_run:
                continue
            print(f"Forecast model {path} missing: collecting turn data and training it first.", flush=True)
            subprocess.run([PY, "scripts/collect_turn_data.py", "--scenarios", cfg["scenario"],
                            "--seeds", "0", "1", "2", "3", "4"], check=True)
            subprocess.run([PY, "scripts/train_forecaster.py", "--scenario", cfg["scenario"]], check=True)


def summarise(exp: str, prefix: str = "") -> str | None:
    """Combine the evaluation CSVs of one experiment into a table.

    Args:
        exp: Experiment ID.
        prefix: Output folder prefix.

    Returns:
        str: The Markdown table, or ``None`` if there are no results yet.
    """
    import pandas as pd

    out_dir = os.path.join("results", f"{prefix}experiments", exp)
    frames = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*__*.csv"))):
        variant, condition = Path(path).stem.split("__", 1)
        df = pd.read_csv(path)
        df["variant"] = [variant if variant != "baselines" else c for c in df["controller"]]
        df["condition"] = condition
        frames.append(df)
    if not frames:
        return None
    data = pd.concat(frames, ignore_index=True)
    metrics = [m for m in METRICS if m in data.columns]
    g = data.groupby(["condition", "variant"], sort=False)[metrics]
    mean, std = g.mean(), g.std().fillna(0)
    table = mean.copy().astype(object)
    for m in metrics:  # "mean ± std", or "-" where a metric does not apply (e.g. no emergency vehicles)
        table[m] = [f"{a:.1f} ± {b:.1f}" if a == a else "-" for a, b in zip(mean[m], std[m])]
    table["runs"] = g.size()
    table = table.reset_index()
    table.to_csv(os.path.join("results", f"{prefix}experiments", f"{exp}_summary.csv"), index=False)

    lines = [f"### {exp}: {EXPERIMENTS[exp]['question']}", "",
             "| Condition | Controller | " + " | ".join(metrics) + " | Runs |",
             "|" + "---|" * (len(metrics) + 3)]
    for _, row in table.iterrows():
        lines.append(f"| {row['condition']} | {row['variant']} | " + " | ".join(row[m] for m in metrics)
                     + f" | {row['runs']} |")
    md = "\n".join(lines) + "\n"
    os.makedirs(os.path.join("docs", "figures"), exist_ok=True)
    with open(os.path.join("docs", "figures", f"{prefix}{exp}_summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def main():
    """Plan the jobs of the chosen experiments and run the chosen stages."""
    args = parse_args()
    if args.list:
        for exp, e in EXPERIMENTS.items():
            print(f"{exp}: {e['question']}\n  variants:   {', '.join(e['variants'])}"
                  f"\n  conditions: {', '.join(e['conditions'])}\n  baselines:  {e['baselines']}")
        return
    exps = list(EXPERIMENTS) if args.exp == ["all"] else [e.upper() for e in args.exp]
    unknown = [e for e in exps if e not in EXPERIMENTS]
    if unknown:
        sys.exit(f"Unknown experiments {unknown}; choose from {list(EXPERIMENTS)}.")

    failed = 0
    if args.stage in ("train", "eval", "all"):
        ensure_forecaster(exps, args)
    if args.stage in ("train", "all"):
        train_jobs, _ = plan(exps, args)
        print(f"{len(train_jobs)} training job(s)", flush=True)
        if args.dry_run:
            for name, cmd, _ in train_jobs:
                print(" ", name, ":", " ".join(cmd[1:]))
        else:
            failed += run_jobs(train_jobs, args.jobs, args.prefix)
    if args.stage in ("eval", "all"):
        _, eval_jobs = plan(exps, args)  # planned after training, so it sees the new models
        print(f"{len(eval_jobs)} evaluation job(s)", flush=True)
        if args.dry_run:
            for name, cmd, _ in eval_jobs:
                print(" ", name, ":", " ".join(cmd[1:]))
        else:
            failed += run_jobs(eval_jobs, args.jobs, args.prefix)
    if args.stage in ("summary", "all") and not args.dry_run:
        for exp in exps:
            md = summarise(exp, args.prefix)
            print(md or f"{exp}: no results yet")
    if failed:
        sys.exit(f"{failed} job(s) failed; see results/logs/{args.prefix}experiments/")


if __name__ == "__main__":
    main()
