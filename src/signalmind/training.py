"""Shared helpers for training and evaluating RL agents with Stable-Baselines3.

The training, evaluation and plotting scripts in ``scripts/`` all use these
helpers, so a run is always built, saved and reloaded in the same way.

An experiment config is the environment config (the blocks of
``configs/env_default.yaml``) plus three extra keys::

    algo: ppo                 # ppo | dqn
    timesteps: 100000         # total environment steps to train for
    hyperparams: {...}        # passed straight to the Stable-Baselines3 constructor
    validation:               # optional: keep the best checkpoint
      every: 50000            # training steps between validation runs
      seed: 50                # a seed used neither for training nor for evaluation

Folder layout of one run::

    results/<run_name>/seed<k>/model.zip      trained weights (end of training)
    results/<run_name>/seed<k>/best_model.zip best weights on the validation seed (optional)
    results/<run_name>/seed<k>/validation.csv one row per validation run (optional)
    results/<run_name>/seed<k>/episodes.csv   one row per training episode
    results/<run_name>/seed<k>/config.yaml    exact config used
    results/<run_name>/seed<k>/tb/            TensorBoard logs
"""

from __future__ import annotations

import copy
import csv
import os
from typing import Any

import numpy as np
import yaml
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback

#: Algorithms that can be named in a config's ``algo`` key.
ALGORITHMS = {"ppo": PPO, "dqn": DQN}


def load_config(path: str) -> dict[str, Any]:
    """Read an experiment config from a YAML file.

    Args:
        path: Path of the YAML file, e.g. ``configs/ppo_ingolstadt1.yaml``.

    Returns:
        dict: The config. ``run_name`` defaults to the file name without extension.
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("run_name", os.path.splitext(os.path.basename(path))[0])
    return cfg


def run_dir(cfg: dict[str, Any], seed: int, root: str = "results") -> str:
    """Return (and create) the output folder of one training run.

    Args:
        cfg: Experiment config with a ``run_name`` key.
        seed: Training seed.
        root: Parent folder of all runs.

    Returns:
        str: Folder such as ``results/ppo_ingolstadt1/seed0``.
    """
    path = os.path.join(root, cfg["run_name"], f"seed{seed}")
    os.makedirs(path, exist_ok=True)
    return path


def build_model(cfg: dict[str, Any], env, seed: int, tensorboard_log: str | None = None):
    """Create a fresh Stable-Baselines3 model from the config.

    ``hyperparams.net_arch`` (a list of layer sizes) is moved into
    ``policy_kwargs`` because that is where Stable-Baselines3 expects it.

    Args:
        cfg: Experiment config with ``algo`` and optional ``hyperparams``.
        env: The Gymnasium environment to train on.
        seed: Seed for the network weights and the exploration noise.
        tensorboard_log: Folder for TensorBoard logs, or ``None`` to disable them.

    Returns:
        BaseAlgorithm: An untrained PPO or DQN model.

    Raises:
        ValueError: If ``algo`` is not one of :data:`ALGORITHMS`.
    """
    algo = cfg.get("algo", "ppo").lower()
    if algo not in ALGORITHMS:
        raise ValueError(f"Unknown algo '{algo}'. Choose one of {sorted(ALGORITHMS)}.")
    hp = copy.deepcopy(cfg.get("hyperparams", {}) or {})
    policy_kwargs = hp.pop("policy_kwargs", {}) or {}
    if "net_arch" in hp:
        policy_kwargs["net_arch"] = hp.pop("net_arch")
    return ALGORITHMS[algo](
        "MlpPolicy",
        env,
        seed=seed,
        verbose=0,
        tensorboard_log=tensorboard_log,
        policy_kwargs=policy_kwargs or None,
        **hp,
    )


def load_model(path: str, algo: str):
    """Load a saved model for evaluation.

    Args:
        path: Path of ``model.zip``.
        algo: ``"ppo"`` or ``"dqn"``.

    Returns:
        BaseAlgorithm: The loaded model (no environment attached).
    """
    return ALGORITHMS[algo.lower()].load(path, device="cpu")


def make_act_fn(model):
    """Wrap a trained model as a controller for ``evaluate_controller``.

    The same policy is applied to every traffic light that has to act, so
    this works for one junction and for a shared multi-junction policy whose
    observations all have the same size.

    Args:
        model: A trained Stable-Baselines3 model.

    Returns:
        Callable: ``act_fn(env, obs_dict) -> {traffic_light_id: phase_index}``.
    """

    def act_fn(_env, obs_dict):
        """Pick the greedy (deterministic) action for each traffic light.

        Args:
            _env: The dictionary environment (unused).
            obs_dict: ``{traffic_light_id: observation}``.

        Returns:
            dict: ``{traffic_light_id: phase_index}``.
        """
        return {ts: int(model.predict(obs, deterministic=True)[0]) for ts, obs in obs_dict.items()}

    return act_fn


class EpisodeLogger(BaseCallback):
    """Write one CSV row and TensorBoard entry per finished training episode.

    Columns of the CSV: ``timesteps`` (total steps so far), ``episode``,
    ``reward`` (sum over the episode of the reward per junction; with several
    junctions the step reward is averaged over them), ``length`` (decisions), ``mean_wait``
    (average over steps of the mean waiting time of all vehicles, seconds) and
    ``mean_queue`` (average number of stopped vehicles). ``mean_wait`` is a
    cheap training-time signal; the official delay comes from
    ``scripts/evaluate_agent.py``.
    """

    FIELDS = ["timesteps", "episode", "reward", "length", "mean_wait", "mean_queue"]

    def __init__(self, csv_path: str):
        """Create the logger.

        Args:
            csv_path: Where to write the per-episode CSV (overwritten).
        """
        super().__init__()
        self.csv_path = csv_path
        self._file = None
        self._writer = None
        self._reset_episode()
        self.episode = 0

    def _reset_episode(self) -> None:
        """Clear the running totals of the current episode."""
        self._reward = 0.0
        self._waits: list[float] = []
        self._queues: list[float] = []

    def _on_training_start(self) -> None:
        """Open the CSV file and write the header."""
        self._file = open(self.csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()

    def _on_step(self) -> bool:
        """Add this step to the running totals and close the episode when it ends.

        Returns:
            bool: Always ``True`` (never stop training early).
        """
        info = self.locals["infos"][0]  # system-wide values are the same in every slot
        self._reward += float(np.mean(self.locals["rewards"]))
        self._waits.append(float(info.get("system_mean_waiting_time", 0.0)))
        self._queues.append(float(info.get("system_total_stopped", 0.0)))
        if self.locals["dones"][0]:
            self.episode += 1
            row = {
                "timesteps": self.num_timesteps,
                "episode": self.episode,
                "reward": self._reward,
                "length": len(self._waits),
                "mean_wait": float(np.mean(self._waits)),
                "mean_queue": float(np.mean(self._queues)),
            }
            self._writer.writerow(row)
            self._file.flush()
            for key in ("reward", "mean_wait", "mean_queue"):
                self.logger.record(f"episode/{key}", row[key])
            self._reset_episode()
        return True

    def _on_training_end(self) -> None:
        """Close the CSV file."""
        if self._file:
            self._file.close()


class BestModelCallback(BaseCallback):
    """Score the policy on a validation seed during training and keep the best weights.

    Every ``every`` training steps (and once more at the end) one full episode
    is run on ``seed`` with ``evaluate_controller``, the same code that scores
    the final agents. If the mean delay is the lowest so far, the model is
    saved as ``best_model.zip``. Each run adds one row to ``validation.csv``.

    The validation seed must differ from the training seeds and the evaluation
    seeds, otherwise choosing the best checkpoint would leak test information.
    It needs a second SUMO instance, so it does not work with libsumo.
    """

    def __init__(self, cfg: dict[str, Any], out_dir: str, every: int, seed: int, act_fn_factory):
        """Create the callback.

        Args:
            cfg: Experiment config (its environment settings are used for validation).
            out_dir: Run folder where ``best_model.zip`` and ``validation.csv`` are written.
            every: Training steps between validation runs.
            seed: Validation seed.
            act_fn_factory: ``factory(model) -> act_fn`` that turns the model into a
                controller, e.g. :func:`make_act_fn`.
        """
        super().__init__()
        self.cfg = cfg
        self.out_dir = out_dir
        self.every = int(every)
        self.seed = int(seed)
        self.act_fn_factory = act_fn_factory
        self.best = float("inf")
        self._next = self.every
        self._rows: list[dict] = []

    def _validate(self) -> None:
        """Run one validation episode, log it and save the model if it is the best so far."""
        from .evaluate import evaluate_controller

        m = evaluate_controller(self.cfg, "validation", self.seed, self.act_fn_factory(self.model))
        delay = float(m.get("mean_delay", float("inf")))
        is_best = delay < self.best
        if is_best:
            self.best = delay
            self.model.save(os.path.join(self.out_dir, "best_model.zip"))
        row = {"timesteps": self.num_timesteps, "mean_delay": delay, "mean_wait": m.get("mean_wait"),
               "arrived": m.get("arrived"), "best": is_best}
        self._rows.append(row)
        with open(os.path.join(self.out_dir, "validation.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(self._rows)
        self.logger.record("validation/mean_delay", delay)
        print(f"  validation at {self.num_timesteps} steps: mean delay {delay:.2f} s" + (" (best)" if is_best else ""),
              flush=True)

    def _on_step(self) -> bool:
        """Validate when the next checkpoint step is reached.

        Returns:
            bool: Always ``True`` (never stop training early).
        """
        if self.num_timesteps >= self._next:
            self._validate()
            self._next += self.every
        return True

    def _on_training_end(self) -> None:
        """Validate the final weights too, so the best checkpoint can be the last one."""
        if not self._rows or self._rows[-1]["timesteps"] != self.num_timesteps:
            self._validate()


def make_callbacks(cfg: dict[str, Any], out_dir: str, act_fn_factory) -> list[BaseCallback]:
    """Build the training callbacks requested by a config.

    Args:
        cfg: Experiment config. A ``validation`` block switches on best-checkpoint saving.
        out_dir: Run folder.
        act_fn_factory: ``factory(model) -> act_fn`` used for validation.

    Returns:
        list: :class:`EpisodeLogger`, plus :class:`BestModelCallback` if configured.

    Raises:
        RuntimeError: If validation is requested together with libsumo.
    """
    callbacks: list[BaseCallback] = [EpisodeLogger(os.path.join(out_dir, "episodes.csv"))]
    val = cfg.get("validation")
    if val:
        if "LIBSUMO_AS_TRACI" in os.environ:
            raise RuntimeError("Validation needs a second SUMO instance; run without --libsumo.")
        callbacks.append(BestModelCallback(cfg, out_dir, val.get("every", 50000), val.get("seed", 50), act_fn_factory))
    return callbacks
