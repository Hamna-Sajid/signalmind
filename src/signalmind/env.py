"""Environment factory: one place that builds every environment from a config.

Baselines, training and evaluation all call the functions here, so they are
guaranteed to use the same signal timings, observation and reward.

A config is a plain dictionary (normally loaded from a YAML file in ``configs/``)::

    cfg = {
        "scenario": "ingolstadt1",
        "signal": {"delta_time": 5, "yellow_time": 3, "min_green": 10, "max_green": 60,
                   "enforce_max_green": True},
        "observation": {"forecast": "none", "sensor_dropout": 0.0, "neighbours": False},
        "reward": {"type": "combined", "wait": 1.0, "pressure": 0.0},
        "stress": {"demand_scale": 1.0, "violator_share": 0.0},  # see stress.py
    }

Only ``scenario`` is required; everything else has a default. By default
(``signal.enforce_max_green: true``) every environment built here switches a
phase that has been green for ``max_green`` seconds (see ``wrappers.py``); set
it to ``false`` only to reproduce runs made before this rule existed.

The ``stress`` section (see ``stress.py``) adds the mixed-traffic stress pack:
demand scaling, motorcycles and rickshaws, red-light violators, lane blockages
and emergency vehicles. Without it the scenarios run unchanged.
"""

from __future__ import annotations

from typing import Any

import signalmind  # noqa: F401  (sets SUMO_HOME before sumo_rl is imported)
import sumo_rl
from sumo_rl import SumoEnvironment

from .observations import make_observation_class
from .rewards import RewardWeights, make_combined_reward
from .scenarios import get_scenario
from .stress import StressConfig, apply_stress, merge_sumo_cmd, sumo_args
from .wrappers import enforce_max_green


def build_env_kwargs(cfg: dict[str, Any], seed: int | None = None, out_csv: str | None = None) -> dict[str, Any]:
    """Translate a project config into keyword arguments for sumo-rl.

    Args:
        cfg: Project config dictionary (see module docstring).
        seed: SUMO random seed. ``None`` means a random seed each episode.
        out_csv: If given, sumo-rl writes per-step metrics to ``<out_csv>_conn0_ep<N>.csv``.

    Returns:
        dict: Keyword arguments accepted by ``sumo_rl.SumoEnvironment``.
    """
    sc = get_scenario(cfg["scenario"])
    sig = cfg.get("signal", {})
    obs_cfg = cfg.get("observation", {})
    rew_cfg = cfg.get("reward", {"type": "combined"})

    if rew_cfg.get("type", "combined") == "combined":
        weights = RewardWeights(**{k: v for k, v in rew_cfg.items() if k != "type"})
        reward_fn = make_combined_reward(weights)
    else:
        reward_fn = rew_cfg["type"]  # a sumo-rl built-in, e.g. "diff-waiting-time"

    return dict(
        net_file=sc.net_file,
        route_file=sc.route_file,
        begin_time=sc.begin_time,
        num_seconds=cfg.get("num_seconds", sc.num_seconds),
        delta_time=sig.get("delta_time", 5),
        yellow_time=sig.get("yellow_time", 3),
        min_green=sig.get("min_green", 10),
        max_green=sig.get("max_green", 60),
        reward_fn=reward_fn,
        observation_class=make_observation_class(
            forecast_mode=obs_cfg.get("forecast", "none"),
            dropout=obs_cfg.get("sensor_dropout", 0.0),
            seed=seed,
            neighbours=obs_cfg.get("neighbours", False),
            neighbour_distance=obs_cfg.get("neighbour_distance", 500.0),
            forecast_model=obs_cfg.get("forecast_model", "results/forecaster/{scenario}.json").format(
                scenario=cfg["scenario"]),
        ),
        sumo_seed=seed if seed is not None else "random",
        use_gui=cfg.get("gui", False),
        out_csv_name=out_csv,
        sumo_warnings=False,
        time_to_teleport=cfg.get("time_to_teleport", 300),
        additional_sumo_cmd=merge_sumo_cmd(sumo_args(StressConfig.from_cfg(cfg))),
    )


def _with_overrides(kw: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply caller overrides to the sumo-rl arguments.

    ``additional_sumo_cmd`` is joined with the stress-pack options instead of
    replacing them, so e.g. the evaluation's tripinfo output and the stress pack
    can be used together.

    Args:
        kw: Arguments from :func:`build_env_kwargs`.
        overrides: Extra arguments from the caller.

    Returns:
        dict: The combined arguments.
    """
    overrides = dict(overrides)
    extra = overrides.pop("additional_sumo_cmd", None)
    kw = {**kw, **overrides}
    kw["additional_sumo_cmd"] = merge_sumo_cmd(kw.get("additional_sumo_cmd"), extra)
    return kw


def _finish(sumo_env, cfg: dict[str, Any]):
    """Add the maximum-green rule and the stress-pack events to a ``SumoEnvironment``.

    Args:
        sumo_env: The environment.
        cfg: Project config dictionary.

    Returns:
        SumoEnvironment: The same object.
    """
    if _max_green_on(cfg):
        enforce_max_green(sumo_env)
    return apply_stress(sumo_env, cfg)


def _max_green_on(cfg: dict[str, Any]) -> bool:
    """Tell whether the config asks for the maximum-green rule.

    Args:
        cfg: Project config dictionary.

    Returns:
        bool: ``signal.enforce_max_green`` (default ``True``).
    """
    return bool(cfg.get("signal", {}).get("enforce_max_green", True))


def make_single_env(cfg: dict[str, Any], seed: int | None = None, out_csv: str | None = None, **overrides):
    """Build a Gymnasium environment for a scenario with ONE traffic light.

    Use this with Stable-Baselines3 (PPO, DQN) on ``toy``, ``ingolstadt1`` or ``cologne1``.
    ``reset()`` returns ``(obs, info)`` and ``step()`` returns
    ``(obs, reward, terminated, truncated, info)``.

    Args:
        cfg: Project config dictionary.
        seed: SUMO random seed.
        out_csv: Optional prefix for sumo-rl's per-step CSV output.
        **overrides: Extra ``SumoEnvironment`` arguments, e.g. ``additional_sumo_cmd``.

    Returns:
        SumoEnvironment: A single-agent Gymnasium environment.
    """
    kw = _with_overrides(build_env_kwargs(cfg, seed, out_csv), overrides)
    return _finish(SumoEnvironment(single_agent=True, **kw), cfg)


def make_dict_env(cfg: dict[str, Any], seed: int | None = None, fixed_ts: bool = False, **overrides):
    """Build a multi-agent environment that uses dictionaries keyed by traffic-light ID.

    This is what the baselines and the evaluation code use, for any scenario.
    ``reset()`` returns ``obs_dict`` and ``step(actions_dict)`` returns
    ``(obs_dict, reward_dict, done_dict, info)``.

    Args:
        cfg: Project config dictionary.
        seed: SUMO random seed.
        fixed_ts: If True, ignore actions and follow the fixed-time plan in the network file.
        **overrides: Extra ``SumoEnvironment`` arguments.

    Returns:
        SumoEnvironment: A multi-agent environment.
    """
    kw = _with_overrides(build_env_kwargs(cfg, seed), overrides)
    return _finish(SumoEnvironment(single_agent=False, fixed_ts=fixed_ts, **kw), cfg)


def make_parallel_env(cfg: dict[str, Any], seed: int | None = None, **overrides):
    """Build a PettingZoo *parallel* environment for multi-agent RL training.

    Use this for corridors and regions (``ingolstadt7``, ``cologne8``, ...).

    Args:
        cfg: Project config dictionary.
        seed: SUMO random seed.
        **overrides: Extra ``SumoEnvironment`` arguments.

    Returns:
        pettingzoo.ParallelEnv: The multi-agent environment.
    """
    kw = _with_overrides(build_env_kwargs(cfg, seed), overrides)
    env = sumo_rl.parallel_env(**kw)
    _finish(env.unwrapped.env, cfg)
    return env
