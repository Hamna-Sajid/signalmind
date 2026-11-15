"""Fast tests that the environment, reward, forecast and baselines work.

Run from the repository root (takes well under a minute)::

    pytest -q
"""

import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

from signalmind.baselines import max_pressure_policy, random_policy  # noqa: E402
from signalmind.env import make_dict_env, make_parallel_env, make_single_env  # noqa: E402
from signalmind.evaluate import evaluate_controller  # noqa: E402
from signalmind.scenarios import SCENARIOS, get_scenario  # noqa: E402

#: Two simulated minutes with every reward term switched on.
CFG = {
    "scenario": "ingolstadt1",
    "num_seconds": 120,
    "reward": {"type": "combined", "wait": 1.0, "pressure": 0.5, "switch": 0.1, "fair": 0.5, "spill": 0.5},
}


def test_all_scenario_files_exist():
    """Every registered scenario must point at files that exist."""
    for name in SCENARIOS:
        get_scenario(name)


def test_single_env_observation_matches_space():
    """Observations must have the declared shape and stay inside [0, 1], for each forecast mode."""
    for mode in ["none", "oracle"]:
        env = make_single_env(dict(CFG, observation={"forecast": mode}), seed=0)
        obs, _ = env.reset()
        assert obs.shape == env.observation_space.shape
        for _ in range(5):
            obs, reward, _term, _trunc, _info = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
        env.close()


def test_sensor_dropout_hides_readings():
    """With 100 percent dropout, lane density and queue readings must all be zero."""
    env = make_single_env(dict(CFG, observation={"sensor_dropout": 1.0}), seed=0)
    obs, _ = env.reset()
    for _ in range(5):
        obs, *_ = env.step(env.action_space.sample())
    ts = env.traffic_signals[env.ts_ids[0]]
    start = ts.num_green_phases + 1
    assert np.all(obs[start : start + 2 * len(ts.lanes)] == 0)
    env.close()


def test_baseline_policies_return_valid_actions():
    """Max-pressure and random must return one valid phase per traffic light."""
    env = make_dict_env(dict(CFG, scenario="ingolstadt7"), seed=0)
    env.reset()
    for policy in (max_pressure_policy, random_policy):
        actions = policy(env)
        assert set(actions) == set(env.ts_ids)
        for ts_id, a in actions.items():
            assert 0 <= a < env.traffic_signals[ts_id].num_green_phases
        env.step(actions)
    env.close()


def test_parallel_env_steps():
    """The PettingZoo environment used for multi-agent training must reset and step."""
    env = make_parallel_env(dict(CFG, scenario="cologne3"), seed=0)
    obs, _ = env.reset()
    assert len(obs) == 3
    env.step({a: env.action_space(a).sample() for a in env.agents})
    env.close()


def test_evaluate_controller_returns_metrics():
    """A full evaluation must return the trip metrics from SUMO's tripinfo file."""
    m = evaluate_controller(dict(CFG, num_seconds=300), "fixed_time", seed=0)
    for key in ["arrived", "mean_delay", "max_wait", "mean_queue"]:
        assert key in m
    assert m["arrived"] > 0
