"""Fast tests for the RL training helpers in ``signalmind.training``.

They train PPO and DQN for a handful of steps on two simulated minutes of
ingolstadt1, then check that the saved model reloads and can be scored by the
same evaluation code as the baselines. Run with ``pytest -q``.
"""

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

from stable_baselines3.common.monitor import Monitor  # noqa: E402

from signalmind.env import make_single_env  # noqa: E402
from signalmind.evaluate import evaluate_controller  # noqa: E402
from signalmind.training import (  # noqa: E402
    EpisodeLogger,
    build_model,
    load_config,
    load_model,
    make_act_fn,
)


@pytest.mark.parametrize("config", ["configs/ppo_ingolstadt1.yaml", "configs/dqn_ingolstadt1.yaml"])
def test_train_save_reload_and_evaluate(config, tmp_path):
    """A tiny training run must log episodes, save a model, reload it and produce metrics."""
    cfg = load_config(config)
    cfg["num_seconds"] = 120  # 24 decisions per episode
    hp = dict(cfg["hyperparams"])
    if cfg["algo"] == "ppo":
        hp.update(n_steps=48, batch_size=24, n_epochs=1)
    else:
        hp.update(learning_starts=10, buffer_size=500)
    cfg["hyperparams"] = hp

    env = Monitor(make_single_env(cfg, seed=0))
    model = build_model(cfg, env, seed=0)
    log = tmp_path / "episodes.csv"
    model.learn(total_timesteps=48, callback=EpisodeLogger(str(log)))
    env.close()

    lines = log.read_text().strip().splitlines()
    assert lines[0].startswith("timesteps,episode,reward")
    assert len(lines) >= 2  # at least one finished episode

    path = str(tmp_path / "model.zip")
    model.save(path)
    act_fn = make_act_fn(load_model(path, cfg["algo"]))
    metrics = evaluate_controller(cfg, f"test_{cfg['algo']}", seed=100, act_fn=act_fn)
    assert metrics["arrived"] > 0
    assert "mean_delay" in metrics and "mean_queue" in metrics
