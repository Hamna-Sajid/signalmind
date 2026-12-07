"""Fast tests for shared-policy multi-agent training in ``signalmind.multiagent``.

They check the observation padding and action mapping, then train a shared
PPO policy for a few steps on ingolstadt7 and score it with the same
evaluation code as the baselines. Run with ``pytest -q``.
"""

import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

from stable_baselines3.common.vec_env import VecMonitor  # noqa: E402

from signalmind.env import make_parallel_env  # noqa: E402
from signalmind.evaluate import evaluate_controller  # noqa: E402
from signalmind.multiagent import PaddingSpec, SharedPolicyVecEnv, make_shared_act_fn  # noqa: E402
from signalmind.training import EpisodeLogger, build_model, load_config  # noqa: E402


def test_padding_and_action_mapping():
    """Observations are padded with zeros plus a one-hot ID; large actions wrap into range."""
    spec = PaddingSpec({"b": 3, "a": 5}, {"b": 2, "a": 3}, agent_id=True)
    assert spec.agents == ["a", "b"]
    assert spec.padded_dim == 5 + 2
    out = spec.pad("b", np.array([0.1, 0.2, 0.3], dtype=np.float32))
    np.testing.assert_allclose(out, [0.1, 0.2, 0.3, 0, 0, 0, 1])
    assert spec.action_space().n == 3
    assert spec.to_phase("b", 2) == 0
    assert spec.to_phase("a", 2) == 2


def test_shared_policy_trains_and_evaluates(tmp_path):
    """A shared policy must step all 7 junctions, log an episode, and evaluate with valid actions."""
    cfg = load_config("configs/ppo_ingolstadt7_shared.yaml")
    cfg["num_seconds"] = 60  # 12 decisions per episode
    cfg["hyperparams"] = dict(cfg["hyperparams"], n_steps=12, batch_size=28, n_epochs=1)

    vec = SharedPolicyVecEnv(make_parallel_env(cfg, seed=0), cfg["multiagent"])
    assert vec.num_envs == 7
    obs = vec.reset()
    assert obs.shape == (7, vec.observation_space.shape[0])
    assert vec.observation_space.contains(obs[0])

    env = VecMonitor(vec)
    model = build_model(cfg, env, seed=0)
    log = tmp_path / "episodes.csv"
    model.learn(total_timesteps=7 * 24, callback=EpisodeLogger(str(log)))
    env.close()
    assert len(log.read_text().strip().splitlines()) >= 2  # header + at least one episode

    metrics = evaluate_controller(dict(cfg, num_seconds=120), "test_shared", seed=100,
                                  act_fn=make_shared_act_fn(model, cfg["multiagent"]))
    assert metrics["arrived"] > 0
