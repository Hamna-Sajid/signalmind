"""Fast tests for experiment E8 (transfer) and best-checkpoint selection.

They check that block padding puts each part of the observation in a fixed
slot, that a policy trained on Ingolstadt runs on a Cologne network without
retraining, and that validation during training writes ``best_model.zip``.
Run with ``pytest -q``.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

from stable_baselines3.common.vec_env import VecMonitor  # noqa: E402

from signalmind.env import make_parallel_env  # noqa: E402
from signalmind.evaluate import evaluate_controller  # noqa: E402
from signalmind.multiagent import PaddingSpec, SharedPolicyVecEnv, make_shared_act_fn  # noqa: E402
from signalmind.training import build_model, load_config, make_callbacks  # noqa: E402

BLOCKS = {"agent_id": False, "padding": "blocks", "max_phases": 3, "max_lanes": 3, "max_out_lanes": 2,
          "max_actions": 3}


def test_block_padding_places_each_part_in_its_slot():
    """Phases, lanes and exit lanes of a small junction must land at the fixed offsets."""
    # junction with P=2 phases, L=1 lane, O=1 exit lane -> length 2+1+3*1+1+1 = 8
    spec = PaddingSpec({"j": 8}, {"j": 2}, layouts={"j": (2, 1, 1)}, ma_cfg=BLOCKS)
    assert spec.padded_dim == 3 + 1 + 3 * 3 + 2 + 1
    obs = np.array([1, 0, 1, 0.5, 0.25, 0.75, 0.4, 0.9], dtype=np.float32)
    # names:   phase phase can dens queue exit time fcast
    out = spec.pad("j", obs)
    expected = [1, 0, 0, 1, 0.5, 0, 0, 0.25, 0, 0, 0.75, 0, 0.4, 0.9, 0, 0]
    np.testing.assert_allclose(out, expected)
    assert spec.action_space().n == 3 and spec.to_phase("j", 2) == 0


def test_block_padding_rejects_junction_too_large():
    """A junction that does not fit the configured block sizes must raise a clear error."""
    with pytest.raises(ValueError):
        PaddingSpec({"j": 2 + 1 + 3 * 4 + 1 + 1}, {"j": 2}, layouts={"j": (2, 4, 1)}, ma_cfg=BLOCKS)


@pytest.fixture(scope="module")
def tiny_transfer_model(tmp_path_factory):
    """Train the E8 single-junction config for a few steps with validation switched on.

    Returns:
        tuple: ``(model, cfg, run_folder)``.
    """
    out = tmp_path_factory.mktemp("transfer")
    cfg = load_config("configs/ppo_ingolstadt1_transfer.yaml")
    cfg["num_seconds"] = 60  # 12 decisions per episode
    cfg["hyperparams"] = dict(cfg["hyperparams"], n_steps=24, batch_size=12, n_epochs=1)
    cfg["validation"] = {"every": 24, "seed": 50}
    env = VecMonitor(SharedPolicyVecEnv(make_parallel_env(cfg, seed=0), cfg["multiagent"]))
    model = build_model(cfg, env, seed=0)
    model.learn(total_timesteps=48, callback=make_callbacks(cfg, str(out),
                                                             lambda m: make_shared_act_fn(m, cfg["multiagent"])))
    env.close()
    return model, cfg, out


def test_validation_saves_best_checkpoint(tiny_transfer_model):
    """Validation must log its runs and save a best model."""
    _model, _cfg, out = tiny_transfer_model
    assert (out / "best_model.zip").exists()
    rows = (out / "validation.csv").read_text().strip().splitlines()
    assert rows[0].startswith("timesteps,mean_delay") and len(rows) >= 3  # header + 2 checks


def test_policy_trained_on_ingolstadt_runs_on_cologne(tiny_transfer_model):
    """The same weights must control cologne1 (4 phases, more lanes) without retraining."""
    model, cfg, _out = tiny_transfer_model
    test_cfg = dict(cfg, scenario="cologne1", num_seconds=120)
    m = evaluate_controller(test_cfg, "test_transfer", seed=100, act_fn=make_shared_act_fn(model, cfg["multiagent"]))
    assert m["arrived"] > 0


def test_end_padded_policy_refuses_other_network(tiny_transfer_model):
    """An end-padded policy with junction IDs must not silently run on a different network."""
    model, cfg, _out = tiny_transfer_model
    act_fn = make_shared_act_fn(model, {"agent_id": True, "padding": "end"})
    with pytest.raises(ValueError):
        evaluate_controller(dict(cfg, scenario="cologne3", num_seconds=30), "test_refuse", seed=100, act_fn=act_fn)
