"""Tests for the experiment definitions in ``scripts/run_experiments.py`` (no simulation needed)."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "run_experiments", Path(__file__).resolve().parents[1] / "scripts" / "run_experiments.py")
rx = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rx)


def test_deep_merge_keeps_untouched_keys():
    """Nested changes replace only the keys they name and leave the inputs alone."""
    base = {"reward": {"wait": 1.0, "pressure": 0.0}, "scenario": "ingolstadt1"}
    out = rx.deep_merge(base, {"reward": {"pressure": 0.1}})
    assert out == {"reward": {"wait": 1.0, "pressure": 0.1}, "scenario": "ingolstadt1"}
    assert base["reward"]["pressure"] == 0.0


def test_variant_names_and_reuse():
    """Trained variants get their own run folder; reused ones point at the E1/E2 run."""
    e3 = rx.EXPERIMENTS["E3"]["variants"]
    assert rx.variant_config("E3", "learned", e3["learned"])["run_name"] == "e3_learned"
    assert rx.variant_config("E3", "learned", e3["learned"])["observation"]["forecast"] == "learned"
    assert rx.variant_config("E3", "none", e3["none"])["run_name"] == "ppo_ingolstadt1"
    assert not rx.needs_training(e3["none"], "") and rx.needs_training(e3["none"], "smoke_")


def test_reward_ablation_switches_off_one_term_each():
    """Each "no_<term>" variant is the full reward with exactly that term at zero."""
    for name, spec in rx.EXPERIMENTS["E4"]["variants"].items():
        if name.startswith("no_"):
            reward = spec["changes"]["reward"]
            term = name[3:]
            assert reward[term] == 0.0
            assert {k: v for k, v in reward.items() if k != term} == \
                {k: v for k, v in rx.FULL_REWARD.items() if k != term}


def test_training_stress_is_not_carried_into_the_test():
    """A model trained under stress is tested only under the stress of the test condition."""
    robust = rx.variant_config("E7", "robust", rx.EXPERIMENTS["E7"]["variants"]["robust"])
    assert robust.get("stress") and robust["observation"]["sensor_dropout"] > 0
    normal = rx.test_config(robust, rx.EXPERIMENTS["E7"]["conditions"]["normal"])
    assert not normal.get("stress") and normal["observation"]["sensor_dropout"] == 0.0
    drop = rx.test_config(robust, rx.EXPERIMENTS["E7"]["conditions"]["dropout_0.3"])
    assert not drop.get("stress") and drop["observation"]["sensor_dropout"] == 0.3
    assert robust["observation"]["sensor_dropout"] == 0.1  # the training config is not changed
