"""Tests for the mixed-traffic stress pack (``signalmind.stress``)."""

import pytest

from signalmind.env import build_env_kwargs, make_dict_env
from signalmind.evaluate import evaluate_controller
from signalmind.stress import StressConfig, merge_sumo_cmd, sumo_args

CFG = {"scenario": "ingolstadt1", "num_seconds": 600}


def test_defaults_change_nothing():
    """Without a stress section, SUMO gets no extra options and no events are attached."""
    assert not StressConfig.from_cfg(CFG).active
    assert build_env_kwargs(CFG, seed=0)["additional_sumo_cmd"] is None
    env = make_dict_env(CFG, seed=0)
    assert getattr(env, "stress_events", None) is None
    env.close()


def test_config_is_checked():
    """Unknown keys and shares above 100 percent are refused."""
    with pytest.raises(ValueError):
        StressConfig.from_cfg({"stress": {"motorcycles": 0.2}})
    with pytest.raises(ValueError):
        StressConfig.from_cfg({"stress": {"motorcycle_share": 0.6, "violator_share": 0.6}})


def test_sumo_options():
    """Demand scale, vehicle-type file and sublane model appear only when needed."""
    assert sumo_args(StressConfig(demand_scale=1.5)) == "--scale 1.5"
    args = sumo_args(StressConfig(motorcycle_share=0.3))
    assert "-a results/_stress/" in args and "--lateral-resolution" in args
    assert "--lateral-resolution" not in sumo_args(StressConfig(motorcycle_share=0.3, sublane=False))
    assert " " not in args.split("-a ")[1].split()[0]  # sumo-rl splits options on spaces
    assert merge_sumo_cmd(None, "", "--scale 2", "--x 1") == "--scale 2 --x 1"
    assert merge_sumo_cmd(None, "") is None


def test_events_happen_and_are_counted():
    """With every condition on, each kind of event happens in a short run."""
    cfg = dict(CFG, stress={"motorcycle_share": 0.2, "rickshaw_share": 0.2, "violator_share": 0.2,
                            "blockages_per_hour": 120, "emergency_per_hour": 60})
    env = make_dict_env(cfg, seed=0, fixed_ts=True)
    env.reset()
    done = False
    while not done:
        _obs, _r, dones, _info = env.step({})
        done = dones["__all__"]
    stats = dict(env.stress_events.stats)
    env.close()
    assert all(stats[k] > 0 for k in ("motorcycles", "rickshaws", "violators", "blockages", "emergency")), stats


def test_events_repeat_with_the_same_seed():
    """The same seed gives the same events, so controllers are compared fairly."""
    cfg = dict(CFG, num_seconds=300, stress={"motorcycle_share": 0.3, "blockages_per_hour": 120})

    def run():
        """Run one short fixed-time episode and return the event counters."""
        env = make_dict_env(cfg, seed=3, fixed_ts=True)
        env.reset()
        for _ in range(60):
            env.step({})
        stats = dict(env.stress_events.stats)
        env.close()
        return stats

    assert run() == run()


def test_evaluation_reports_emergency_vehicles_and_keeps_tripinfo():
    """Stress options and the evaluation's tripinfo output work together."""
    m = evaluate_controller(dict(CFG, stress={"emergency_per_hour": 60, "demand_scale": 1.2}), "fixed_time", 0)
    assert m["arrived"] > 0
    assert m["emergency_arrived"] > 0 and m["emergency_travel_time"] > 0
