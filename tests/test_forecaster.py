"""Tests for the turn-ratio forecaster and the learned forecast mode of the environment."""

import numpy as np
import pytest

from signalmind.env import make_single_env
from signalmind.forecast import forecast, oracle_forecast
from signalmind.forecaster import TurnRatioModel, time_bin

CFG = {"scenario": "ingolstadt1", "num_seconds": 300}


def _rows(lane, edge, next_edges, t=0.0):
    """Build training rows: one move from ``lane`` to each edge in ``next_edges``.

    Args:
        lane: The lane the vehicles leave from.
        edge: Its edge.
        next_edges: The next edge of each move.
        t: Time of the moves.

    Returns:
        list: Rows in the format of ``scripts/collect_turn_data.py``.
    """
    return [{"from_lane": lane, "from_edge": edge, "time": t, "next_edge": e} for e in next_edges]


def test_time_bin_wraps_at_midnight():
    """Times a day apart fall in the same bin, and bins are 15 minutes wide."""
    assert time_bin(0) == time_bin(86400) == "0"
    assert time_bin(899) == "0" and time_bin(900) == "1"


def test_distribution_sums_to_one_and_follows_counts():
    """The distribution is a proper probability and prefers the more common turn."""
    m = TurnRatioModel(alpha=1.0).fit(_rows("a_0", "a", ["b"] * 8 + ["c"] * 2))
    p = m.distribution("a_0", 0.0)
    assert sum(p.values()) == pytest.approx(1.0)
    assert p["b"] > p["c"] > 0
    assert m.predict("a_0", 0.0) == "b"


def test_lane_level_beats_edge_level():
    """With enough data, each lane gets its own turn ratios (lanes often decide the turn)."""
    rows = _rows("a_0", "a", ["left"] * 50) + _rows("a_1", "a", ["right"] * 50)
    m = TurnRatioModel(alpha=1.0).fit(rows)
    assert m.predict("a_0", 0.0) == "left"
    assert m.predict("a_1", 0.0) == "right"


def test_unknown_lane_falls_back_to_edge_and_candidates():
    """An unseen lane uses its edge; an unseen edge uses the given candidates; else nothing."""
    m = TurnRatioModel().fit(_rows("a_0", "a", ["b", "b", "c"]))
    assert m.distribution("a_2", 0.0)["b"] == pytest.approx(2 / 3)
    assert m.distribution("z_0", 0.0, candidates=["x", "y"]) == {"x": 0.5, "y": 0.5}
    assert m.distribution("z_0", 0.0) == {}


def test_save_and_load_give_the_same_model(tmp_path):
    """A model read back from JSON predicts exactly what the original does."""
    m = TurnRatioModel(alpha=2.0).fit(_rows("a_0", "a", ["b", "c", "c"], t=1000) + _rows("a_0", "a", ["b"], t=5000))
    path = tmp_path / "model.json"
    m.save(str(path))
    m2 = TurnRatioModel.load(str(path))
    for t in (1000, 5000, 9000):
        assert m2.distribution("a_0", t) == pytest.approx(m.distribution("a_0", t))


def test_learned_forecast_needs_a_model_file(tmp_path):
    """Choosing the learned forecast without a model file gives a clear error."""
    cfg = dict(CFG, observation={"forecast": "learned", "forecast_model": str(tmp_path / "missing.json")})
    with pytest.raises(FileNotFoundError):
        make_single_env(cfg, seed=0)


def test_learned_forecast_in_env_matches_oracle_shape(tmp_path):
    """A model that knows every turn gives the same forecast as the oracle; observations stay valid."""
    env = make_single_env(dict(CFG, observation={"forecast": "oracle"}), seed=0)
    env.reset()
    ts = env.traffic_signals[env.ts_ids[0]]
    sumo = ts.sumo
    rows, oracle = [], None
    for _ in range(30):  # find a step with traffic upstream, recording each vehicle's true next edge
        env.step(env.action_space.sample())
        rows = []
        for lane in sumo.lane.getIDList():
            for veh in sumo.lane.getLastStepVehicleIDs(lane):
                route, idx = sumo.vehicle.getRoute(veh), sumo.vehicle.getRouteIndex(veh)
                if 0 <= idx < len(route) - 1:
                    rows.append({"from_lane": lane, "from_edge": route[idx], "time": 0, "next_edge": route[idx + 1]})
        oracle = oracle_forecast(ts)
        if sum(oracle) > 0:
            break
    assert sum(oracle) > 0, "no traffic reached the junction in the test window"

    # Only lanes where all vehicles share one next edge, so the model is certain there.
    by_lane = {}
    for r in rows:
        by_lane.setdefault(r["from_lane"], set()).add(r["next_edge"])
    certain = [r for r in rows if len(by_lane[r["from_lane"]]) == 1]
    if len(certain) == len(rows):
        model = TurnRatioModel(alpha=1e-9).fit(certain)
        learned = forecast(ts, "learned", model)
        assert learned == pytest.approx(oracle, abs=1e-6)
    env.close()

    path = tmp_path / "ingolstadt1.json"
    TurnRatioModel().fit(rows).save(str(path))
    env = make_single_env(dict(CFG, observation={"forecast": "learned", "forecast_model": str(path)}), seed=0)
    obs, _ = env.reset()
    for _ in range(5):
        obs, *_ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs) and np.all(np.isfinite(obs))
    env.close()
