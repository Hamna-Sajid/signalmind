"""Tests for the environment features added after the starter code.

One short test per feature: sorted exit lanes, maximum green, the actuated
baseline, neighbour information, person-weighted delay and the emergency term.
The two reward terms are checked on a small fake junction, so the exact
situation (a waiting bus, a stopped ambulance) can be set up without a
scenario that contains those vehicles. Run with ``pytest -q``.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

from signalmind.baselines import actuated_30_policy, actuated_policy  # noqa: E402
from signalmind.env import make_dict_env, make_parallel_env, make_single_env  # noqa: E402
from signalmind.evaluate import evaluate_controller  # noqa: E402
from signalmind.observations import neighbour_map  # noqa: E402
from signalmind.rewards import RewardWeights, emergency_penalty, make_combined_reward, person_waiting  # noqa: E402
from signalmind.wrappers import max_green_action  # noqa: E402

CFG = {"scenario": "ingolstadt1", "num_seconds": 120}


def test_exit_lanes_are_in_sorted_order():
    """The exit-lane block of the observation must follow the sorted lane IDs."""
    env = make_single_env(CFG, seed=0)
    env.reset()
    for _ in range(10):
        obs, *_ = env.step(env.action_space.sample())
    ts = env.traffic_signals[env.ts_ids[0]]
    start = ts.num_green_phases + 1 + 2 * len(ts.lanes)
    density = dict(zip(ts.out_lanes, ts.get_out_lanes_density()))
    expected = [density[lane] for lane in sorted(ts.out_lanes)]
    np.testing.assert_allclose(obs[start : start + len(expected)], expected, rtol=1e-5)
    env.close()


def test_max_green_rule():
    """A green that has run for max_green seconds must be switched; a shorter one must not."""
    ts = SimpleNamespace(green_phase=1, num_green_phases=3, is_yellow=False, yellow_time=3,
                         max_green=60, time_since_last_phase_change=63)
    assert max_green_action(ts, 1) == 2  # asked to keep phase 1 after 60 s of green: next phase
    assert max_green_action(ts, 0) == 0  # a requested switch is left alone
    ts.time_since_last_phase_change = 40
    assert max_green_action(ts, 1) == 1  # 37 s of green: may continue

    # in a real run, always asking for phase 0 must still produce other phases
    cfg = dict(CFG, num_seconds=300, signal={"max_green": 20, "enforce_max_green": True})
    env = make_dict_env(cfg, seed=0)
    env.reset()
    phases, done = set(), False
    while not done:
        _obs, _r, dones, _info = env.step({ts_id: 0 for ts_id in env.ts_ids})
        phases.add(env.traffic_signals[env.ts_ids[0]].green_phase)
        done = dones["__all__"]
    env.close()
    assert len(phases) > 1


def test_actuated_baseline():
    """The actuated controller must return valid phases and move traffic."""
    env = make_dict_env(dict(CFG, scenario="ingolstadt7"), seed=0)
    env.reset()
    actions = actuated_policy(env)
    assert set(actions) == set(env.ts_ids)
    for ts_id, a in actions.items():
        assert 0 <= a < env.traffic_signals[ts_id].num_green_phases
    short = actuated_30_policy(env)
    assert set(short) == set(env.ts_ids)
    env.close()
    m = evaluate_controller(dict(CFG, num_seconds=300), "actuated", seed=0,
                            act_fn=lambda env, obs: actuated_policy(env))
    assert m["arrived"] > 0


def test_neighbour_information():
    """With neighbours on, each junction's state grows by 2 values per neighbour and stays in [0, 1]."""
    cfg = dict(CFG, scenario="ingolstadt7", observation={"neighbours": True})
    plain = make_parallel_env(dict(CFG, scenario="ingolstadt7"), seed=0)
    env = make_parallel_env(cfg, seed=0)
    obs, _ = env.reset()
    nbrs = neighbour_map(env.unwrapped.env.sumo)
    assert any(nbrs.values())  # a corridor has neighbours
    for a, others in nbrs.items():
        for b in others:
            assert a in nbrs[b]  # the relation is symmetric
        extra = env.observation_space(a).shape[0] - plain.observation_space(a).shape[0]
        assert extra == 2 * len(others)
    obs, *_ = env.step({a: env.action_space(a).sample() for a in env.agents})
    for a, o in obs.items():
        assert env.observation_space(a).contains(o)
    env.close()
    plain.close()


class FakeSumo:
    """Minimal stand-in for a TraCI connection, with fixed vehicles on one lane."""

    def __init__(self, vehicles):
        """Store the vehicles.

        Args:
            vehicles: ``{vehicle_id: dict(type, vclass, wait, speed, persons)}``.
        """
        v = vehicles
        self.lane = SimpleNamespace(getLastStepVehicleIDs=lambda lane: list(v))
        self.vehicle = SimpleNamespace(
            getTypeID=lambda veh: v[veh]["type"],
            getPersonNumber=lambda veh: v[veh].get("persons", 0),
            getAccumulatedWaitingTime=lambda veh: v[veh]["wait"],
            getWaitingTime=lambda veh: v[veh]["wait"],
            getSpeed=lambda veh: v[veh]["speed"],
        )
        classes = {d["type"]: d["vclass"] for d in v.values()}
        self.vehicletype = SimpleNamespace(getVehicleClass=lambda t: classes[t])


def fake_ts(vehicles):
    """Build a fake junction with one incoming lane holding the given vehicles.

    Args:
        vehicles: See :class:`FakeSumo`.

    Returns:
        SimpleNamespace: An object with the attributes the reward terms read.
    """
    return SimpleNamespace(lanes=["in_0"], sumo=FakeSumo(vehicles))


def test_person_weighted_delay_counts_bus_passengers():
    """A waiting bus must weigh as much as its passengers; a car as one person."""
    table = RewardWeights().occupancy
    car = fake_ts({"c": {"type": "car", "vclass": "passenger", "wait": 100, "speed": 0}})
    bus = fake_ts({"b": {"type": "bus", "vclass": "bus", "wait": 100, "speed": 0}})
    full_car = fake_ts({"c": {"type": "car", "vclass": "passenger", "wait": 100, "speed": 0, "persons": 4}})
    assert person_waiting(car, table) == 1.0
    assert person_waiting(bus, table) == 30.0
    assert person_waiting(full_car, table) == 4.0  # persons modelled in SUMO win over the table
    # in the combined reward, more person-waiting gives a lower reward
    reward = make_combined_reward(RewardWeights(wait=0.0, person=1.0))
    bus.get_accumulated_waiting_time_per_lane = lambda: [0.0]
    assert reward(bus) == -30.0


def test_emergency_vehicle_penalty():
    """A stopped ambulance must be penalised, more the longer it waits; a moving one not at all."""
    stopped = fake_ts({"e": {"type": "amb", "vclass": "emergency", "wait": 60, "speed": 0.0}})
    moving = fake_ts({"e": {"type": "amb", "vclass": "emergency", "wait": 60, "speed": 8.0}})
    car = fake_ts({"c": {"type": "car", "vclass": "passenger", "wait": 60, "speed": 0.0}})
    assert emergency_penalty(stopped) == 2.0  # 1 + 60 s / 60
    assert emergency_penalty(moving) == 0.0
    assert emergency_penalty(car) == 0.0
    reward = make_combined_reward(RewardWeights(wait=0.0, emergency=0.5))
    stopped.get_accumulated_waiting_time_per_lane = lambda: [0.0]
    assert reward(stopped) == -1.0


def test_all_new_terms_run_in_a_real_episode():
    """Every new option switched on at once must still give valid observations and finite rewards."""
    cfg = dict(CFG, scenario="ingolstadt7",
               signal={"enforce_max_green": True},
               observation={"neighbours": True},
               reward={"type": "combined", "wait": 1.0, "person": 0.5, "emergency": 1.0})
    env = make_parallel_env(cfg, seed=0)
    env.reset()
    for _ in range(5):
        obs, rewards, *_ = env.step({a: env.action_space(a).sample() for a in env.agents})
        assert all(np.isfinite(r) for r in rewards.values())
        assert all(env.observation_space(a).contains(o) for a, o in obs.items())
    env.close()
