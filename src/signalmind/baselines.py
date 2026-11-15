"""Non-RL baseline controllers that the RL agents must beat.

Every policy has the same signature::

    policy(env) -> {traffic_light_id: phase_index}

and works on the environment returned by ``signalmind.env.make_dict_env``.

Controllers
-----------
* ``fixed_time``    No policy needed. Build the environment with ``fixed_ts=True``
  and SUMO follows the signal plan stored in the network file.
* ``random``        Picks a random green phase at every decision.
* ``max_pressure``  Picks the phase with the highest pressure. This is the
  strongest classic baseline (Varaiya's max-pressure control).
"""

from __future__ import annotations

import numpy as np

_rng = np.random.default_rng(0)


def random_policy(env) -> dict:
    """Choose a random green phase for every traffic light.

    Args:
        env: Environment from ``make_dict_env``.

    Returns:
        dict: ``{traffic_light_id: phase_index}``.
    """
    return {ts_id: int(_rng.integers(ts.num_green_phases)) for ts_id, ts in env.traffic_signals.items()}


def phase_pressure(ts, phase_idx: int) -> float:
    """Compute the pressure of one green phase.

    Pressure = sum over the movements that get green in this phase of
    (stopped vehicles on the incoming lane - stopped vehicles on the exit lane).
    A high value means: many vehicles are waiting and there is room downstream.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        phase_idx: Index of the green phase.

    Returns:
        float: The pressure of the phase.
    """
    state = ts.green_phases[phase_idx].state
    links = ts.sumo.trafficlight.getControlledLinks(ts.id)
    pressure = 0.0
    for signal_idx, link_group in enumerate(links):
        if signal_idx >= len(state) or state[signal_idx] not in "Gg":
            continue
        for in_lane, out_lane, _via in link_group:
            pressure += ts.sumo.lane.getLastStepHaltingNumber(in_lane)
            pressure -= ts.sumo.lane.getLastStepHaltingNumber(out_lane)
    return pressure


def max_pressure_policy(env) -> dict:
    """Choose, for every traffic light, the green phase with the highest pressure.

    Args:
        env: Environment from ``make_dict_env``.

    Returns:
        dict: ``{traffic_light_id: phase_index}``.
    """
    actions = {}
    for ts_id, ts in env.traffic_signals.items():
        pressures = [phase_pressure(ts, i) for i in range(ts.num_green_phases)]
        actions[ts_id] = int(np.argmax(pressures))
    return actions


#: Policies that need a function. ``fixed_time`` is handled by the environment itself.
POLICIES = {"random": random_policy, "max_pressure": max_pressure_policy}
