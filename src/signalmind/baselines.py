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
* ``actuated``      Rule-based, like a vehicle-actuated signal with loop
  detectors: keep the current green while vehicles are still arriving at its
  stop lines and ``max_green`` is not reached, otherwise move on to the next
  phase (in cycle order) that has vehicles waiting.
* ``actuated_30``   The same rule with its own maximum green of 30 seconds
  instead of the environment's ``max_green``. Actuated control depends strongly
  on this setting: with 60 s, greens on busy roads almost always run to the
  maximum and the controller behaves like a slow fixed-time plan. 30 s was
  chosen by comparing 5-30 m detectors and 30/60 s maxima on seed 0 of
  ingolstadt1, so it is lightly tuned on that scenario.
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


#: Distance in metres before the stop line in which a vehicle counts as "arriving"
#: (the length of a typical detector zone of an actuated signal).
DETECTOR_M = 30.0


def green_lanes(ts, phase_idx: int) -> set[str]:
    """Return the incoming lanes that get green in one phase.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        phase_idx: Index of the green phase.

    Returns:
        set: Lane IDs.
    """
    state = ts.green_phases[phase_idx].state
    links = ts.sumo.trafficlight.getControlledLinks(ts.id)
    return {
        in_lane
        for signal_idx, link_group in enumerate(links)
        if signal_idx < len(state) and state[signal_idx] in "Gg"
        for in_lane, _out, _via in link_group
    }


def vehicles_near_stop_line(ts, lanes, detector_m: float = DETECTOR_M) -> int:
    """Count vehicles within ``detector_m`` metres of the stop line on the given lanes.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        lanes: Incoming lane IDs.
        detector_m: Length of the detection zone in metres.

    Returns:
        int: Number of vehicles in the detection zones (moving or waiting).
    """
    count = 0
    for lane in lanes:
        length = ts.sumo.lane.getLength(lane)
        for veh in ts.sumo.lane.getLastStepVehicleIDs(lane):
            if length - ts.sumo.vehicle.getLanePosition(veh) <= detector_m:
                count += 1
    return count


def actuated_action(ts, detector_m: float = DETECTOR_M, max_green: float | None = None) -> int:
    """Choose the next phase of one junction with the actuated rule.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        detector_m: Length of the detection zone in metres.
        max_green: The controller's own maximum green in seconds (default: the
            environment's ``max_green``).

    Returns:
        int: The green phase to show next.
    """
    from .wrappers import green_time

    limit = max_green or ts.max_green
    current = ts.green_phase
    if ts.is_yellow:
        return current
    if green_time(ts) < limit and vehicles_near_stop_line(ts, green_lanes(ts, current), detector_m) > 0:
        return current  # traffic is still arriving: extend the green
    n = ts.num_green_phases
    for step in range(1, n):  # next phase in cycle order that has a vehicle waiting
        candidate = (current + step) % n
        if vehicles_near_stop_line(ts, green_lanes(ts, candidate), detector_m) > 0:
            return candidate
    # nobody waits anywhere else: keep the green unless max_green forces a change
    return current if green_time(ts) < limit else (current + 1) % n


def actuated_policy(env) -> dict:
    """Choose, for every traffic light, the next phase with the actuated rule.

    Args:
        env: Environment from ``make_dict_env``.

    Returns:
        dict: ``{traffic_light_id: phase_index}``.
    """
    return {ts_id: actuated_action(ts) for ts_id, ts in env.traffic_signals.items()}


def actuated_30_policy(env) -> dict:
    """The actuated rule with its own 30-second maximum green.

    Args:
        env: Environment from ``make_dict_env``.

    Returns:
        dict: ``{traffic_light_id: phase_index}``.
    """
    return {ts_id: actuated_action(ts, max_green=30) for ts_id, ts in env.traffic_signals.items()}


#: Policies that need a function. ``fixed_time`` is handled by the environment itself.
POLICIES = {"random": random_policy, "max_pressure": max_pressure_policy, "actuated": actuated_policy,
            "actuated_30": actuated_30_policy}
