"""Reward functions (how an agent is scored after each decision).

The combined reward follows the project proposal::

    r = + w.wait     * (decrease in total waiting time)
        + w.pressure * (vehicles on exit lanes - vehicles on incoming lanes) / 10
        - w.switch   * 1 if the phase was switched
        - w.fair     * max(0, longest wait - fair_cap) / 60
        - w.spill    * number of exit lanes that are almost full
        + w.person   * (decrease in person-weighted waiting time)
        - w.emergency * sum over stopped emergency vehicles of (1 + their wait / 60)

Setting a weight to 0 switches that term off. This is how the reward
ablation experiment (E4) is run: train once per weight setting and compare.

**Person-weighted delay.** A full bus waiting is worse than a car with one
driver. Each vehicle's waiting time is multiplied by its number of people: the
number SUMO reports if the vehicle carries modelled persons, otherwise the
occupancy of its vehicle class from ``RewardWeights.occupancy`` (for example
``bus: 30``). The default occupancies are placeholders; set them in the config
from the sources used for the vehicle mix (Member 3, stress pack).

**Emergency vehicles** (experiment E9). Any vehicle of SUMO class
``emergency`` that stands still on an incoming lane costs ``1 + wait / 60`` per
decision, so the penalty grows the longer an ambulance is held at red.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Default people per vehicle by SUMO vehicle class (placeholders; override in the config).
DEFAULT_OCCUPANCY = {"passenger": 1.0, "taxi": 1.0, "motorcycle": 1.0, "moped": 1.0, "bicycle": 1.0,
                     "bus": 30.0, "coach": 30.0, "tram": 60.0, "delivery": 1.0, "truck": 1.0,
                     "emergency": 2.0}


@dataclass
class RewardWeights:
    """Weights and thresholds of the combined reward.

    Attributes:
        wait: Weight on the change in accumulated waiting time.
        pressure: Weight on intersection pressure.
        switch: Penalty applied each time the green phase changes.
        fair: Weight of the fairness penalty.
        spill: Penalty per exit lane that is almost full (spill-back risk).
        person: Weight on the change in person-weighted waiting time.
        emergency: Weight of the penalty for stopped emergency vehicles.
        fair_cap: Waiting time in seconds above which the fairness penalty starts.
        spill_threshold: Exit-lane density (0-1) that counts as "almost full".
        occupancy: People per vehicle by SUMO vehicle class; classes not listed count as 1.
    """

    wait: float = 1.0
    pressure: float = 0.0
    switch: float = 0.0
    fair: float = 0.0
    spill: float = 0.0
    person: float = 0.0
    emergency: float = 0.0
    fair_cap: float = 120.0
    spill_threshold: float = 0.9
    occupancy: dict = field(default_factory=lambda: dict(DEFAULT_OCCUPANCY))

    def __post_init__(self):
        """Fill in default occupancies for classes the config does not list."""
        self.occupancy = {**DEFAULT_OCCUPANCY, **(self.occupancy or {})}


def max_wait(ts) -> float:
    """Return the longest current waiting time at a junction.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.

    Returns:
        float: Longest waiting time in seconds over all vehicles on the incoming lanes.
    """
    longest = 0.0
    for lane in ts.lanes:
        for veh in ts.sumo.lane.getLastStepVehicleIDs(lane):
            longest = max(longest, ts.sumo.vehicle.getWaitingTime(veh))
    return longest


def vehicle_class(ts, veh: str) -> str:
    """Return a vehicle's SUMO class, caching it per vehicle type.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        veh: Vehicle ID.

    Returns:
        str: SUMO vehicle class such as ``"passenger"``, ``"bus"`` or ``"emergency"``.
    """
    cache = ts.__dict__.setdefault("_sm_vclass", {})
    vtype = ts.sumo.vehicle.getTypeID(veh)
    if vtype not in cache:
        cache[vtype] = ts.sumo.vehicletype.getVehicleClass(vtype)
    return cache[vtype]


def occupancy(ts, veh: str, table: dict) -> float:
    """Return the number of people in a vehicle.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        veh: Vehicle ID.
        table: People per vehicle class (``RewardWeights.occupancy``).

    Returns:
        float: Persons modelled in SUMO if any, otherwise the class occupancy (1 if unknown).
    """
    persons = ts.sumo.vehicle.getPersonNumber(veh)
    return float(persons) if persons > 0 else float(table.get(vehicle_class(ts, veh), 1.0))


def person_waiting(ts, table: dict) -> float:
    """Total person-weighted accumulated waiting time on the incoming lanes.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        table: People per vehicle class.

    Returns:
        float: Sum of ``accumulated waiting time x people`` over all vehicles, in seconds / 100.
    """
    total = 0.0
    for lane in ts.lanes:
        for veh in ts.sumo.lane.getLastStepVehicleIDs(lane):
            total += ts.sumo.vehicle.getAccumulatedWaitingTime(veh) * occupancy(ts, veh, table)
    return total / 100.0


def emergency_penalty(ts) -> float:
    """Penalty for emergency vehicles standing still on the incoming lanes.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.

    Returns:
        float: Sum over stopped emergency vehicles of ``1 + waiting time / 60``; 0 if none.
    """
    penalty = 0.0
    for lane in ts.lanes:
        for veh in ts.sumo.lane.getLastStepVehicleIDs(lane):
            if vehicle_class(ts, veh) == "emergency" and ts.sumo.vehicle.getSpeed(veh) < 0.1:
                penalty += 1.0 + ts.sumo.vehicle.getWaitingTime(veh) / 60.0
    return penalty


def make_combined_reward(w: RewardWeights):
    """Build the combined reward function for the given weights.

    Args:
        w: The reward weights.

    Returns:
        Callable: ``reward_fn(ts) -> float``, the signature that sumo-rl expects.
        sumo-rl calls it once per agent after every decision step.
    """

    def reward_fn(ts) -> float:
        """Compute the reward of one traffic signal for the last decision step.

        Args:
            ts: A ``sumo_rl`` ``TrafficSignal`` object.

        Returns:
            float: The reward (higher is better).
        """
        # 1) Change in accumulated waiting time: positive when waiting went down.
        wait_now = sum(ts.get_accumulated_waiting_time_per_lane()) / 100.0
        last = getattr(ts, "_sm_last_wait", 0.0)
        ts._sm_last_wait = wait_now
        r = w.wait * (last - wait_now)

        # 2) Pressure. sumo-rl returns (out - in), so a big incoming queue gives a negative value.
        if w.pressure:
            r += w.pressure * ts.get_pressure() / 10.0

        # 3) Switch penalty: every switch costs yellow time, so do not flicker.
        if w.switch:
            last_phase = getattr(ts, "_sm_last_phase", ts.green_phase)
            if ts.green_phase != last_phase:
                r -= w.switch
            ts._sm_last_phase = ts.green_phase

        # 4) Fairness: nobody should wait longer than fair_cap seconds.
        if w.fair:
            r -= w.fair * max(0.0, max_wait(ts) - w.fair_cap) / 60.0

        # 5) Spill-back: do not push vehicles into exit lanes that are already full.
        if w.spill:
            full = sum(d >= w.spill_threshold for d in ts.get_out_lanes_density())
            r -= w.spill * full

        # 6) Person-weighted delay: a waiting bus counts as many people, not one vehicle.
        if w.person:
            person_now = person_waiting(ts, w.occupancy)
            last_person = getattr(ts, "_sm_last_person", 0.0)
            ts._sm_last_person = person_now
            r += w.person * (last_person - person_now)

        # 7) Emergency vehicles must not be held at red.
        if w.emergency:
            r -= w.emergency * emergency_penalty(ts)

        return float(r)

    return reward_fn
