"""Reward functions (how an agent is scored after each decision).

The combined reward follows the project proposal::

    r = + w.wait     * (decrease in total waiting time)
        + w.pressure * (vehicles on exit lanes - vehicles on incoming lanes) / 10
        - w.switch   * 1 if the phase was switched
        - w.fair     * max(0, longest wait - fair_cap) / 60
        - w.spill    * number of exit lanes that are almost full

Setting a weight to 0 switches that term off. This is how the reward
ablation experiment (E4) is run: train once per weight setting and compare.

Not implemented yet (see docs/ROADMAP.md): person-weighted delay (buses count
more than cars) and the emergency-vehicle delay term.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardWeights:
    """Weights and thresholds of the combined reward.

    Attributes:
        wait: Weight on the change in accumulated waiting time.
        pressure: Weight on intersection pressure.
        switch: Penalty applied each time the green phase changes.
        fair: Weight of the fairness penalty.
        spill: Penalty per exit lane that is almost full (spill-back risk).
        fair_cap: Waiting time in seconds above which the fairness penalty starts.
        spill_threshold: Exit-lane density (0-1) that counts as "almost full".
    """

    wait: float = 1.0
    pressure: float = 0.0
    switch: float = 0.0
    fair: float = 0.0
    spill: float = 0.0
    fair_cap: float = 120.0
    spill_threshold: float = 0.9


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

        return float(r)

    return reward_fn
