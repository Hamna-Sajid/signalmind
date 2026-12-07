"""Safety rules added on top of sumo-rl: enforcing the maximum green time.

sumo-rl already enforces a *minimum* green (a phase cannot be switched before
``min_green`` seconds) but not a *maximum* green. Without it, a controller can
keep one approach green forever and starve the others: this is exactly what the
Ingolstadt policies did on Cologne in experiment E8. The proposal promises a
maximum green, so it is added here.

How it works: every time actions are applied, any junction whose current green
has lasted at least ``max_green`` seconds and that is asked to *keep* that phase
is switched to the next green phase in the cycle instead
(``(current + 1) % number_of_green_phases``). sumo-rl then shows the yellow
phase as usual. Decisions happen every ``delta_time`` seconds, so the green can
last up to ``max_green + delta_time - 1`` seconds before the switch starts.

The rule is applied by replacing the ``_apply_actions`` method of one
``SumoEnvironment`` object. That single method is used by the single-agent, the
dictionary and the PettingZoo environments, so one function covers all three.
It is switched on with ``signal.enforce_max_green: true`` in the config.
"""

from __future__ import annotations

import types


def green_time(ts) -> float:
    """Return how long the current green phase has been shown.

    sumo-rl resets ``time_since_last_phase_change`` when a switch starts, so the
    yellow time is part of it; it is subtracted here.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.

    Returns:
        float: Seconds of green so far (0 while yellow is showing).
    """
    if ts.is_yellow:
        return 0.0
    return max(0.0, ts.time_since_last_phase_change - ts.yellow_time)


def max_green_action(ts, action: int) -> int:
    """Replace an action that would extend a green beyond ``max_green``.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        action: The requested green phase.

    Returns:
        int: ``action``, or the next green phase if the current one has run out.
    """
    action = int(action)
    if action == ts.green_phase and green_time(ts) >= ts.max_green and ts.num_green_phases > 1:
        return (ts.green_phase + 1) % ts.num_green_phases
    return action


def enforce_max_green(sumo_env):
    """Make one ``SumoEnvironment`` enforce the maximum green time.

    Args:
        sumo_env: A ``sumo_rl.SumoEnvironment``. For a PettingZoo environment pass
            ``par_env.unwrapped.env``.

    Returns:
        SumoEnvironment: The same object, for chaining. Applying it twice is harmless.
    """
    if getattr(sumo_env, "_sm_max_green", False):
        return sumo_env
    original = sumo_env._apply_actions

    def _apply_actions(self, actions):
        """Apply actions after replacing any that would exceed the maximum green.

        Args:
            actions: An int (single-agent) or ``{traffic_light_id: phase}``.
        """
        if self.fixed_ts:
            return original(actions)
        if self.single_agent:
            ts = self.traffic_signals[self.ts_ids[0]]
            return original(max_green_action(ts, actions))
        return original({ts_id: max_green_action(self.traffic_signals[ts_id], a) for ts_id, a in actions.items()})

    sumo_env._apply_actions = types.MethodType(_apply_actions, sumo_env)
    sumo_env._sm_max_green = True
    return sumo_env
