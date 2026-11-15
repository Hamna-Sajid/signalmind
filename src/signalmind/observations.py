"""Observation functions (the *state*: what each agent sees).

The extended observation is one flat vector with every value in [0, 1]:

==========================  ======================  ================================
Part                        Length                  Meaning
==========================  ======================  ================================
phase one-hot               number of green phases  which phase is green now
can-switch flag             1                       1 once minimum green has passed
incoming lane density       number of in-lanes      how full each approach lane is
incoming lane queue         number of in-lanes      share of stopped vehicles
exit lane density           number of out-lanes     spill-back warning
time in phase               1                       seconds in phase / max_green
route forecast              number of in-lanes      vehicles about to arrive
==========================  ======================  ================================

The first four parts are sumo-rl's default observation; the last three are ours.
Sensor dropout (stress pack, experiment E7) sets the density and queue of
randomly chosen lanes to zero, as if a camera had failed.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from sumo_rl.environment.observations import ObservationFunction

from .forecast import forecast


def make_observation_class(forecast_mode: str = "none", dropout: float = 0.0, seed: int | None = None):
    """Create an observation class with the chosen forecast mode and sensor dropout.

    sumo-rl wants a *class* (it creates one object per traffic signal), so this
    function builds the class with the settings baked in.

    Args:
        forecast_mode: ``"none"``, ``"oracle"`` or ``"learned"`` (see ``forecast.py``).
        dropout: Probability (0-1) that a lane's sensor reading is lost at each step.
        seed: Seed for the dropout random numbers, for repeatable experiments.

    Returns:
        type: A subclass of ``sumo_rl`` ``ObservationFunction``.
    """
    rng = np.random.default_rng(seed)

    class ExtendedObservation(ObservationFunction):
        """sumo-rl default observation plus exit density, time in phase and route forecast."""

        def __call__(self) -> np.ndarray:
            """Build the observation vector for this traffic signal.

            Returns:
                np.ndarray: ``float32`` vector with all values in [0, 1].
            """
            ts = self.ts
            phase = [1.0 if ts.green_phase == i else 0.0 for i in range(ts.num_green_phases)]
            can_switch = [0.0 if ts.time_since_last_phase_change < ts.min_green + ts.yellow_time else 1.0]
            density = ts.get_lanes_density()
            queue = ts.get_lanes_queue()
            out_density = ts.get_out_lanes_density()
            t_in_phase = [min(1.0, ts.time_since_last_phase_change / max(1, ts.max_green))]
            fc = forecast(ts, forecast_mode)

            if dropout > 0:  # a failed sensor reports zero
                mask = (rng.random(len(ts.lanes)) >= dropout).astype(float)
                density = list(np.array(density) * mask)
                queue = list(np.array(queue) * mask)

            obs = phase + can_switch + density + queue + out_density + t_in_phase + fc
            return np.array(obs, dtype=np.float32)

        def observation_space(self) -> spaces.Box:
            """Describe the shape and range of the observation.

            Returns:
                spaces.Box: Box of zeros to ones with the observation's length.
            """
            ts = self.ts
            n = ts.num_green_phases + 1 + 2 * len(ts.lanes) + len(ts.out_lanes) + 1 + len(ts.lanes)
            return spaces.Box(low=np.zeros(n, dtype=np.float32), high=np.ones(n, dtype=np.float32))

    return ExtendedObservation
