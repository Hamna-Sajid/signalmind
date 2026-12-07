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
neighbours (optional)       2 per neighbour         neighbour's phase and queue
==========================  ======================  ================================

The first four parts are sumo-rl's default observation; the rest are ours.
Sensor dropout (stress pack, experiment E7) sets the density and queue of
randomly chosen lanes to zero, as if a camera had failed.

Exit lanes are always listed in sorted order. sumo-rl builds its exit-lane list
from a Python ``set``, whose order changes from one Python process to the next,
so without sorting a model trained in one process would see the exit-lane
values shuffled when it is evaluated in another.

**Neighbour information** (``observation.neighbours: true``, experiment E5): two
junctions are neighbours when traffic leaving one reaches the other within
``neighbour_distance`` metres of road without passing another traffic light. For
each neighbour, in sorted order, the state gets its current green phase scaled
to [0, 1] (``phase / (number of phases - 1)``) and its mean incoming-lane queue.
This lets agents coordinate, for example hold a green for a platoon that a
neighbour has just released.
"""

from __future__ import annotations

import os

import numpy as np
from gymnasium import spaces
from sumo_rl.environment.observations import ObservationFunction

from .forecast import forecast
from .forecaster import TurnRatioModel

#: Cache of neighbour maps, keyed by the network's traffic-light IDs and the distance.
_NEIGHBOUR_CACHE: dict[tuple, dict[str, list[str]]] = {}


def neighbour_map(sumo, max_dist: float = 500.0) -> dict[str, list[str]]:
    """Find, for every traffic light, the traffic lights directly up- or downstream of it.

    Starting from a junction's exit lanes, the road is followed lane by lane
    (through ``lane.getLinks``) until another junction's incoming lane is
    reached, or ``max_dist`` metres have been covered. The relation is then made
    symmetric, so upstream junctions count as neighbours too.

    Args:
        sumo: The TraCI/libsumo connection.
        max_dist: Longest road distance in metres between two neighbours.

    Returns:
        dict: ``{traffic_light_id: sorted list of neighbour IDs}``.
    """
    tls_ids = sorted(sumo.trafficlight.getIDList())
    key = (tuple(tls_ids), float(max_dist))
    if key in _NEIGHBOUR_CACHE:
        return _NEIGHBOUR_CACHE[key]

    incoming = {t: set(sumo.trafficlight.getControlledLanes(t)) for t in tls_ids}
    owner = {lane: t for t, lanes in incoming.items() for lane in lanes}
    links: dict[str, list[str]] = {}

    def successors(lane: str) -> list[str]:
        """Return the lanes that traffic on ``lane`` can drive onto next."""
        if lane not in links:
            links[lane] = [link[0] for link in sumo.lane.getLinks(lane)]
        return links[lane]

    found = {t: set() for t in tls_ids}
    for t in tls_ids:
        starts = {link[0][1] for link in sumo.trafficlight.getControlledLinks(t) if link}
        frontier = [(lane, 0.0) for lane in starts]
        seen = set(starts)
        while frontier:
            lane, dist = frontier.pop()
            other = owner.get(lane)
            if other is not None and other != t:
                found[t].add(other)  # reached the next traffic light: stop here
                continue
            dist += sumo.lane.getLength(lane)
            if dist > max_dist:
                continue
            for nxt in successors(lane):
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append((nxt, dist))
    for t in tls_ids:  # make it symmetric: upstream junctions are neighbours too
        for other in list(found[t]):
            found[other].add(t)
    result = {t: sorted(found[t]) for t in tls_ids}
    _NEIGHBOUR_CACHE[key] = result
    return result


def make_observation_class(forecast_mode: str = "none", dropout: float = 0.0, seed: int | None = None,
                           neighbours: bool = False, neighbour_distance: float = 500.0,
                           forecast_model: str | None = None):
    """Create an observation class with the chosen forecast mode, sensor dropout and neighbour option.

    sumo-rl wants a *class* (it creates one object per traffic signal), so this
    function builds the class with the settings baked in.

    Args:
        forecast_mode: ``"none"``, ``"oracle"`` or ``"learned"`` (see ``forecast.py``).
        dropout: Probability (0-1) that a lane's sensor reading is lost at each step.
        seed: Seed for the dropout random numbers, for repeatable experiments.
        neighbours: Append each neighbouring junction's phase and queue.
        neighbour_distance: Longest road distance in metres between two neighbours.
        forecast_model: JSON file of the turn-ratio model, for the ``"learned"`` forecast
            (written by ``scripts/train_forecaster.py``).

    Returns:
        type: A subclass of ``sumo_rl`` ``ObservationFunction``.

    Raises:
        FileNotFoundError: If the learned forecast is chosen and the model file is missing.
    """
    rng = np.random.default_rng(seed)
    model = None
    if forecast_mode == "learned":
        if not forecast_model or not os.path.exists(forecast_model):
            raise FileNotFoundError(
                f"Forecast model {forecast_model!r} not found. Run scripts/collect_turn_data.py and "
                "scripts/train_forecaster.py for this scenario first.")
        model = TurnRatioModel.load(forecast_model)

    class ExtendedObservation(ObservationFunction):
        """sumo-rl default observation plus exit density, time in phase, route forecast and neighbours."""

        def __init__(self, ts):
            """Remember the junction, its sorted exit lanes and (optionally) its neighbours.

            Args:
                ts: The ``sumo_rl`` ``TrafficSignal`` this observation belongs to.
            """
            super().__init__(ts)
            self.forecast_cache: dict = {}
            self.neighbours = neighbour_map(ts.sumo, neighbour_distance).get(ts.id, []) if neighbours else []

        def _exit_density(self) -> list[float]:
            """Density of each exit lane, in sorted lane order (see module docstring).

            Returns:
                list: One value in [0, 1] per exit lane.
            """
            ts = self.ts
            return [
                min(1.0, ts.sumo.lane.getLastStepVehicleNumber(lane)
                    / (ts.lanes_length[lane] / (ts.MIN_GAP + ts.sumo.lane.getLastStepLength(lane))))
                for lane in sorted(ts.out_lanes)
            ]

        def _neighbour_features(self) -> list[float]:
            """Phase (scaled to [0, 1]) and mean queue of every neighbouring junction.

            Returns:
                list: Two values per neighbour.
            """
            values = []
            for nb_id in self.neighbours:
                nb = self.ts.env.traffic_signals.get(nb_id)
                if nb is None:  # not built yet (only possible during set-up)
                    values += [0.0, 0.0]
                    continue
                queue = nb.get_lanes_queue()
                values += [nb.green_phase / max(1, nb.num_green_phases - 1),
                           float(np.mean(queue)) if queue else 0.0]
            return values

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
            out_density = self._exit_density()
            t_in_phase = [min(1.0, ts.time_since_last_phase_change / max(1, ts.max_green))]
            fc = forecast(ts, forecast_mode, model, self.forecast_cache)

            if dropout > 0:  # a failed sensor reports zero
                mask = (rng.random(len(ts.lanes)) >= dropout).astype(float)
                density = list(np.array(density) * mask)
                queue = list(np.array(queue) * mask)

            obs = phase + can_switch + density + queue + out_density + t_in_phase + fc + self._neighbour_features()
            return np.clip(np.array(obs, dtype=np.float32), 0.0, 1.0)

        def observation_space(self) -> spaces.Box:
            """Describe the shape and range of the observation.

            Returns:
                spaces.Box: Box of zeros to ones with the observation's length.
            """
            ts = self.ts
            n = ts.num_green_phases + 1 + 2 * len(ts.lanes) + len(ts.out_lanes) + 1 + len(ts.lanes)
            n += 2 * len(self.neighbours)
            return spaces.Box(low=np.zeros(n, dtype=np.float32), high=np.ones(n, dtype=np.float32))

    return ExtendedObservation
