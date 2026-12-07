"""Route forecast: how many vehicles are about to arrive at a junction?

Three modes, matching experiment E3 of the proposal:

* ``"none"``    - zeros, the agent gets no forecast.
* ``"oracle"``  - uses every vehicle's true route from SUMO. This is perfect
  knowledge that a real system would not have; it gives the upper bound.
* ``"learned"`` - a turn-ratio model (``forecaster.py``) trained on observed
  turns, so no true routes are needed: what a real system with lane detectors
  upstream could do.

Both look one step upstream, at the edges entering the junction where one of
our incoming edges starts. The oracle counts the vehicles there whose route
continues onto our incoming edge. The learned forecast adds up, for each
vehicle there, the model's probability that it turns onto our incoming edge
(given its lane and the time of day): the *expected* number of arrivals. Both
are normalised the same way, so they can be swapped without changing anything
else.

Requires SUMO >= 1.17 (``edge.getFromJunction`` and ``junction.getIncomingEdges``).
"""

from __future__ import annotations

from typing import List

from .forecaster import TurnRatioModel

#: Assumed space taken by one vehicle (metres), used to normalise counts.
VEHICLE_SPACE_M = 7.5


def upstream_lanes(sumo, edge: str) -> List[str]:
    """Return the lanes of all edges that feed into ``edge``.

    Args:
        sumo: The TraCI/libsumo connection (``ts.sumo``).
        edge: ID of an edge that enters our junction.

    Returns:
        List[str]: Lane IDs one step upstream of ``edge``.
    """
    lanes: List[str] = []
    from_junction = sumo.edge.getFromJunction(edge)
    for up_edge in sumo.junction.getIncomingEdges(from_junction):
        if up_edge.startswith(":"):  # internal junction edges are not real roads
            continue
        lanes += [f"{up_edge}_{i}" for i in range(sumo.edge.getLaneNumber(up_edge))]
    return lanes


def oracle_forecast(ts) -> List[float]:
    """Forecast arrivals using the vehicles' true routes.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.

    Returns:
        List[float]: One value in [0, 1] per incoming lane of the junction:
        the number of vehicles about to enter that lane's edge, shared equally
        over the edge's lanes and divided by the lane's capacity.
    """
    sumo = ts.sumo
    lane_edge = {lane: sumo.lane.getEdgeID(lane) for lane in ts.lanes}
    counts = {edge: 0 for edge in set(lane_edge.values())}

    for edge in counts:
        for up_lane in upstream_lanes(sumo, edge):
            for veh in sumo.lane.getLastStepVehicleIDs(up_lane):
                route = sumo.vehicle.getRoute(veh)
                idx = sumo.vehicle.getRouteIndex(veh)
                if 0 <= idx < len(route) - 1 and route[idx + 1] == edge:
                    counts[edge] += 1

    return _normalise_counts(ts, lane_edge, counts)


def _normalise_counts(ts, lane_edge: dict, counts: dict) -> List[float]:
    """Turn arrival counts per incoming edge into one value per incoming lane.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        lane_edge: ``{incoming lane: its edge}``.
        counts: ``{incoming edge: (expected) number of arriving vehicles}``.

    Returns:
        List[float]: Count shared equally over the edge's lanes and divided by
        the lane's capacity, capped at 1.
    """
    values = []
    for lane in ts.lanes:
        edge = lane_edge[lane]
        n_lanes = max(1, ts.sumo.edge.getLaneNumber(edge))
        capacity = max(1.0, ts.lanes_length[lane] / VEHICLE_SPACE_M)
        values.append(min(1.0, counts[edge] / n_lanes / capacity))
    return values


def learned_forecast(ts, model: TurnRatioModel, cache: dict | None = None) -> List[float]:
    """Forecast arrivals with a turn-ratio model instead of the true routes.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        model: A fitted :class:`~signalmind.forecaster.TurnRatioModel`.
        cache: Optional dict kept between calls; stores the upstream lanes of
            each edge, which never change during a run.

    Returns:
        List[float]: One value in [0, 1] per incoming lane, scaled like
        :func:`oracle_forecast` but from expected instead of known counts.
    """
    sumo = ts.sumo
    cache = {} if cache is None else cache
    lane_edge = {lane: sumo.lane.getEdgeID(lane) for lane in ts.lanes}
    counts = {edge: 0.0 for edge in set(lane_edge.values())}
    now = sumo.simulation.getTime()

    probs = {}  # upstream lane -> {next edge: probability}, computed once per step
    for edge in counts:
        if edge not in cache:
            cache[edge] = upstream_lanes(sumo, edge)
        for up_lane in cache[edge]:
            n = sumo.lane.getLastStepVehicleNumber(up_lane)
            if not n:
                continue
            if up_lane not in probs:
                probs[up_lane] = model.distribution(up_lane, now)
            counts[edge] += n * probs[up_lane].get(edge, 0.0)
    return _normalise_counts(ts, lane_edge, counts)


def forecast(ts, mode: str, model: TurnRatioModel | None = None, cache: dict | None = None) -> List[float]:
    """Return the route forecast for one junction.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        mode: ``"none"``, ``"oracle"`` or ``"learned"``.
        model: The turn-ratio model, needed for ``"learned"``.
        cache: Optional per-junction cache for ``"learned"`` (see :func:`learned_forecast`).

    Returns:
        List[float]: One value in [0, 1] per incoming lane.

    Raises:
        ValueError: For an unknown mode, or ``"learned"`` without a model.
    """
    if mode == "none":
        return [0.0] * len(ts.lanes)
    if mode == "oracle":
        return oracle_forecast(ts)
    if mode == "learned":
        if model is None:
            raise ValueError("The learned forecast needs a model (observation.forecast_model).")
        return learned_forecast(ts, model, cache)
    raise ValueError(f"Unknown forecast mode: {mode}")
