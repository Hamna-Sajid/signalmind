"""Route forecast: how many vehicles are about to arrive at a junction?

Three modes, matching experiment E3 of the proposal:

* ``"none"``    - zeros, the agent gets no forecast.
* ``"oracle"``  - uses every vehicle's true route from SUMO. This is perfect
  knowledge that a real system would not have; it gives the upper bound.
* ``"learned"`` - a model that predicts turns without seeing true routes.
  NOT implemented yet: this is Member 3's task (see docs/ROADMAP.md).

The oracle looks one step upstream: it counts vehicles that are on an edge
entering the junction where one of our incoming edges starts, and whose route
continues onto that incoming edge.

Requires SUMO >= 1.17 (``edge.getFromJunction`` and ``junction.getIncomingEdges``).
"""

from __future__ import annotations

from typing import List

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

    values = []
    for lane in ts.lanes:
        edge = lane_edge[lane]
        n_lanes = max(1, sumo.edge.getLaneNumber(edge))
        capacity = max(1.0, ts.lanes_length[lane] / VEHICLE_SPACE_M)
        values.append(min(1.0, counts[edge] / n_lanes / capacity))
    return values


def forecast(ts, mode: str) -> List[float]:
    """Return the route forecast for one junction.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.
        mode: ``"none"``, ``"oracle"`` or ``"learned"``.

    Returns:
        List[float]: One value in [0, 1] per incoming lane.

    Raises:
        NotImplementedError: For ``"learned"`` (Member 3's task).
        ValueError: For an unknown mode.
    """
    if mode == "none":
        return [0.0] * len(ts.lanes)
    if mode == "oracle":
        return oracle_forecast(ts)
    if mode == "learned":
        raise NotImplementedError("Learned forecast is not implemented yet (see docs/ROADMAP.md).")
    raise ValueError(f"Unknown forecast mode: {mode}")
