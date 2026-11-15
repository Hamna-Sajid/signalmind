"""Registry of traffic scenarios.

A *scenario* is a road network file plus a route (traffic demand) file for SUMO.
The real-city scenarios come from the RESCO benchmark (Ault and Sharon, NeurIPS 2021)
and are shipped inside the ``sumo-rl`` package, so nothing is downloaded by hand.

Usage::

    from signalmind.scenarios import get_scenario, SCENARIOS
    sc = get_scenario("ingolstadt1")
    print(sc.net_file, sc.num_agents)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import signalmind  # noqa: F401  (sets SUMO_HOME before sumo_rl is imported)
import sumo_rl

#: Folder inside the sumo-rl package that holds all network files.
SUMO_RL_NETS = os.path.join(os.path.dirname(sumo_rl.__file__), "nets")
#: Folder with the RESCO real-city scenarios.
RESCO = os.path.join(SUMO_RL_NETS, "RESCO")


@dataclass(frozen=True)
class Scenario:
    """Everything needed to start one traffic scenario.

    Attributes:
        name: Short name used in configs and on the command line.
        net_file: Path of the SUMO network file (``.net.xml``).
        route_file: Path of the SUMO route/demand file (``.rou.xml``).
        begin_time: Simulation start time in seconds since midnight.
        num_seconds: Length of one episode in simulated seconds.
        num_agents: Number of traffic lights (= number of RL agents).
        description: Human-readable description.
    """

    name: str
    net_file: str
    route_file: str
    begin_time: int
    num_seconds: int
    num_agents: int
    description: str


def _resco(name: str, begin: int, end: int, agents: int, desc: str) -> Scenario:
    """Build a :class:`Scenario` for one RESCO folder.

    Args:
        name: RESCO folder name, e.g. ``"ingolstadt7"``.
        begin: Start time in seconds since midnight.
        end: End time in seconds since midnight.
        agents: Number of traffic lights in the network.
        desc: Human-readable description.

    Returns:
        Scenario: The scenario description.
    """
    folder = os.path.join(RESCO, name)
    return Scenario(
        name=name,
        net_file=os.path.join(folder, f"{name}.net.xml"),
        route_file=os.path.join(folder, f"{name}.rou.xml"),
        begin_time=begin,
        num_seconds=end - begin,
        num_agents=agents,
        description=desc,
    )


#: All scenarios known to the project. Start/end times follow ``sumo_rl.resco_envs``
#: (Ingolstadt: 16:00-17:00, Cologne: 07:00-08:00).
SCENARIOS: dict[str, Scenario] = {
    "toy": Scenario(
        name="toy",
        net_file=os.path.join(SUMO_RL_NETS, "single-intersection", "single-intersection.net.xml"),
        route_file=os.path.join(SUMO_RL_NETS, "single-intersection", "single-intersection.rou.xml"),
        begin_time=0,
        num_seconds=3600,
        num_agents=1,
        description="Synthetic single intersection (sumo-rl example), for debugging",
    ),
    "ingolstadt1": _resco("ingolstadt1", 57600, 61200, 1, "Ingolstadt, single intersection"),
    "ingolstadt7": _resco("ingolstadt7", 57600, 61200, 7, "Ingolstadt, arterial corridor"),
    "ingolstadt21": _resco("ingolstadt21", 57600, 61200, 21, "Ingolstadt, downtown region"),
    "cologne1": _resco("cologne1", 25200, 28800, 1, "Cologne, single intersection"),
    "cologne3": _resco("cologne3", 25200, 28800, 3, "Cologne, arterial corridor"),
    "cologne8": _resco("cologne8", 25200, 28800, 8, "Cologne, downtown region"),
}


def get_scenario(name: str) -> Scenario:
    """Look up a scenario by name and check that its files exist.

    Args:
        name: One of the keys of :data:`SCENARIOS`.

    Returns:
        Scenario: The matching scenario.

    Raises:
        KeyError: If the name is unknown.
        FileNotFoundError: If the network or route file is missing on disk.
    """
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario '{name}'. Options: {sorted(SCENARIOS)}")
    sc = SCENARIOS[name]
    for f in (sc.net_file, sc.route_file):
        if not os.path.exists(f):
            raise FileNotFoundError(f"Scenario file missing: {f}")
    return sc
