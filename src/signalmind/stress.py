"""Mixed-traffic stress pack: conditions that make the real-city scenarios harder.

The proposal's environment contribution. Every condition is switched on in the
``stress`` section of a config; with the defaults nothing changes::

    stress:
      demand_scale: 1.0          # E6: 0.5 off-peak, 1.0 normal, 1.5 peak, 2.0 oversaturated
      motorcycle_share: 0.0      # share of passenger cars turned into motorcycles
      rickshaw_share: 0.0        # share of passenger cars turned into auto-rickshaws
      sublane: true              # lane-free driving for two-wheelers (SUMO sublane model)
      violator_share: 0.0        # share of passenger cars that run early red lights
      violator_red_time: 3       # how many seconds into red a violator still drives on
      blockages_per_hour: 0      # vehicles that stop in a lane (a bus stop, a breakdown)
      blockage_duration: 60      # seconds each blockage lasts
      emergency_per_hour: 0      # E9: ambulances / fire trucks inserted into the traffic
      seed: null                 # seed of the events (default: the SUMO seed)

Sensor dropout (also part of E7) is an observation setting:
``observation.sensor_dropout``.

How each condition is made:

* **Demand**: SUMO's ``--scale`` option multiplies every flow and trip.
* **Vehicle types**: written once to an additional file
  (``results/_stress/vtypes.xml``) and loaded with ``-a``. Motorcycles and
  rickshaws are short and narrow; with ``sublane`` on, SUMO's sublane model
  (``--lateral-resolution 0.8``) lets them share lanes and filter past cars,
  the "little lane discipline" of mixed traffic.
* **Mixed fleet and violators**: when a passenger car departs it is given the
  motorcycle, rickshaw or violator type with the chosen probabilities. A
  violator's junction model setting ``jmDriveAfterRedTime`` makes it drive
  through a red light that started less than ``violator_red_time`` seconds ago.
* **Blockages**: at random moments (a Poisson process) a car on a signal's
  incoming lane, away from the stop line, is stopped for ``blockage_duration``
  seconds; vehicles behind it must change lanes or wait.
* **Emergency vehicles**: at random moments an emergency vehicle is inserted on
  the route of a car that has just departed. It has a blue-light device, so
  other vehicles make way and it may pass red lights slowly, like in reality.
  Its travel time is reported by ``evaluate.py`` (``emergency_travel_time``).

Events are seeded with the SUMO seed, and every kind of event has its own random
stream, so a controller comparison sees the same events on the same seed: the
moments of blockages and emergency calls are drawn once per simulated second,
whatever the traffic does, and whether a car is converted depends only on its
ID. (Which car gets blocked, and which route an emergency vehicle takes, still
depend on the traffic at that moment.) The pack is
applied by wrapping two methods of one ``SumoEnvironment`` object (the same
technique as ``wrappers.py``), so it works for the single-agent, dictionary and
PettingZoo environments and for every controller, including fixed time.
"""

from __future__ import annotations

import os
import types
import zlib
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

#: Folder for the generated vehicle-type file (relative: sumo-rl splits its extra options on spaces).
STRESS_DIR = os.path.join("results", "_stress")
#: Type IDs created by the stress pack.
MOTORCYCLE, RICKSHAW, VIOLATOR, EMERGENCY = "sm_motorcycle", "sm_rickshaw", "sm_violator", "sm_emergency"
#: Lateral resolution (m) of the sublane model.
LATERAL_RESOLUTION = 0.8


@dataclass
class StressConfig:
    """Settings of the stress pack (see module docstring for their meaning)."""

    demand_scale: float = 1.0
    motorcycle_share: float = 0.0
    rickshaw_share: float = 0.0
    sublane: bool = True
    violator_share: float = 0.0
    violator_red_time: float = 3.0
    blockages_per_hour: float = 0.0
    blockage_duration: float = 60.0
    emergency_per_hour: float = 0.0
    seed: int | None = None

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "StressConfig":
        """Read the ``stress`` section of a project config.

        Args:
            cfg: Project config dictionary.

        Returns:
            StressConfig: The settings (all defaults if the section is missing).

        Raises:
            ValueError: For unknown keys or shares that add up to more than 1.
        """
        section = dict(cfg.get("stress") or {})
        known = {f.name for f in fields(cls)}
        unknown = set(section) - known
        if unknown:
            raise ValueError(f"Unknown stress settings: {sorted(unknown)}")
        sc = cls(**section)
        if sc.motorcycle_share + sc.rickshaw_share + sc.violator_share > 1.0:
            raise ValueError("motorcycle_share + rickshaw_share + violator_share must be at most 1.")
        return sc

    @property
    def two_wheelers(self) -> bool:
        """Whether any cars are turned into motorcycles or rickshaws."""
        return self.motorcycle_share > 0 or self.rickshaw_share > 0

    @property
    def needs_events(self) -> bool:
        """Whether anything has to happen while the simulation runs."""
        return (self.two_wheelers or self.violator_share > 0 or self.blockages_per_hour > 0
                or self.emergency_per_hour > 0)

    @property
    def active(self) -> bool:
        """Whether the stress pack changes anything at all."""
        return self.needs_events or self.demand_scale != 1.0


def vtypes_xml(sc: StressConfig) -> str:
    """Build the additional file that defines the stress-pack vehicle types.

    Args:
        sc: Stress settings (the violators' red-light time goes into the file).

    Returns:
        str: The XML text.
    """
    lat = ' latAlignment="arbitrary" lcSublane="2"'
    return f"""<additional>
    <vType id="{MOTORCYCLE}" vClass="motorcycle" length="2.2" width="0.8" minGap="1.0" accel="3.5" decel="6.0"
           maxSpeed="20" speedDev="0.15" color="255,200,0" guiShape="motorcycle" minGapLat="0.3"{lat}/>
    <vType id="{RICKSHAW}" vClass="passenger" length="2.7" width="1.3" minGap="1.0" accel="1.5" decel="4.0"
           maxSpeed="12" speedDev="0.15" color="0,170,0" guiShape="passenger/hatchback" minGapLat="0.3"{lat}/>
    <vType id="{VIOLATOR}" vClass="passenger" color="255,0,255" jmDriveAfterRedTime="{sc.violator_red_time}"
           jmDriveRedSpeed="13.9"/>
    <vType id="{EMERGENCY}" vClass="emergency" length="6.5" speedFactor="1.3" color="0,0,255" guiShape="emergency">
        <param key="has.bluelight.device" value="true"/>
    </vType>
</additional>
"""


def write_vtypes(sc: StressConfig) -> str:
    """Write the vehicle-type file (once per content) and return its relative path.

    The file name contains the violators' red-light time, and the file is written
    to a temporary name and then moved, so parallel runs never read half a file.

    Args:
        sc: Stress settings.

    Returns:
        str: Path relative to the repository root.
    """
    os.makedirs(STRESS_DIR, exist_ok=True)
    path = os.path.join(STRESS_DIR, f"vtypes_red{sc.violator_red_time:g}.xml").replace(os.sep, "/")
    text = vtypes_xml(sc)
    if not os.path.exists(path) or open(path).read() != text:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    return path


def sumo_args(sc: StressConfig) -> str:
    """Extra SUMO command-line options for the stress settings.

    Args:
        sc: Stress settings.

    Returns:
        str: Options for sumo-rl's ``additional_sumo_cmd`` (empty if nothing is on).
    """
    args = []
    if sc.demand_scale != 1.0:
        args += ["--scale", f"{sc.demand_scale:g}"]
    if sc.needs_events:
        args += ["-a", write_vtypes(sc)]
    if sc.two_wheelers and sc.sublane:
        args += ["--lateral-resolution", str(LATERAL_RESOLUTION)]
    return " ".join(args)


def merge_sumo_cmd(*parts: str | None) -> str | None:
    """Join several ``additional_sumo_cmd`` strings.

    Args:
        *parts: Option strings, any of which may be empty or ``None``.

    Returns:
        str: The joined options, or ``None`` if there are none.
    """
    joined = " ".join(p for p in parts if p)
    return joined or None


class StressEvents:
    """Random events of one simulation run (mixed fleet, blockages, emergency vehicles).

    Attributes:
        sc: Stress settings.
        stats: Counters of what happened in the current run: ``motorcycles``,
            ``rickshaws``, ``violators``, ``blockages`` and ``emergency``.
    """

    def __init__(self, sc: StressConfig, lanes: list[str], seed: int | None):
        """Prepare the events.

        Args:
            sc: Stress settings.
            lanes: Incoming lanes of the controlled junctions (where blockages happen).
            seed: Seed of the event random numbers.
        """
        self.sc = sc
        self.lanes = sorted(set(lanes))
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        """Start a new run: reseed the random numbers and clear the counters."""
        root = np.random.SeedSequence(self.seed)
        self.base_seed = int(root.generate_state(1)[0])  # also fixed when seed is None
        self.rng_emergency, self.rng_block, self.rng_pick = (np.random.default_rng(s) for s in root.spawn(3))
        self.blocked: dict[str, float] = {}  # vehicle -> time to release it
        self.pending_emergency = 0
        self.stats = {"motorcycles": 0, "rickshaws": 0, "violators": 0, "blockages": 0, "emergency": 0}

    def _convert(self, sumo, veh: str) -> None:
        """Maybe give a departing passenger car a stress-pack type.

        Args:
            sumo: TraCI connection.
            veh: Vehicle ID.
        """
        sc = self.sc
        u = np.random.default_rng([self.base_seed, zlib.crc32(veh.encode())]).random()  # same car, same draw
        for share, vtype, key in ((sc.motorcycle_share, MOTORCYCLE, "motorcycles"),
                                  (sc.rickshaw_share, RICKSHAW, "rickshaws"),
                                  (sc.violator_share, VIOLATOR, "violators")):
            if u < share:
                sumo.vehicle.setType(veh, vtype)
                self.stats[key] += 1
                return
            u -= share

    def _start_blockage(self, sumo, now: float) -> None:
        """Stop one random car on a random incoming lane, away from the stop line.

        Args:
            sumo: TraCI connection.
            now: Current simulation time.
        """
        for lane in self.rng_pick.permutation(self.lanes):  # first lane with a suitable car
            length = sumo.lane.getLength(lane)
            cars = [v for v in sumo.lane.getLastStepVehicleIDs(lane)
                    if v not in self.blocked and sumo.vehicle.getTypeID(v) != EMERGENCY
                    and sumo.vehicle.getLanePosition(v) < length - 30.0]
            if cars:
                veh = cars[int(self.rng_pick.integers(len(cars)))]
                sumo.vehicle.setSpeed(veh, 0.0)
                sumo.vehicle.setColor(veh, (255, 120, 0, 255))
                self.blocked[veh] = now + self.sc.blockage_duration
                self.stats["blockages"] += 1
                return

    def _release_blockages(self, sumo, now: float) -> None:
        """Let blocked cars drive on once their time is up.

        Args:
            sumo: TraCI connection.
            now: Current simulation time.
        """
        for veh, until in list(self.blocked.items()):
            if now >= until:
                try:
                    sumo.vehicle.setSpeed(veh, -1)  # back to normal driving
                except Exception:  # noqa: BLE001  (it left the network, e.g. teleported)
                    pass
                del self.blocked[veh]

    def _insert_emergency(self, sumo, route: list[str]) -> None:
        """Insert one emergency vehicle on a copy of ``route``.

        Args:
            sumo: TraCI connection.
            route: Edge IDs of the route to drive.
        """
        k = self.stats["emergency"]
        rid, vid = f"sm_ev_route_{k}", f"sm_ev_{k}"
        sumo.route.add(rid, route)
        sumo.vehicle.add(vid, rid, typeID=EMERGENCY, departLane="best", departSpeed="max")
        self.stats["emergency"] += 1

    def step(self, sumo) -> None:
        """Apply the events of the simulation second that has just been run.

        Args:
            sumo: TraCI connection.
        """
        sc = self.sc
        now = sumo.simulation.getTime()
        if sc.emergency_per_hour > 0 and self.rng_emergency.random() < sc.emergency_per_hour / 3600.0:
            self.pending_emergency += 1
        for veh in sumo.simulation.getDepartedIDList():
            if veh.startswith("sm_ev_") or sumo.vehicle.getVehicleClass(veh) != "passenger":
                continue
            if self.pending_emergency:  # use the route of a car that has just appeared
                self._insert_emergency(sumo, list(sumo.vehicle.getRoute(veh)))
                self.pending_emergency -= 1
            self._convert(sumo, veh)
        if self.blocked:
            self._release_blockages(sumo, now)
        if sc.blockages_per_hour > 0 and self.rng_block.random() < sc.blockages_per_hour / 3600.0:
            self._start_blockage(sumo, now)


def apply_stress(sumo_env, cfg: dict[str, Any]):
    """Run the stress-pack events in one ``SumoEnvironment``.

    The SUMO options (demand, vehicle types, sublane model) are added by
    :func:`sumo_args` when the environment is built; this function adds the
    events that happen while it runs. Applying it twice is harmless.

    Args:
        sumo_env: A ``sumo_rl.SumoEnvironment`` (for PettingZoo: ``par_env.unwrapped.env``).
        cfg: Project config dictionary.

    Returns:
        SumoEnvironment: The same object, with ``stress_events`` set when events are on.
    """
    sc = StressConfig.from_cfg(cfg)
    if not sc.needs_events or getattr(sumo_env, "stress_events", None) is not None:
        return sumo_env
    lanes = [lane for ts in sumo_env.traffic_signals.values() for lane in ts.lanes]
    seed = sc.seed if sc.seed is not None else (
        sumo_env.sumo_seed if isinstance(sumo_env.sumo_seed, int) else None)
    events = StressEvents(sc, lanes, seed)
    start, sumo_step = sumo_env._start_simulation, sumo_env._sumo_step

    def _start_simulation(self):
        """Start SUMO as usual, then restart the event generator for the new run."""
        start()
        events.reset()

    def _sumo_step(self):
        """Advance SUMO by one second, then apply that second's events."""
        sumo_step()
        events.step(self.sumo)

    sumo_env._start_simulation = types.MethodType(_start_simulation, sumo_env)
    sumo_env._sumo_step = types.MethodType(_sumo_step, sumo_env)
    sumo_env.stress_events = events
    return sumo_env
