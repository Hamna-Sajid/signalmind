"""Collect turning data for the route forecaster (experiment E3).

Runs SUMO on a scenario and records, for every vehicle that leaves a road
(edge) and drives onto the next one:

=============  ===========================================================
Column         Meaning
=============  ===========================================================
scenario       scenario name
seed           SUMO seed of the run
vehicle        vehicle ID
vtype          vehicle type ID (e.g. ``bus``, ``pkw``)
vclass         SUMO vehicle class (e.g. ``bus``, ``passenger``)
time           simulation time in seconds since midnight when the edge was left
from_edge      the edge the vehicle came from
from_lane      the last lane it used on that edge (lanes often decide the turn)
next_edge      the edge it went to next (what the forecaster has to predict)
=============  ===========================================================

The signals run their normal fixed-time plans: turning choices come from the
vehicles' routes, not from the controller, so the controller does not matter
here. Vehicles are tracked every simulated second through TraCI subscriptions,
which is fast enough for a whole simulated hour in about a minute.

Examples::

    python scripts/collect_turn_data.py --scenarios ingolstadt1 --seeds 0 1 2 3 4
    python scripts/collect_turn_data.py --scenarios ingolstadt7 cologne8 --seeds 0 1 2 --minutes 30

Output: ``results/turn_data/<scenario>_seed<k>.csv`` (one file per run).
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

FIELDS = ["scenario", "seed", "vehicle", "vtype", "vclass", "time", "from_edge", "from_lane", "next_edge"]


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Log which edge every vehicle takes next, for the forecaster.")
    p.add_argument("--scenarios", nargs="+", default=["ingolstadt1"], help="scenario names")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="SUMO seeds (one run each)")
    p.add_argument("--minutes", type=float, default=None, help="shorten the run (default: whole scenario)")
    p.add_argument("--out-dir", default="results/turn_data", help="output folder")
    return p.parse_args()


def collect(scenario: str, seed: int, minutes: float | None = None) -> list[dict]:
    """Run one simulation and return one row per edge-to-edge move.

    Args:
        scenario: Scenario name from ``signalmind.scenarios``.
        seed: SUMO random seed.
        minutes: Simulated minutes to run (``None`` = the scenario's full length).

    Returns:
        list: Rows with the columns in :data:`FIELDS`.
    """
    from signalmind.scenarios import get_scenario  # sets SUMO_HOME before the SUMO tools are imported

    import sumolib
    import traci
    import traci.constants as tc

    sc = get_scenario(scenario)
    end = sc.begin_time + (int(minutes * 60) if minutes else sc.num_seconds)
    label = f"collect_{scenario}_{seed}_{os.getpid()}"
    traci.start([sumolib.checkBinary("sumo"), "-n", sc.net_file, "-r", sc.route_file,
                 "-b", str(sc.begin_time), "-e", str(end), "--seed", str(seed),
                 "--no-warnings", "--no-step-log", "--time-to-teleport", "300"], label=label)
    conn = traci.getConnection(label)
    vtype, vclass_of_type, last = {}, {}, {}  # vehicle -> (edge, lane) on the last normal edge
    rows = []
    try:
        while conn.simulation.getTime() < end and conn.simulation.getMinExpectedNumber() > 0:
            conn.simulationStep()
            now = conn.simulation.getTime()
            for veh in conn.simulation.getDepartedIDList():
                conn.vehicle.subscribe(veh, [tc.VAR_ROAD_ID, tc.VAR_LANE_ID])
                t = conn.vehicle.getTypeID(veh)
                vtype[veh] = t
                if t not in vclass_of_type:
                    vclass_of_type[t] = conn.vehicletype.getVehicleClass(t)
            for veh, values in conn.vehicle.getAllSubscriptionResults().items():
                edge, lane = values[tc.VAR_ROAD_ID], values[tc.VAR_LANE_ID]
                if not edge or edge.startswith(":"):  # inside a junction: wait until the next real edge
                    continue
                prev = last.get(veh)
                if prev and prev[0] != edge:
                    rows.append({"scenario": scenario, "seed": seed, "vehicle": veh, "vtype": vtype[veh],
                                 "vclass": vclass_of_type[vtype[veh]], "time": now, "from_edge": prev[0],
                                 "from_lane": prev[1], "next_edge": edge})
                last[veh] = (edge, lane)
            for veh in conn.simulation.getArrivedIDList():
                last.pop(veh, None)
    finally:
        conn.close()
    return rows


def main():
    """Collect every requested (scenario, seed) run and save one CSV per run."""
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for scenario in args.scenarios:
        for seed in args.seeds:
            start = time.time()
            rows = collect(scenario, seed, args.minutes)
            path = os.path.join(args.out_dir, f"{scenario}_seed{seed}.csv")
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            print(f"{scenario} seed {seed}: {len(rows)} moves in {time.time() - start:.0f} s -> {path}")


if __name__ == "__main__":
    main()
