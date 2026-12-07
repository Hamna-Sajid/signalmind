"""Evaluation: run one episode with any controller and collect the metrics.

Trip-level metrics come from SUMO's *tripinfo* output, a file SUMO writes with
one line per finished vehicle. It is the simulator's own measurement, so every
controller (baseline or RL) is scored in exactly the same way.

Metrics returned
----------------
arrived            vehicles that finished their trip (throughput)
mean_travel_time   average trip duration in seconds
mean_delay         average time lost compared with free-flow driving (seconds)
mean_wait          average time spent standing still (seconds)
max_wait           longest standing time of any vehicle (fairness)
mean_stops         average number of stops per vehicle
mean_queue         average number of stopped vehicles in the network

With stress-pack emergency vehicles (``stress.emergency_per_hour``) also:
emergency_arrived, emergency_travel_time and emergency_delay (their mean
trip duration and time loss in seconds).
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from typing import Callable, Optional

import numpy as np

from .stress import EMERGENCY


def tripinfo_path(tag: str, seed: int, folder: str = os.path.join("results", "_tripinfo")) -> str:
    """Return a file path for a tripinfo output and create its folder.

    The path is relative and has no spaces on purpose: sumo-rl splits extra
    SUMO options on spaces, so a path such as ``C:\\My Folder\\x.xml`` would break.

    Args:
        tag: Short label, e.g. the controller name.
        seed: Seed of the run.
        folder: Relative folder for the files.

    Returns:
        str: Relative path such as ``results/_tripinfo/max_pressure_0.xml``.
    """
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{tag}_{seed}.xml").replace("\\", "/")


def tripinfo_cmd(path: str) -> str:
    """Build the extra SUMO options that switch on tripinfo output.

    Args:
        path: Output path from :func:`tripinfo_path`.

    Returns:
        str: Value for sumo-rl's ``additional_sumo_cmd`` argument.
    """
    return f"--tripinfo-output {path}"


def parse_tripinfo(path: str) -> dict[str, float]:
    """Read a tripinfo file and compute the trip-level metrics.

    Args:
        path: Path of the tripinfo XML file.

    Returns:
        dict: Metric name -> value. Empty if the file does not exist.
    """
    if not os.path.exists(path):
        return {}
    trips = ET.parse(path).getroot().findall("tripinfo")
    if not trips:
        return {"arrived": 0}
    duration = np.array([float(t.get("duration")) for t in trips])
    loss = np.array([float(t.get("timeLoss")) for t in trips])
    wait = np.array([float(t.get("waitingTime")) for t in trips])
    stops = np.array([float(t.get("waitingCount")) for t in trips])
    metrics = {
        "arrived": len(trips),
        "mean_travel_time": float(duration.mean()),
        "mean_delay": float(loss.mean()),
        "mean_wait": float(wait.mean()),
        "max_wait": float(wait.max()),
        "mean_stops": float(stops.mean()),
    }
    ev = [t for t in trips if t.get("vType") == EMERGENCY]
    if ev:  # emergency vehicles of the stress pack (experiment E9)
        metrics["emergency_arrived"] = len(ev)
        metrics["emergency_travel_time"] = float(np.mean([float(t.get("duration")) for t in ev]))
        metrics["emergency_delay"] = float(np.mean([float(t.get("timeLoss")) for t in ev]))
    return metrics


def run_episode(env, act_fn: Optional[Callable] = None) -> dict[str, float]:
    """Run one full episode on a dictionary-style environment.

    Args:
        env: Environment from ``signalmind.env.make_dict_env``.
        act_fn: ``act_fn(env, obs_dict) -> actions_dict``. Use ``None`` for
            fixed-time control (environment built with ``fixed_ts=True``).

    Returns:
        dict: ``mean_queue`` over the episode. Combine it with
        :func:`parse_tripinfo` for the trip-level metrics.
    """
    obs = env.reset()
    done = False
    queues = []
    while not done:
        actions = act_fn(env, obs) if act_fn else {}
        obs, _rewards, dones, info = env.step(actions)
        queues.append(info["system_total_stopped"])
        done = dones["__all__"]
    env.close()
    return {"mean_queue": float(np.mean(queues))}


def evaluate_controller(cfg: dict, controller: str, seed: int, act_fn: Optional[Callable] = None) -> dict:
    """Evaluate one controller on one seed and return all metrics.

    Args:
        cfg: Project config dictionary.
        controller: Label for the results table, e.g. ``"fixed_time"`` or ``"ppo"``.
            ``"fixed_time"`` makes the environment follow the built-in signal plan.
        seed: SUMO random seed.
        act_fn: ``act_fn(env, obs_dict) -> actions_dict`` (not needed for fixed-time).

    Returns:
        dict: All metrics plus ``controller``, ``seed`` and ``scenario``.
    """
    from .env import make_dict_env

    # Scenario and process ID in the name keep runs that execute at the same time
    # (e.g. two experiment scripts) from overwriting each other's file.
    trip = tripinfo_path(f"{cfg['scenario']}_{controller}_p{os.getpid()}", seed)
    if os.path.exists(trip):
        os.remove(trip)
    env = make_dict_env(
        cfg, seed=seed, fixed_ts=(controller == "fixed_time"), additional_sumo_cmd=tripinfo_cmd(trip)
    )
    metrics = run_episode(env, None if controller == "fixed_time" else act_fn)
    metrics.update(parse_tripinfo(trip))
    if os.path.exists(trip):  # metrics are read; the file is no longer needed
        os.remove(trip)
    metrics.update(controller=controller, seed=seed, scenario=cfg["scenario"])
    return metrics
