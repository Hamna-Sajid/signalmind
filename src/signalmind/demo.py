"""Drawing the traffic for demos: roads, vehicles and signal colours, frame by frame.

SUMO's own window (``sumo-gui``) is good for watching live, but its screenshot
function crashed on our Windows setup. This module draws the scene itself with
matplotlib from data read over TraCI, so recordings work without any window
and look the same on every computer:

* roads are grey lanes drawn at their real width along SUMO's lane shapes,
* vehicles are small rectangles, **red when standing still and blue when moving**,
* every controlled approach has a bar at its stop line in the current signal
  colour (green, yellow or red).

It also loads any controller (fixed-time, max-pressure, random or a trained
agent) in one call, so demo scripts and a future dashboard can share it.
"""

from __future__ import annotations

import os
from typing import Any, Callable

import numpy as np

#: Colours used in the drawings.
ROAD, BACKGROUND = "#6b6b6b", "#f2f1ec"
STOPPED, MOVING = "#dc2828", "#286ee6"
SIGNAL = {"G": "#1fa83a", "g": "#1fa83a", "y": "#f2b705", "Y": "#f2b705", "r": "#d62020", "R": "#d62020"}
#: Display names of the controllers.
LABELS = {"fixed_time": "Fixed-time", "max_pressure": "Max-pressure", "random": "Random"}


def load_controller(name: str, base_config: str = "configs/env_default.yaml", agent_config: str | None = None,
                    checkpoint: str = "final", train_seed: int = 0) -> tuple[dict, Callable | None, str]:
    """Load the config and action function of a controller.

    Args:
        name: ``"fixed_time"``, ``"max_pressure"``, ``"random"`` or ``"agent"``.
        base_config: Environment config used for the baselines.
        agent_config: Training config of the agent (required for ``"agent"``); the agent
            always runs with its own environment settings.
        checkpoint: ``"final"`` (``model.zip``) or ``"best"`` (``best_model.zip``).
        train_seed: Which trained seed's model to load.

    Returns:
        tuple: ``(cfg, act_fn, label)``; ``act_fn`` is ``None`` for fixed-time.

    Raises:
        FileNotFoundError: If the agent's model file does not exist.
        ValueError: If ``name`` is unknown or an agent has no config.
    """
    from .baselines import POLICIES
    from .training import load_config, load_model, make_act_fn

    if name == "agent":
        if not agent_config:
            raise ValueError("The agent controller needs agent_config (the config it was trained with).")
        cfg = load_config(agent_config)
        file = "best_model.zip" if checkpoint == "best" else "model.zip"
        path = os.path.join("results", cfg["run_name"], f"seed{train_seed}", file)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found: {path}")
        model = load_model(path, cfg.get("algo", "ppo"))
        if "multiagent" in cfg:
            from .multiagent import make_shared_act_fn

            act_fn = make_shared_act_fn(model, cfg["multiagent"])
        else:
            act_fn = make_act_fn(model)
        return cfg, act_fn, f"RL agent ({cfg.get('algo', 'ppo').upper()})"
    if name not in LABELS:
        raise ValueError(f"Unknown controller '{name}'.")
    cfg = load_config(base_config)
    policy = POLICIES.get(name)
    act_fn = (lambda env, obs, f=policy: f(env)) if policy else None
    return cfg, act_fn, LABELS[name]


class SceneDrawer:
    """Draws one running environment into a matplotlib axis.

    The road layout is read once; vehicles and signal colours are read every
    time :meth:`draw` is called.
    """

    def __init__(self, env, radius: float | None = None):
        """Read the road layout and choose the visible area.

        Args:
            env: A ``sumo_rl`` environment after ``reset()`` (dictionary style).
            radius: Half-width in metres of the view around a single junction.
                ``None`` means a close-up (100 m) for one junction and the whole
                network otherwise.
        """
        self.env = env
        sumo = env.sumo
        self.lanes = [lane for lane in sumo.lane.getIDList()]
        self.shapes = {lane: np.array(sumo.lane.getShape(lane)) for lane in self.lanes}
        self.widths = {lane: sumo.lane.getWidth(lane) for lane in self.lanes}
        # stop-line bars: (incoming lane, traffic light, link indices)
        self.signal_lanes: list[tuple[str, str, list[int]]] = []
        for ts in env.ts_ids:
            per_lane: dict[str, list[int]] = {}
            for idx, links in enumerate(sumo.trafficlight.getControlledLinks(ts)):
                for in_lane, _out, _via in links:
                    per_lane.setdefault(in_lane, []).append(idx)
            self.signal_lanes += [(lane, ts, idxs) for lane, idxs in per_lane.items()]

        if len(env.ts_ids) == 1:
            ends = np.array([self.shapes[lane][-1] for lane, _ts, _i in self.signal_lanes])
            cx, cy = ends.mean(axis=0)
            r = radius or 100.0
            self.xlim, self.ylim = (cx - r, cx + r), (cy - r * 0.75, cy + r * 0.75)
        else:
            (x0, y0), (x1, y1) = sumo.simulation.getNetBoundary()
            pad = 0.03 * max(x1 - x0, y1 - y0)
            self.xlim, self.ylim = (x0 - pad, x1 + pad), (y0 - pad, y1 + pad)
        span = self.xlim[1] - self.xlim[0]
        self.vehicle_scale = max(1.0, span / 250.0)  # enlarge vehicles on big maps so they stay visible

    def draw(self, ax, title: str = "") -> dict[str, Any]:
        """Draw the current state of the simulation.

        Args:
            ax: Matplotlib axis (cleared first).
            title: Text shown above the drawing.

        Returns:
            dict: ``stopped`` and ``vehicles`` counts at this moment.
        """
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Rectangle
        from matplotlib.transforms import Affine2D

        sumo = self.env.sumo
        ax.clear()
        ax.set_facecolor(BACKGROUND)
        ax.set_xlim(*self.xlim)
        ax.set_ylim(*self.ylim)
        ax.set_aspect("equal")
        # draw each lane at its real width: convert metres to points for this axis size
        fig = ax.figure
        fig.canvas.draw_idle()
        pts_per_m = ax.get_window_extent().width / (self.xlim[1] - self.xlim[0]) * 72 / fig.dpi
        ax.add_collection(LineCollection([self.shapes[lane] for lane in self.lanes], colors=ROAD,
                                         linewidths=[max(0.8, self.widths[lane] * pts_per_m) for lane in self.lanes],
                                         capstyle="butt", zorder=1))

        # signal bars at the stop lines
        states = {ts: sumo.trafficlight.getRedYellowGreenState(ts) for ts in self.env.ts_ids}
        segs, cols = [], []
        for lane, ts, idxs in self.signal_lanes:
            chars = [states[ts][i] for i in idxs if i < len(states[ts])]
            ch = "G" if any(c in "Gg" for c in chars) else ("y" if any(c in "yY" for c in chars) else "r")
            shape = self.shapes[lane]
            p1, p0 = shape[-1], shape[-2] if len(shape) > 1 else shape[-1]
            d = p1 - p0
            n = d / (np.linalg.norm(d) or 1.0)
            perp = np.array([-n[1], n[0]]) * 1.8 * self.vehicle_scale
            segs.append([p1 - perp, p1 + perp])
            cols.append(SIGNAL[ch])
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=3.0, zorder=3))

        # vehicles as rotated rectangles, front of the vehicle at its reported position
        stopped, count = 0, 0
        length, width = 4.5 * self.vehicle_scale, 2.0 * self.vehicle_scale
        for veh in sumo.vehicle.getIDList():
            x, y = sumo.vehicle.getPosition(veh)
            angle = sumo.vehicle.getAngle(veh)  # degrees, 0 = north, clockwise
            is_stopped = sumo.vehicle.getSpeed(veh) < 0.1
            stopped += is_stopped
            count += 1
            rect = Rectangle((-width / 2, -length), width, length, facecolor=STOPPED if is_stopped else MOVING,
                             edgecolor="none", zorder=4)
            rect.set_transform(Affine2D().rotate_deg(-angle).translate(x, y) + ax.transData)
            ax.add_patch(rect)

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, fontsize=12, loc="left")
        return {"stopped": stopped, "vehicles": count}
