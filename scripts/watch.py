"""Watch a controller drive the traffic lights live in SUMO's own window.

Opens ``sumo-gui`` on a scenario and lets fixed-time, max-pressure, random or a
trained agent control the signals. Stopped vehicles are coloured red and moving
ones blue, so queues stand out; for a single junction the view zooms in on it.
Use the window's own controls to zoom, pan, or click a vehicle or light for details.

This is for live viewing only. To record a GIF (also side by side, fixed-time
versus RL) use ``scripts/make_demo.py``: sumo-gui's screenshot function crashed
on our Windows setup, so recordings are drawn separately.

Examples::

    # max-pressure on ingolstadt1, 10 simulated minutes
    python scripts/watch.py --controller max_pressure

    # the trained PPO agent (it runs with its own config and its seed-0 model)
    python scripts/watch.py --controller agent --agent-config configs/ppo_ingolstadt1.yaml

    # the shared policy on the 7-junction corridor, slowed down
    python scripts/watch.py --controller agent --agent-config configs/ppo_ingolstadt7_shared_v2.yaml \
        --checkpoint best --delay 0.2
"""

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

#: Name of the main view in sumo-gui.
VIEW = "View #0"
#: Colour of a vehicle that is standing still (red) and of one that is moving (blue).
STOPPED, MOVING = (220, 40, 40, 255), (40, 110, 230, 255)
#: sumo-gui display settings: light background and larger vehicles coloured by this script.
#: The path is relative and has no spaces because sumo-rl splits options on spaces.
#: Keep it minimal: some options (e.g. vehicleQuality) made sumo-gui 1.28 crash.
SETTINGS_FILE = "results/_gui/gui_settings.xml"
SETTINGS_XML = """<viewsettings>
    <scheme name="signalmind">
        <background backgroundColor="235,235,230" showGrid="0"/>
        <vehicles vehicleMode="0" vehicle_exaggeration="2.5"/>
    </scheme>
</viewsettings>
"""


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Watch a controller live in sumo-gui.")
    p.add_argument("--controller", default="max_pressure", choices=["fixed_time", "max_pressure", "random", "agent"])
    p.add_argument("--config", default="configs/env_default.yaml", help="environment config for baselines")
    p.add_argument("--agent-config", default=None, help="training config of the agent (controller=agent)")
    p.add_argument("--train-seed", type=int, default=0, help="which trained seed's model to load")
    p.add_argument("--checkpoint", choices=["final", "best"], default="final", help="model.zip or best_model.zip")
    p.add_argument("--scenario", default=None, help="override the scenario")
    p.add_argument("--seed", type=int, default=100, help="SUMO seed (100-104 were never used in training)")
    p.add_argument("--minutes", type=int, default=10, help="simulated minutes to show")
    p.add_argument("--delay", type=float, default=0.1, help="pause in seconds after each 5-second decision")
    p.add_argument("--zoom", type=float, default=None,
                   help="zoom in percent (default: close-up for one junction, whole network otherwise)")
    p.add_argument("--size", default="1200,850", help="window size in pixels, width,height")
    return p.parse_args()


def focus_view(env, zoom: float | None) -> None:
    """Point the camera at the traffic light when there is only one, and apply the zoom.

    Args:
        env: Dictionary environment running in sumo-gui.
        zoom: Zoom in percent, or ``None`` for the default (close-up for one junction).
    """
    if len(env.ts_ids) == 1:
        lanes = env.traffic_signals[env.ts_ids[0]].lanes
        ends = [env.sumo.lane.getShape(lane)[-1] for lane in lanes]  # stop lines of the approaches
        env.sumo.gui.setOffset(VIEW, sum(p[0] for p in ends) / len(ends), sum(p[1] for p in ends) / len(ends))
        env.sumo.gui.setZoom(VIEW, zoom or 400)
    elif zoom:
        env.sumo.gui.setZoom(VIEW, zoom)


def colour_vehicles(env) -> None:
    """Colour every vehicle red if it is standing still and blue if it is moving.

    Args:
        env: Dictionary environment running in sumo-gui.
    """
    for veh in env.sumo.vehicle.getIDList():
        env.sumo.vehicle.setColor(veh, STOPPED if env.sumo.vehicle.getSpeed(veh) < 0.1 else MOVING)


def main():
    """Open sumo-gui and run one episode with the chosen controller."""
    from signalmind.demo import load_controller
    from signalmind.env import make_dict_env

    args = parse_args()
    cfg, act_fn, label = load_controller(args.controller, args.config, args.agent_config, args.checkpoint,
                                         args.train_seed)
    if args.scenario:
        cfg["scenario"] = args.scenario
    cfg["num_seconds"] = args.minutes * 60
    cfg["gui"] = True
    os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
    with open(SETTINGS_FILE, "w") as f:
        f.write(SETTINGS_XML)

    env = make_dict_env(cfg, seed=args.seed, fixed_ts=(args.controller == "fixed_time"),
                        additional_sumo_cmd=f"--window-size {args.size} --gui-settings-file {SETTINGS_FILE}")
    obs = env.reset()
    env.sumo.gui.setSchema(VIEW, "signalmind")  # sumo-rl switches to "real world" on start
    focus_view(env, args.zoom)
    print(f"Showing {label} on {cfg['scenario']} (seed {args.seed}). Close the window to stop early.")
    done, stopped = False, []
    try:
        while not done:
            actions = act_fn(env, obs) if act_fn else {}
            obs, _rewards, dones, info = env.step(actions)
            done = dones["__all__"]
            if not done:
                colour_vehicles(env)
            stopped.append(info["system_total_stopped"])
            if args.delay:
                time.sleep(args.delay)
    except Exception as err:  # the user closed the window
        print(f"Stopped early ({type(err).__name__}).")
    finally:
        try:
            env.close()
        except Exception:
            pass
    if stopped:
        print(f"Average number of stopped vehicles: {sum(stopped) / len(stopped):.1f}")


if __name__ == "__main__":
    main()
