"""Record an animated GIF of the traffic: one controller, or two side by side.

Both panels run the same scenario with the same SUMO seed, so they see exactly
the same cars arriving; only the traffic-light controller differs. Vehicles are
red when stopped and blue when moving, and each approach shows its signal colour
at the stop line, so queues building up or clearing are easy to see. Each panel
shows the simulated clock, the number of stopped vehicles and the average so far.

No SUMO window is needed: the frames are drawn with matplotlib
(``signalmind.demo``). To watch live in SUMO's own window use ``scripts/watch.py``.

Examples::

    # fixed-time versus the trained PPO agent on ingolstadt1 (10 simulated minutes)
    python scripts/make_demo.py --left fixed_time --right agent \
        --agent-config configs/ppo_ingolstadt1.yaml --out docs/figures/demo_ingolstadt1.gif

    # the 7-junction corridor: max-pressure versus the shared policy
    python scripts/make_demo.py --left max_pressure --right agent \
        --agent-config configs/ppo_ingolstadt7_shared_v2.yaml --checkpoint best \
        --out docs/figures/demo_ingolstadt7.gif

    # a single panel
    python scripts/make_demo.py --left max_pressure --scenario cologne8 --out results/demo_cologne8.gif
"""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

CONTROLLERS = ["fixed_time", "max_pressure", "random", "agent"]


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Record a GIF of one or two controllers running side by side.")
    p.add_argument("--left", default="fixed_time", choices=CONTROLLERS, help="controller in the left panel")
    p.add_argument("--right", default=None, choices=CONTROLLERS, help="controller in the right panel (optional)")
    p.add_argument("--config", default="configs/env_default.yaml", help="environment config for baselines")
    p.add_argument("--agent-config", default=None, help="training config of the agent")
    p.add_argument("--checkpoint", choices=["final", "best"], default="final")
    p.add_argument("--train-seed", type=int, default=0, help="which trained seed's model to use")
    p.add_argument("--scenario", default=None,
                   help="scenario (default: the agent's, else the config's). Must match the agent for a fair view.")
    p.add_argument("--seed", type=int, default=100, help="SUMO seed (100-104 were never used in training)")
    p.add_argument("--warmup", type=float, default=5, help="simulated minutes to run before recording starts")
    p.add_argument("--minutes", type=float, default=10, help="simulated minutes to record")
    p.add_argument("--every", type=int, default=1, help="record every n-th decision (1 decision = 5 s)")
    p.add_argument("--radius", type=float, default=None, help="half-width in metres of a single-junction view")
    p.add_argument("--fps", type=int, default=8, help="frames per second of the GIF")
    p.add_argument("--out", default="results/demo.gif", help="output GIF")
    return p.parse_args()


def make_panel(name: str, args):
    """Build one panel: controller, environment and drawer.

    Args:
        name: Controller name.
        args: Parsed command-line options.

    Returns:
        dict: ``env``, ``obs``, ``act_fn``, ``label``, ``drawer``, ``stopped`` (history).
    """
    from signalmind.demo import SceneDrawer, load_controller
    from signalmind.env import make_dict_env

    cfg, act_fn, label = load_controller(name, args.config, args.agent_config, args.checkpoint, args.train_seed)
    if args.scenario:
        cfg["scenario"] = args.scenario
    elif args.agent_config and name != "agent":
        from signalmind.training import load_config

        cfg["scenario"] = load_config(args.agent_config)["scenario"]  # same roads as the agent panel
    cfg["num_seconds"] = int((args.warmup + args.minutes) * 60) + 10
    env = make_dict_env(cfg, seed=args.seed, fixed_ts=(name == "fixed_time"))
    obs = env.reset()
    return {"env": env, "obs": obs, "act_fn": act_fn, "label": label, "scenario": cfg["scenario"],
            "drawer": SceneDrawer(env, args.radius), "stopped": [], "start": env.sim_step}


def step_panel(panel) -> bool:
    """Advance one panel by one decision.

    Args:
        panel: Panel built by :func:`make_panel`.

    Returns:
        bool: ``True`` when the episode has ended.
    """
    env = panel["env"]
    actions = panel["act_fn"](env, panel["obs"]) if panel["act_fn"] else {}
    panel["obs"], _rewards, dones, _info = env.step(actions)
    return dones["__all__"]


def main():
    """Run the panels in lockstep, draw a frame after each recorded decision and save the GIF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    args = parse_args()
    names = [args.left] + ([args.right] if args.right else [])
    panels = [make_panel(n, args) for n in names]
    if len({p["scenario"] for p in panels}) > 1:
        sys.exit("Both panels must use the same scenario.")

    d = panels[0]["drawer"]
    ratio = (d.xlim[1] - d.xlim[0]) / (d.ylim[1] - d.ylim[0])  # width / height of the area shown
    panel_w = min(9.0, max(4.8, 5.6 * ratio))  # fit each panel to the network's shape
    fig, axes = plt.subplots(1, len(panels), figsize=(panel_w * len(panels), 6.8), dpi=100)
    axes = np.atleast_1d(axes)
    frames = []
    warmup_steps = int(args.warmup * 60 / 5)
    record_steps = int(args.minutes * 60 / 5)
    for step in range(warmup_steps + record_steps):
        if any([step_panel(p) for p in panels]):
            break
        if step < warmup_steps or (step - warmup_steps) % args.every:
            continue
        for ax, p in zip(axes, panels):
            t = p["env"].sim_step - p["start"]
            mm, ss = divmod(int(t), 60)
            info = p["drawer"].draw(ax)
            p["stopped"].append(info["stopped"])
            ax.set_title(f"{p['label']}     t = {mm:02d}:{ss:02d}\nstopped now: {info['stopped']:3d}\n"
                         f"average stopped: {np.mean(p['stopped']):5.1f}", fontsize=12, loc="left")
        fig.suptitle(f"{panels[0]['scenario']}  (seed {args.seed})   red = stopped, blue = moving",
                     fontsize=11, y=0.02)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(colors=128))
        print(f"\rframe {len(frames)}/{record_steps // args.every}", end="", flush=True)
    for p in panels:
        p["env"].close()
    print()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0)
    print(f"Saved {args.out} ({len(frames)} frames)")
    for p in panels:
        print(f"  {p['label']}: average stopped vehicles while recording {np.mean(p['stopped']):.1f}")


if __name__ == "__main__":
    main()
