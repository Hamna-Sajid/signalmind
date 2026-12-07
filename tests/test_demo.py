"""Fast test for the demo drawing code in ``signalmind.demo``.

It runs a baseline for a few decisions on ingolstadt1 and checks that a frame
is drawn without a SUMO window and that the vehicle counts make sense.
Run with ``pytest -q``.
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

from signalmind.demo import SceneDrawer, load_controller  # noqa: E402
from signalmind.env import make_dict_env  # noqa: E402


def test_scene_is_drawn_headless():
    """A frame with roads, signal bars and vehicles must be drawn and counted."""
    cfg, act_fn, label = load_controller("max_pressure")
    assert label == "Max-pressure"
    env = make_dict_env(dict(cfg, num_seconds=120), seed=0)
    obs = env.reset()
    for _ in range(10):
        obs, *_ = env.step(act_fn(env, obs))
    drawer = SceneDrawer(env)
    fig, ax = plt.subplots()
    info = drawer.draw(ax)
    env.close()
    assert info["vehicles"] > 0 and 0 <= info["stopped"] <= info["vehicles"]
    assert len(ax.collections) == 2  # roads and signal bars
    assert len(ax.patches) == info["vehicles"]
    plt.close(fig)
