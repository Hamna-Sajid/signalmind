"""Check that this computer is ready to run the project.

Run this first, from anywhere, with the virtual environment active::

    python scripts/check_setup.py

It checks the Python packages, finds SUMO, and runs a 50-second simulation of
the Ingolstadt intersection. Each line prints ``[ OK ]`` or ``[FAIL]``.
"""

import importlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

all_ok = True


def check(name, fn, required=True):
    """Run one check and print the result.

    Args:
        name: Label shown to the user.
        fn: Function with no arguments that returns a short message or raises an error.
        required: If False, a failure is reported as a warning and does not fail the run.
    """
    global all_ok
    try:
        print(f"[ OK ] {name}: {fn()}")
    except Exception as e:  # noqa: BLE001  (we want to report every kind of failure)
        if required:
            all_ok = False
        print(f"[{'FAIL' if required else 'WARN'}] {name}: {e}")


def package_version(pkg):
    """Return the version of an installed package.

    Args:
        pkg: Import name of the package.

    Returns:
        str: Version string, or ``"installed"`` if the package has no version attribute.
    """
    return getattr(importlib.import_module(pkg), "__version__", "installed")


def sumo_location():
    """Find SUMO and return where it is installed.

    Returns:
        str: The value of ``SUMO_HOME``.
    """
    import signalmind

    return f"SUMO_HOME = {signalmind.ensure_sumo_home()}"


def short_simulation():
    """Run ten decisions on the Ingolstadt intersection with random actions.

    Returns:
        str: Summary of the run.
    """
    from signalmind.env import make_single_env

    cfg = {"scenario": "ingolstadt1", "num_seconds": 300, "reward": {"type": "combined"}}
    env = make_single_env(cfg, seed=0)
    obs, _ = env.reset()
    reward = 0.0
    for _ in range(10):
        obs, reward, _term, _trunc, _info = env.step(env.action_space.sample())
    env.close()
    return f"10 decisions on ingolstadt1, observation size {obs.shape[0]}, last reward {reward:.3f}"


if __name__ == "__main__":
    check("Python", lambda: sys.version.split()[0])
    for pkg in ["numpy", "pandas", "yaml", "matplotlib", "gymnasium", "pettingzoo"]:
        check(pkg, lambda p=pkg: package_version(p))
    check("SUMO", sumo_location)
    check("sumo_rl", lambda: package_version("sumo_rl"))
    check("Short simulation", short_simulation)
    # Only needed for training (Member 2), so a failure here is a warning.
    check("torch (training only)", lambda: package_version("torch"), required=False)
    check("stable_baselines3 (training only)", lambda: package_version("stable_baselines3"), required=False)

    print("\nAll good - you are ready." if all_ok else "\nSome checks failed - see README, section Troubleshooting.")
    sys.exit(0 if all_ok else 1)
