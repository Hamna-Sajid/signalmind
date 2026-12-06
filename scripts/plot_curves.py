"""Plot learning curves: reward and waiting time against training steps.

For every run folder the ``seed*/episodes.csv`` files written by
``scripts/train.py`` are put on a common grid of training steps, then drawn
as the mean over seeds with a shaded band of one standard deviation.

Examples::

    python scripts/plot_curves.py --runs results/ppo_ingolstadt1
    python scripts/plot_curves.py --runs results/ppo_ingolstadt1 results/dqn_ingolstadt1 \
        --out docs/figures/curves_ingolstadt1.png

Output: a PNG (default ``results/plots/curves.png``).
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

#: Columns of episodes.csv that are plotted, with their axis labels.
PANELS = {
    "reward": "Episode reward (sum)",
    "mean_wait": "Mean waiting time per vehicle (s)",
}


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Plot mean +/- std learning curves over seeds.")
    p.add_argument("--runs", nargs="+", required=True, help="run folders, e.g. results/ppo_ingolstadt1")
    p.add_argument("--points", type=int, default=100, help="number of grid points on the x axis")
    p.add_argument("--smooth", type=int, default=5, help="moving-average window in episodes (1 = off)")
    p.add_argument("--out", default="results/plots/curves.png", help="output PNG")
    return p.parse_args()


def load_run(folder: str, smooth: int) -> list[pd.DataFrame]:
    """Read and smooth the per-episode logs of every seed of one run.

    Args:
        folder: Run folder containing ``seed*/episodes.csv``.
        smooth: Moving-average window in episodes.

    Returns:
        list: One DataFrame per seed (seeds with no finished episode are skipped).
    """
    frames = []
    for path in sorted(glob.glob(os.path.join(folder, "seed*", "episodes.csv"))):
        df = pd.read_csv(path)
        if df.empty:
            continue
        for col in PANELS:
            df[col] = df[col].rolling(smooth, min_periods=1).mean()
        frames.append(df)
    return frames


def mean_std_on_grid(frames: list[pd.DataFrame], column: str, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate each seed onto a shared step grid and take mean and standard deviation.

    Args:
        frames: Per-seed DataFrames with a ``timesteps`` column.
        column: Column to aggregate.
        grid: Training steps at which to evaluate the curves.

    Returns:
        tuple: ``(mean, std)`` arrays with the same length as ``grid``.
    """
    curves = np.stack([np.interp(grid, f["timesteps"], f[column]) for f in frames])
    return curves.mean(axis=0), curves.std(axis=0)


def main():
    """Draw one panel per metric with one mean +/- std curve per run, and save it."""
    args = parse_args()
    fig, axes = plt.subplots(1, len(PANELS), figsize=(6 * len(PANELS), 4))

    for folder in args.runs:
        frames = load_run(folder, max(1, args.smooth))
        if not frames:
            print(f"warning: no episodes.csv found in {folder}, skipped")
            continue
        start = max(f["timesteps"].min() for f in frames)
        end = min(f["timesteps"].max() for f in frames)  # only where every seed has data
        grid = np.linspace(start, end, args.points) if end > start else np.array([end])
        name = os.path.basename(os.path.normpath(folder)).lstrip("_")  # matplotlib hides "_" labels
        label = f"{name} ({len(frames)} seeds)"
        for ax, column in zip(axes, PANELS):
            mean, std = mean_std_on_grid(frames, column, grid)
            (line,) = ax.plot(grid, mean, label=label)
            ax.fill_between(grid, mean - std, mean + std, color=line.get_color(), alpha=0.25)

    for ax, (column, ylabel) in zip(axes, PANELS.items()):
        ax.set_xlabel("Training steps")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    sys.exit(main())
