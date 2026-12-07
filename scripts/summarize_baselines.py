"""Collect the baseline results of all scenarios into one table (experiment E1 reference).

Reads every ``results/baselines_<scenario>.csv`` written by
``scripts/run_baselines.py`` and writes, per scenario and controller, the mean
and standard deviation over seeds of the main metrics, as a CSV and as a
Markdown table that can be pasted into the report.

Example::

    python scripts/summarize_baselines.py --out docs/figures/baselines_summary

Output: ``<out>.csv`` and ``<out>.md``.
"""

import argparse
import glob
import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)

#: Metrics shown in the table, with their column titles.
METRICS = {
    "mean_delay": "Mean delay (s)",
    "mean_wait": "Mean wait (s)",
    "mean_queue": "Mean queue (veh)",
    "max_wait": "Max wait (s)",
    "arrived": "Arrived",
}
#: Order of the scenarios and controllers in the table.
SCENARIO_ORDER = ["ingolstadt1", "ingolstadt7", "ingolstadt21", "cologne1", "cologne3", "cologne8"]
CONTROLLER_ORDER = ["fixed_time", "actuated", "actuated_30", "max_pressure", "random"]


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Summarise baseline CSVs into one table.")
    p.add_argument("--pattern", default="results/baselines_*.csv", help="input files")
    p.add_argument("--out", default="docs/figures/baselines_summary", help="output path without extension")
    return p.parse_args()


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and standard deviation over seeds per scenario and controller.

    Args:
        df: All baseline rows (one per scenario, controller and seed).

    Returns:
        pd.DataFrame: One row per (scenario, controller) with ``<metric>_mean``,
        ``<metric>_std`` and ``seeds`` columns, in a fixed order.
    """
    g = df.groupby(["scenario", "controller"])
    out = g[list(METRICS)].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["seeds"] = g["seed"].nunique()
    out = out.reset_index()
    out["_s"] = out["scenario"].map({s: i for i, s in enumerate(SCENARIO_ORDER)}).fillna(99)
    out["_c"] = out["controller"].map({c: i for i, c in enumerate(CONTROLLER_ORDER)}).fillna(99)
    return out.sort_values(["_s", "_c"]).drop(columns=["_s", "_c"]).reset_index(drop=True)


def to_markdown(summary: pd.DataFrame) -> str:
    """Format the summary as a Markdown table with ``mean ± std`` cells.

    The lowest mean delay of each scenario is shown in bold.

    Args:
        summary: Output of :func:`summarise`.

    Returns:
        str: The Markdown table.
    """
    best = summary.groupby("scenario")["mean_delay_mean"].transform("min")
    header = "| Scenario | Controller | " + " | ".join(METRICS.values()) + " | Seeds |"
    lines = [header, "|" + "---|" * (len(METRICS) + 3)]
    for i, row in summary.iterrows():
        cells = []
        for m in METRICS:
            mean, std = row[f"{m}_mean"], row[f"{m}_std"]
            text = f"{mean:.1f} ± {std:.1f}" if m != "arrived" else f"{mean:.0f} ± {std:.0f}"
            if m == "mean_delay" and mean == best[i]:
                text = f"**{text}**"
            cells.append(text)
        lines.append(f"| {row['scenario']} | {row['controller']} | " + " | ".join(cells) + f" | {row['seeds']} |")
    return "\n".join(lines) + "\n"


def main():
    """Read all baseline CSVs and write the summary CSV and Markdown table."""
    args = parse_args()
    files = sorted(glob.glob(args.pattern))
    if not files:
        raise SystemExit(f"No files match {args.pattern}. Run scripts/run_baselines.py first.")
    summary = summarise(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    summary.to_csv(args.out + ".csv", index=False)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(to_markdown(summary))
    print(to_markdown(summary))
    print(f"Saved {args.out}.csv and {args.out}.md")


if __name__ == "__main__":
    main()
