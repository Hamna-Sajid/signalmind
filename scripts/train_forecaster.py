"""Train the route forecaster (turn-ratio model and a small neural network) and report its accuracy.

Uses the CSVs from ``scripts/collect_turn_data.py``. Some seeds are used to
train and the rest (default: the last seed) to test, so accuracy is measured on
traffic the model has not seen. Four predictors are compared:

* ``uniform``       every possible next edge equally likely (no knowledge)
* ``majority``      always the most common next edge of the road (edge level only)
* ``turn_ratio``    the back-off turn-ratio model (lane, time of day; see ``forecaster.py``)
* ``neural_net``    a small MLP on lane, vehicle class and time of day (optional, ``--nn``)

Metrics: top-1 **accuracy** (share of moves where the most likely edge was the
true one) and **log-loss** (average ``-log p(true edge)``, lower is better; it
also rewards well-calibrated probabilities, which is what the forecast uses).
They are reported for all moves and for *real choices* only (moves from a road
with more than one possible next edge), because roads with a single exit make
every predictor look perfect.

The turn-ratio model is saved and used by the environment's ``learned`` forecast.

Example::

    python scripts/train_forecaster.py --scenario ingolstadt1 --nn

Output: ``results/forecaster/<scenario>.json`` (model) and
``results/forecaster/<scenario>_report.json`` (metrics), plus a table on screen.
"""

import argparse
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

from signalmind.forecaster import TurnRatioModel  # noqa: E402

#: Smallest probability used in the log-loss, so an impossible guess costs a finite amount.
EPS = 1e-6


def parse_args():
    """Read the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    p = argparse.ArgumentParser(description="Train and evaluate the route forecaster.")
    p.add_argument("--scenario", required=True, help="scenario whose turn data to use")
    p.add_argument("--data-dir", default="results/turn_data", help="folder with <scenario>_seed<k>.csv")
    p.add_argument("--test-seeds", type=int, nargs="+", default=None, help="held-out seeds (default: the last)")
    p.add_argument("--alpha", type=float, default=5.0, help="back-off pseudo-count of the turn-ratio model")
    p.add_argument("--nn", action="store_true", help="also train and report a small neural network")
    p.add_argument("--out-dir", default="results/forecaster", help="output folder")
    return p.parse_args()


def score(dists: list[dict], truth: list[str]) -> dict:
    """Accuracy and log-loss of a list of predicted distributions.

    Args:
        dists: One ``{edge: probability}`` per move.
        truth: The true next edge of each move.

    Returns:
        dict: ``accuracy``, ``log_loss`` and ``n``.
    """
    hits, loss = 0, 0.0
    for p, y in zip(dists, truth):
        if p and max(p, key=p.get) == y:
            hits += 1
        loss += -math.log(max(EPS, p.get(y, 0.0) if p else 0.0))
    n = max(1, len(truth))
    return {"accuracy": hits / n, "log_loss": loss / n, "n": len(truth)}


def neural_net_dists(train: pd.DataFrame, test: pd.DataFrame, epochs: int = 40, seed: int = 0) -> list[dict]:
    """Train a small MLP and return its predicted distributions on the test moves.

    Inputs: one-hot lane (unknown lanes share one slot), one-hot vehicle class
    and time of day as sine and cosine. The output covers every next edge seen
    in training, masked to the edges seen after the same road, so it never
    predicts an impossible turn.

    Args:
        train: Training moves.
        test: Test moves.
        epochs: Passes over the training data.
        seed: Seed for the weights.

    Returns:
        list: One ``{edge: probability}`` per test move.
    """
    import numpy as np
    import torch

    torch.manual_seed(seed)
    lanes = {lane: i + 1 for i, lane in enumerate(sorted(train.from_lane.unique()))}  # 0 = unknown
    classes = {c: i + 1 for i, c in enumerate(sorted(train.vclass.unique()))}
    edges = sorted(train.next_edge.unique())
    edge_idx = {e: i for i, e in enumerate(edges)}
    allowed = defaultdict(set)
    for fe, ne in zip(train.from_edge, train.next_edge):
        allowed[fe].add(edge_idx[ne])

    def features(df: pd.DataFrame):
        """Encode moves as input vectors and masks of allowed outputs."""
        x = np.zeros((len(df), len(lanes) + 1 + len(classes) + 1 + 2), dtype=np.float32)
        mask = np.zeros((len(df), len(edges)), dtype=bool)
        for i, (lane, vc, t, fe) in enumerate(zip(df.from_lane, df.vclass, df.time, df.from_edge)):
            x[i, lanes.get(lane, 0)] = 1
            x[i, len(lanes) + 1 + classes.get(vc, 0)] = 1
            angle = 2 * math.pi * (t % 86400) / 86400
            x[i, -2:] = (math.sin(angle), math.cos(angle))
            mask[i, list(allowed.get(fe, range(len(edges))))] = True
        return torch.tensor(x), torch.tensor(mask)

    x_tr, m_tr = features(train)
    y_tr = torch.tensor([edge_idx[e] for e in train.next_edge])
    model = torch.nn.Sequential(torch.nn.Linear(x_tr.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, len(edges)))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        for idx in torch.randperm(len(x_tr)).split(256):
            logits = model(x_tr[idx]).masked_fill(~m_tr[idx], -1e9)
            loss = torch.nn.functional.cross_entropy(logits, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    x_te, m_te = features(test)
    with torch.no_grad():
        probs = torch.softmax(model(x_te).masked_fill(~m_te, -1e9), dim=1).numpy()
    return [{edges[j]: float(row[j]) for j in np.nonzero(row > 1e-9)[0]} for row in probs]


def main():
    """Split the data by seed, fit every predictor, score it and save the turn-ratio model."""
    args = parse_args()
    files = sorted(glob.glob(os.path.join(args.data_dir, f"{args.scenario}_seed*.csv")))
    if not files:
        sys.exit(f"No turn data for {args.scenario} in {args.data_dir}. Run scripts/collect_turn_data.py first.")
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    seeds = sorted(data.seed.unique())
    test_seeds = args.test_seeds or [seeds[-1]]
    if len(seeds) < 2 and not args.test_seeds:
        sys.exit("Need at least two seeds of data so one can be held out for testing.")
    train, test = data[~data.seed.isin(test_seeds)], data[data.seed.isin(test_seeds)]

    model = TurnRatioModel(alpha=args.alpha).fit(train.to_dict("records"))
    successors = train.groupby("from_edge").next_edge.agg(lambda s: Counter(s))
    choice = test.from_edge.map(lambda e: len(successors.get(e, {})) > 1).to_numpy()

    preds = {
        "uniform": [{k: 1 / len(successors[e]) for k in successors[e]} if e in successors else {}
                    for e in test.from_edge],
        "majority": [{max(successors[e], key=successors[e].get): 1.0} if e in successors else {}
                     for e in test.from_edge],
        "turn_ratio": [model.distribution(lane, t, fe) for lane, t, fe in zip(test.from_lane, test.time, test.from_edge)],
    }
    if args.nn:
        preds["neural_net"] = neural_net_dists(train, test)

    truth = list(test.next_edge)
    report = {"scenario": args.scenario, "train_seeds": [int(s) for s in seeds if s not in test_seeds],
              "test_seeds": [int(s) for s in test_seeds], "train_moves": len(train), "results": {}}
    print(f"{args.scenario}: {len(train)} training moves, {len(test)} test moves "
          f"({int(choice.sum())} at roads with a real choice)\n")
    print(f"{'predictor':<12} {'acc (all)':>10} {'acc (choice)':>13} {'log-loss (choice)':>18}")
    for name, dists in preds.items():
        all_moves = score(dists, truth)
        real = score([d for d, c in zip(dists, choice) if c], [y for y, c in zip(truth, choice) if c])
        report["results"][name] = {"all": all_moves, "choice": real}
        print(f"{name:<12} {all_moves['accuracy']:>10.3f} {real['accuracy']:>13.3f} {real['log_loss']:>18.3f}")

    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, f"{args.scenario}.json")
    model.save(model_path)
    with open(os.path.join(args.out_dir, f"{args.scenario}_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {model_path} and the report.")


if __name__ == "__main__":
    main()
