"""Turn-ratio model: predicts which edge a vehicle will drive onto next.

This is the "learned" route forecast of experiment E3. Instead of reading a
vehicle's true route (the oracle, which a real system cannot do), it estimates
the probability of each next edge from data collected with
``scripts/collect_turn_data.py``: how often vehicles that left a given lane, at
a given time of day, went to each next edge.

Probabilities are counted at three levels and blended (back-off smoothing):

1. lane and 15-minute time bin: the most specific, used when there is data;
2. lane at any time: when that time bin was rarely seen;
3. edge at any time: for lanes with little data.

Each level is mixed with the next coarser one with a pseudo-count ``alpha``:
``P = (count(next) + alpha * P_coarser(next)) / (total + alpha)``. With many
observations the specific counts dominate; with few, the coarser estimate does.
Lanes never seen in training fall back to the edge, and edges never seen fall
back to a uniform choice over the possible next edges.

Saved as a small JSON file, so it loads instantly inside the environment.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Iterable

#: Width of a time-of-day bin in seconds.
TIME_BIN_S = 900


def time_bin(t: float, width: int = TIME_BIN_S) -> str:
    """Return the time-of-day bin of a simulation time.

    Args:
        t: Seconds since midnight.
        width: Bin width in seconds.

    Returns:
        str: Bin index as a string (JSON keys are strings).
    """
    return str(int(t % 86400) // width)


def _normalise(counts: dict[str, float]) -> dict[str, float]:
    """Turn counts into probabilities.

    Args:
        counts: ``{edge: count}``.

    Returns:
        dict: ``{edge: probability}``; empty if there are no counts.
    """
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total else {}


class TurnRatioModel:
    """Back-off turn-ratio model (see module docstring).

    Attributes:
        alpha: Pseudo-count used when blending a level with the coarser one.
        width: Time-bin width in seconds.
        lane_time: ``{lane: {bin: {next_edge: count}}}``.
        lane: ``{lane: {next_edge: count}}``.
        edge: ``{from_edge: {next_edge: count}}``.
    """

    def __init__(self, alpha: float = 5.0, width: int = TIME_BIN_S):
        """Create an empty model.

        Args:
            alpha: Back-off pseudo-count.
            width: Time-bin width in seconds.
        """
        self.alpha = alpha
        self.width = width
        self.lane_time: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.lane: dict = defaultdict(lambda: defaultdict(float))
        self.edge: dict = defaultdict(lambda: defaultdict(float))

    def fit(self, rows: Iterable[dict]) -> "TurnRatioModel":
        """Count the observed moves.

        Args:
            rows: Dicts with ``from_edge``, ``from_lane``, ``time`` and ``next_edge``.

        Returns:
            TurnRatioModel: ``self``.
        """
        for r in rows:
            b = time_bin(float(r["time"]), self.width)
            self.lane_time[r["from_lane"]][b][r["next_edge"]] += 1
            self.lane[r["from_lane"]][r["next_edge"]] += 1
            self.edge[r["from_edge"]][r["next_edge"]] += 1
        return self

    def _blend(self, counts: dict[str, float], prior: dict[str, float]) -> dict[str, float]:
        """Mix counts with a coarser distribution using the pseudo-count ``alpha``.

        Args:
            counts: ``{edge: count}`` at the specific level.
            prior: ``{edge: probability}`` from the coarser level.

        Returns:
            dict: Blended probabilities.
        """
        total = sum(counts.values())
        if not total:
            return dict(prior)
        if not prior:
            return _normalise(counts)
        keys = set(counts) | set(prior)
        return {k: (counts.get(k, 0.0) + self.alpha * prior.get(k, 0.0)) / (total + self.alpha) for k in keys}

    def distribution(self, from_lane: str, t: float, from_edge: str | None = None,
                     candidates: Iterable[str] | None = None) -> dict[str, float]:
        """Probability of each next edge for a vehicle on ``from_lane`` at time ``t``.

        Args:
            from_lane: The lane the vehicle is on.
            t: Seconds since midnight.
            from_edge: Its edge (default: the lane ID without the ``_<index>`` suffix).
            candidates: Possible next edges, used only if nothing at all is known.

        Returns:
            dict: ``{next_edge: probability}`` (sums to 1, or empty if nothing is known).
        """
        from_edge = from_edge or from_lane.rsplit("_", 1)[0]
        p = _normalise(self.edge.get(from_edge, {}))
        if not p and candidates:
            cands = list(candidates)
            p = {c: 1.0 / len(cands) for c in cands}
        p = self._blend(self.lane.get(from_lane, {}), p)
        p = self._blend(self.lane_time.get(from_lane, {}).get(time_bin(t, self.width), {}), p)
        return p

    def predict(self, from_lane: str, t: float, from_edge: str | None = None) -> str | None:
        """Most likely next edge.

        Args:
            from_lane: The lane the vehicle is on.
            t: Seconds since midnight.
            from_edge: Its edge (optional).

        Returns:
            str: The next edge with the highest probability, or ``None`` if unknown.
        """
        p = self.distribution(from_lane, t, from_edge)
        return max(p, key=p.get) if p else None

    def to_dict(self) -> dict:
        """Convert the model to plain dictionaries.

        Returns:
            dict: JSON-serialisable form of the model.
        """
        plain = lambda d: json.loads(json.dumps(d))  # noqa: E731  (defaultdicts -> dicts)
        return {"type": "turn_ratio", "alpha": self.alpha, "width": self.width,
                "lane_time": plain(self.lane_time), "lane": plain(self.lane), "edge": plain(self.edge)}

    def save(self, path: str) -> None:
        """Write the model to a JSON file.

        Args:
            path: Output path.
        """
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str) -> "TurnRatioModel":
        """Read a model written by :meth:`save`.

        Args:
            path: JSON file.

        Returns:
            TurnRatioModel: The model.
        """
        with open(path) as f:
            d = json.load(f)
        m = cls(alpha=d["alpha"], width=d["width"])
        m.lane_time, m.lane, m.edge = d["lane_time"], d["lane"], d["edge"]
        return m
