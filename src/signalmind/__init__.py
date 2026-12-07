"""SignalMind: route-aware multi-agent RL for adaptive traffic signal control.

Importing this package makes sure the ``SUMO_HOME`` environment variable is set,
because ``sumo_rl`` refuses to import without it. Always import ``signalmind``
(or anything inside it) BEFORE importing ``sumo_rl`` in your own scripts.

Modules
-------
scenarios     Registry of the traffic scenarios (Ingolstadt, Cologne, toy).
env           Builds single-agent and multi-agent environments from a config.
observations  What each agent sees (state).
rewards       How each agent is scored (reward).
forecast      Route forecast: vehicles about to arrive at a junction.
forecaster    Turn-ratio model behind the learned forecast.
baselines     Non-RL controllers (max-pressure, random).
stress        Mixed-traffic stress pack (demand, two-wheelers, violators, blockages, emergency).
evaluate      Runs an episode and collects the performance metrics.
"""

import os
import sys


def ensure_sumo_home() -> str:
    """Set ``SUMO_HOME`` if it is missing and return its value.

    If SUMO was installed with ``pip install eclipse-sumo`` the location is
    found automatically. If SUMO was installed with the official installer,
    the user must set ``SUMO_HOME`` themselves.

    Returns:
        str: Path of the SUMO installation folder.

    Raises:
        SystemExit: If ``SUMO_HOME`` is not set and ``eclipse-sumo`` is not installed.
    """
    if not os.environ.get("SUMO_HOME"):
        try:
            import sumo  # provided by the eclipse-sumo pip package

            os.environ["SUMO_HOME"] = sumo.SUMO_HOME
        except ImportError:
            sys.exit(
                "SUMO_HOME is not set and the eclipse-sumo package is not installed.\n"
                "Run `pip install eclipse-sumo` or set SUMO_HOME to your SUMO install folder."
            )
    return os.environ["SUMO_HOME"]


ensure_sumo_home()

__version__ = "0.1.0"
