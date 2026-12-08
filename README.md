# SignalMind

Multi-agent reinforcement learning for adaptive traffic-signal control, tested on
real city networks in the SUMO traffic simulator.

Each traffic light is an agent that decides every 5 seconds which phase to show
next. The agents learn with PPO or DQN from what lane sensors would measure
(queues, occupancy, how long the phase has been green) plus a forecast of the
traffic about to arrive. They are compared with the usual rule-based controllers
on identical traffic, and then tested under the kind of conditions found in
mixed-traffic cities: heavy demand, broken sensors, red-light violators, blocked
lanes, motorcycles and rickshaws, and emergency vehicles.

![Fixed-time signals (left) and the trained PPO agent (right) on the same traffic](docs/figures/demo_ingolstadt1_fixed_vs_ppo.gif)

*Fixed-time signals (left) and the trained PPO agent (right) on the same traffic.
Red vehicles are stopped, blue ones are moving.*

## Main results

Mean delay per vehicle in seconds, mean ± standard deviation over 5 trained models
× 5 evaluation seeds that were never used in training. Baselines run on the same
seeds.

| Question | Result |
|---|---|
| Can RL match the best rule-based controller at one junction? (E1, E2) | Yes. Fixed-time 27.6, max-pressure 13.4, PPO 13.7 ± 0.9, DQN 13.2 ± 1.1. |
| Does a better reward help? (E4) | Yes. Pressure term on and no switch penalty: **11.9 ± 0.6**, 11 % below max-pressure. |
| Does a route forecast help? (E3) | A little. No forecast 13.7, learned forecast 13.4, true routes 13.0. |
| Can one shared policy run a 7-junction corridor? (E5) | Yes. 38.0 against 107.5 for fixed-time, but max-pressure (34.6) is still better. |
| Where does RL beat max-pressure? (E6, E7) | Under twice the normal demand (41.6 against 45.5) and with blocked lanes (16.8 against 22.7). |
| Does training under stress make the agent robust? (E7) | Yes. Better under every stress condition, more consistent, and no worse in normal traffic. |
| Does a policy trained in one city work in another? (E8) | No. It matches max-pressure at home but is 5 to 15 times worse on Cologne. |
| Does an emergency-vehicle penalty give ambulances priority? (E9) | No. No better than plain PPO. |

The negative results are reported as they are. All tables and plots are in
[`notebooks/results.ipynb`](notebooks/results.ipynb). How each experiment was run
is in [`docs/algorithms.md`](docs/algorithms.md) (E1, E2, E5, E8) and
[`docs/experiments.md`](docs/experiments.md) (E3, E4, E6, E7, E9).

## Networks

The six RESCO benchmark networks shipped with `sumo-rl`, each with one hour of
its real demand:

| Network | Traffic lights | Description |
|---|---|---|
| `ingolstadt1` | 1 | Ingolstadt, single junction (main test bed) |
| `ingolstadt7` | 7 | Ingolstadt, arterial corridor |
| `ingolstadt21` | 21 | Ingolstadt, downtown region |
| `cologne1` | 1 | Cologne, single junction |
| `cologne3` | 3 | Cologne, arterial corridor |
| `cologne8` | 8 | Cologne, downtown region |

## Setup

Python 3.12 on Windows, Linux or macOS. SUMO comes from `pip` as the
`eclipse-sumo` package, so no separate install is needed.

    python -m venv .venv
    .venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python scripts/check_setup.py     # every line should print [ OK ]
    python -m pytest -q               # 41 tests, about a minute

To run the notebook, also install `ipykernel` (`pip install ipykernel`). If SUMO
was installed with the official installer instead, set `SUMO_HOME` to its folder.

## Usage

Every run is described by a YAML file in `configs/`; defaults are in
`configs/env_default.yaml`. Results go to `results/`. The trained models and raw results of every experiment are committed there, so they can be tested again without retraining.
Every script starts with usage examples in its docstring.

**Baselines** (fixed-time, actuated, max-pressure, random):

    python scripts/run_baselines.py --scenario ingolstadt1 --seeds 0 1 2 3 4

**Train and evaluate an agent** (5 seeds, then scored on seeds 100 to 104 next to
the baselines):

    python scripts/train.py --config configs/ppo_ingolstadt1.yaml --all-seeds --libsumo
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt1.yaml --baselines
    python scripts/plot_curves.py --runs results/ppo_ingolstadt1 results/dqn_ingolstadt1 --out results/curves.png

**Several junctions with one shared policy**, and transfer to a new city:

    python scripts/train_multi.py --config configs/ppo_ingolstadt7_shared_v2.yaml --all-seeds
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt7_shared_v2.yaml --checkpoint best --baselines
    python scripts/train_multi.py --config configs/ppo_ingolstadt7_transfer.yaml --all-seeds
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt7_transfer.yaml --checkpoint best --scenario cologne8 --baselines

**Learned route forecast:**

    python scripts/collect_turn_data.py --scenarios ingolstadt1
    python scripts/train_forecaster.py --scenario ingolstadt1

**Experiments E3, E4, E6, E7, E9** (trains what is missing, evaluates and writes
the tables; can be stopped and resumed):

    python scripts/run_experiments.py --list
    python scripts/run_experiments.py --exp all --stage all --jobs 8

**Watch or record a controller:**

    python scripts/watch.py --controller agent --agent-config configs/ppo_ingolstadt1.yaml
    python scripts/make_demo.py --left fixed_time --right agent --agent-config configs/ppo_ingolstadt1.yaml --out results/demo.gif

Training one 100 000-step model on `ingolstadt1` takes about 40 minutes on one CPU
core. The full set of experiments (45 models plus their evaluations) took about
6 hours with 6 to 12 runs in parallel.

## Stress conditions

Set in the `stress:` section of a config (`src/signalmind/stress.py`); all are off
by default.

| Setting | Effect |
|---|---|
| `demand_scale` | more or fewer vehicles on the same routes |
| `motorcycle_share`, `rickshaw_share` | share of cars replaced by two- and three-wheelers that filter between lanes |
| `violator_share` | share of drivers who run a red light that has just turned |
| `blockages_per_hour` | vehicles that stop on a lane near the junction (breakdowns, stopped rickshaws) |
| `emergency_per_hour` | ambulances on random routes, with their own delay reported |
| `observation.sensor_dropout` | share of lane sensors that read zero |

Events come from fixed random streams, so every controller meets exactly the same
stress.

## Metrics

From SUMO's trip records: mean delay (time lost compared with free-flow driving),
mean waiting time, longest single wait, mean queue, vehicles that finished, and
stops per vehicle; for emergency vehicles, their travel time and delay.

## Repository layout

    configs/            run configurations (YAML)
    src/signalmind/     the package
      env.py              builds single- and multi-agent environments from a config
      observations.py     what an agent sees, including padding for shared policies
      rewards.py          reward terms: wait, pressure, switch, fairness, spillback, emergency
      forecast.py         oracle and learned route forecasts
      forecaster.py       turn-ratio model behind the learned forecast
      wrappers.py         maximum-green rule
      baselines.py        fixed-time, actuated, max-pressure, random
      stress.py           mixed-traffic stress pack
      multiagent.py       shared-policy training for several junctions
      training.py         shared helpers for training, checkpoints and evaluation
      evaluate.py         runs an episode and computes the metrics
      demo.py             frames for the demo GIFs
    scripts/            command-line tools
    tests/              pytest suite
    docs/               method notes (algorithms.md, experiments.md) and result figures
    notebooks/          results.ipynb, every result in one place

## Licence

MIT, see [LICENSE](LICENSE).
