# Route forecast, stress pack and experiments E3, E4, E6, E7, E9

These notes cover the learned route forecast, the mixed-traffic stress pack and
the experiments that use them. E1, E2, E5 and E8 are described in
`docs/algorithms.md`. Every table here is produced by `scripts/run_experiments.py`
and is also in `docs/figures/E*_summary.md`.

## 1. Learned route forecast

The observation has a route-forecast part: for each incoming edge, how many of
the vehicles now on the lanes upstream will turn into it. The **oracle** mode reads
each vehicle's real route from SUMO, which a real controller cannot do. The
**learned** mode replaces the route with a prediction.

**Data.** `scripts/collect_turn_data.py` runs the scenario with fixed-time signals
and records every move from one edge to the next (lane, time, next edge).

**Model.** `src/signalmind/forecaster.py` holds a turn-ratio model: the share of
vehicles leaving a lane for each next edge. It is counted per lane and per
15-minute bin of the day, and falls back to the lane over the whole day, then to
the whole edge, when a bin has few vehicles. The fallback is blended in with a
pseudo-count of 5. The learned forecast is the sum of these probabilities over
the vehicles upstream, normalised exactly like the oracle.

**Accuracy** on a seed not used for fitting, counted only on roads where a vehicle
has a real choice (`scripts/train_forecaster.py`):

| Scenario | Uniform guess | Most common turn | Turn-ratio model | Small neural net |
|---|---|---|---|---|
| `ingolstadt1` | 0.717 | 0.775 | **0.955** (log-loss 0.136) | 0.955 (0.136) |
| `ingolstadt7` | 0.685 | 0.764 | **0.925** (log-loss 0.179) | 0.923 (0.182) |

The neural net is no better than the counting model, so the counting model is
used: it is smaller, faster and easy to read. Reports are in
`docs/figures/forecaster_*_report.json`.

## 2. Stress pack

`src/signalmind/stress.py` adds the conditions of real traffic in Pakistan and
other mixed-traffic cities. Everything is set in the `stress:` section of the
config, and with no section nothing changes.

| Setting | What happens in SUMO |
|---|---|
| `demand_scale` | SUMO's `--scale`: more or fewer vehicles on the same routes |
| `motorcycle_share`, `rickshaw_share` | that share of departing cars becomes a motorcycle or a rickshaw (own size, speed and lane-sharing); the sublane model (`--lateral-resolution 0.8`) lets them filter between cars |
| `violator_share` | that share of cars drives through red if it has been red for less than `violator_red_time` seconds |
| `blockages_per_hour`, `blockage_duration` | a random vehicle near the junction stops on its lane for the duration (a breakdown or a stopped rickshaw) |
| `emergency_per_hour` | an ambulance (`vClass emergency`, blue light) is sent on a random route |
| `observation.sensor_dropout` | that share of lane sensors reads zero (in the observation code, not the stress pack) |

Each kind of event has its own random stream, and whether a car is converted is
decided by a hash of its ID. Events therefore happen at the same moments
whatever the signals do, so every controller meets exactly the same stress
(tested in `tests/test_stress.py`). `evaluate.py` also reports the travel time
and delay of the emergency vehicles.

## 3. How the experiments are run

Each experiment is a set of **variants** (models trained on `ingolstadt1` with PPO)
tested under a set of **conditions** (settings used only at test time).

* Variants that need no new training reuse the PPO and DQN models of E1/E2
  (wait-only reward, no forecast). The same PPO model is therefore the reference
  row in E3, E4, E6 and E7 (13.7 s under normal traffic).
* New variants are trained with 5 seeds for 100 000 steps, like E1/E2.
* Each model is scored on evaluation seeds 100 to 104, with the final checkpoint.
  The tables give mean ± std over 5 models × 5 seeds (25 runs), or over the 5 seeds
  for the baselines.
* A model is tested only under the conditions of the test. Stress or sensor
  dropout used in training is removed first (`test_config` in
  `run_experiments.py`).
* Fixed-time, actuated (30 s max green) and max-pressure run under every condition
  of E6, E7 and E9, on the same seeds.

## 4. Results

All numbers are on `ingolstadt1`, in seconds. Under normal traffic, fixed-time
gives a mean delay of 27.6, actuated 19.2 and max-pressure 13.4.

### E3: does route awareness help?

| Forecast in the observation | Mean delay | Max wait |
|---|---|---|
| None | 13.7 ± 0.9 | 139 |
| Learned (turn-ratio model) | 13.4 ± 0.6 | 138 |
| Oracle (true routes) | **13.0 ± 0.7** | **120** |

The forecast helps, in the expected order: the oracle is best and the learned
forecast closes about 40 % of the gap to it. The gains are small and within one
standard deviation. At a single junction, the queues on the incoming lanes already
show most of what is coming. The forecast should matter more on a network, where
traffic from upstream junctions can be seen before it arrives.

### E4: what do the reward terms change?

The full reward has weights wait 1.0, pressure 0.1, switch 0.05, fairness 0.2 and
spillback 0.1. Each other row switches one term off.

| Reward | Mean delay | Max wait |
|---|---|---|
| Wait only (E1) | 13.7 ± 0.9 | 139 |
| Full | 12.7 ± 0.8 | 169 |
| Full without pressure | 13.3 ± 1.4 | 169 |
| Full without switch penalty | **11.9 ± 0.6** | **139** |
| Full without fairness | 12.4 ± 1.1 | 170 |
| Full without spillback | 12.8 ± 1.3 | 165 |

The full reward beats both the wait-only reward and max-pressure (13.4).

* **Pressure** is the most useful term: removing it costs 0.6 s and makes results
  less consistent between seeds.
* **The switch penalty** works against delay: without it the agent gets the best
  result of all runs and the lowest maximum wait. The max-green and min-green
  rules already stop needless switching, so the penalty only holds phases too long.
* **Fairness and spillback** make little difference at a single junction, where
  long waits are rare and exit lanes seldom fill.

### E6: different amounts of traffic

| Demand | Fixed-time | Actuated | Max-pressure | PPO | DQN |
|---|---|---|---|---|---|
| ×0.5 (off-peak) | 16.6 | 11.6 | **6.1** | 6.2 ± 0.7 | 7.3 ± 1.3 |
| ×1 (normal) | 27.6 | 19.2 | 13.4 | 13.7 ± 0.9 | **13.2 ± 1.1** |
| ×1.5 (peak) | 53.5 | 39.4 | 34.4 | **33.5 ± 2.7** | 36.0 ± 4.6 |
| ×2 (oversaturated) | 56.6 | 49.5 | 45.5 | **41.6 ± 1.7** | 51.9 ± 17.3 |

Both agents were trained only at ×1. PPO holds up best when traffic grows, and
at twice the normal demand it beats max-pressure by about 9 %. The price is a
longer worst-case wait: 1 230 s against 919 s, because it keeps the busiest
approach moving. DQN gets unstable at ×2: some models do well and others collapse
(std 17.3). In light traffic the agents give no gain over max-pressure.

### E7: robustness

The robust model was trained with 10 % sensor dropout, 5 % red-light violators,
20 blockages per hour and 15 % motorcycles.

| Test condition | Fixed-time | Max-pressure | PPO | Robust PPO |
|---|---|---|---|---|
| Normal | 27.6 | 13.4 | 13.7 ± 0.9 | **13.4 ± 0.6** |
| Sensor dropout 10 % | 27.6 | 13.4 | 13.7 ± 0.8 | **13.4 ± 0.6** |
| Sensor dropout 30 % | 27.6 | **13.4** | 14.3 ± 0.8 | 13.7 ± 0.7 |
| 10 % red-light violators | 26.9 | **13.1** | 13.5 ± 0.8 | 13.2 ± 0.5 |
| 30 blockages per hour | 30.2 | 22.7 | 17.3 ± 1.3 | **16.8 ± 1.1** |
| 20 % motorcycles + 10 % rickshaws | 28.1 | **13.0** | 14.5 ± 4.2 | 13.1 ± 0.7 |
| All of the above together | 30.0 | 18.0 | 16.7 ± 1.4 | **15.9 ± 1.1** |

* Training under stress costs nothing in normal traffic and helps under every
  condition. It also makes the models much more alike: with two-wheelers the
  standard deviation drops from 4.2 to 0.7, and the worst waits drop
  (for example 173 to 144 s with blockages).
* **Blockages** are where RL clearly wins: both agents beat max-pressure by 5–6 s.
  A likely reason: max-pressure keeps giving green to a blocked lane, because its queue
  stays long; the agents learn to serve the other approaches.
* Sensor dropout does not affect the baselines, because they read the true state
  from SUMO. A real max-pressure controller would also lose its sensors, so its
  dropout rows are a best case.

### E9: emergency vehicles

30 ambulances per hour on random routes. The emergency-aware model was trained
with these vehicles and an extra penalty (weight 1.0) for every emergency vehicle
waiting at the junction.

| Controller | Mean delay (all traffic) | Emergency-vehicle travel time | Emergency-vehicle delay |
|---|---|---|---|
| Fixed-time | 28.7 | 39.9 | 24.7 |
| Actuated | 20.3 | 41.5 | 25.4 |
| Max-pressure | **14.5** | **35.1** | **19.4** |
| PPO (E1) | 14.9 ± 2.8 | 35.4 ± 9.4 | 19.6 ± 9.0 |
| Emergency-aware PPO | 15.1 ± 5.3 | 36.8 ± 10.7 | 21.0 ± 10.3 |

The emergency penalty did **not** help. Adaptive control already cuts emergency
delay by about a fifth against fixed-time, but the emergency-aware model is no
better than plain PPO, and less consistent. With 30 vehicles an hour at one
junction, the penalty is rare during training and is lost among the much larger
wait term. A stronger signal would be needed: for example a separate input that
shows an approaching emergency vehicle and its lane, or a rule-based pre-emption
layer on top of the agent, as real systems use.

## 5. Summary of findings

* Learned agents match max-pressure in normal traffic and do better under heavy
  demand (E6) and blockages (E7).
* A better reward (E4: pressure on, switch penalty off) gives the best result:
  11.9 s, 11 % below max-pressure.
* Route forecasts help a little at one junction (E3).
* Training under stress makes the agent both more robust and more consistent,
  at no cost in normal traffic (E7).
* Rewarding emergency vehicles alone is not enough to give them priority (E9).

## 6. Commands

    python scripts/collect_turn_data.py --scenarios ingolstadt1
    python scripts/train_forecaster.py --scenario ingolstadt1 --nn
    python scripts/run_experiments.py --list
    python scripts/run_experiments.py --exp all --stage all --jobs 12
    python scripts/run_experiments.py --exp E7 --stage eval --force
    python scripts/run_experiments.py --exp all --stage summary
