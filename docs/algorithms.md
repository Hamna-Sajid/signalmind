# RL algorithms: DQN and PPO

These notes explain the two algorithms used to train the SignalMind agents, how
each one maps onto the traffic-signal problem, and which hyperparameters were
used. Training is done with Stable-Baselines3 (`scripts/train.py`); the settings
live in `configs/dqn_ingolstadt1.yaml` and `configs/ppo_ingolstadt1.yaml`.

## 1. The problem the agent solves

Every 5 simulated seconds (`delta_time`) the agent at a junction sees the state
vector built in `src/signalmind/observations.py`: the current phase, whether
minimum green has passed, how full and how queued each incoming lane is, how full
each exit lane is, how long the phase has been green, and the route forecast. All
values are in [0, 1]. It then chooses an action, the index of the green phase to
show next. If it picks a different phase, sumo-rl inserts a yellow phase first and
never switches before `min_green`. After the step it gets the combined reward from
`src/signalmind/rewards.py`.

This is a Markov decision process with a continuous state and a small discrete
action set (3 green phases at ingolstadt1). Both DQN and PPO handle that setting.

| Item | Value at ingolstadt1 |
|---|---|
| Decisions per episode | 3600 s / 5 s = 720 |
| Action space | `Discrete(number of green phases)` |
| Observation | `Box([0, 1])` with 32 numbers |
| Discount factor gamma | 0.99. The agent looks about 1 / (1 - 0.99) = 100 decisions (around 8 minutes) ahead |

## 2. DQN (Deep Q-Network)

DQN learns the action-value function Q(s, a): the expected discounted return of
choosing phase *a* in state *s* and acting well afterwards. A neural network
(two hidden layers of 64 units) outputs one Q-value per phase, and the agent picks
the phase with the largest value.

**Learning rule.** For a stored transition (s, a, r, s') the network is moved
towards the one-step target

    y = r + gamma * max_a' Q_target(s', a')

by minimising the squared (Huber) error between Q(s, a) and y.

**Replay buffer.** Transitions go into a buffer of the last 50 000 steps, and every
update uses a random mini-batch of 64 from it. Random sampling breaks the strong
correlation between consecutive traffic states, and each transition is reused many
times, which makes DQN sample-efficient.

**Target network.** The target y uses a separate copy of the network that is only
updated every 500 steps. Without it the target would move with every gradient step
and training could diverge.

**Epsilon-greedy exploration.** With probability epsilon the agent picks a random
phase, otherwise the greedy one. Epsilon starts at 1.0 and falls linearly to 0.02
over the first 20 % of training, so the agent tries many phase orders early and
then mostly uses what it has learned.

| Hyperparameter | Value | Why |
|---|---|---|
| learning_rate | 1e-3 | Standard for small MLPs with Adam |
| buffer_size | 50 000 | About 70 episodes of experience |
| learning_starts | 1 000 | Fill the buffer with random play before learning |
| batch_size | 64 | |
| gamma | 0.99 | See section 1 |
| train_freq | 1 | One gradient step per decision |
| target_update_interval | 500 | Stable targets |
| exploration_fraction | 0.2 | Epsilon decays over the first 20 % of steps |
| exploration_final_eps | 0.02 | Keep a little exploration |
| net_arch | [64, 64] | |

## 3. PPO (Proximal Policy Optimization)

PPO is an actor-critic, policy-gradient method. The actor network outputs a
probability for each phase, and the critic network estimates the state value V(s).
PPO is *on-policy*: it collects a fresh batch of experience with the current
policy, improves the policy on that batch for a few epochs, and then throws the
batch away.

**Advantage estimation (GAE).** For each step the advantage A says how much better
the chosen phase was than the policy's average in that state. PPO uses
Generalised Advantage Estimation, an exponentially weighted mix of n-step
estimates:

    delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
    A_t     = delta_t + (gamma * lambda) * delta_{t+1} + (gamma * lambda)^2 * delta_{t+2} + ...

With lambda = 0.95 this trades a little bias for much lower variance than the
plain return.

**Clipped objective.** Let ratio = pi_new(a|s) / pi_old(a|s). PPO maximises

    L_clip = E[ min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A) ]

with eps = 0.2. The clip removes any gain from moving the probability of an action
more than 20 % away from the old policy in one update. This keeps each update
small and safe, which is the main reason PPO is stable and easy to tune.

**Entropy bonus.** A term `ent_coef * entropy(pi)` is added to the objective. It
rewards the policy for keeping some randomness, so it does not lock onto one
phase order too early. The critic is trained at the same time with a squared
error loss weighted by `vf_coef`.

| Hyperparameter | Value | Why |
|---|---|---|
| learning_rate | 3e-4 | Stable-Baselines3 default |
| n_steps | 1 024 | About 1.4 episodes of experience per update |
| batch_size | 64 | Mini-batch size within an update |
| n_epochs | 10 | Passes over each batch |
| gamma | 0.99 | See section 1 |
| gae_lambda | 0.95 | GAE bias/variance trade-off |
| clip_range | 0.2 | Clipped objective |
| ent_coef | 0.01 | Small entropy bonus |
| vf_coef | 0.5 | Weight of the critic loss |
| max_grad_norm | 0.5 | Gradient clipping |
| net_arch | [64, 64] | Same size as DQN for a fair comparison |

## 4. DQN versus PPO (experiment E2)

| | DQN | PPO |
|---|---|---|
| Learns | Q-values (value-based) | Policy and value (actor-critic) |
| Data use | Off-policy, replays old data | On-policy, uses each batch once |
| Sample efficiency | Usually higher | Usually lower |
| Stability | Sensitive to target update and epsilon schedule | Robust because of clipping |
| Exploration | Epsilon-greedy | Sampling from the policy plus entropy bonus |

## 5. Shared policy for several junctions (experiment E5)

`ingolstadt7` has 7 traffic lights. Instead of training 7 separate networks, one
PPO network controls all of them (parameter sharing). Each junction still learns
from its own reward, so this is *independent learning with a shared network*:
every junction adds experience to the same weights, which gives 7 times more data
per simulated hour than a single junction would.

The junctions differ in size (observations of 28 to 49 numbers, 2 or 3 green
phases), so `src/signalmind/multiagent.py` brings them to a common shape:

* **Observation padding.** Each observation is filled with zeros up to the longest
  one (49). A one-hot junction ID (7 numbers) is appended, because after padding
  the same position can mean different lanes at different junctions. The ID lets
  the network learn junction-specific behaviour. The network input has 56 numbers.
* **Action mapping.** The shared action space has 3 actions (the most phases at
  any junction). At a junction with only 2 phases, action 2 is mapped to phase
  `2 % 2 = 0`, so every output is a valid phase.

`SharedPolicyVecEnv` presents the PettingZoo environment to Stable-Baselines3 as a
vectorised environment with one slot per junction, so standard PPO trains on it
without changes. Because all junctions decide at the same moment, one
simulation step yields 7 transitions. `timesteps` therefore counts one step per
junction: one episode of 720 decisions is 5 040 steps.

| Hyperparameter (`configs/ppo_ingolstadt7_shared.yaml`) | Value | Why |
|---|---|---|
| timesteps | 500 000 | About 100 episodes |
| n_steps | 512 | Per junction, so 3 584 samples per update |
| batch_size | 256 | Larger batches for the larger update |
| net_arch | [128, 128] | One network serves 7 different junctions |
| other settings | as single-junction PPO | |

Coordinated agents for E5 add each neighbour's phase and queue to the
observation (Member 1, `observations.py`). The shared policy works unchanged with
that because padding adapts to any observation length.

## 6. Choosing the checkpoint on a validation seed

A policy's performance during training goes up and down, so the weights at the
very end are not always the best ones. The first `ingolstadt7` run had its lowest
waiting time around 200 000 steps and got worse afterwards. With a `validation`
block in the config, `BestModelCallback` (`src/signalmind/training.py`) runs one
full episode every `every` steps on **validation seed 50**, scores it with the same
`evaluate_controller` code as the final evaluation, and saves `best_model.zip`
whenever the mean delay is the lowest so far.

Seed 50 is neither a training seed (0 to 4) nor an evaluation seed (100 to 104).
Choosing the checkpoint on an evaluation seed would let test information leak
into the model choice and make the results look better than they are.
`evaluate_agent.py --checkpoint best` scores the selected weights, and
`--checkpoint final` scores the last ones, so the effect of the selection can be
reported separately.

`configs/ppo_ingolstadt7_shared_v2.yaml` is the second attempt at E5. It is the
same as the first except for two changes: a learning rate of 1e-4 instead of 3e-4
(smaller, steadier updates) and checkpoint selection.

## 7. Transfer to a new city (experiment E8)

E8 trains on Ingolstadt and tests on Cologne without any retraining. That
needs one network that accepts every junction of both cities. End padding
(section 5) is not enough: lane values land at different positions on different
networks, so the network would read Cologne's numbers as if they were other
quantities. The junction ID has the same problem, because Cologne's junctions
were never seen in training.

**Block padding** (`padding: blocks`) solves this. Each part of the observation
is padded separately to a fixed size that fits every junction of both cities:

| Part | Size at a junction | Fixed slot size |
|---|---|---|
| Phase one-hot | number of green phases (2 to 4) | 4 |
| Can-switch flag | 1 | 1 |
| Lane density | incoming lanes (2 to 12) | 12 |
| Lane queue | incoming lanes | 12 |
| Exit-lane density | exit lanes (3 to 8) | 8 |
| Time in phase | 1 | 1 |
| Route forecast | incoming lanes | 12 |

Every input position then always means the same kind of value, and the network
has 50 inputs and 4 actions on every network. A junction with fewer phases maps
an action that is too large back into range with modulo. The junction ID is
switched off.

Two training configs are used: `ppo_ingolstadt1_transfer.yaml` (one junction, tested
on `cologne1`) and `ppo_ingolstadt7_transfer.yaml` (7 junctions, tested on
`cologne3` and `cologne8`). The best checkpoint is chosen on an Ingolstadt
validation seed, never on Cologne, so nothing about Cologne is used before testing.

**Limits of this transfer.** Lanes are put in the order SUMO lists them, and phase
*k* at one junction is not the same movement as phase *k* at another. The policy
can therefore only transfer general rules, such as "serve the phase whose lanes
have long queues", and not exact timings. The results show how far that goes.

## 8. Results so far

All numbers are means over 5 trained models x 5 unseen evaluation seeds (100 to
104); baselines run on the same seeds. Full tables are in `docs/figures/`.

This section covers E1, E2, E5 and E8. The route-forecast, reward, demand,
robustness and emergency-vehicle experiments (E3, E4, E6, E7, E9) are in
`docs/experiments.md`.

All runs below use the maximum-green rule (60 s) and the sorted exit-lane
order (Member 1, `wrappers.py` and `observations.py`). Baselines for every
scenario are in `docs/figures/baselines_summary.md`.

**E1/E2, `ingolstadt1` (mean delay in seconds, mean ± std over the 5 trained models):**

| Controller | Mean delay | Max wait | Vehicles arrived |
|---|---|---|---|
| Fixed-time | 27.6 ± 0.4 | 212 | 1 690 |
| Max-pressure | 13.4 ± 0.5 | 122 | 1 700 |
| PPO | 13.7 ± 0.9 | 139 | 1 700 |
| DQN | **13.2 ± 1.1** | **119** | 1 700 |

Both algorithms halve the fixed-time delay and reach max-pressure level. DQN is
slightly better than max-pressure on average (it wins 16 of 25 model-seed pairs,
PPO 7 of 25), but its five models differ more (12.2 to 14.5 s), so the
difference between the three is within about one standard deviation. Before
the max-green rule and the fixed lane order, PPO was at 12.8 and DQN at 14.9:
DQN gained most from the stable lane order. Training curves:
`docs/figures/curves_ingolstadt1.png`.

**E5, `ingolstadt7`, independent versus coordinated agents (shared policy, mean delay in seconds):**

| Controller | Mean delay | Vehicles arrived | Max wait |
|---|---|---|---|
| Fixed-time | 107.5 ± 10.6 | 2 791 | 1 075 |
| Max-pressure | **34.6 ± 0.4** | 2 775 | 657 |
| Independent PPO (v2), best checkpoint | 38.8 ± 1.2 | 2 804 | **599** |
| Independent PPO (v2), final weights | 39.5 ± 1.5 | 2 803 | 590 |
| Coordinated PPO (neighbour phases and queues), best checkpoint | 38.0 ± 2.3 | 2 820 | 1 162 |
| Coordinated PPO, final weights | 38.6 ± 1.4 | **2 831** | 610 |

Every PPO variant is about 64 % better than fixed-time and lets slightly more
vehicles finish than max-pressure, but max-pressure still has about 10 % less
mean delay. Adding the neighbours' phases and queues (`observation.neighbours`)
lowers the delay by under 1 s, which is within the spread between seeds; it
does not yet give the coordination gain hoped for. The best coordinated
checkpoint of one model (seed 2) lets a few vehicles wait very long (max wait
above 2 000 s), which is why its average max wait is high; the fairness reward
term (E4) is the intended fix. Training curves:
`docs/figures/curves_ingolstadt7_independent_vs_coordinated.png`.

Earlier runs without the max-green rule, for reference: first shared run 44.1 s,
v2 best 37.2 s (max wait 1 949 s), block-layout model 37.1 s.

**E8, trained on Ingolstadt, tested on Cologne without retraining (mean delay in seconds, mean ± std over 5 models × 5 test seeds, best checkpoint):**

| Test network | Fixed-time | Max-pressure | PPO before max-green rule | Same models, rule on at test time | PPO retrained with the rule |
|---|---|---|---|---|---|
| `ingolstadt1` (home) | 27.6 | 13.4 | 13.1 | - | 13.2 ± 0.5 |
| `cologne1` | 38.8 | 19.4 | 669.4 | 190.9 ± 98.1 | 292.6 ± 95.1 (949 of ~2 000 vehicles arrive) |
| `ingolstadt7` (home) | 107.5 | 34.6 | 37.1 | - | 35.0 ± 1.1 (max wait 256 s, max-pressure 657 s) |
| `cologne3` | 34.5 | 19.8 | 145.8 | 122.5 ± 86.9 | 174.7 ± 111.9 |
| `cologne8` | 47.9 | 27.0 | 110.6 | 81.2 ± 64.1 | 132.5 ± 70.1 |

On the home networks the retrained models match max-pressure: 13.2 against 13.4 s
on `ingolstadt1` (better on 14 of 25 model–seed pairs), and 35.0 against 34.6 s on
`ingolstadt7`. On `ingolstadt7` they also cut the longest wait from 657 s to 256 s
and let about 180 more vehicles finish.

Transfer still fails. No transferred model beats max-pressure on any Cologne
network (0 of 25 pairs on each), and most are worse than fixed-time. Results differ
a lot between training seeds: on `cologne3` two models reach about 49 s and the
other three 200–305 s; on `cologne1` the best model gets 161 s and the worst 450 s.
The max-green rule removes the worst case before it (one phase kept green
forever), but the models still serve the wrong approaches. Their policies rely on
phase numbers and lane order, which mean something different on another network.
Retraining with the rule did not help over switching it on at test time only.
Real transfer needs an observation that does not depend on how SUMO numbers phases
and lanes, for example features built per movement and a policy shared across
movements.

Files: `docs/figures/ppo_ingolstadt*_transfer_eval*_best.csv` (retrained models)
and `docs/figures/e8_old_models_rule_cologne*.csv` (old models, rule on at test time).

## 9. Protocol that keeps the comparison fair

* Each configuration is trained with 5 seeds (`train_seeds: [0, 1, 2, 3, 4]`).
  The seed sets SUMO's random numbers and the network's initial weights.
* Agents are scored by `scripts/evaluate_agent.py` on seeds 100 to 104, which were
  never used in training. The scoring uses the greedy action and the same
  `evaluate_controller` code and tripinfo metrics as the baselines.
* `--baselines` runs fixed-time and max-pressure on the same evaluation seeds, so
  RL and baselines are compared on identical traffic.
* Learning curves (`scripts/plot_curves.py`) show the mean over seeds with a band
  of one standard deviation.
* Results are reported as mean and standard deviation, including the cases where
  RL loses to max-pressure.

## 10. Commands

    python scripts/train.py --config configs/ppo_ingolstadt1.yaml --all-seeds --libsumo
    python scripts/train.py --config configs/dqn_ingolstadt1.yaml --all-seeds --libsumo
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt1.yaml --baselines
    python scripts/evaluate_agent.py --config configs/dqn_ingolstadt1.yaml
    python scripts/plot_curves.py --runs results/ppo_ingolstadt1 results/dqn_ingolstadt1 --out docs/figures/curves_ingolstadt1.png
    python scripts/train_multi.py --config configs/ppo_ingolstadt7_shared.yaml --all-seeds --libsumo
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt7_shared.yaml --baselines
    python scripts/train_multi.py --config configs/ppo_ingolstadt7_shared_v2.yaml --all-seeds
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt7_shared_v2.yaml --checkpoint best --baselines
    python scripts/train_multi.py --config configs/ppo_ingolstadt7_transfer.yaml --all-seeds
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt7_transfer.yaml --checkpoint best --scenario cologne8 --baselines
