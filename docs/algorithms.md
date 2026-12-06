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

## 6. Protocol that keeps the comparison fair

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

## 7. Commands

    python scripts/train.py --config configs/ppo_ingolstadt1.yaml --all-seeds --libsumo
    python scripts/train.py --config configs/dqn_ingolstadt1.yaml --all-seeds --libsumo
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt1.yaml --baselines
    python scripts/evaluate_agent.py --config configs/dqn_ingolstadt1.yaml
    python scripts/plot_curves.py --runs results/ppo_ingolstadt1 results/dqn_ingolstadt1 --out docs/figures/curves_ingolstadt1.png
    python scripts/train_multi.py --config configs/ppo_ingolstadt7_shared.yaml --all-seeds --libsumo
    python scripts/evaluate_agent.py --config configs/ppo_ingolstadt7_shared.yaml --baselines
