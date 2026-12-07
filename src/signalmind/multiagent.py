"""Shared-policy multi-agent training: every junction is controlled by one network.

The junctions of a corridor such as ``ingolstadt7`` have different numbers of
lanes and phases, so their observations and action spaces differ in size. One
network can only serve all of them if everything is brought to a common size:

* **Observations** are zero-padded to the longest observation in the network.
  Optionally a one-hot *junction ID* is appended so the shared network can tell
  the junctions apart (their padded vectors have different layouts).
  For running a policy on a network it was not trained on (experiment E8),
  *block padding* pads each part of the observation separately instead; see
  :class:`PaddingSpec`.
* **Actions** use the largest number of green phases. A junction with fewer
  phases maps an action that is too large back into range with modulo
  (``action % num_phases``), so every network output is a valid phase.

:class:`SharedPolicyVecEnv` presents the PettingZoo parallel environment from
``signalmind.env.make_parallel_env`` to Stable-Baselines3 as a vectorised
environment with one slot per junction. Every slot is trained with its own
junction's reward (independent learners with parameter sharing), and all
slots update the same weights.

:func:`make_shared_act_fn` applies the same padding at evaluation time, so a
trained shared policy can be scored with ``evaluate_controller`` like any
baseline.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv


#: Default multi-agent settings (the ``multiagent`` block of a config).
DEFAULT_MA_CFG = {"agent_id": True, "padding": "end"}


def junction_layout(ts) -> tuple[int, int, int]:
    """Read the block sizes of one junction's observation.

    The observation from ``observations.py`` is laid out as
    ``phase(P) + can_switch(1) + density(L) + queue(L) + exit_density(O) + time_in_phase(1) + forecast(L)``.

    Args:
        ts: A ``sumo_rl`` ``TrafficSignal`` object.

    Returns:
        tuple: ``(P, L, O)``, the number of green phases, incoming lanes and exit lanes.
    """
    return ts.num_green_phases, len(ts.lanes), len(ts.out_lanes)


class PaddingSpec:
    """Sizes and junction order needed to pad observations and map actions.

    Two padding modes are available (``padding`` in the ``multiagent`` config block):

    * ``"end"``: zeros are appended after each observation up to the longest one in
      the network. Simple, but position *i* means different things at different
      junctions, so it only suits training and testing on the same network.
    * ``"blocks"``: each part of the observation (phases, lane densities, lane queues,
      exit densities, forecast) is padded separately to a fixed size given in the
      config (``max_phases``, ``max_lanes``, ``max_out_lanes``). Position *i* then
      always means the same kind of value, which is needed to run a policy on a
      network it was not trained on (experiment E8).

    Attributes:
        agents: Junction IDs in a fixed (sorted) order. The order defines the one-hot ID.
        obs_sizes: Observation length of each junction.
        n_actions: Number of green phases of each junction.
        layouts: ``{junction_id: (P, L, O)}``; needed for ``"blocks"`` padding.
        obs_dim: Length of the padded observation (without the ID).
        max_actions: Size of the shared action space.
        agent_id: Whether a one-hot junction ID is appended.
        mode: ``"end"`` or ``"blocks"``.
    """

    def __init__(
        self,
        obs_sizes: dict[str, int],
        n_actions: dict[str, int],
        agent_id: bool = True,
        layouts: dict[str, tuple[int, int, int]] | None = None,
        ma_cfg: dict | None = None,
    ):
        """Work out the common sizes.

        Args:
            obs_sizes: ``{junction_id: observation length}``.
            n_actions: ``{junction_id: number of green phases}``.
            agent_id: Append a one-hot junction ID to each observation.
            layouts: ``{junction_id: (P, L, O)}``, required for ``"blocks"`` padding.
            ma_cfg: The ``multiagent`` config block. Overrides ``agent_id`` when given.

        Raises:
            ValueError: If a junction does not fit the configured block sizes, or its
                observation length does not match its layout.
        """
        cfg = {**DEFAULT_MA_CFG, "agent_id": agent_id, **(ma_cfg or {})}
        self.agents = sorted(obs_sizes)
        self.obs_sizes = dict(obs_sizes)
        self.n_actions = dict(n_actions)
        self.layouts = dict(layouts or {})
        self.agent_id = bool(cfg["agent_id"])
        self.mode = cfg["padding"]

        if self.mode == "blocks":
            self.blocks = (cfg["max_phases"], cfg["max_lanes"], cfg["max_out_lanes"])
            P, L, O = self.blocks
            self.obs_dim = P + 1 + 3 * L + O + 1
            for a in self.agents:
                p, l, o = self.layouts[a]
                if p > P or l > L or o > O:
                    raise ValueError(f"Junction {a} has layout {(p, l, o)}, larger than max {self.blocks}.")
                if obs_sizes[a] != p + 1 + 3 * l + o + 1:
                    raise ValueError(
                        f"Junction {a}: observation length {obs_sizes[a]} does not match layout {(p, l, o)}. "
                        "Block padding assumes the observation layout of observations.py."
                    )
        elif self.mode == "end":
            self.obs_dim = max(obs_sizes.values())
        else:
            raise ValueError(f"Unknown padding '{self.mode}'. Use 'end' or 'blocks'.")
        self.max_actions = int(cfg.get("max_actions") or max(n_actions.values()))
        if self.max_actions < max(n_actions.values()):
            raise ValueError(f"max_actions={self.max_actions} is smaller than a junction's phase count.")

    @property
    def padded_dim(self) -> int:
        """Length of the vector the network sees.

        Returns:
            int: Padded observation length plus the ID length (if used).
        """
        return self.obs_dim + (len(self.agents) if self.agent_id else 0)

    def observation_space(self) -> spaces.Box:
        """Shared observation space.

        Returns:
            spaces.Box: Values in [0, 1] of length :attr:`padded_dim`.
        """
        n = self.padded_dim
        return spaces.Box(low=np.zeros(n, dtype=np.float32), high=np.ones(n, dtype=np.float32))

    def action_space(self) -> spaces.Discrete:
        """Shared action space.

        Returns:
            spaces.Discrete: ``max_actions`` actions.
        """
        return spaces.Discrete(self.max_actions)

    def _pad_blocks(self, agent: str, obs: np.ndarray, out: np.ndarray) -> None:
        """Copy each part of the observation into its fixed slot of ``out``.

        Args:
            agent: Junction ID.
            obs: The junction's own observation.
            out: Zero vector of length :attr:`padded_dim`, filled in place.
        """
        p, l, o = self.layouts[agent]
        P, L, O = self.blocks
        src_sizes = [p, 1, l, l, o, 1, l]
        dst_sizes = [P, 1, L, L, O, 1, L]
        src = dst = 0
        for n_src, n_dst in zip(src_sizes, dst_sizes):
            out[dst : dst + n_src] = obs[src : src + n_src]
            src += n_src
            dst += n_dst

    def pad(self, agent: str, obs: np.ndarray) -> np.ndarray:
        """Bring one junction's observation to the shared size.

        Args:
            agent: Junction ID.
            obs: The junction's own observation.

        Returns:
            np.ndarray: ``float32`` vector of length :attr:`padded_dim`.
        """
        out = np.zeros(self.padded_dim, dtype=np.float32)
        if self.mode == "blocks":
            self._pad_blocks(agent, obs, out)
        else:
            out[: len(obs)] = obs
        if self.agent_id:
            out[self.obs_dim + self.agents.index(agent)] = 1.0
        return out

    def to_phase(self, agent: str, action: int) -> int:
        """Map a shared action to a valid phase of one junction.

        Args:
            agent: Junction ID.
            action: Action chosen by the shared network.

        Returns:
            int: Phase index in ``[0, number of phases of this junction)``.
        """
        return int(action) % self.n_actions[agent]


class SharedPolicyVecEnv(VecEnv):
    """A PettingZoo parallel environment seen by Stable-Baselines3 as one slot per junction.

    All junctions act at the same time (sumo-rl uses one ``delta_time`` for
    every junction), so one call to :meth:`step_wait` advances the simulation
    once and returns one transition per junction. When the episode ends the
    environment is reset automatically, and the last observation of each slot
    is stored in ``info["terminal_observation"]`` as Stable-Baselines3 expects.
    """

    def __init__(self, par_env, ma_cfg: dict | None = None):
        """Wrap a parallel environment.

        Args:
            par_env: Environment from ``signalmind.env.make_parallel_env``.
            ma_cfg: The ``multiagent`` config block (``agent_id``, ``padding`` and,
                for block padding, ``max_phases``, ``max_lanes``, ``max_out_lanes``,
                ``max_actions``). ``None`` means end padding with a junction ID.
        """
        self.par_env = par_env
        agents = list(par_env.possible_agents)
        signals = par_env.unwrapped.env.traffic_signals
        self.spec_pad = PaddingSpec(
            {a: par_env.observation_space(a).shape[0] for a in agents},
            {a: par_env.action_space(a).n for a in agents},
            layouts={a: junction_layout(signals[a]) for a in agents},
            ma_cfg=ma_cfg,
        )
        self.agents = self.spec_pad.agents
        self._actions = None
        self._seed = None
        super().__init__(len(self.agents), self.spec_pad.observation_space(), self.spec_pad.action_space())

    def _stack(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Pad every junction's observation and stack them in slot order.

        Args:
            obs: ``{junction_id: observation}``.

        Returns:
            np.ndarray: Array of shape ``(num_junctions, padded_dim)``.
        """
        return np.stack([self.spec_pad.pad(a, obs[a]) for a in self.agents])

    def reset(self) -> np.ndarray:
        """Start a new episode.

        Returns:
            np.ndarray: Padded observations, shape ``(num_junctions, padded_dim)``.
        """
        obs, _infos = self.par_env.reset(seed=self._seed)
        self._seed = None  # sumo-rl keeps its own seed after the first reset
        return self._stack(obs)

    def step_async(self, actions: np.ndarray) -> None:
        """Store the actions for the next :meth:`step_wait`.

        Args:
            actions: One shared action per slot.
        """
        self._actions = actions

    def step_wait(self):
        """Apply the stored actions and advance the simulation by one decision.

        Returns:
            tuple: ``(obs, rewards, dones, infos)`` with one entry per junction.
        """
        actions = {a: self.spec_pad.to_phase(a, act) for a, act in zip(self.agents, self._actions)}
        obs, rewards, terms, truncs, infos = self.par_env.step(actions)
        stacked = self._stack(obs)
        rew = np.array([float(rewards.get(a, 0.0)) for a in self.agents], dtype=np.float32)
        done = any(terms.values()) or any(truncs.values()) or not self.par_env.agents
        dones = np.full(self.num_envs, done)
        info_list = [dict(infos.get(a, {})) for a in self.agents]
        if done:
            for i, info in enumerate(info_list):
                info["terminal_observation"] = stacked[i]
            stacked = self.reset()
        return stacked, rew, dones, info_list

    def close(self) -> None:
        """Stop the SUMO simulation."""
        self.par_env.close()

    def seed(self, seed: int | None = None):
        """Remember a seed for the next reset (SUMO's seed is set when the env is built).

        Args:
            seed: Seed value.

        Returns:
            list: The seed once per slot.
        """
        self._seed = seed
        return [seed] * self.num_envs

    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        """Read an attribute of the wrapped environment (same value for every slot).

        Args:
            attr_name: Attribute name.
            indices: Slots to read (all if ``None``).

        Returns:
            list: The attribute once per requested slot. ``render_mode`` is ``None``
            because sumo-rl's PettingZoo environment does not define it.
        """
        value = None if attr_name == "render_mode" else getattr(self.par_env, attr_name)
        return [value] * len(self._get_indices(indices))

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        """Set an attribute of the wrapped environment.

        Args:
            attr_name: Attribute name.
            value: New value.
            indices: Ignored; there is only one underlying environment.
        """
        setattr(self.par_env, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> list[Any]:
        """Call a method of the wrapped environment once.

        Args:
            method_name: Method name.
            *method_args: Positional arguments.
            indices: Slots to report the result for (all if ``None``).
            **method_kwargs: Keyword arguments.

        Returns:
            list: The method's result once per requested slot.
        """
        result = getattr(self.par_env, method_name)(*method_args, **method_kwargs)
        return [result] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        """Report that no slot is wrapped by a Gymnasium wrapper.

        Args:
            wrapper_class: Wrapper type to check for.
            indices: Slots to check (all if ``None``).

        Returns:
            list: ``False`` for every requested slot.
        """
        return [False] * len(self._get_indices(indices))


def spec_from_dict_env(env, ma_cfg: dict | None = None) -> PaddingSpec:
    """Build the padding spec from a dictionary environment (used at evaluation time).

    Args:
        env: Environment from ``signalmind.env.make_dict_env``.
        ma_cfg: The ``multiagent`` config block used in training.

    Returns:
        PaddingSpec: Same sizes and junction order as during training (on the
        training network) or the matching block layout (on a new network).
    """
    return PaddingSpec(
        {ts: env.observation_spaces(ts).shape[0] for ts in env.ts_ids},
        {ts: env.action_spaces(ts).n for ts in env.ts_ids},
        layouts={ts: junction_layout(env.traffic_signals[ts]) for ts in env.ts_ids},
        ma_cfg=ma_cfg,
    )


def make_shared_act_fn(model, ma_cfg: dict | None = None):
    """Wrap a trained shared policy as a controller for ``evaluate_controller``.

    Args:
        model: Stable-Baselines3 model trained on :class:`SharedPolicyVecEnv`.
        ma_cfg: The ``multiagent`` config block used in training.

    Returns:
        Callable: ``act_fn(env, obs_dict) -> {junction_id: phase_index}``.

    Raises:
        ValueError: If the padded observation does not match the model's input size
            (for example an end-padded policy run on a different network).
    """
    cache: dict[int, PaddingSpec] = {}

    def act_fn(env, obs_dict):
        """Pad each junction's observation, run the shared policy and map actions to phases.

        Args:
            env: The dictionary environment (used once to read the junction sizes).
            obs_dict: ``{junction_id: observation}`` for the junctions that act now.

        Returns:
            dict: ``{junction_id: phase_index}``.
        """
        if id(env) not in cache:
            spec = spec_from_dict_env(env, ma_cfg)
            expected = model.observation_space.shape[0]
            if spec.padded_dim != expected or spec.max_actions > model.action_space.n:
                raise ValueError(
                    f"Policy expects {expected} inputs and {model.action_space.n} actions, but this network "
                    f"gives {spec.padded_dim} and {spec.max_actions}. Use block padding without junction "
                    "IDs to run a policy on another network."
                )
            cache[id(env)] = spec
        spec = cache[id(env)]
        if not obs_dict:
            return {}
        ids = list(obs_dict)
        batch = np.stack([spec.pad(ts, obs_dict[ts]) for ts in ids])
        acts, _ = model.predict(batch, deterministic=True)
        return {ts: spec.to_phase(ts, a) for ts, a in zip(ids, acts)}

    return act_fn
