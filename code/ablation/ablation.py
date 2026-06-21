"""Orchestration helpers for the DQN ablation study.

This module runs the canonical 2x2 ablation that isolates each device:

    Full DQN      replay + target network   
    No target net replay, online bootstrap  
    No replay     target network, online data 
    Vanilla NN-Q  neither                    

It builds fresh ``DQNAgent`` instances
with the two ablation switches set, trains them with ``rlc.utils.training.train``
across several seeds, and collects both the evaluation learning curves and the
agent's built-in stability diagnostics (gradient and weight norms). Aggregation
and plotting live alongside so the notebook only has to call ``run_ablation``
and hand the result to the plotting helpers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import gymnasium as gym


from rlc.envs.realistic_microbe import RealisticMicrobeEnv
from rlc.envs.wrappers import NormalizeObs
from rlc.utils.training import train, TrainingHistory

from ablation.dqn import DQNAgent
from ablation.blooming_microbe import BloomingMicrobeEnv


# The four ablation cells: (display name, use_replay, use_target_net).
ABLATION_CONFIGS: list[tuple[str, bool, bool]] = [
    ("Full DQN",      True,  True),
    ("No target net", True,  False),
    ("No replay",     False, True),
    ("Vanilla NN-Q",  False, False),
]


# ---------------------------------------------------------------------------
# Environment factories
# ---------------------------------------------------------------------------

def make_static_env(**env_kwargs) -> gym.Env:
    """Stationary realistic microbe, observations rescaled to [0, 1]^4."""
    return NormalizeObs(RealisticMicrobeEnv(**env_kwargs))


def make_blooming_env(**env_kwargs) -> gym.Env:
    """Non-stationary microbe: a toxin source blooms mid-episode."""
    return NormalizeObs(BloomingMicrobeEnv(**env_kwargs))


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class ConfigResult:
    """All runs of one ablation cell, across seeds."""

    name: str
    use_replay: bool
    use_target_net: bool
    histories: list[TrainingHistory] = field(default_factory=list)
    grad_norms: list[list[float]] = field(default_factory=list)
    weight_norms: list[list[float]] = field(default_factory=list)
    final_greedy_returns: list[float] = field(default_factory=list)
    final_greedy_success: list[bool] = field(default_factory=list)
    # Spread (std) of the greedy state-value max_a Q(s,a) over a fixed grid of
    # states: near-zero means the learned value function is degenerate (flat).
    q_spreads: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Single run / per-config / full ablation
# ---------------------------------------------------------------------------

def _greedy_rollout(agent: DQNAgent, env: gym.Env, max_steps: int
                    ) -> tuple[float, bool]:
    """One greedy episode. The env is deterministic, so one rollout is exact."""
    obs, _ = env.reset()
    ep_return, steps, success = 0.0, 0, False
    while True:
        obs, reward, terminated, truncated, _ = env.step(
            agent.select_action(obs, greedy=True))
        ep_return += reward
        steps += 1
        if terminated:
            success = True
            break
        if truncated or steps >= max_steps:
            break
    return ep_return, success


def _q_spread(agent: DQNAgent, n_states: int = 256) -> float:
    """Std of the greedy value max_a Q(s,a) over a fixed grid of states.

    A near-zero spread means the network collapsed to an (almost) constant
    value function — it failed to *learn*, as opposed to diverging. Uses a
    deterministic grid so the diagnostic is comparable across configurations.
    """
    rng = np.random.default_rng(0)
    states = rng.random((n_states, agent.q_net.net[0].in_features),
                        dtype=np.float64).astype(np.float32)  # obs are in [0,1]
    values = np.array([agent.state_value(s) for s in states])
    return float(values.std())


def run_config(
    name: str,
    use_replay: bool,
    use_target_net: bool,
    env_factory: Callable[[], gym.Env],
    *,
    n_seeds: int,
    n_episodes: int,
    max_steps: int,
    eval_every: int,
    dqn_kwargs: Optional[dict] = None,
    progress: bool = False,
) -> ConfigResult:
    """Train one ablation cell across ``n_seeds`` seeds."""
    dqn_kwargs = dict(dqn_kwargs or {})
    result = ConfigResult(name, use_replay, use_target_net)

    for seed in range(n_seeds):
        env, eval_env = env_factory(), env_factory()
        agent = DQNAgent(
            n_state_features=env.observation_space.shape[0],
            n_actions=env.action_space.n,
            use_replay=use_replay,
            use_target_net=use_target_net,
            seed=seed,
            **dqn_kwargs,
        )
        history = train(
            agent, env, n_episodes,
            max_steps_per_episode=max_steps,
            eval_every=eval_every, eval_episodes=1,  # deterministic env
            eval_env=eval_env, eval_max_steps=max_steps,
            seed=seed, progress=progress,
        )
        ret, success = _greedy_rollout(agent, eval_env, max_steps)

        result.histories.append(history)
        result.grad_norms.append(list(agent.grad_norms))
        result.weight_norms.append(list(agent.weight_norms))
        result.final_greedy_returns.append(ret)
        result.final_greedy_success.append(success)
        result.q_spreads.append(_q_spread(agent))

    return result


def run_ablation(
    env_factory: Callable[[], gym.Env],
    *,
    n_seeds: int = 5,
    n_episodes: int = 600,
    max_steps: int = 250,
    eval_every: int = 25,
    configs: Optional[list[tuple[str, bool, bool]]] = None,
    dqn_kwargs: Optional[dict] = None,
    progress: bool = False,
    verbose: bool = True,
) -> dict[str, ConfigResult]:
    """Run every ablation cell on ``env_factory`` and return results by name."""
    configs = configs or ABLATION_CONFIGS
    results: dict[str, ConfigResult] = {}
    for name, use_replay, use_target_net in configs:
        if verbose:
            print(f"[ablation] {name:<14} "
                  f"(replay={use_replay}, target_net={use_target_net}) ...",
                  flush=True)
        res = run_config(
            name, use_replay, use_target_net, env_factory,
            n_seeds=n_seeds, n_episodes=n_episodes, max_steps=max_steps,
            eval_every=eval_every, dqn_kwargs=dqn_kwargs, progress=progress,
        )
        if verbose:
            rets = np.array(res.final_greedy_returns)
            succ = int(np.sum(res.final_greedy_success))
            print(f"           goal {succ}/{n_seeds} "
                  f"| median return {np.median(rets):+.0f} "
                  f"[{rets.min():+.0f}, {rets.max():+.0f}] "
                  f"| max |w| {max(max(w) for w in res.weight_norms):.1f} "
                  f"| median q-spread {np.median(res.q_spreads):.2f}",
                  flush=True)
        results[name] = res
    return results


# ---------------------------------------------------------------------------
# Aggregation for plotting
# ---------------------------------------------------------------------------

def eval_curve(result: ConfigResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean +/- std of the greedy eval return across seeds.

    Returns (episodes, mean, std), each of shape (n_evals,). The evaluation
    schedule is identical across seeds, so the snapshots line up directly.
    """
    episodes = np.asarray(result.histories[0].eval_episodes, dtype=float)
    curves = np.stack([np.asarray(h.eval_mean_returns, dtype=float)
                       for h in result.histories])  # (n_seeds, n_evals)
    return episodes, curves.mean(axis=0), curves.std(axis=0)


def eval_curve_median(result: ConfigResult
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Median and inter-quartile band of the greedy eval return across seeds.

    Returns (episodes, median, q25, q75). Preferred over mean/std when the
    across-seed distribution is bimodal (some seeds solve, others collapse),
    because a single outlier seed then dominates the mean and inflates the std.
    """
    episodes = np.asarray(result.histories[0].eval_episodes, dtype=float)
    curves = np.stack([np.asarray(h.eval_mean_returns, dtype=float)
                       for h in result.histories])  # (n_seeds, n_evals)
    return (episodes, np.median(curves, axis=0),
            np.percentile(curves, 25, axis=0), np.percentile(curves, 75, axis=0))


def training_curve(result: ConfigResult, smooth: int = 20
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean +/- std of the (smoothed) behaviour-policy return across seeds.

    Each seed's per-episode returns are smoothed with a trailing moving
    average of width ``smooth`` before aggregating, to expose the trend
    through the epsilon-greedy noise.
    """
    returns = np.stack([np.asarray(h.episode_returns, dtype=float)
                        for h in result.histories])  # (n_seeds, n_episodes)
    if smooth > 1:
        kernel = np.ones(smooth) / smooth
        returns = np.stack([np.convolve(r, kernel, mode="valid")
                            for r in returns])
    x = np.arange(returns.shape[1]) + (smooth if smooth > 1 else 0)
    return x, returns.mean(axis=0), returns.std(axis=0)


def stability_table(results: dict[str, ConfigResult]) -> str:
    """Compact robust summary per ablation cell.

    Reports the *success rate* and the *median* greedy return (robust to the
    bimodal across-seed distribution), the [min, max] range, the peak weight
    norm (fingerprint of divergence), and the median Q-spread (near-zero =
    degenerate, flat value function = failure to learn rather than divergence).
    """
    lines = [
        f"{'config':<14} {'goal':>6} {'median ret':>11} {'[min, max]':>16} "
        f"{'max |w|':>9} {'q-spread':>9}",
        "-" * 70,
    ]
    for name, res in results.items():
        rets = np.array(res.final_greedy_returns)
        succ = int(np.sum(res.final_greedy_success))
        n = len(res.final_greedy_returns)
        max_w = max(max(w) for w in res.weight_norms)
        qsp = float(np.median(res.q_spreads))
        lines.append(
            f"{name:<14} {succ:>3}/{n} {np.median(rets):>+11.1f} "
            f"[{rets.min():+7.0f},{rets.max():+7.0f}] {max_w:>9.2f} {qsp:>9.2f}")
    return "\n".join(lines)
