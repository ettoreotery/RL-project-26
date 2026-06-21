"""Shared plotting functions for the ablation study.

Used both by the notebook (inline display) and by
``code/results/scripts/make_figures.py`` (saving to file for the report).
Each function **builds and returns** a ``matplotlib.figure.Figure``:
it is up to the caller to show it (notebook) or save it to disk (make_figures).

Robust statistics throughout: the learning curves show the *median* across
seeds with an inter-quartile band, because the across-seed distribution is
bimodal (some seeds solve, others collapse) and a single outlier would
dominate a mean/std band.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ablation.ablation import eval_curve_median
from ablation.blooming_microbe import BloomingMicrobeEnv

# One colour per ablation cell, shared across all figures.
CONFIG_COLORS = {
    "Full DQN":      "#1b7837",   # green  — the textbook agent
    "No target net": "#e08214",   # orange — moving target
    "No replay":     "#3a6fb0",   # blue   — correlated updates
    "Vanilla NN-Q":  "#b2182b",   # red    — both pathologies
}


def eval_curves(results, title, *, figsize=(7.2, 4.3), colors=CONFIG_COLORS):
    """Learning curves: median + IQR band of the greedy return."""
    fig, ax = plt.subplots(figsize=figsize)
    for name, r in results.items():
        x, med, q25, q75 = eval_curve_median(r)
        c = colors[name]
        ax.plot(x, med, color=c, lw=2, label=name)
        ax.fill_between(x, q25, q75, color=c, alpha=0.15)
    ax.set_xlabel("training episode")
    ax.set_ylabel("greedy return (median, IQR band; 8 seeds)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    ax.axhline(0, color="k", lw=0.6, ls=":")
    return fig


def weight_norms(results, title, *, figsize=(7.2, 4.3), colors=CONFIG_COLORS):
    """L2 norm of the weights over time (mean +/- std across seeds, log scale)."""
    fig, ax = plt.subplots(figsize=figsize)
    for name, r in results.items():
        c = colors[name]
        L = min(len(w) for w in r.weight_norms)
        W = np.stack([np.asarray(w[:L]) for w in r.weight_norms])
        m, s = W.mean(0), W.std(0)
        xs = np.arange(L)
        ax.plot(xs, m, color=c, lw=2, label=name)
        ax.fill_between(xs, np.maximum(m - s, 1e-3), m + s, color=c, alpha=0.15)
    ax.set_yscale("log")
    ax.set_xlabel("learning step (update)")
    ax.set_ylabel(r"$\|\theta\|$ (weight norm)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=9)
    return fig


def qspread(results, title, *, figsize=(7.2, 3.4), colors=CONFIG_COLORS):
    """Median q-spread per configuration (horizontal bars, log scale).

    The q-spread is the standard deviation of max_a Q(s,a) over a fixed grid
    of states: near-zero = flat value function; very large = diverging values.
    """
    names = list(results.keys())
    meds = [float(np.median(results[n].q_spreads)) for n in names]
    cs = [colors[n] for n in names]
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(names[::-1], meds[::-1], color=cs[::-1], alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlabel("Q-value spread (std of max Q over 256 states, log scale)")
    ax.set_title(title)
    for bar, v in zip(bars, meds[::-1]):
        label = f"{v:.1f}" if v < 1e4 else f"{v:.1e}"
        ax.text(v * 2, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=9)
    return fig


def static_vs_blooming(static, blooming, *, figsize=(7.2, 4.3),
                       colors=CONFIG_COLORS):
    """Full DQN in the two environments, to isolate the cost of non-stationarity."""
    fig, ax = plt.subplots(figsize=figsize)
    for results, ls, lab in ((static, "-", "static"),
                             (blooming, "--", "blooming")):
        x, med, q25, q75 = eval_curve_median(results["Full DQN"])
        ax.plot(x, med, ls, color=colors["Full DQN"], lw=2,
                label=f"Full DQN — {lab}")
        ax.fill_between(x, q25, q75, color=colors["Full DQN"], alpha=0.12)
    ax.set_xlabel("training episode")
    ax.set_ylabel("greedy return (median, IQR band; 8 seeds)")
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_title("Full DQN: static vs blooming")
    ax.legend(loc="lower right")
    return fig


def bloom_field(bloom_step=5, *, figsize=(10, 2.9)):
    """Render of the toxin field before and after the bloom."""
    env = BloomingMicrobeEnv(bloom_step=bloom_step, render_mode="rgb_array")
    env.reset()
    pre = env.render()
    for _ in range(bloom_step):
        env.step(1)
    post = env.render()
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    for a, im, t in ((ax[0], pre, "Pre-bloom"), (ax[1], post, "Post-bloom")):
        a.imshow(im)
        a.set_title(t, fontsize=10)
        a.axis("off")
    return fig
