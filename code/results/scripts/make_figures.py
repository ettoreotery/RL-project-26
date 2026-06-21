"""Regenerate the report figures from the cached results.

Thin wrapper: the plotting logic lives in ``ablation.plots`` (shared with the
notebook); this script only loads the cached results, calls those functions,
and saves the figures the report embeds.

Run with the project venv after run_experiments.py:
    python code/results/scripts/make_figures.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent                  # code/results/scripts/
_PROJ = _HERE.parent.parent.parent                       # project root
sys.path.insert(0, str(_PROJ))                           # -> import rlc
sys.path.insert(0, str(_PROJ / "code"))                  # -> import ablation

from ablation import plots

FIG = _HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 11, "savefig.bbox": "tight"})

load = lambda n: pickle.load(open(_HERE.parent / "logs" / n, "rb"))
S = load("ablation_static.pkl")["results"]
B = load("ablation_blooming.pkl")["results"]
BLOOM_STEP = load("ablation_blooming.pkl")["meta"]["bloom_step"]


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


# Learning curves and weight norms (the report's quantitative figures).
save(plots.eval_curves(S, "Static environment"), "static_eval.png")
save(plots.eval_curves(B, f"Blooming environment (at step {BLOOM_STEP})"),
     "blooming_eval.png")
save(plots.weight_norms(S, "Static environment — weight norm (log scale)"),
     "static_wnorm.png")
save(plots.weight_norms(B, "Blooming environment — weight norm (log scale)"),
     "blooming_wnorm.png")

# Environment: the toxin field before and after the bloom.
save(plots.bloom_field(bloom_step=5), "env_bloom.png")

print("figures written to", FIG)
