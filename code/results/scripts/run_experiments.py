"""Run the DQN ablation study and cache the results.

Two experiments, both on the same 2x2 design (replay x target network):

  1. STATIC   — the stationary RealisticMicrobeEnv. Baseline ablation.
  2. BLOOMING — the BloomingMicrobeEnv, whose toxin field jumps at step BLOOM_STEP
                of every episode. BLOOM_STEP is set *below* the length of the
                converged solution, so the bloom actually perturbs the greedy
                trajectory (it is not merely "out-run").

Methodological notes:
  * The "no replay" ablation draws the most recent *consecutive* minibatch
    (same batch size and reuse as full DQN), so it isolates decorrelation alone.
  * We report success rate and median (robust to the bimodal across-seed
    distribution), not just mean +/- std.

Results are pickled to results/ for the notebook/report. Re-run to regenerate.
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

# Path bootstrap: `rlc` (course code, unmodified) and `ablation` (mine).
_HERE = Path(__file__).resolve().parent                  # code/results/scripts/
_PROJ = _HERE.parent.parent.parent                       # project root
sys.path.insert(0, str(_PROJ))                           # -> import rlc
sys.path.insert(0, str(_PROJ / "code"))                  # -> import ablation

from ablation.ablation import (
    make_static_env, make_blooming_env, run_ablation, stability_table,
)

# Experimental protocol.
N_SEEDS = 8
N_EPISODES = 500
MAX_STEPS = 150
EVAL_EVERY = 25
BLOOM_STEP = 12   # < converged solution length (~20-30), so the bloom truly bites

RESULTS_DIR = Path(__file__).resolve().parent.parent / "logs"
RESULTS_DIR.mkdir(exist_ok=True)


def main() -> None:
    t0 = time.time()
    meta = dict(n_seeds=N_SEEDS, n_episodes=N_EPISODES, max_steps=MAX_STEPS,
                eval_every=EVAL_EVERY, bloom_step=BLOOM_STEP)

    print("=" * 72)
    print("ABLATION 1/2 — STATIC realistic microbe (baseline)")
    print(f"  seeds={N_SEEDS} episodes={N_EPISODES} max_steps={MAX_STEPS}")
    print("=" * 72)
    static = run_ablation(
        make_static_env,
        n_seeds=N_SEEDS, n_episodes=N_EPISODES,
        max_steps=MAX_STEPS, eval_every=EVAL_EVERY,
    )
    print("\n" + stability_table(static) + "\n")

    print("=" * 72)
    print("ABLATION 2/2 — BLOOMING microbe (non-stationary stress test)")
    print(f"  toxin source blooms at step {BLOOM_STEP} of every episode")
    print("=" * 72)
    blooming = run_ablation(
        lambda: make_blooming_env(bloom_step=BLOOM_STEP),
        n_seeds=N_SEEDS, n_episodes=N_EPISODES,
        max_steps=MAX_STEPS, eval_every=EVAL_EVERY,
    )
    print("\n" + stability_table(blooming) + "\n")

    with open(RESULTS_DIR / "ablation_static.pkl", "wb") as f:
        pickle.dump(dict(results=static, meta=meta), f)
    with open(RESULTS_DIR / "ablation_blooming.pkl", "wb") as f:
        pickle.dump(dict(results=blooming, meta=meta), f)

    print(f"Saved results to {RESULTS_DIR}/  (elapsed {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
