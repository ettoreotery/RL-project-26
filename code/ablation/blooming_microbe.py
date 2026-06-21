"""Blooming microbe environment — a non-stationary variant of the realistic
microbe for the DQN ablation study.

This is a thin subclass of :class:`RealisticMicrobeEnv` that introduces a
*within-episode* distribution shift: for the first ``bloom_step`` steps of
every episode the dish carries only its baseline toxin sources, but at step
``bloom_step`` a new toxin source suddenly *blooms* — a fresh Gaussian source
switches on, typically right across the microbe's usual route to the goal.

The bloom is deliberately **not observable**: the observation stays
``(x, y, vx, vy)``, with no flag signalling the event (mirroring the
"hidden event" challenging variant of the Traffic-Controller project idea).
The agent therefore cannot condition on the bloom directly; a robust policy
must hedge against it, and a value function that bootstraps from a moving
target is stressed exactly when the reward landscape jumps.

"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from rlc.envs.realistic_microbe import RealisticMicrobeEnv


class BloomingMicrobeEnv(RealisticMicrobeEnv):
    """Realistic microbe whose toxin field jumps mid-episode.

    Parameters
    ----------
    bloom_step : int
        Number of steps after ``reset`` at which the bloom switches on. For
        every episode, steps ``1 .. bloom_step - 1`` see only the baseline
        toxin sources; from step ``bloom_step`` onward the bloom sources are
        added to the field. Must be positive.
    bloom_centers : sequence of (x, y)
        Centres of the toxin sources that switch on at the bloom step. They
        share the parent's ``toxic_sigma`` width. Default: a single source at
        the centre of the dish, astride the start->goal route.
    **kwargs
        Forwarded to :class:`RealisticMicrobeEnv` (geometry, drag, thrust,
        reward weights, render mode, ...).
    """

    def __init__(
        self,
        bloom_step: int = 30,
        bloom_centers: tuple[tuple[float, float], ...] = ((6.5, 3.0),),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        if int(bloom_step) < 1:
            raise ValueError(f"bloom_step must be positive, got {bloom_step}.")
        self.bloom_step = int(bloom_step)
        self._bloom_centers = tuple((float(cx), float(cy))
                                    for cx, cy in bloom_centers)

        # Snapshot the baseline sources (what the parent validated against),
        # so reset can restore them and step can append the bloom to them.
        self._base_centers = tuple(self.toxic_centers)

        # Validate bloom geometry: in bounds, and not burying start/goal once
        # active (which would make the task ill-posed in the second phase).
        for cx, cy in self._bloom_centers:
            if not (0 <= cx <= self.width and 0 <= cy <= self.height):
                raise ValueError(
                    f"bloom center ({cx}, {cy}) is out of bounds.")
        self.toxic_centers = self._base_centers + self._bloom_centers
        try:
            for name, p in (("start_pos", self.start_pos),
                            ("goal_center", self.goal_center)):
                c = self.toxin_concentration(p)
                if c > 0.5:
                    raise ValueError(
                        f"with the bloom active, {name} sits in high toxin "
                        f"concentration ({c:.2f}); move the bloom source.")
        finally:
            self.toxic_centers = self._base_centers

        # Episode-local step counter and bloom state.
        self._t: int = 0
        self._bloom_active: bool = False

    # ------------------------------------------------------------------
    # Gymnasium API (only the non-stationarity hooks are overridden)
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        self._t = 0
        self._bloom_active = False
        # Start every episode in the baseline (pre-bloom) toxin field.
        self.toxic_centers = self._base_centers
        self._background = None  # force the render to reflect the field
        return obs, info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._t += 1
        # The bloom switches on exactly once, at step ``bloom_step``. Mutating
        # the source set before delegating means this very step's reward (and
        # any render) already feels the bloom.
        if not self._bloom_active and self._t >= self.bloom_step:
            self._bloom_active = True
            self.toxic_centers = self._base_centers + self._bloom_centers
            self._background = None

        obs, reward, terminated, truncated, info = super().step(action)
        info["bloom_active"] = self._bloom_active
        info["t"] = self._t
        return obs, reward, terminated, truncated, info
