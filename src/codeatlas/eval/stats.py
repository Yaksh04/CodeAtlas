"""Is a difference between two runs bigger than the noise from which questions were asked?"""

from __future__ import annotations

import random
from collections.abc import Sequence

from codeatlas.eval.metrics import mean


def paired_bootstrap(
    differences: Sequence[float], resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """``(mean, low, high)``: the mean per-question difference and its 95% interval, from
    resampling the questions with replacement. Deterministic for a given seed."""
    if not differences:
        raise ValueError("no differences to resample")
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(resamples))
    low = means[int(0.025 * resamples)]
    high = means[min(resamples - 1, int(0.975 * resamples))]
    return mean(differences), low, high
