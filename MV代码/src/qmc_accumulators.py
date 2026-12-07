"""Log-domain QMC contribution accumulation inherited from V5.2."""

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

TOP_PERCENTS = (1, 5, 10)


def replicate_estimate(log_estimates: np.ndarray) -> tuple[float | None, float | None]:
    """Combine equal-size replicates and estimate relative SE on the linear scale."""
    best = float(np.max(log_estimates))
    if best == -math.inf:
        return None, None
    scaled = np.exp(log_estimates - best)
    mean = float(scaled.mean())
    return best + math.log(mean), float(scaled.std(ddof=1) / (math.sqrt(len(scaled)) * mean))


@dataclass
class Contribution:
    """Accumulate exact diagnostics, retaining only the largest 10% at max budget."""

    capacity: int
    peak: float = -math.inf
    scaled_sum: float = 0.
    scaled_square_sum: float = 0.
    count: int = 0
    hits: int = 0
    top: np.ndarray = field(default_factory=lambda: np.empty(0))

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or np.any(np.isnan(values) | np.isposinf(values)):
            raise ValueError("QMC likelihood must return one finite value or -inf per point")
        self.count += values.size
        positive = values[np.isfinite(values)]
        self.hits += positive.size
        if not positive.size:
            return
        peak = max(self.peak, float(positive.max()))
        with np.errstate(over="ignore", under="ignore"):
            scale = math.exp(self.peak - peak)
            weights = np.exp(positive - peak)
            self.scaled_sum = self.scaled_sum * scale + float(weights.sum())
            self.scaled_square_sum = self.scaled_square_sum * scale**2 + float(np.square(weights).sum())
        self.peak = peak
        if self.top.size == self.capacity:
            positive = positive[positive > self.top[0]]
        if positive.size:
            pool = np.concatenate((self.top, positive))
            cut = pool.size - self.capacity
            self.top = np.partition(pool, cut)[cut:].copy() if cut >= 0 else pool

    def log_mean(self) -> float:
        return self.peak + math.log(self.scaled_sum / self.count) if self.hits else -math.inf

    def diagnostics(self) -> dict[str, Any]:
        ess = self.scaled_sum**2 / self.scaled_square_sum if self.hits else None
        maximum = 1. / self.scaled_sum if self.hits else None
        top = np.sort(self.top)[::-1]
        shares = {}
        with np.errstate(over="ignore", under="ignore"):
            for percent in TOP_PERCENTS:
                size = (self.count * percent + 99) // 100
                shares[f"top_{percent}pct_contribution_share"] = (
                    min(1., float(np.exp(top[:size] - self.peak).sum()) / self.scaled_sum)
                    if self.hits else None
                )
        fraction = ess / self.count if ess is not None else None
        if ess is None:
            status = "NOT_EVALUATED"
        else:
            status = ("CONCENTRATION_WARNING" if fraction < .01 or maximum > .01
                      or shares["top_1pct_contribution_share"] >= .5 else "OK")
        return dict(finite_likelihood_samples=self.hits, finite_likelihood_fraction=self.hits / self.count,
                    contribution_ess=ess, contribution_ess_fraction=fraction,
                    max_normalized_contribution=maximum, concentration_status=status, **shares)


