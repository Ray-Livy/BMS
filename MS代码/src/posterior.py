"""Weighted summaries, ArviZ credible intervals and density diagnostics."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d


def normalize(weights):
    weights = np.asarray(weights, dtype=float)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0 or not np.all(weights >= 0):
        raise ValueError("Invalid posterior weights")
    return weights / total


def ess(weights):
    w = normalize(weights)
    return 1 / np.dot(w, w)


def quantiles(samples, weights, p):
    order = np.argsort(samples)
    values, w = np.asarray(samples)[order], normalize(weights)[order]
    positive = w > 0
    values, w = values[positive], w[positive]
    return np.interp(p, np.cumsum(w) - w / 2, values)


def arviz_intervals(samples, weights, *probabilities):
    """Compute shortest contiguous HDIs from the empirical posterior using ArviZ."""
    from arviz_stats import hdi

    weights = normalize(weights)
    positive = weights > 0
    values, weights = np.asarray(samples)[positive], weights[positive]
    if np.any(weights != weights[0]):
        # Deterministic inverse-CDF resampling for legacy unequal-weight files.
        order = np.argsort(values)
        cdf = np.cumsum(weights[order])
        cdf /= cdf[-1]
        count = max(len(values), 20000)
        levels = (np.arange(count) + .5) / count
        values = values[order[np.searchsorted(cdf, levels)]]
    return [[hdi(values, prob=probability, method="nearest").tolist()]
            for probability in probabilities]


@dataclass(frozen=True)
class Density:
    edges: np.ndarray
    pdf: np.ndarray
    bandwidth: float

    @property
    def centers(self):
        return (self.edges[1:] + self.edges[:-1]) / 2

    @property
    def cdf(self):
        return np.r_[0, np.cumsum(self.pdf * np.diff(self.edges))]

    def hdi(self, mass=0.95):
        ranked = np.argsort(-self.pdf, kind="stable")
        probabilities = self.pdf * np.diff(self.edges)
        count = np.searchsorted(np.cumsum(probabilities[ranked]), mass) + 1
        included = np.zeros(len(self.pdf), dtype=bool)
        included[ranked[:count]] = True
        switches = np.flatnonzero(np.diff(np.r_[False, included, False]))
        return self.edges[switches].reshape(-1, 2).tolist()


def density(samples, weights, lower, upper, bins=4096):
    x = np.asarray(samples)
    w = normalize(weights)
    positive = x[w > 0]
    if positive.min() == positive.max():
        # A point posterior needs a representable interval for density and HDI.
        point = positive[0]
        step = 8 * np.spacing(max(abs(point), 1.))
        edges = np.array([max(lower, point - step), min(upper, point + step)])
        width = edges[1] - edges[0]
        return Density(edges, np.array([1 / width]), float(width))
    mean = np.dot(x, w)
    sd = np.sqrt(np.dot((x - mean) ** 2, w))
    # Evaluate the quartiles and grid bounds with one weighted sort.
    qlo, q1, q3, qhi = quantiles(x, w, [1e-7, 0.25, 0.75, 1 - 1e-7])
    scale = min(sd, (q3 - q1) / 1.349) if q3 > q1 else sd
    reference = max(0.9 * scale * ess(w) ** (-0.2), np.finfo(float).eps)
    # Trim only numerical tails from the density grid, while retaining actual
    # prior boundaries wherever the smoothing kernel reaches them.
    edges = np.linspace(max(lower, qlo - 7 * reference),
                        min(upper, qhi + 7 * reference), bins + 1)
    dx = edges[1] - edges[0]
    histogram = np.histogram(x, bins=edges, weights=w)[0]
    indices = np.searchsorted(edges, x, side="right") - 1
    use = (indices >= 0) & (indices < bins) & (w > 0)
    indices, local_w = indices[use], w[use]
    reflection = np.minimum(2 * indices + 1, 2 * (bins - indices) - 1)
    best_score = -np.inf
    for bandwidth in reference * np.array([0.125, 0.25, 0.5, 1.0]):
        sigma = max(bandwidth / dx, 0.5)
        smoothed = gaussian_filter1d(histogram, sigma, mode="reflect", truncate=6)
        radius = int(6 * sigma + 0.5)
        offsets = np.arange(-radius, radius + 1)
        kernel_sum = np.exp(-0.5 * (offsets / sigma) ** 2).sum()
        self_mass = (1 + np.exp(-0.5 * (reflection / sigma) ** 2)) / kernel_sum
        loo = np.maximum(smoothed[indices] - local_w * self_mass, 1e-300)
        score = np.dot(local_w, np.log(loo))
        if score > best_score:
            best_score = score
            kernel = smoothed
            selected = sigma * dx
    return Density(edges, normalize(kernel) / dx, selected)


def summary(samples, weights, estimate):
    x, w = np.asarray(samples), normalize(weights)
    mean = float(np.dot(x, w))
    p025, median, p975, p99 = quantiles(x, w, [0.025, 0.5, 0.975, 0.99])
    hdi90, hdi95 = arviz_intervals(x, w, .90, .95)
    return {
        "mean": mean,
        "sd": float(np.sqrt(np.dot((x - mean) ** 2, w))),
        "median": float(median),
        "p025": float(p025),
        "p50": float(median),
        "p975": float(p975),
        "p99": float(p99),
        "map": float(estimate.centers[np.argmax(estimate.pdf)]),
        "hdi90": hdi90,
        "hdi95": hdi95,
        "weighted_ess": float(ess(w)),
        "density_bandwidth": float(estimate.bandwidth),
    }
