"""Weighted posterior diagnostics for the independent-seed review."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from src.diagnostics import boundary_mass
from src.posterior import Density, normalize, quantiles, summary
from src.priors import posterior_parameter_bounds


def domains(model, data, priors=None):
    return posterior_parameter_bounds(model, data, priors)


PHYSICAL_VALIDITY_RULE = "tf > t_last"
NO_VALID_MASS = "NO_PHYSICALLY_VALID_POSTERIOR_MASS"
LOW_VALID_ESS = 20
LOW_VALID_MASS = .05


def physical_validity(tf_samples, weights, t_last):
    """Split normalized full posterior mass and normalize the future subset."""
    tf = np.asarray(tf_samples, dtype=float)
    weights = normalize(weights)
    if tf.ndim != 1 or tf.shape != weights.shape or not np.isfinite(tf).all() or not np.isfinite(t_last):
        raise ValueError("Invalid failure times or posterior weight shape")
    valid_mask = tf > t_last
    valid_mass = float(weights[valid_mask].sum())
    invalid_mass = float(weights[~valid_mask].sum())
    if not np.isclose(valid_mass + invalid_mass, 1., rtol=0, atol=1e-12):
        raise ValueError("Posterior validity masses do not sum to one")
    total_mass = valid_mass + invalid_mass
    valid_mass, invalid_mass = valid_mass / total_mass, invalid_mass / total_mass
    conditional_weights = normalize(weights[valid_mask]) if valid_mass > 0 else np.array([])
    valid_ess = float(1 / np.dot(conditional_weights, conditional_weights)) if valid_mass else 0.
    return dict(
        valid_mask=valid_mask, conditional_weights=conditional_weights,
        valid_mass=valid_mass, invalid_mass=invalid_mass,
        valid_sample_count=int(valid_mask.sum()), invalid_sample_count=int((~valid_mask).sum()),
        valid_weight_ess=valid_ess,
        status=(NO_VALID_MASS if valid_mass == 0 else
                "LOW_VALID_WEIGHT_ESS" if valid_ess < LOW_VALID_ESS else "OK"),
    )


def masses(sample, weights, estimate, segments):
    cdf = estimate.cdf
    grid_mass = [
        float(np.interp(high, estimate.edges, cdf) - np.interp(low, estimate.edges, cdf))
        for low, high in segments
    ]
    empirical = [
        float(weights[(sample >= low) & (sample <= high)].sum())
        for low, high in segments
    ]
    return grid_mass, empirical


def describe(model, parameter, sample, weights, estimate):
    stats = summary(sample, weights, estimate)
    p05, p95 = quantiles(sample, weights, [.05,.95])
    segments90 = stats["hdi90"]
    grid, empirical = masses(sample, weights, estimate, stats["hdi95"])
    grid90, empirical90 = masses(sample, weights, estimate, segments90)
    return dict(model=model, parameter=parameter, **stats, q05=float(p05), q95=float(p95),
                eti90=[float(p05),float(p95)], eti95=[stats["p025"],stats["p975"]],
                hdi90_grid_mass=grid90, hdi90_empirical_mass=empirical90,
                hdi95_grid_mass=grid, hdi95_empirical_mass=empirical,
                hdi95_grid_mass_total=sum(grid), hdi95_empirical_mass_total=sum(empirical),
                weighted_rows=len(sample))


def oinv_posterior_monotonicity(samples, weights, data):
    """Summarize the minimum OOA-to-failure decline rate among positive-weight posterior rows."""
    positive = weights > 0
    from src.pymc_backend.oinv_stable import margin64
    margin = margin64(samples[positive], data)
    finite = np.isfinite(margin)
    p01, median = quantiles(margin[finite], weights[positive][finite], [.01, .5]) if finite.any() else (None, None)
    return dict(
        positive_weight_draws=len(margin),
        nonpositive_draws=int(np.sum(finite & (margin <= 0.0))),
        nonfinite_draws=int(np.sum(~finite)),
        minimum=float(margin[finite].min()) if finite.any() else None,
        p01=float(p01) if p01 is not None else None,
        median=float(median) if median is not None else None,
    )


def posterior_boundary(model, parameter, sample, weights, domain):
    window = "induced_tf_support" if model == "MINV" and parameter == "tf" else "uniform_prior_support"
    low, high = boundary_mass(sample, weights, *domain)
    lo, hi = domain
    limits = [lo+.01*(hi-lo), hi-.01*(hi-lo)]
    flag = max(low,high) >= .10
    return dict(model=model, parameter=parameter, window=window, cutoffs=limits,
                lower_mass=low, upper_mass=high, boundary_flag=flag)


def peak_case(sample, weights, estimate, settings):
    values = estimate.pdf
    # Pad by zero so a monotone density can have a legitimate boundary mode.
    indices, _ = find_peaks(np.r_[0.,values,0.],
                            prominence=settings["prominence_fraction"] * values.max())
    indices = indices - 1
    cuts = [0] + [int(a + np.argmin(values[a:b+1]) + 1)
                  for a,b in zip(indices[:-1],indices[1:])] + [len(values)]
    peaks = []
    for number, (index,left,right) in enumerate(zip(indices,cuts[:-1],cuts[1:])):
        lo,hi = estimate.edges[[left,right]]
        # Use the full posterior tails in the two outermost basins.
        keep = (sample >= lo) & (sample < hi)
        if number == 0:
            keep |= sample < lo
        if number == len(indices) - 1:
            keep |= sample >= hi
        mass = float(weights[keep].sum())
        if mass >= settings["major_basin_mass_fraction"]:
            peaks.append(dict(position=float(estimate.centers[index]), mass=mass, grid_basin=[float(lo),float(hi)],
                              density=float(values[index])))
    return peaks


def sensitivity(model, parameter, sample, weights, estimate, settings):
    result, curves = [], []
    step = float(np.diff(estimate.edges)[0])
    histogram = np.histogram(sample, bins=estimate.edges, weights=weights)[0]
    for factor in settings["sensitivity_bandwidth_factors"]:
        if factor == 1:
            varied = estimate
        else:
            bandwidth = max(.5*step, factor*estimate.bandwidth)
            smoothed = gaussian_filter1d(histogram, bandwidth/step, mode="reflect", truncate=6)
            varied = Density(estimate.edges, normalize(smoothed)/step, bandwidth)
        hdi = varied.hdi(.95)
        grid, empirical = masses(sample, weights, varied, hdi)
        result.append(dict(model=model, parameter=parameter, factor=factor, grid_step=step,
                           bandwidth=float(varied.bandwidth), peaks=peak_case(sample,weights,varied,settings),
                           hdi95=hdi, hdi95_grid_segment_mass=grid, hdi95_empirical_segment_mass=empirical,
                           grid_mass_total=sum(grid), empirical_mass_total=sum(empirical)))
        curves.append(varied)
    return result, curves


def compare_peaks(a, b, position_limit, mass_limit_pp):
    pa,pb = a["peaks"],b["peaks"]
    if not pa or len(pa) != len(pb):
        return dict(peak_counts=[len(pa),len(pb)], peak_position_max_difference=None,
                    peak_mass_max_difference_pp=None, peaks_pass=False)
    position_difference = max(abs(x["position"] - y["position"]) for x, y in zip(pa, pb))
    mass_difference = max(100 * abs(x["mass"] - y["mass"]) for x, y in zip(pa, pb))
    return dict(
        peak_counts=[len(pa), len(pb)],
        peak_position_max_difference=position_difference,
        peak_mass_max_difference_pp=mass_difference,
        peaks_pass=position_difference <= position_limit and mass_difference <= mass_limit_pp,
    )
