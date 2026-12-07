"""Paired scrambled Sobol integration on the original prior cube."""
from concurrent.futures import ProcessPoolExecutor
import math
from multiprocessing import get_context
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from .checkpoints import Checkpoint
from .io_utils import object_hash, write_json
from .model_evaluation import paired_evidence_likelihood_for, transform_for_case
from .priors import MODELS, names, sampling_names, validate_priors
from .qmc_accumulators import Contribution, replicate_estimate


METHOD = "scrambled_sobol_conditional_minv_uniform_slope_oinv_ooa_v57"
VERSION = 2
QMC_SEED_OFFSETS = {"INV": 0, "SINV": 32, "KINV": 64, "OINV": 96, "MINV": 128}
PRODUCTION_QMC = dict(method=METHOD, initial_power=16, max_power=22, replicates=32,
                      conditional_relative_se_tolerance=.01, conditional_logz_stability_tolerance=.01,
                      required_stable_refinements=2, batch_size=65536, seed_base=930000,
                      max_parallel_models=4)


def targets(model, count):
    if model not in MODELS or count < 2:
        raise ValueError("A known model and at least two observations are required")
    if model == "MINV":
        return dict(target="anchor", full_indices=[], initial_indices=[], anchor_indices=list(range(1, count)))
    return dict(target="full_over_initial", full_indices=list(range(count)), initial_indices=[0], anchor_indices=[])


def paired_estimate(full, initial):
    full, initial = np.asarray(full, dtype=float), np.asarray(initial, dtype=float)
    log_full, full_rse = replicate_estimate(full)
    log_initial, initial_rse = replicate_estimate(initial)
    if log_full is None or log_initial is None:
        return log_full, full_rse, log_initial, initial_rse, None, None
    differences = np.exp(full - log_full) - np.exp(initial - log_initial)
    rse = math.sqrt(math.expm1(float(np.var(differences, ddof=1)) / len(differences)))
    return log_full, full_rse, log_initial, initial_rse, log_full - log_initial, rse


def _summarize(accumulators, seeds, power, durations, anchored):
    labels = ("anchor",) if anchored else ("full", "initial")
    rows = []
    for index, (seed, per_target) in enumerate(zip(seeds, accumulators)):
        row = dict(replicate_id=index + 1, seed=seed, power=power, points=1 << power,
                   elapsed_seconds=durations[index])
        for key in ("full", "initial", "anchor"):
            row[f"logZ_{key}"] = None
            for field in ("finite_likelihood_samples", "finite_likelihood_fraction", "contribution_ess",
                          "contribution_ess_fraction", "max_normalized_contribution",
                          "top_1pct_contribution_share", "top_5pct_contribution_share",
                          "top_10pct_contribution_share", "concentration_status"):
                row[f"{key}_{field}"] = None
        for label, contribution in zip(labels, per_target):
            row[f"logZ_{label}"] = contribution.log_mean()
            row.update({f"{label}_{key}": value for key, value in contribution.diagnostics().items()})
        numerator = row[f"logZ_{labels[0]}"]
        denominator = 0. if anchored else row["logZ_initial"]
        row["logZ_conditional"] = numerator - denominator if all(map(math.isfinite, (numerator, denominator))) else None
        rows.append(row)
    estimates = {name: np.array([row[f"logZ_{name}"] for row in rows]) for name in labels}
    if anchored:
        anchor, rse = replicate_estimate(estimates["anchor"])
        full = initial = full_rse = initial_rse = None
        logz = anchor
    else:
        full, full_rse, initial, initial_rse, logz, rse = paired_estimate(estimates["full"], estimates["initial"])
        anchor = None
    valid = all(row["logZ_conditional"] is not None for row in rows) and all(
        value is not None and math.isfinite(value) for value in
        ((anchor, logz, rse) if anchored else (full, initial, logz, full_rse, initial_rse, rse)))
    concentration = ("CONCENTRATION_WARNING"
                     if any(row[f"{name}_concentration_status"] == "CONCENTRATION_WARNING"
                            for row in rows for name in labels)
                     else "OK" if valid else "NOT_EVALUATED")
    return dict(logZ_full=full, logZ_initial=initial, logZ_anchor=anchor, logZ_conditional=logz,
                full_relative_se=full_rse, initial_relative_se=initial_rse, conditional_relative_se=rse,
                concentration_status=concentration, replicates=rows, numerically_valid=valid)


def _checkpoint_state(result, history, accumulators, stable, durations):
    state = dict(result=result, history=history, stable_refinements=stable, durations=durations,
                 accumulators=[])
    for ri, row in enumerate(accumulators):
        state["accumulators"].append([])
        for ci, contribution in enumerate(row):
            name = f"top_{ri}_{ci}"
            state[name] = contribution.top
            fields = {key: value for key, value in vars(contribution).items() if key != "top"}
            state["accumulators"][ri].append(dict(fields, top=name))
    return state


def integrate(loglike, dimension, model, settings, *, checkpoint=None):
    """Evaluate one transform/likelihood call per batch across all targets."""
    begin = perf_counter_ns()
    cfg = settings
    seeds = [cfg["seed_base"] + QMC_SEED_OFFSETS[model] + i for i in range(cfg["replicates"])]
    engines = [qmc.Sobol(d=dimension, scramble=True, seed=seed) for seed in seeds]
    anchored = model == "MINV"
    result, history, stable, processed = None, [], 0, 0
    durations = [0.] * len(seeds)
    capacity = ((1 << cfg["max_power"]) + 9) // 10
    accumulators = [[Contribution(capacity) for _ in range(1 if anchored else 2)] for _ in seeds]
    state = None if checkpoint is None else checkpoint.state
    prior_power = cfg["initial_power"] - 1
    if state is not None:
        result, history, stable = state["result"], state["history"], state["stable_refinements"]
        durations = state["durations"]
        prior_power, processed = result["power"], result["samples_per_replicate"]
        if result["status"] != "QMC_REFINING":
            return dict(result, seconds=(perf_counter_ns() - begin) / 1e9, worker_pid=os.getpid(), resumed=True)
        for engine in engines:
            engine.fast_forward(processed)
        accumulators = [
            [Contribution(**{key: (-math.inf if value == "-Infinity" else value)
                              for key, value in fields.items() if key != "top"}, top=state[fields["top"]])
             for fields in row] for row in state["accumulators"]
        ]
    for power in range(prior_power + 1, cfg["max_power"] + 1):
        end = 1 << power
        for ri, (engine, accum) in enumerate(zip(engines, accumulators)):
            start = perf_counter_ns()
            for cursor in range(processed, end, cfg["batch_size"]):
                points = engine.random(min(cfg["batch_size"], end - cursor))
                values = loglike(points)
                if len(values) != len(accum):
                    raise ValueError("QMC likelihood returned the wrong number of targets")
                for contribution, vector in zip(accum, values):
                    if np.shape(vector) != (len(points),):
                        raise ValueError("QMC likelihood returned the wrong number of values")
                    contribution.add(vector)
            durations[ri] += (perf_counter_ns() - start) / 1e9
        current = _summarize(accumulators, seeds, power, durations, anchored)
        previous = None if result is None else result["logZ_conditional"]
        logz = current["logZ_conditional"]
        delta = abs(logz - previous) if logz is not None and previous is not None else None
        passed = (current["numerically_valid"] and delta is not None
                  and current["conditional_relative_se"] <= cfg["conditional_relative_se_tolerance"]
                  and delta <= cfg["conditional_logz_stability_tolerance"])
        stable = stable + 1 if passed else 0
        status = "QMC_REFINING"
        if stable >= cfg["required_stable_refinements"]:
            status = "QMC_CONVERGED"
        elif power == cfg["max_power"]:
            status = "QMC_NOT_CONVERGED" if current["numerically_valid"] else "QMC_INVALID"
        history.append(dict(power=power, logZ_conditional=logz, logZ_delta=delta,
                            conditional_relative_se=current["conditional_relative_se"],
                            stable_refinements=stable, status=status))
        result = dict(current, status=status, power=power, samples_per_replicate=end,
                      total_parameter_points=end * len(seeds), stable_refinements=stable,
                      seed_block=seeds, logZ_delta=delta, history=history)
        processed = end
        if checkpoint is not None:
            checkpoint.save(_checkpoint_state(result, history, accumulators, stable, durations))
        if status != "QMC_REFINING":
            break
    return dict(result, seconds=(perf_counter_ns() - begin) / 1e9, worker_pid=os.getpid(),
                resumed=state is not None)


def effective_batch_size(maximum, observations):
    limit = min(maximum, max(1, 1_000_000 // observations))
    return 1 << (limit.bit_length() - 1)


def checkpoint_identity(provenance, model, cfg, observations):
    return dict(**provenance, model=model, method=METHOD, version=VERSION,
                batch_size=effective_batch_size(cfg["batch_size"], observations),
                seed_block_start=cfg["seed_base"] + QMC_SEED_OFFSETS[model])


def run_model_qmc(model, folder, settings, data, provenance, resume):
    started = perf_counter_ns()
    cfg = dict(settings["qmc_evidence"])
    priors = settings["priors"]
    validate_priors(priors)
    identity = dict(checkpoint_identity(provenance, model, cfg, len(data.t)),
                    parameter_order=names(model), prior_sha256=object_hash(priors))
    cfg["batch_size"] = identity["batch_size"]
    transform = transform_for_case(model, data, priors)
    likelihood = paired_evidence_likelihood_for(model, data, priors)
    checkpoint = Checkpoint(folder, identity, resume)
    try:
        with threadpool_limits(limits=1):
            result = integrate(lambda points: likelihood(transform(points)), len(sampling_names(model)),
                               model, cfg, checkpoint=checkpoint)
    except Exception as error:
        result = dict(status="QMC_INVALID", error=str(error), replicates=[], worker_pid=os.getpid(),
                      seconds=(perf_counter_ns() - started) / 1e9)
    result.update(model=model, evidence_method=METHOD, **targets(model, len(data.t)),
                  batch_size=cfg["batch_size"], started_ns=started, ended_ns=perf_counter_ns())
    write_json(folder / "run.json", result)
    return result


def run_all_qmc(output: Path, settings, data, provenance, resume):
    start = perf_counter_ns()
    rows = []
    with ProcessPoolExecutor(max_workers=settings["qmc_evidence"]["max_parallel_models"],
                             mp_context=get_context("spawn")) as pool:
        futures = {m: pool.submit(run_model_qmc, m, output / "qmc_runs" / m, settings,
                                  data, provenance, resume) for m in MODELS}
        for model, future in futures.items():
            try:
                rows.append(future.result())
            except Exception as error:
                rows.append(dict(model=model, evidence_method=METHOD, status="QMC_INVALID",
                                 **targets(model, len(data.t)), error=str(error), replicates=[]))
    return rows, (perf_counter_ns() - start) / 1e9
