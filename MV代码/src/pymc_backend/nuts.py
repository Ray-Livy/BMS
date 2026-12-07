"""Native PyMC NUTS with independent chains and a physical-parameter posterior export."""
from itertools import combinations
import os
from time import perf_counter_ns
import traceback

import numpy as np
from scipy.stats import wasserstein_distance

from src.checkpoints import write_npz
from src.io_utils import digest, read, require, table, write_json
from src.model_evaluation import paired_evidence_likelihood_for, posterior_observation_indices
from src.priors import _transform, case_bounds, minv_tf_from_q, names, sampling_names, tf_bounds
from .settings import METHOD, PACKAGE, THRESHOLDS, VERSION


def sampling_seeds(seed, chains):
    return [int(rng.integers(2**30)) for rng in np.random.default_rng(seed).spawn(chains)]


def compile_mode(model):
    import pytensor
    from pytensor.compile.mode import Mode

    require(pytensor.config.floatX == "float64", "Expected PyTensor float64")
    # Use the strict floating-point compilation mode for OINV.
    if model == "OINV":
        from .tensor_ops import strict_numba_mode
        return strict_numba_mode()
    return Mode(linker="numba", optimizer="fast_run")


def _initial_points(model, data, priors, cfg):
    from .parameter_transforms import inverse

    lo, hi = case_bounds(model, data, priors)
    scores = paired_evidence_likelihood_for(model, data, priors)
    sources = np.random.SeedSequence([cfg["seeds"][model], 1]).spawn(cfg["chains"])
    choices, receipts = [], []
    for source in sources:
        cube = np.random.default_rng(source).random((4096, len(lo)))
        physical = _transform(cube, lo, hi)
        ll = scores(physical)[0]
        valid = np.flatnonzero(np.isfinite(ll))
        require(len(valid) >= 8, f"{model}: insufficient legal initialization candidates")
        best = valid[np.argsort(ll[valid])[-min(32, len(valid)):]]
        if choices:
            distances = np.linalg.norm(cube[best, None] - np.stack(choices)[None], axis=-1)
            i = best[np.argmax(distances.min(axis=1))]
        else:
            i = best[-1]
        choices.append(cube[i])
        z = inverse(model, physical[i], data, priors)
        receipts.append(dict(initial_z=z.tolist(), initial_physical=dict(zip(names(model), physical[i].tolist())),
                             initialization_spawn_key=list(source.spawn_key), initial_log_likelihood=float(ll[i])))
    require(len({tuple(row["initial_z"]) for row in receipts}) == cfg["chains"],
            f"{model}: duplicate chain initial points")
    return receipts


def diagnostic_blockers(parameters, chains, stability, expected_chains):
    limits = THRESHOLDS
    blockers = []
    if len(chains) != expected_chains:
        blockers.append("INCOMPLETE_CHAINS")
    for key, bound, condition in (
        ("rhat", limits["max_rhat"], float.__le__),
        ("bulk_ess", limits["min_bulk_ess"], float.__ge__),
        ("tail_ess", limits["min_tail_ess"], float.__ge__),
    ):
        if any(row.get(key) is None or not np.isfinite(row[key]) or not condition(float(row[key]), bound)
               for row in parameters.values()):
            blockers.append(key.upper())
    for key, bound, condition in (
        ("bfmi", limits["min_bfmi"], float.__ge__),
        ("divergences", limits["max_divergences"], float.__le__),
        ("max_depth_fraction", limits["max_depth_fraction"], float.__le__),
    ):
        if any(row.get(key) is None or not np.isfinite(row[key]) or not condition(float(row[key]), bound)
               for row in chains):
            blockers.append(key.upper())
    blockers.extend(stability.get("blockers", ["MIXING_NOT_EVALUATED"]))
    return blockers


def _diagnose(posterior, stats, unit, chains, model, data, priors):
    from arviz_stats import bfmi, ess, mcse, rhat
    from src.posterior_modes import marginal_modes

    parameters = {}
    for key in posterior:
        if key.startswith("z"):
            continue
        values = posterior[key].values
        parameters[key] = dict(rhat=float(rhat(values)), bulk_ess=float(ess(values, method="bulk")),
                               tail_ess=float(ess(values, method="tail", prob=.05)),
                               mcse_mean=float(mcse(values, method="mean")),
                               mcse_sd=float(mcse(values, method="sd")))
    energy = bfmi(stats["energy"].values)
    for i, row in enumerate(chains):
        depth = stats["tree_depth"].values[i]
        row.update(bfmi=float(energy[i]), divergences=int(stats["diverging"].values[i].sum()),
                   max_tree_depth=int(depth.max()), mean_tree_depth=float(depth.mean()),
                   max_depth_fraction=float(stats["reached_max_treedepth"].values[i].mean()),
                   sampling_seconds=float(stats["perf_counter_diff"].values[i].sum()))
    dimensions = unit.shape[-1]
    pooled = unit.reshape(-1, dimensions)
    modes = marginal_modes(unit, pooled)
    blockers = ["MODE_OMISSION_FLAG"] if any(row["omission_flag"] for row in modes) else []
    distance = float(max(wasserstein_distance(x, y) for a, b in combinations(unit, 2)
                         for x, y in zip(a.T, b.T)))
    quantile_range = float(np.ptp(np.quantile(unit, [.025, .5, .975], axis=1), axis=1).max())
    if distance > .03 or quantile_range > .05:
        blockers.append("CHAIN_MIXING")
    tail_probabilities = [.95, .99]
    tf_low, tf_high = tf_bounds(data, priors)
    tf = (minv_tf_from_q(posterior["q"].values, data, support=(tf_low, tf_high))
          if model == "MINV" else posterior["tf"].values)
    tf_unit = (tf - tf_low) / (tf_high - tf_low)
    tf_tail = np.quantile(tf_unit, tail_probabilities, axis=1)
    tail_range = float(np.ptp(tf_tail, axis=1).max())
    if tail_range > .05:
        blockers.append("TF_TAIL_MIXING")
    tail_ess = ({str(prob): float(ess(tf, method="quantile", prob=prob))
                 for prob in tail_probabilities} if model == "MINV" else {})
    return parameters, dict(passed=not blockers, blockers=blockers, mode_diagnostics=modes,
                            multimodal_limitation="MULTIMODAL_LIMITATION_CONFIRMED",
                            max_pairwise_wasserstein_unit=distance,
                            max_quantile_difference_unit=quantile_range,
                            max_tf_tail_difference_prior_fraction=tail_range, minv_tf_tail_ess=tail_ess)


def run_model(model, folder, settings, data, provenance, resume=False):
    started = perf_counter_ns()
    cfg = settings["posterior_sampling"]
    priors = settings["priors"]
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "run.json"
    if resume and receipt.is_file():
        saved = read(receipt)
        if (saved.get("provenance") == provenance and saved.get("sampler_config") == cfg
                and saved.get("posterior_sampler_method") == METHOD
                and saved.get("parameter_order") == names(model)
                and saved.get("status") in {"MCMC_CONVERGED", "POSTERIOR_PROVISIONAL"}
                and all((folder / name).is_file() and digest(folder / name) == expected
                        for name, expected in saved.get("artifact_hashes", {}).items())
                and saved.get("artifact_hashes")):
            return saved
    run = dict(model=model, posterior_sampler_method=METHOD, posterior_sampler_package=PACKAGE,
               posterior_sampler_version=VERSION, provenance=provenance, sampler_config=cfg,
               parameter_order=names(model), anchor_time=data.t_min, anchor_inverse_velocity=data.y0,
               tf_support=tf_bounds(data, priors),
               likelihood_observation_indices=list(posterior_observation_indices(model, len(data.t))),
               status="MCMC_FAILED", worker_pid=os.getpid(), worker_pids=[os.getpid()], replicates=[])
    try:
        from .settings import configure_tensor_cache
        configure_tensor_cache()
        import pymc as pm
        import pytensor
        from .target_builders import pymc_model

        chains = _initial_points(model, data, priors, cfg)
        run["replicates"] = chains
        sample_seed = cfg["seeds"][model]
        for i, (row, seed) in enumerate(zip(chains, sampling_seeds(sample_seed, cfg["chains"])), 1):
            row.update(replicate_id=i, seed=seed, rng_spawn_key=[i-1], rng_entropy=sample_seed,
                       draws=cfg["draws"], tune=cfg["tune"])
        run["initialization_likelihood_seconds"] = (perf_counter_ns() - started) / 1e9
        with pytensor.config.change_flags(numba__fastmath=False):
            mode = compile_mode(model)
            graph = pymc_model(model, data, priors)
            initial = [{"z": np.array(row["initial_z"])} for row in chains]
            logp = graph.compile_logp(mode=mode)
            for row, position in zip(chains, initial):
                row["initial_logp"] = float(logp(position))
                require(np.isfinite(row["initial_logp"]), f"{model}: nonfinite compiled initial logp")
            run["compile_and_check_seconds"] = (perf_counter_ns() - started) / 1e9 - run["initialization_likelihood_seconds"]
            write_json(folder / "chain_initialization.json", chains)
            with graph:
                step = pm.NUTS(target_accept=cfg["target_accept"], max_treedepth=cfg["max_treedepth"],
                               compile_kwargs={"mode": mode})
                sampling_start = perf_counter_ns()
                idata = pm.sample(draws=cfg["draws"], tune=cfg["tune"], chains=cfg["chains"],
                                  cores=cfg["cores"], step=step, nuts_sampler="pymc",
                                  random_seed=sample_seed, initvals=initial, blas_cores=1,
                                  discard_tuned_samples=False, progressbar=False,
                                  compute_convergence_checks=False, return_inferencedata=True,
                                  compile_kwargs={"mode": mode}, mp_ctx="spawn")
                end = perf_counter_ns()
        run.update(active_intervals_ns=[[sampling_start, end]], posterior_sampling_active_seconds=(end-sampling_start)/1e9,
                   model_wall_seconds=(end-started)/1e9)
        posterior, stats = idata.posterior, idata.sample_stats
        warmup = idata.warmup_sample_stats
        run["warmup_compute_seconds"] = float(warmup["perf_counter_diff"].sum())
        run["production_compute_seconds"] = float(stats["perf_counter_diff"].sum())
        for i, row in enumerate(chains):
            row.update(warmup_seconds=float(warmup["perf_counter_diff"].values[i].sum()),
                       warmup_divergences=int(warmup["diverging"].values[i].sum()))
        export_start = perf_counter_ns()
        raw = dict(z=posterior["z"].values)
        raw.update({k: posterior[k].values for k in dict.fromkeys(names(model) + sampling_names(model))})
        for prefix, group in (("sample", stats), ("warmup", warmup)):
            for key in ("diverging", "energy", "tree_depth", "reached_max_treedepth", "step_size", "perf_counter_diff"):
                raw[f"{prefix}_{key}"] = group[key].values
        write_npz(folder / "nuts_chains.npz", **raw)
        labels = sampling_names(model)
        physical = np.stack([posterior[k].values for k in names(model)], axis=-1)
        lo, hi = case_bounds(model, data, priors)
        unit = (physical-lo)/(hi-lo)
        if model == "OINV":
            from .oinv_stable import margin64
            margin = margin64(physical.reshape(-1, len(names(model))), data)
            run["physical_support_violations"] = int(np.count_nonzero(~np.isfinite(margin) | (margin <= 0)))
        shape = (cfg["chains"], cfg["draws"], len(labels))
        require(physical.shape == shape and np.isfinite(physical).all() and np.all((unit > 0.) & (unit < 1.)),
                f"{model}: invalid posterior shape or physical prior box")
        flat = np.column_stack([posterior[k].values.ravel() for k in labels])
        arrays = dict(names=np.array(labels), samples=flat, unit_samples=unit.reshape(flat.shape),
                      weights=np.full(len(flat), 1/len(flat)),
                      replicate_id=np.repeat(np.arange(1, cfg["chains"]+1), cfg["draws"]))
        run["posterior_export_seconds"] = (perf_counter_ns() - export_start) / 1e9
        onset = perf_counter_ns()
        parameters, stability = _diagnose(posterior, stats, unit, chains, model, data, priors)
        blockers = diagnostic_blockers(parameters, chains, stability, cfg["chains"])
        if run.get("physical_support_violations"):
            blockers.append("EXPORTED_PHYSICAL_SUPPORT")
        run.update(status="POSTERIOR_PROVISIONAL" if blockers or settings.get("mode") == "SMOKE" else "MCMC_CONVERGED",
                   blockers=blockers, parameters=parameters, stability=stability,
                   diagnostics_seconds=(perf_counter_ns() - onset) / 1e9)
        filename = "weighted_posterior.npz" if run["status"] == "MCMC_CONVERGED" else "weighted_posterior_provisional.npz"
        write_npz(folder / filename, **arrays)
        table(folder / "mcmc_trace.csv", [dict(replicate_id=i+1, draw=j+1,
              **{key: raw["sample_"+key][i,j].item() for key in ("diverging", "energy", "tree_depth")})
              for i in range(cfg["chains"]) for j in range(cfg["draws"])])
        run.update(posterior_file=filename, posterior_sha256=digest(folder / filename))
    except Exception:
        run.update(status="MCMC_FAILED", error=traceback.format_exc())
    for name in ("weighted_posterior.npz", "weighted_posterior_provisional.npz"):
        if name != run.get("posterior_file"):
            (folder / name).unlink(missing_ok=True)
    run["total_seconds"] = (perf_counter_ns() - started) / 1e9
    diagnostics = folder / "mcmc_diagnostics.json"
    write_json(diagnostics, dict(run, thresholds=THRESHOLDS))
    run["diagnostics_sha256"] = digest(diagnostics)
    if "posterior_file" in run:
        files = [run["posterior_file"], "nuts_chains.npz", diagnostics.name, "chain_initialization.json", "mcmc_trace.csv"]
        run["artifact_hashes"] = {name: digest(folder / name) for name in files}
    write_json(receipt, run)
    return run
