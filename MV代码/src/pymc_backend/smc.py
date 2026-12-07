"""Native PyMC IMH-SMC over the original normalized physical priors."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from math import log, sqrt
from multiprocessing import get_context
from time import perf_counter, perf_counter_ns
import traceback

import numpy as np
from scipy.special import logsumexp

from src.checkpoints import write_npz
from src.io_utils import digest, object_hash, read, require, write_json
from src.model_evaluation import likelihood_for
from src.posterior_modes import marginal_modes
from src.priors import MODELS, case_bounds, names, tf_bounds
from .smc_settings import COMPLETED, FAILED, INFERENCE_SCHEME, METHOD, VALID, WARNING, configure_tensor_cache

TARGETS = {m: ("anchor",) if m == "MINV" else ("full", "initial") for m in MODELS}
TARGET_KEYS = tuple((model, target) for model in MODELS for target in TARGETS[model])


def targets(model, count):
    return dict(target="anchor" if model == "MINV" else "full_over_initial",
                full_indices=[] if model == "MINV" else list(range(count)),
                initial_indices=[] if model == "MINV" else [0],
                anchor_indices=list(range(1, count)) if model == "MINV" else [])


def target_seeds(seed_base, model, target, chains, attempt=1):
    stream = np.random.SeedSequence([seed_base, TARGET_KEYS.index((model,target)), attempt])
    return [int(child.generate_state(1,dtype=np.uint64)[0]) for child in stream.spawn(chains)]


def build_smc_model(model, data, priors, observation_indices):
    import pymc as pm
    import pytensor.tensor as pt
    from .likelihoods import terms

    lo, hi = case_bounds(model,data,priors)
    # The original Uniform prior is normalized by PyMC; physical support belongs in datalogp.
    with pm.Model() as graph:
        rv = [pm.Uniform(label,lower=a,upper=b) for label,a,b in zip(names(model),lo,hi)]
        likelihood = terms(model,pt.stack(rv),data,priors,observation_indices=observation_indices)
        pm.Potential("gaussian_and_support",likelihood.log_likelihood)
    return graph


def compile_mode(model):
    from pytensor.compile.mode import Mode
    from .tensor_ops import strict_numba_mode
    return strict_numba_mode() if model == "OINV" else Mode(linker="numba",optimizer="fast_run")


def extract_smc_log_evidence(stats):
    beta = np.asarray(stats["beta"],dtype=float).ravel()
    logz = np.asarray(stats["log_marginal_likelihood"],dtype=float).ravel()
    acceptance = np.asarray(stats["accept_rate"],dtype=float).ravel()
    support = np.asarray(stats["initial_support_fraction"],dtype=float).ravel()
    require(beta.size and beta.shape == logz.shape == acceptance.shape == support.shape
            and np.all(np.isfinite(beta)) and np.all(np.diff(beta)>0) and 0 < beta[0] <= 1
            and beta[-1] == 1 and np.isfinite(logz[-1]) and np.all(np.isfinite(acceptance))
            and np.all((acceptance>=0)&(acceptance<=1)) and 0 < support[0] <= 1,
            "Invalid native SMC stage statistics or missing finite final evidence")
    return dict(final_beta=float(beta[-1]), stages=len(beta), log_marginal_likelihood=float(logz[-1]),
                mean_acceptance_rate=float(acceptance.mean()), initial_support_fraction=float(support[0]),
                beta_history=beta.tolist(), acceptance_history=acceptance.tolist())


def extract_final_particles(trace, model, chains):
    if hasattr(trace,"posterior"):
        return np.stack([trace.posterior[name].transpose("chain","draw").values for name in names(model)],axis=-1)
    return np.stack([np.column_stack([trace.get_values(name,chains=[i]) for name in names(model)])
                     for i in range(chains)])


def stage_statistics(trace, index, chains):
    keys = ("beta", "log_marginal_likelihood", "accept_rate", "initial_support_fraction")
    if hasattr(trace,"sample_stats"):
        data = {key: trace.sample_stats[key].isel(chain=index).values for key in keys}
        return {key: value.item() if value.ndim == 0 else value for key,value in data.items()}
    return {key: getattr(trace.report,key)[index] if chains > 1 else getattr(trace.report,key) for key in keys}


def summarize_smc_replicates(replicates):
    values = np.array([rep["log_marginal_likelihood"] for rep in replicates])
    peak = values.max()
    linear = np.exp(values-peak)
    cv = float(linear.std(ddof=1)/linear.mean()) if len(values)>1 else None
    return dict(logZ=float(logsumexp(values)-log(len(values))),
                logZ_sd=float(values.std(ddof=1)) if len(values)>1 else None,
                logZ_min=float(values.min()),logZ_max=float(peak),logZ_range=float(np.ptp(values)),
                evidence_cv=cv, evidence_rse=None if cv is None else cv/sqrt(len(values)))


def _check_particles(particles, model, data, priors, indices, cfg):
    require(particles.shape == (cfg["chains"],cfg["draws"],len(names(model))),"SMC posterior shape differs")
    lo, hi = case_bounds(model,data,priors)
    require(np.isfinite(particles).all() and np.all((particles>lo)&(particles<hi)), "Invalid SMC prior support")
    flat = particles.reshape(-1,particles.shape[-1])
    likelihood = likelihood_for(model,data,priors,indices)
    require(np.isfinite(likelihood(flat)).all(),"Final SMC particles violate likelihood support")
    return (particles-lo)/(hi-lo)


def run_smc_target(model, target, folder, cfg, data, priors, indices, attempt=1):
    configure_tensor_cache()
    import pymc as pm
    import pytensor
    from .smc_kernel import RecordedIMH

    folder.mkdir(parents=True,exist_ok=True)
    start = perf_counter_ns()
    seeds = target_seeds(cfg["seed_base"],model,target,cfg["chains"],attempt)
    receipt = dict(model=model,target=target,attempt=attempt,indices=indices,seed_block=seeds,
                   inference_scheme=INFERENCE_SCHEME,method=METHOD,parameter_order=names(model),
                   prior_sha256=object_hash(priors),
                   draws=cfg["draws"],chains=cfg["chains"],cores=cfg["cores"],replicates=[],
                   status=FAILED,seconds=0.,error=None)
    try:
        graph = build_smc_model(model,data,priors,indices)
        timeout = cfg["max_target_runtime_seconds"]
        deadline = None if timeout is None else perf_counter()+timeout
        with pytensor.config.change_flags(numba__fastmath=False):
            trace = pm.sample_smc(model=graph,kernel=RecordedIMH,draws=cfg["draws"],chains=cfg["chains"],
                                  cores=cfg["cores"],blas_cores=cfg["blas_cores"]*cfg["cores"],
                                  threshold=cfg["threshold"],correlation_threshold=cfg["correlation_threshold"],
                                  deadline=deadline,random_seed=seeds,mp_ctx="spawn",
                                  compile_kwargs={"mode":compile_mode(model)},progressbar=cfg["progressbar"],
                                  return_inferencedata=cfg["chains"]>1,compute_convergence_checks=False)
        particles = extract_final_particles(trace,model,cfg["chains"])
        for i, seed in enumerate(seeds):
            stats = extract_smc_log_evidence(stage_statistics(trace,i,cfg["chains"]))
            stats.update(replicate_id=i+1,seed=seed,draws=cfg["draws"],
                         unique_particle_fraction=float(len(np.unique(particles[i],axis=0))/cfg["draws"]))
            receipt["replicates"].append(stats)
        unit = _check_particles(particles,model,data,priors,indices,cfg)
        summary = summarize_smc_replicates(receipt["replicates"])
        modes = marginal_modes(unit,unit.reshape(-1,unit.shape[-1])) if target!="initial" else []
        warnings = []
        if summary["logZ_range"] > log(2):
            warnings.append("REPLICATE_EVIDENCE_SPAN_EXCEEDS_FACTOR_TWO")
        if len(seeds)<2:
            warnings.append("INDEPENDENT_REPLICATE_SPREAD_UNAVAILABLE")
        if min(r["unique_particle_fraction"] for r in receipt["replicates"]) < .1:
            warnings.append("LOW_FINAL_PARTICLE_DIVERSITY")
        if any(r["omission_flag"] for r in modes):
            warnings.append("MULTIMODAL_LIMITATION_CONFIRMED")
        receipt.update(summary,warnings=warnings,mode_diagnostics=modes,
                       status=WARNING if warnings else COMPLETED,
                       returned_type=type(trace).__name__)
        if target!="initial":
            arrays = dict(physical=particles, unit=unit)
            arrays["names"] = np.array(names(model))
            write_npz(folder/"particles.npz", **arrays)
            receipt["particles_sha256"] = digest(folder/"particles.npz")
    except Exception as error:
        detail=traceback.format_exc()
        anomalies=("No initial prior particle", "temperature failed to advance",
                   "missing finite final evidence", "covariance", "positive definite")
        retryable=isinstance(error,FloatingPointError) or any(marker in detail for marker in anomalies)
        receipt.update(status=FAILED,error=detail,retryable=retryable)
    receipt["seconds"] = (perf_counter_ns()-start)/1e9
    write_json(folder/"target.json",receipt)
    return receipt


def target_schema_matches(receipt, model, target):
    return (receipt.get("inference_scheme") == INFERENCE_SCHEME
            and receipt.get("method") == METHOD
            and receipt.get("model") == model and receipt.get("target") == target
            and receipt.get("parameter_order") == names(model))


def export_posterior(output, model, attempt, receipt):
    require(target_schema_matches(receipt, model, TARGETS[model][0]), "Invalid SMC posterior target schema")
    raw = attempt/"particles.npz"
    require(digest(raw)==receipt["particles_sha256"], "SMC physical particle hash differs")
    with np.load(raw,allow_pickle=False) as archive:
        require("names" in archive and archive["names"].tolist() == names(model),
                "Invalid SMC raw particle parameter order")
        physical = archive["physical"]
        unit = archive["unit"]
    chains, draws, dimension = physical.shape
    require((chains, draws, dimension) == (receipt["chains"], receipt["draws"], len(names(model)))
            and unit.shape == physical.shape, "Invalid SMC raw particle shape")
    flat = physical.reshape(-1,dimension).copy()
    arrays = dict(names=np.array(names(model)),samples=flat,
                  unit_samples=unit.reshape(-1,dimension),weights=np.full(len(flat),1/len(flat)),
                  replicate_id=np.repeat(np.arange(1,chains+1),draws))
    write_npz(output/"weighted_posterior.npz",**arrays)
    write_npz(output/"smc_posterior_particles.npz",**arrays,physical_particles=physical,
              physical_names=np.array(names(model)))


def target_attempts(output, settings, data, key, progress):
    """Yield sampling work for one target, reusing checkpoints and retrying only that target."""
    model, target = key
    cfg, priors = settings["smc_sampling"], settings["priors"]
    indices = targets(model, len(data.t))[f"{target}_indices"]
    history = []
    for attempt in (1, 2):
        budget = dict(cfg, draws=cfg["draws"] * (2 if attempt == 2 else 1))
        folder = output / "models" / model / "smc_runs" / target / f"attempt_{attempt:02d}"
        saved = folder / "target.json"
        if saved.exists():
            result = read(saved)
            require(target_schema_matches(result, model, target) and result.get("indices") == indices
                    and result.get("attempt") == attempt, "Saved SMC target schema or identity differs")
            require(result.get("prior_sha256") == object_hash(priors),
                    "Saved SMC target prior fingerprint differs. Start a new run with the current priors.")
            if result["status"] in VALID and target != "initial":
                require(digest(folder / "particles.npz") == result["particles_sha256"],
                        "Saved SMC particle hash differs")
        else:
            progress(model, target, attempt)
            result = yield model, target, folder, budget, data, priors, indices, attempt
        history.append(result)
        if not result.get("retryable") or settings["mode"] != "PRODUCTION":
            break
    return dict(result, attempts=history)


def schedule_targets(output, settings, data, progress):
    slots = settings["performance"].get("smc_max_parallel_targets", 1)
    receipts = {}
    if slots == 1:
        for key in TARGET_KEYS:
            attempts = target_attempts(output, settings, data, key, progress)
            result = None
            while True:
                try:
                    args = attempts.send(result)
                except StopIteration as finished:
                    receipts[key] = finished.value
                    break
                result = run_smc_target(*args)
        return receipts

    # Start OINV early. Give every other model's posterior target priority over
    # its first-observation target. Publish in canonical order after all finish.
    queue = iter(sorted(TARGET_KEYS, key=lambda key: (key[0] != "OINV", key[1] == "initial")))
    active = {}
    # Executor workers can start their own native PyMC population processes.
    with ProcessPoolExecutor(max_workers=slots, mp_context=get_context("spawn")) as pool:
        def advance(key, attempts, result=None):
            try:
                args = attempts.send(result)
            except StopIteration as finished:
                receipts[key] = finished.value
            else:
                active[pool.submit(run_smc_target, *args)] = (key, attempts)

        def fill_slots():
            while len(active) < slots:
                key = next(queue, None)
                if key is None:
                    break
                advance(key, target_attempts(output, settings, data, key, progress))

        fill_slots()
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                key, attempts = active.pop(future)
                advance(key, attempts, future.result())
            fill_slots()
    return receipts


def run_all_smc(output, settings, data, provenance, *, progress):
    """Schedule all targets and publish their results in model order."""
    targets_done = schedule_targets(output, settings, data, progress)
    runs = {}
    for model in MODELS:
        folder = output/"models"/model
        folder.mkdir(parents=True,exist_ok=True)
        receipts = {target: targets_done[model, target] for target in TARGETS[model]}
        posterior_target = TARGETS[model][0]
        posterior = receipts[posterior_target]
        status = FAILED if any(row["status"]==FAILED for row in receipts.values()) else (
            WARNING if any(row["status"]==WARNING for row in receipts.values()) else COMPLETED)
        run = dict(model=model,status=status,targets=receipts,provenance=provenance,
                   posterior_target=posterior_target,replicates=posterior["replicates"],
                   parameter_order=names(model), anchor_time=data.t_min, anchor_inverse_velocity=data.y0,
                   tf_support=tf_bounds(data, settings["priors"]),
                   likelihood_observation_indices=posterior["indices"],
                   total_seconds=sum(a["seconds"] for row in receipts.values() for a in row["attempts"]))
        if posterior["status"] in VALID:
            attempt = folder/"smc_runs"/posterior_target/f"attempt_{posterior['attempt']:02d}"
            export_posterior(folder,model,attempt,posterior)
            run.update(posterior_file="weighted_posterior.npz",
                       posterior_sha256=digest(folder/"weighted_posterior.npz"),
                       particle_sha256=digest(folder/"smc_posterior_particles.npz"))
        write_json(folder/"run.json",run)
        runs[model] = run
    return runs
