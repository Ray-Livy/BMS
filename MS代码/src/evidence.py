"""Validity checks and normalized anchor-conditional SMC estimates."""
import csv
import math
from numbers import Real

import numpy as np
from src.models import pls_b
from scipy.special import logsumexp

from .configuration import production_budget
from .io_utils import digest, object_hash, read, require
from .priors import MODELS, model_prior_probabilities, names
from .pymc_backend.smc import TARGETS, target_schema_matches, targets
from .pymc_backend.smc_settings import INFERENCE_SCHEME, METHOD, PACKAGE, VALID, VERSION
from .units import configured_units_match

EVIDENCE_SCHEMA_VERSION = "ms_anchor_mh_smc_v6_input_units"
FORMAL_CASE_STATUS = "ALL_MODELS_PASSED"
PROVISIONAL = "CONDITIONAL_EVIDENCE_PROVISIONAL"
CSV_NAME = "model_evidence_and_probabilities.csv"
SMC_ARTIFACTS = ("smc_evidence.json","smc_replicates.csv","smc_diagnostics.json")
RUN_KEYS = ("run_id","inference_scheme","input_sha256","observation_sha256","config_sha256",
            "smc_config_sha256","source_hashes","mode","observation_count","likelihood_observation_count",
            "posterior_sampler_method","posterior_sampler_package","posterior_sampler_version",
            "dependencies","python","workbook","worksheet","case_name")


def evidence_provenance(metadata):
    return {key:metadata[key] for key in RUN_KEYS}


def finite(value):
    return isinstance(value,Real) and not isinstance(value,bool) and math.isfinite(value)


def conditional_probabilities(logz, prior):
    require(set(logz) == set(prior) == set(MODELS), "Expected evidence and priors for five models")
    require(all(finite(x) for x in logz.values()), "Nonfinite conditional log evidence")
    require(all(finite(x) and x >= 0. for x in prior.values())
            and math.isclose(sum(prior.values()), 1., rel_tol=0., abs_tol=1e-12), "Invalid conditional prior")
    center = max(logz[m] for m in MODELS if prior[m] > 0.)
    scores = np.array([logz[m] - center + math.log(prior[m]) if prior[m] > 0. else -np.inf for m in MODELS])
    return dict(zip(MODELS,map(float,np.exp(scores-logsumexp(scores)))))


def summarize_model_evidence(runs, prior, seed, rounds=2048):
    rng=np.random.default_rng(np.random.SeedSequence([seed,100]))
    rows, conditional_boot = [], []
    for model in MODELS:
        run=runs[model]
        target_runs=run["targets"]
        plan={f"logZ_{name}":target_runs.get(name,{}).get("logZ") for name in ("full","initial","anchor")}
        row=dict(model=model,status=run["status"],**plan,logZ_conditional=None,
                 conditional_relative_se=None,conditional_logZ_interval95=None,
                 weight_interval95=None,weight_winner_frequency=None,
                 warnings=[w for target in target_runs.values() for w in target.get("warnings",[])])
        samples=None
        if run["status"] in VALID:
            anchor = target_runs["anchor"]
            row["logZ_conditional"] = anchor["logZ"]
            values = np.array([r["log_marginal_likelihood"] for r in anchor["replicates"]])
            if len(values) > 1:
                picks = rng.integers(len(values), size=(rounds,len(values)))
                samples = logsumexp(values[picks],axis=1)-np.log(len(values))
                row["conditional_logZ_interval95"] = np.quantile(samples,[.025,.975]).tolist()
                row["conditional_relative_se"] = anchor["evidence_rse"]
        conditional_boot.append(samples)
        rows.append(row)
    if all(s is not None for s in conditional_boot):
        with np.errstate(divide="ignore"):
            raw=np.stack(conditional_boot,axis=1)
            if np.max(np.abs(raw)) > 1e12:
                raw=raw-np.max(raw[:,[prior[m]>0 for m in MODELS]],axis=1,keepdims=True)
            scores=raw+np.log([prior[m] for m in MODELS])
        weights=np.exp(scores-logsumexp(scores,axis=1,keepdims=True))
        winners=np.argmax(weights,axis=1)
        for i,row in enumerate(rows):
            row["weight_interval95"]=np.quantile(weights[:,i],[.025,.975]).tolist()
            row["weight_winner_frequency"]=float(np.mean(winners==i))
    return rows


def formally_completed(metadata):
    return (metadata.get("mode")=="PRODUCTION" and metadata.get("status")==FORMAL_CASE_STATUS
            and metadata.get("evidence_schema_version")==EVIDENCE_SCHEMA_VERSION
            and metadata.get("inference_scheme")==INFERENCE_SCHEME
            and metadata.get("posterior_sampler_method")==metadata.get("evidence_method")==METHOD
            and metadata.get("posterior_sampler_package")==PACKAGE
            and metadata.get("posterior_sampler_version")==VERSION
            and metadata.get("sampling_status") in VALID
            and metadata.get("best_model") in MODELS
            and finite(metadata.get("best_conditional_model_selection_weight"))
            and bool(metadata.get("smc_execution_sha256")))


def _posterior_valid(path, model, replicates, *, particles_path=None):
    labels=names(model)
    counts=[rep["draws"] for rep in replicates]
    shape=(sum(counts),len(labels))
    with np.load(path,allow_pickle=False) as posterior:
        unit,sample,weights=posterior["unit_samples"],posterior["samples"],posterior["weights"]
        valid = (posterior["names"].tolist()==labels and unit.shape==sample.shape==shape
                and np.all(np.isfinite(sample)) and np.all((unit>0.)&(unit<1.))
                and weights.shape==(shape[0],) and np.all(weights==1./shape[0])
                and np.array_equal(posterior["replicate_id"],np.repeat(np.arange(1,len(counts)+1),counts)))
        fields = {"names", "samples", "unit_samples", "weights", "replicate_id"}
        if model == "PLS":
            fields.add("derived_B")
            valid = valid and "derived_B" in posterior and np.array_equal(
                posterior["derived_B"], pls_b(*sample[:,:3].T))
        valid = valid and set(posterior.files) == fields
        if not valid or particles_path is None:
            return valid
        with np.load(particles_path, allow_pickle=False) as particles:
            physical = particles["physical_particles"]
            return (set(particles.files) == fields | {"physical_particles", "physical_names"}
                    and particles["physical_names"].tolist() == labels
                    and len(set(counts)) == 1
                    and physical.shape == (len(counts), counts[0], len(labels))
                    and np.array_equal(physical.reshape(shape), sample)
                    and all(np.array_equal(particles[key], posterior[key]) for key in fields))


def reported_conditional_weights(rows):
    require(set(rows)==set(MODELS),"Expected five conditional weights")
    for model,row in rows.items():
        require(row.get("model")==model and row.get("inference_scheme")==INFERENCE_SCHEME
                and str(row.get("evidence_schema_version"))==str(EVIDENCE_SCHEMA_VERSION)
                and row.get("evidence_method")==row.get("posterior_sampler_method")==METHOD
                and row.get("posterior_sampler_package")==PACKAGE and row.get("posterior_sampler_version")==VERSION
                and row.get("smc_status") in VALID and row.get("conditional_weight_status")==FORMAL_CASE_STATUS,
                f"{model}: invalid SMC evidence receipt")
    weights={m:float(rows[m]["conditional_model_selection_weight"]) for m in MODELS}
    require(all(0<=x<=1 for x in weights.values()) and math.isclose(sum(weights.values()),1,abs_tol=1e-12),
            "Invalid conditional weights")
    return weights


def published_evidence_verified(directory,metadata):
    """Verify source-bound receipts, final particle archives and published weights."""
    if not formally_completed(metadata):
        return False
    try:
        manifest=directory/"smc_execution.json"
        config=read(directory/"config_used.json")
        execution=read(manifest)
        require(production_budget(config), "Formal SMC budget differs")
        require(configured_units_match(read(directory/"data_audit.json"), config["input"]["units"]),
                "Formal result input unit declaration differs")
        prior_hash=metadata.get("prior_sha256")
        if prior_hash is not None:
            require(prior_hash == object_hash(config["priors"]) and metadata.get("priors") == config["priors"],
                    "SMC run priors differ from the saved configuration")
        require(digest(manifest)==metadata["smc_execution_sha256"]
                and object_hash(config)==metadata["config_sha256"]
                and object_hash(config["smc_sampling"])==metadata["smc_config_sha256"]
                and execution["provenance"]==evidence_provenance(metadata),"SMC execution identity differs")
        require(execution["hashes"]=={name:digest(directory/name) for name in SMC_ARTIFACTS+(CSV_NAME,)},
                "SMC report hash differs")
        runs={}
        for model in MODELS:
            folder=directory/"models"/model
            run=read(folder/"run.json")
            require(digest(folder/"run.json")==execution["run_hashes"][model]
                    and run["status"] in VALID and run["provenance"]==execution["provenance"]
                    and run.get("parameter_order") == names(model),
                    "Invalid SMC target provenance")
            plan=targets(model,metadata["observation_count"])
            require(set(run["targets"])==set(TARGETS[model]),"Invalid SMC target set")
            for target,row in run["targets"].items():
                attempt = folder/"smc_runs"/target/f"attempt_{row['attempt']:02d}"
                require(read(attempt/"target.json")=={k:v for k,v in row.items() if k!="attempts"}
                        and digest(attempt/"particles.npz")==row["particles_sha256"], "Target artifact differs")
                require(row.get("prior_sha256") == prior_hash, "SMC target prior fingerprint differs")
                require(target_schema_matches(row, model, target)
                        and row["status"] in VALID and row["indices"]==plan[f"{target}_indices"]
                        and len(row["replicates"])==config["smc_sampling"]["chains"]
                        and all(r["final_beta"]==1 and finite(r["log_marginal_likelihood"]) for r in row["replicates"]),
                        "Invalid SMC population")
            posterior=folder/run["posterior_file"]
            particles=folder/"smc_posterior_particles.npz"
            require(digest(posterior)==run["posterior_sha256"] and digest(particles)==run["particle_sha256"]
                    and _posterior_valid(posterior,model,run["replicates"],particles_path=particles),
                    "Invalid posterior artifact")
            runs[model]=run
        prior=model_prior_probabilities(config["priors"])
        with (directory/CSV_NAME).open(encoding="utf-8-sig",newline="") as stream:
            records=list(csv.DictReader(stream))
        require(len(records)==len(MODELS),"Invalid model table length")
        by_model={r["model"]:r for r in records}
        weights=reported_conditional_weights(by_model)
        computed=summarize_model_evidence(runs,prior,config["smc_sampling"]["seed_base"])
        logz={r["model"]:r["logZ_conditional"] for r in computed}
        winner=max(weights,key=weights.get)
        return (read(directory/"smc_evidence.json")==computed and weights==conditional_probabilities(logz,prior)
                and winner==metadata["best_model"] and weights[winner]==metadata["best_conditional_model_selection_weight"]
                and all(float(by_model[m]["logZ_conditional"])==logz[m] for m in MODELS))
    except (KeyError, TypeError, ValueError, OSError):
        return False
