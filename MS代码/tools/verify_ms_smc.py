"""Re-read an MS-SMC run and independently verify its artifacts and ArviZ summaries."""
import argparse
import csv
import json
from pathlib import Path
import sys

from arviz_stats import hdi
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import yaml

from src.evidence import CSV_NAME, published_evidence_verified
from src.io_utils import digest, object_hash, read, require
from src.model_evaluation import likelihood_for
from src.models import pls_b
from src.posterior import density, normalize
from src.priors import MODELS, names, prior_scheme, transform_for_case
from src.pymc_backend.smc import target_seeds
from src.pymc_backend.smc_settings import INFERENCE_SCHEME, VALID
from src.time_definition import series_from_observations
from src.units import configured_units_match, unit_metadata


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def verify_boundary(row, samples, kind, domain):
    lo, hi = domain
    if kind == "loguniform":
        cutoffs = np.exp(np.log(lo) + np.array([.01, .99]) * (np.log(hi) - np.log(lo)))
    else:
        cutoffs = [lo + .01 * (hi - lo), hi - .01 * (hi - lo)]
    np.testing.assert_allclose(json.loads(row["cutoffs"]), cutoffs, rtol=1e-13)
    low = float(np.mean(samples <= cutoffs[0]))
    high = float(np.mean(samples >= cutoffs[1]))
    require(row["window"] == kind and row["boundary_flag"] == str(max(low, high) >= .10),
            "Prior boundary labels differ")
    np.testing.assert_allclose([float(row["lower_mass"]), float(row["upper_mass"])],
                               [low, high], rtol=1e-12, atol=1e-14)


def verify(folder):
    folder=folder.resolve()
    entries={}
    for line in (folder/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        sha, name=line.split("  ",1)
        target=(folder/name).resolve()
        require(target.is_relative_to(folder) and target.is_file() and name not in entries
                and digest(target)==sha,f"File hash differs: {name}")
        entries[name]=sha
    actual={p.relative_to(folder).as_posix() for p in folder.rglob("*")
            if p.is_file() and p.name not in {"SHA256SUMS.txt",".run.lock"}}
    require(actual==set(entries),"Run file listing differs from SHA256SUMS.txt")
    metadata=read(folder/"run_metadata.json")
    audit=read(folder/"data_audit.json")
    cfg=read(folder/"config_used.json")
    priors=cfg["priors"]
    scheme=prior_scheme(priors)
    require(metadata.get("prior_scheme")==scheme and metadata.get("priors")==priors
            and metadata.get("prior_sha256")==object_hash(priors),"Prior scheme or fingerprint differs")
    yaml_cfg = yaml.safe_load((folder/"config_used.yaml").read_text(encoding="utf8"))
    require(yaml_cfg["priors"] == priors and yaml_cfg["input"] == cfg["input"],
            "YAML and JSON priors or input units differ")
    require(metadata["inference_scheme"]==INFERENCE_SCHEME,"Wrong run schema")
    units = cfg["input"]["units"]
    require(configured_units_match(audit, units), "Run does not meet unit declaration checks")
    formal=metadata["mode"]=="PRODUCTION"
    if formal:
        require(published_evidence_verified(folder,metadata),
                "Run does not meet formal publication checks")
    else:
        require(metadata["mode"]=="SMOKE" and not metadata["best_model"]
                and not published_evidence_verified(folder,metadata),"SMOKE identity differs")
    obs=rows(folder/"observations.csv")
    data=series_from_observations(obs,audit)
    unit_fields=unit_metadata(units)
    for row in obs:
        require(all((float(row[key]) if isinstance(value,float) else row[key]) == value
                    for key,value in unit_fields.items())
                and row["movement_direction"] == data.movement_direction,
                "Saved observation units or movement direction differ")
    require((audit["T0"], audit["T_last_original"], audit["t_last"], audit["T0_raw"], audit["T_last_raw"],
            audit["S0_input"], audit["movement_direction"]) ==
            (data.T0, data.T_last_original, data.t_last, data.original_time_raw[0], data.original_time_raw[-1],
             data.S0_input, data.movement_direction), "Saved audit coordinates differ")
    require(data.n==audit["n"]==metadata["observation_count"] and data.n-1==audit["likelihood_n"],
            "Invalid audit and likelihood counts")
    require(np.array_equal(data.original_time,[float(r["time_original_d"]) for r in obs])
            and np.array_equal(data.t,[float(r["time_relative_d"]) for r in obs])
            and np.array_equal(data.y,[float(r["displacement_relative_m"]) for r in obs]),
            "Invalid saved observation transforms")
    posterior_folder=folder if formal else folder/"posterior_provisional"
    summaries={r["model"]:r for r in rows(posterior_folder/"failure_time_posterior_summary.csv")}
    valid={r["model"]:r for r in rows(posterior_folder/"failure_time_posterior_valid_summary.csv")}
    params={(r["model"],r["parameter"]):r for r in rows(posterior_folder/"parameter_posterior_summary.csv")}
    boundary={(r["model"],r["parameter"]):r for r in rows(posterior_folder/"prior_boundary_diagnostics.csv")}
    scores={}
    for model in MODELS:
        model_folder=folder/"models"/model
        run=read(model_folder/"run.json")
        row=run["targets"]["anchor"]
        require(run["status"] in VALID and row["indices"]==list(range(1,data.n)),"Invalid target")
        require(row["seed_block"]==target_seeds(cfg["smc_sampling"]["seed_base"],model,"anchor",
                row["chains"],row["attempt"]),"Invalid replicate seeds")
        stage=[r for r in row["replicates"] if r["beta_history"][-1]==1.
               and np.all(np.diff(r["beta_history"])>0)]
        require(len(stage)==row["chains"],"Invalid native tempering sequence")
        z=[rep["log_marginal_likelihood"] for rep in stage]
        logz=float(logsumexp(z)-np.log(len(z)))
        require(abs(logz-row["logZ"])<1e-12,"Invalid pooled evidence")
        scores[model]=logz
        attempt=model_folder/"smc_runs"/"anchor"/f"attempt_{row['attempt']:02d}"
        with np.load(attempt/"particles.npz",allow_pickle=False) as raw:
            physical,unit=raw["physical"],raw["unit"]
        shape=(row["chains"],row["draws"],len(names(model)))
        require(physical.shape==unit.shape==shape,"Raw particle shape differs")
        with np.load(model_folder/"weighted_posterior.npz",allow_pickle=False) as archive:
            samples=archive["samples"]
            if model=="PLS":
                np.testing.assert_array_equal(archive["derived_B"],pls_b(*samples[:,:3].T))
            require(archive["names"].tolist()==names(model)
                    and np.array_equal(samples,physical.reshape(-1,shape[-1]))
                    and np.array_equal(archive["unit_samples"],unit.reshape(samples.shape))
                    and np.array_equal(archive["replicate_id"],np.repeat(np.arange(1,shape[0]+1),shape[1]))
                    and np.all(archive["weights"]==1./len(samples)),"Weighted archive contents differ")
        prior=transform_for_case(model,data,priors)
        require(prior.contains(samples).all() and np.allclose(prior(unit.reshape(samples.shape)),samples,
                rtol=1e-9,atol=1e-12) and np.isfinite(likelihood_for(model,data,priors)(samples)).all(),
                "Posterior support differs")
        posterior_weights = normalize(np.full(len(samples), 1. / len(samples)))
        weights = normalize(posterior_weights)
        midpoints = np.cumsum(weights) - weights / 2
        domains=prior.domains()
        for index,label in enumerate(names(model)):
            values=samples[:,index]
            parameter=params[model,label]
            for mass in (90,95):
                comparator=np.array(json.loads(parameter[f"hdi{mass}"]))[0]
                np.testing.assert_array_equal(comparator,hdi(values,prob=mass/100.,method="nearest"))
            median = np.interp(.5, midpoints, np.sort(values))
            np.testing.assert_allclose([float(parameter[k]) for k in ("mean","sd","median")],
                                       [values.mean(),values.std(),median],rtol=1e-10,atol=1e-12)
            with threadpool_limits(limits=1, user_api="blas"):
                estimate=density(values,posterior_weights,*domains[label])
            np.testing.assert_allclose(float(parameter["map"]),estimate.centers[np.argmax(estimate.pdf)],
                                       rtol=1e-10,atol=1e-12,err_msg=f"{model} {label} density mode differs")
            kind=("conditional_b_marginal_support" if model=="MLOG" and label=="b"
                  else prior.specifications[index][0])
            verify_boundary(boundary[model,label],values,kind,domains[label])
        if model=="MLOG":
            kind="conditional_uniform_cdf" if scheme=="P3" else "conditional_loguniform_cdf"
            verify_boundary(boundary[model,"q|a,tf"],prior.coordinates(samples)[:,1],kind,(0.,1.))
        if model=="PLS":
            original_b=pls_b(*samples[:,:3].T)
            saved=params[model,"B"]
            require(saved["parameter_role"]=="derived" and params[model,"K"]["parameter_role"]=="sampled",
                    "PLS parameter role differs")
            np.testing.assert_allclose(float(saved["mean"]),original_b.mean(),rtol=1e-12)
            for mass in (90,95):
                np.testing.assert_array_equal(json.loads(saved[f"hdi{mass}"])[0],
                                              hdi(original_b,prob=mass/100.,method="nearest"))
        tf=samples[:,-2]
        require(np.all(tf>data.t_last) and float(valid[model]["valid_mass"])==1.,"Invalid future mass")
        for label,offset in (("tf_relative_d",0.),("Tf_original_d",data.T0),("lead_time_d",-data.t_last)):
            for statistic in ("mean","median","map"):
                key=f"{label}_{statistic}"
                value=float(params[model,"tf"][statistic])+offset
                np.testing.assert_allclose(float(summaries[model][key]),value,rtol=1e-10,atol=1e-12)
        for mass in (90,95):
            bounds=hdi(tf,prob=mass/100.,method="nearest")
            for label,offset in (("tf_relative_d",0.),("Tf_original_d",data.T0),("lead_time_d",-data.t_last)):
                key=f"{label}_hdi{mass}"
                require(summaries[model][key]==valid[model][key],"Full and valid HDI differ")
                np.testing.assert_array_equal(json.loads(summaries[model][key])[0],bounds+offset)
    score=np.array(list(scores.values()))
    weight=np.exp(score-logsumexp(score))
    records=rows(folder/CSV_NAME)
    weights=[float(r["conditional_model_selection_weight" if formal
                     else "diagnostic_conditional_model_selection_weight"]) for r in records]
    np.testing.assert_allclose(weights,weight,rtol=1e-12,atol=1e-12)
    return dict(mode=metadata["mode"],observations=data.n,verified_files=len(entries),
                winner=metadata["best_model"],quality=metadata["sampling_status"],logZ=scores)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    try:
        print(json.dumps(verify(args.run),ensure_ascii=False))
    except (AssertionError, KeyError, ValueError, OSError, TypeError) as error:
        print(f"Verification failed: {error}",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
