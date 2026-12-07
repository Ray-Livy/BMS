"""Verify the five-case release and prepare workbook inputs."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from src.evidence import conditional_probabilities, summarize_model_evidence
from src.io_utils import digest, object_hash, read, write_json
from src.model_evaluation import likelihood_for
from src.posterior import density, normalize, summary
from src.priors import MODELS, MODEL_PRIOR, default_priors
from src.pymc_backend.smc_settings import VALID
from src.time_definition import series_from_observations
from src.workflow import source_hashes
from .verify_ms_smc import verify

CASES=("New_Vaal_P10","Dosan","Brienz_R725","Cadia","Allori")
SEEDS=(930000,930001)


def rows(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def load_run(path):
    found=list(path.glob("*/run_*/run_metadata.json"))
    if len(found)!=1:
        raise ValueError(f"Expected one archive: {path}; found {len(found)}")
    return found[0].parent


def time_stats(samples,weights,tlast,offset):
    tf=samples[:,-2]
    stat=summary(tf,weights,density(tf,weights,tlast,tlast+500.))
    return dict(lead_mean=stat["mean"]-tlast,lead_median=stat["median"]-tlast,
        lead_mode=stat["map"]-tlast,lead90_lo=stat["hdi90"][0][0]-tlast,lead90_hi=stat["hdi90"][0][1]-tlast,
        lead95_lo=stat["hdi95"][0][0]-tlast,lead95_hi=stat["hdi95"][0][1]-tlast,
        tf_rel_median=stat["median"],tf_original_median=stat["median"]+offset)


def historic(old,case,seed,current, audit):
    old20=old.parent/"MS_SMC_V2.0/verification"/{
        "New_Vaal_P10":"new_vaal","Allori":"Allori","Dosan":"Dosan","Cadia":"Cadia","Brienz_R725":"Brienz"}[case]
    ref,=(f.parent for f in old20.glob("*/run_*/run_metadata.json")
          if "checkpoint_" not in str(f))
    oldmeta=read(ref/"run_metadata.json")
    input_keys=("Time_original","S_original","time_relative_d","displacement_relative_m")
    assert [[float(r[k]) for k in input_keys] for r in rows(ref/"observations.csv")]==[
           [float(r[k]) for k in input_keys] for r in rows(current/"observations.csv")]
    root=old.parent/"MS_SMC/validation/mh_comparison"
    source=root/"runs"/case/"S2"/str(seed)
    comparison=old/"verification/comparison.json"
    diagnostic={r["model"]:r for r in read(comparison)["models"]
                if (r["case"],r["seed"],r["scheme"])==(case,seed,"P0")} if comparison.is_file() else {}
    results=[]
    for m in MODELS:
        path=source/m
        receipt=read(path/"target.json")
        ident=receipt["identity"]
        assert ident["input_sha256"]==audit["sha256"] and ident["observation_sha256"]==oldmeta["observation_sha256"]
        assert ident["kernel_sha256"]==digest(root/"kernel.py")
        assert (ident["arm"],ident["draws"],ident["chains"],ident["seed"],ident["threshold"],ident["correlation_threshold"],
                ident["precise"],ident["cores"],ident["blas_cores"])==("S2",25000,4,seed,.8,.01,False,4,1)
        assert digest(path/"particles.npz")==receipt["particle_sha256"]
        with np.load(path/"particles.npz",allow_pickle=False) as f:
            draws=f["physical"]
            assert draws.shape[:2]==(4,25000)
            arr=draws.reshape(-1,draws.shape[-1])
        vals=[r["log_marginal_likelihood"] for r in receipt["replicates"]]
        prev=read(ref/"models"/m/"run.json")["targets"]["anchor"]
        warnings=prev["warnings"] if seed==930000 else (
            ["REPLICATE_EVIDENCE_SPAN_EXCEEDS_FACTOR_TWO"] if receipt["logZ_range"]>np.log(2) else [])
        if seed==930001 and m in diagnostic:
            historical=diagnostic[m]
            assert abs(historical["logZ"]-receipt["logZ"])<1e-12
            warnings=historical["warnings"].split(" / ") if historical["warnings"] else []
        if seed==930000: assert abs(receipt["logZ"]-prev["logZ"])<1e-12
        results.append((m,receipt,arr,vals,warnings))
    return results


def new_records(run,case,seed):
    meta=read(run/"run_metadata.json")
    cfg=read(run/"config_used.json")
    assert meta["mode"]=="PRODUCTION" and meta["prior_scheme"]=="P0_CALIBRATED_V22"
    assert meta["prior_sha256"]==object_hash(default_priors())
    sampling=cfg["smc_sampling"]
    assert [sampling[k] for k in ("draws","chains","cores","threshold","correlation_threshold","seed_base","blas_cores")]==[
        25000,4,4,.8,.01,seed,1]
    assert cfg["performance"]["smc_max_parallel_targets"]==3
    active=source_hashes()
    saved=meta["source_hashes"]
    assert active.keys()==saved.keys()
    differences={source for source in active if saved[source]!=active[source]}
    if meta.get("finalization_validation_source_sha256"):
        assert differences=={"src/evidence.py"} and meta["finalization_validation_source_sha256"]==active["src/evidence.py"]
    else:
        assert not differences,differences
    assert verify(run)["mode"]=="PRODUCTION"
    results=[]
    for m in MODELS:
        p=run/"models"/m
        r=read(p/"run.json")["targets"]["anchor"]
        if r["attempt"]!=1 or r["draws"]!=25000 or r["chains"]!=4 or r["status"] not in VALID:
            raise ValueError(f"Non-comparable production receipt {case}/{seed}/{m}: {r['status']} attempt {r['attempt']}")
        with np.load(p/"weighted_posterior.npz",allow_pickle=False) as f: arr=f["samples"]
        results.append((m,r,arr,[x["log_marginal_likelihood"] for x in r["replicates"]],r["warnings"]))
    return results,meta


def evidence_rows(result,case,seed,scheme,audit):
    scores={m:r["logZ"] for m,r,*_ in result}
    p=conditional_probabilities(scores,MODEL_PRIOR)
    receipt={m:dict(status="SMC_COMPLETED_APPROXIMATE",targets={"anchor":r}) for m,r,*_ in result}
    intervals={r["model"]:r for r in summarize_model_evidence(receipt,MODEL_PRIOR,seed)}
    for m,r,x,vals,warnings in result:
        if m=="PLS":
            a,shape,tf=x[:,:3].T
            logB=(np.log(a)-np.log(-shape)-shape*np.log(tf) if scheme=="P0_CALIBRATED_V22" else np.log(a))
            logK=(np.log(a) if scheme=="P0_CALIBRATED_V22" else logB+np.log(-shape)+shape*np.log(tf))
            corr=dict(pls_logB_m=float(spearmanr(logB,shape).statistic),pls_logK_m=float(spearmanr(logK,shape).statistic),
                      pls_logK_logB=float(spearmanr(logK,logB).statistic))
        else:
            corr=dict(pls_logB_m=None,pls_logK_m=None,pls_logK_logB=None)
        time=time_stats(x,normalize(np.full(len(x),1/len(x))),audit["t_last"],audit["T0"])
        ci=intervals[m]
        yield dict(case=case,seed=seed,scheme=scheme,model=m,logZ=r["logZ"],logZ_range=r["logZ_range"],
                   rse=r["evidence_rse"],chain1=vals[0],chain2=vals[1],chain3=vals[2],chain4=vals[3],
                   prob=p[m],ci_lo=ci["weight_interval95"][0],ci_hi=ci["weight_interval95"][1],
                   winner_freq=ci["weight_winner_frequency"],winner=max(p,key=p.get),
                   seconds=r.get("sampler_seconds",r.get("seconds")),warn=" / ".join(warnings),**time,**corr)


def independent(ref_root,evidences):
    for model in MODELS:
        path=ref_root/f"{model}.json"
        if not path.is_file(): continue
        raw=read(path)
        row=raw[model] if model in raw else raw
        rounds=row.get("reference_rounds",row.get("estimates"))
        last=rounds[-1]
        z=last["logZ"]
        stable=row["verdict"]=="REFERENCE_STABLE"
        spread=last.get("range",abs(z-rounds[-2]["logZ"]) if len(rounds)>1 else None)
        for seed in SEEDS:
            obs=next((r for r in evidences if (r["case"],r["scheme"],r["seed"],r["model"])==
                      ("New_Vaal_P10","P0_CALIBRATED_V22",seed,model)),None)
            error=None if obs is None else abs(z-obs["logZ"])
            verdict="INCONCLUSIVE" if not stable else "PENDING" if error is None else "PASS" if error<=.3 else "FAIL"
            yield dict(model=model,seed=seed,ref=z,ref_status=row["verdict"],spread=spread,verdict=verdict,
                       smc=None if obs is None else obs["logZ"],error=error,
                       chain_span=None if obs is None else obs["logZ_range"],
                       seconds=row.get("seconds",sum(r.get("seconds",0.) for r in rounds)))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--old-project",type=Path,default=Path("../MS_SMC_V2.1"))
    cli.add_argument("--verification",type=Path,default=Path("verification"))
    cli.add_argument("--partial",action="store_true")
    args=cli.parse_args()
    out=args.verification
    scores=[]
    states=[]
    params=[]
    boundaries=[]
    with threadpool_limits(limits=1,user_api="blas"):
        for case in CASES:
            for seed in SEEDS:
                maybe=list((out/"formal"/str(seed)/case).glob("*/run_*/run_metadata.json"))
                if args.partial and (not maybe or read(maybe[0])["status"]!="ALL_MODELS_PASSED"): continue
                final=load_run(out/"formal"/str(seed)/case)
                audit=read(final/"data_audit.json")
                new,meta=new_records(final,case,seed)
                prior="P0_CALIBRATED_V22"
                states.append(dict(case=case,seed=seed,n=audit["n"],status=meta["status"],quality=meta["sampling_status"],
                                   winner=meta["best_model"],seconds=meta["smc_seconds"]))
                records=list(evidence_rows(new,case,seed,prior,audit))
                if case in ("New_Vaal_P10","Allori","Dosan"):
                    obs=rows(final/"observations.csv")
                    data=series_from_observations(obs,audit)
                    points=next(r[2] for r in new if r[0]=="HAY")
                    record=next(r for r in records if r["model"]=="HAY")
                    ll=likelihood_for("HAY",data,default_priors())(points)
                    record["peak_logL"]=float(ll.max())
                scores.extend(records)
                if args.old_project.exists():
                    scores.extend(evidence_rows(historic(args.old_project,case,seed,final,audit),case,seed,"P0_V21",audit))
                for r in rows(final/"parameter_posterior_summary.csv"):
                    params.append(dict(case=case,seed=seed,model=r["model"],parameter=r["parameter"],role=r["parameter_role"],
                        mean=float(r["mean"]),median=float(r["median"]),mode=float(r["map"]),hdi90=r["hdi90"],hdi95=r["hdi95"]))
                for r in rows(final/"prior_boundary_diagnostics.csv"):
                    boundaries.append(dict(case=case,seed=seed,model=r["model"],parameter=r["parameter"],window=r["window"],
                        lower=float(r["lower_mass"]),upper=float(r["upper_mass"]),flag=r["boundary_flag"]))
    seeds=[]
    for case in CASES:
        for scheme in ("P0_V21","P0_CALIBRATED_V22"):
            a,b=([r for r in scores if (r["case"],r["scheme"],r["seed"])==(case,scheme,seed)] for seed in SEEDS)
            if a and b:
                seeds.append(dict(case=case,scheme=scheme,winner0=a[0]["winner"],winner1=b[0]["winner"],
                                  tv=sum(abs(x["prob"]-y["prob"]) for x,y in zip(a,b,strict=True))/2))
    pred=[]
    for r in rows(out/"prior_predictive_full/aggregate.csv"):
        pred.append({k:float(x) if k not in ("scheme","model") else x for k,x in r.items() if x!=""})
    refs=list(independent(out/"reference",scores))
    write_json(out/"comparison.json",dict(states=states,scores=scores,seeds=seeds,predictive=pred,
               references=refs,params=params,boundaries=boundaries))
    print(len(states),"V2.2 formal runs,",len(scores),"model rows incl. V2.1,",len(refs),"reference comparisons")


if __name__=="__main__":
    main()
