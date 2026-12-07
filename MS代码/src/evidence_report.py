"""Publish validated SMC evidence and explicit independent-replicate uncertainty."""
from math import exp, log
from sys import float_info

from src.evidence import (CSV_NAME,EVIDENCE_SCHEMA_VERSION,FORMAL_CASE_STATUS,PROVISIONAL,SMC_ARTIFACTS,
                          conditional_probabilities,evidence_provenance,finite,summarize_model_evidence)
from src.io_utils import digest,table,write_json
from src.configuration import production_budget
from src.priors import MODELS,model_prior_probabilities
from src.pymc_backend.smc import targets
from src.pymc_backend.smc_settings import COMPLETED,FAILED,METHOD,PACKAGE,VALID,VERSION,WARNING


def linear_evidence(log_evidence):
    if not finite(log_evidence):
        return None
    return "Infinity" if log_evidence > log(float_info.max) else exp(log_evidence)


def publish_evidence(output,settings,metadata,runs):
    prior=model_prior_probabilities(settings["priors"])
    evidence=summarize_model_evidence(runs,prior,settings["smc_sampling"]["seed_base"])
    valid=all(r["status"] in VALID for r in evidence)
    warn=any(r["status"]==WARNING for r in evidence)
    quality=(WARNING if warn else COMPLETED) if valid else FAILED
    publish=valid and metadata["mode"]=="PRODUCTION" and production_budget(settings)
    diagnostic=conditional_probabilities({r["model"]:r["logZ_conditional"] for r in evidence},prior) if valid else {}
    status=FORMAL_CASE_STATUS if publish else PROVISIONAL
    write_json(output/"smc_evidence.json",evidence)
    write_json(output/"smc_diagnostics.json",dict(quality=quality,multimodal_limitation="MULTIMODAL_LIMITATION_CONFIRMED",
               bootstrap=dict(replicates=2048,method="independent target-population bootstrap"),
               targets={m:r["targets"] for m,r in runs.items()}))
    cols=("model","target","attempt","replicate_id","seed","draws","stages","final_beta",
          "log_marginal_likelihood","mean_acceptance_rate","initial_support_fraction","unique_particle_fraction")
    reps=[dict(zip(cols,[m,t,a["attempt"],*[rep[k] for k in cols[3:]]]))
          for m,run in runs.items() for t,row in run["targets"].items()
          for a in row["attempts"] for rep in a["replicates"]]
    if reps:
        table(output/"smc_replicates.csv",reps)
    else:
        (output/"smc_replicates.csv").write_text(",".join(cols)+"\n",encoding="utf-8")
    records=[]
    for row in evidence:
        m=row["model"]
        plan=targets(m,metadata["observation_count"])
        records.append(dict(model=m,mode=metadata["mode"],observation_count=metadata["observation_count"],
            likelihood_observation_count=metadata["likelihood_observation_count"],inference_scheme=metadata["inference_scheme"],
            evidence_schema_version=EVIDENCE_SCHEMA_VERSION,posterior_sampler_method=METHOD,
            posterior_sampler_package=PACKAGE,posterior_sampler_version=VERSION,evidence_method=METHOD,
            sampling_status=runs[m]["status"],qmc_status=None,conditional_weight_status=status,
            concentration_status=None,conditional_model_prior=prior[m], evidence_target=plan["target"],
            full_indices=plan["full_indices"],initial_indices=plan["initial_indices"],anchor_indices=plan["anchor_indices"],
            logZ_full=row["logZ_full"] if publish else None,logZ_initial=row["logZ_initial"] if publish else None,
            logZ_anchor=row["logZ_anchor"] if publish else None,
            logZ_conditional=row["logZ_conditional"] if publish else None,
            conditional_relative_se=row["conditional_relative_se"],power=None,
            conditional_model_selection_weight=diagnostic[m] if publish else None,
            diagnostic_logZ_conditional=None if publish else row["logZ_conditional"],
            diagnostic_conditional_model_selection_weight=None if publish else diagnostic.get(m),
            conditional_evidence=linear_evidence(row["logZ_conditional"]) if publish else None,
            smc_status=row["status"],conditional_logZ_interval95=row["conditional_logZ_interval95"],
            weight_interval95=row["weight_interval95"],weight_winner_frequency=row["weight_winner_frequency"]))
    for name in ("conditional_model_evidence.csv",CSV_NAME):
        table(output/name,records)
    write_json(output/"conditional_model_evidence.json",records)
    write_json(output/"smc_execution.json",dict(provenance=evidence_provenance(metadata),
               hashes={name:digest(output/name) for name in SMC_ARTIFACTS+(CSV_NAME,)},
               run_hashes={m:digest(output/"models"/m/"run.json") for m in MODELS}))
    winner=max(diagnostic,key=diagnostic.get) if diagnostic else None
    if publish:
        blockers=[]
    elif valid:
        blockers=["NON_PRODUCTION_BUDGET"]
    else:
        blockers=[f'{m}/{t}:{row["status"]}' for m,run in runs.items()
                  for t,row in run["targets"].items() if row["status"]==FAILED]
    return dict(status=status,sampling_status=quality,conditional_weight_status=status,
                conditional_evidence_status=status,evidence_blockers=blockers,
                best_model=winner if publish else None,best_conditional_model_selection_weight=diagnostic[winner] if publish else None,
                diagnostic_best_model=winner if not publish else None,
                diagnostic_best_weight=diagnostic[winner] if winner and not publish else None,
                smc_execution_sha256=digest(output/"smc_execution.json")),records
