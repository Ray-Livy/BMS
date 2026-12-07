"""Orchestrate native SMC case runs, with compatible reports and resume."""
from importlib.metadata import version
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
import traceback
from uuid import uuid4

import numpy as np
import scipy
import yaml

from src.configuration import check_api, validate_output_mode
from src.report import publish
from src.resources import THREAD_LIMITS, monitor
from src.case_data import CaseData
from src.evidence import EVIDENCE_SCHEMA_VERSION, FORMAL_CASE_STATUS, evidence_provenance, published_evidence_verified
from src.units import configured_units_match, unit_metadata
from src.io_utils import ROOT, digest, object_hash, read, require, table, write_json
from src.model_evaluation import likelihood_metadata
from src.priors import MODELS, prior_scheme
from src.pymc_backend.smc import run_all_smc, targets
from src.pymc_backend.smc_settings import INFERENCE_SCHEME, METHOD, PACKAGE, VERSION, configure_tensor_cache


def source_hashes():
    files = [ROOT / name for name in ("run_xlsx.py", "run_batch_xlsx.py", "requirements.txt")]
    files.extend(sorted((ROOT / "src").rglob("*.py")))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def write_hashes(output):
    destination = output / "SHA256SUMS.txt"
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path not in (destination, temporary) and path.name != ".run.lock":
                stream.write(f"{digest(path)}  {path.relative_to(output).as_posix()}\n")
    temporary.replace(destination)


@contextmanager
def protect_checkpoint_directory(output):
    with (output / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def record(output, message):
    print(message, flush=True)
    with (output / "orchestrator.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")


def _progress(output, stage, states):
    result = {model: dict(stage=states.get(model, {}).get("status", stage)) for model in MODELS}
    write_json(output / "worker_progress.json", result)


def run_jobs(output, settings, data, provenance, resume):
    """Schedule the five anchor SMC targets with parallel populations inside each target."""
    states = {}
    slots = settings["performance"].get("smc_max_parallel_targets", 1)
    record(output, f"SMC · 最多 {slots} 个并发目标，每目标 {settings['smc_sampling']['cores']} 个并行群体")

    def progress(model,target,attempt):
        states[model] = {"status":"SMC_RUNNING"}
        _progress(output,"SMC_QUEUED",states)
        record(output,f"{model}/{target} · SMC attempt {attempt}")

    return run_all_smc(output,settings,data,provenance,progress=progress)


def prepare_output(output, metadata, settings, resume):
    if resume:
        previous=read(output/"run_metadata.json")
        require(previous["status"]!=FORMAL_CASE_STATUS,"Completed run is protected")
        require(previous.get("prior_sha256") == metadata.get("prior_sha256"),
                "Resume refused: prior fingerprint differs. Start a new run with the current priors.")
        require(evidence_provenance(previous)==evidence_provenance(metadata)
                and read(output/"config_used.json")==settings
                and yaml.safe_load((output/"config_used.yaml").read_text(encoding="utf-8"))==settings,
                "Resume refused: SMC provenance or configuration changed")
        history=output/"resume_history"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        history.mkdir(parents=True)
        for name in ("run_metadata.json","FINAL_REPORT.md","smc_execution.json","sampling_timing.json"):
            if (output/name).is_file():
                shutil.copy2(output/name,history/name)
        return
    write_json(output/"config_used.json",settings)
    (output/"config_used.yaml").write_text(yaml.safe_dump(settings,allow_unicode=True,sort_keys=False),encoding="utf8")


def run_case(output: Path, case: CaseData, settings: dict, resume: bool=False) -> dict:
    """Run one preflighted case and publish usable approximate estimates."""
    configure_tensor_cache()
    start=perf_counter_ns()
    name,data,audit,rows=case
    mode=settings.get("mode","PRODUCTION")
    require(mode in {"PRODUCTION","SMOKE"},"Unknown run mode")
    check_api(settings)
    validate_output_mode(settings["paths"]["output_root"], mode)
    target_root=Path(settings["paths"]["output_root"]).resolve()
    require(output.resolve().is_relative_to(target_root), "Run directory must be inside its configured output root")
    if mode == "PRODUCTION":
        require(configured_units_match(audit, settings["input"]["units"]),
                "Production requires consistent declared input units")
    require(digest(Path(audit["workbook"]))==audit["sha256"],"Workbook changed since preflight")
    if not resume:
        output.mkdir(parents=True,exist_ok=False)
    with protect_checkpoint_directory(output):
        previous=read(output/"run_metadata.json") if resume else {}
        cfg=settings["smc_sampling"]
        policies={model:likelihood_metadata(model, data, settings["priors"]) for model in MODELS}
        plans={model:targets(model,len(data.t)) for model in MODELS}
        settings=dict(settings,mode=mode,likelihood_policy_by_model=policies,smc_target_by_model=plans)
        metadata=dict(case_name=name,workbook=audit["workbook"],worksheet=audit["worksheet"],
                      run_id=previous.get("run_id") or uuid4().hex,mode=mode,inference_scheme=INFERENCE_SCHEME,
                      evidence_schema_version=EVIDENCE_SCHEMA_VERSION,posterior_sampler_method=METHOD,
                      posterior_sampler_package=PACKAGE,posterior_sampler_version=VERSION,evidence_method=METHOD,
                      source_hashes=source_hashes(),input_sha256=audit["sha256"],observation_count=len(data.t),
                      likelihood_observation_count=data.n-1,
                      observation_sha256=object_hash(dict(t=data.t.tolist(),y=data.y.tolist(),t0=data.T0, t_last=data.t_last,
                                                          original_last=data.T_last_original, original_time_raw=data.original_time_raw.tolist(),
                                                          units=unit_metadata(settings["input"]["units"]),
                                                          movement_direction=data.movement_direction, rows=rows)),
                      config_sha256=object_hash(settings),smc_config_sha256=object_hash(cfg),
                      prior_sha256=object_hash(settings["priors"]),priors=settings["priors"],
                      prior_scheme=prior_scheme(settings["priors"]),
                      dependencies=dict(numpy=np.__version__,scipy=scipy.__version__,pymc=version(PACKAGE),
                                        pytensor=version("pytensor"),arviz_stats=version("arviz-stats")),
                      python=sys.version,threads={k:os.environ.get(k) for k in THREAD_LIMITS},
                      likelihood_policy_by_model=policies,smc_target_by_model=plans,sampler_config=cfg,
                      status="SMC_RUNNING",resumed=resume,started_utc=datetime.now(timezone.utc).isoformat())
        prepare_output(output,metadata,settings,resume)
        provenance=evidence_provenance(metadata)
        write_json(output/"run_metadata.json",metadata)
        write_json(output/"data_audit.json",dict(audit,likelihood_policy_by_model=policies,smc_target_by_model=plans))
        table(output/"observations.csv",rows)
        enabled=settings["performance"]["enable_cpu_monitor"]
        with monitor(enabled) as resources:
            sampling=perf_counter_ns()
            try:
                runs=run_jobs(output,settings,data,provenance,resume)
            except Exception:
                metadata.update(status="SMC_EXECUTION_FAILED", execution_error=traceback.format_exc())
                write_json(output/"run_metadata.json",metadata)
                raise
            smc_seconds=(perf_counter_ns()-sampling)/1e9
            _progress(output,"REPORTING",{})
            reporting=perf_counter_ns()
            try:
                summary=publish(output,data,audit,runs,settings,metadata)
            except Exception:
                metadata.update(status="REPORT_FAILED",report_error=traceback.format_exc())
                write_json(output/"run_metadata.json",metadata)
                raise
            reporting_seconds=(perf_counter_ns()-reporting)/1e9
        write_json(output/"resource_usage.json",resources)
        preparation=audit.get("input_preparation_seconds",0.)
        computation=sum(run["total_seconds"] for run in runs.values())
        measured=dict(smc_seconds=smc_seconds,case_calculation_seconds=smc_seconds,
                      five_model_smc_active_parallel_wall_seconds=smc_seconds,
                      smc_target_seconds_sum=computation,
                      smc_max_parallel_targets=settings["performance"].get("smc_max_parallel_targets", 1),
                      input_preparation_seconds=preparation,report_seconds=reporting_seconds,
                      end_to_end_wall_seconds=(perf_counter_ns()-start)/1e9+preparation,
                      models={m:{"total_seconds":run["total_seconds"],
                                 "targets":{t:x["seconds"] for t,x in run["targets"].items()}}
                              for m,run in runs.items()})
        failures={f"{m}/{t}":x["error"] for m,run in runs.items()
                  for t,x in run["targets"].items() if x["error"]}
        if failures:
            write_json(output/"execution_failures.json",failures)
        else:
            (output/"execution_failures.json").unlink(missing_ok=True)
        write_json(output/"sampling_timing.json",measured)
        table(output/"sampling_timing.csv",[dict(model=m,**row) for m,row in measured["models"].items()])
        metadata.update(summary,**{k:v for k,v in measured.items() if k!="models"},
                        completed_utc=datetime.now(timezone.utc).isoformat())
        if metadata["status"]==FORMAL_CASE_STATUS:
            require(published_evidence_verified(output,metadata),"Cannot finalize inconsistent SMC estimates")
        write_json(output/"run_metadata.json",metadata)
        _progress(output,"FINISHED",runs)
        with (output/"FINAL_REPORT.md").open("a",encoding="utf8") as stream:
            stream.write(f"\nSMC 调度上限 {measured['smc_max_parallel_targets']} 个目标。"
                         f"阶段墙钟 {smc_seconds:.3f} 秒，目标累计 {computation:.3f} 秒，"
                         f"端到端 {measured['end_to_end_wall_seconds']:.3f} 秒。\n")
        record(output,f"{name} · {metadata['sampling_status']}")
        write_hashes(output)
        return dict(metadata,output=str(output))
