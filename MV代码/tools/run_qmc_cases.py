"""Run an auxiliary V5.7 QMC evidence comparison for selected workbooks."""
from datetime import datetime
from math import isfinite
from multiprocessing import freeze_support
from pathlib import Path
from shutil import copy2
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    freeze_support()
    from run_xlsx import prepare_cases
    from src.conditional_evidence import METHOD, PRODUCTION_QMC, run_model_qmc, run_all_qmc
    from src.workflow import source_hashes
    from src.evidence import conditional_probabilities
    from src.io_utils import digest, object_hash, table, write_json
    from src.priors import MODELS, model_prior_probabilities
    from src.pymc_backend.settings import configure_tensor_cache
    from src.configuration import read_config
    from src.evidence_report import linear_evidence

    configure_tensor_cache()
    settings = read_config()
    settings["qmc_evidence"] = dict(PRODUCTION_QMC)
    workbooks = [Path(path).resolve(strict=True) for path in sys.argv[1:]]
    cases = prepare_cases(ROOT / "examples", [str(path) for path in workbooks], None, "auto", settings)
    case_order = {path: index for index, path in enumerate(workbooks)}
    batch = ROOT / "outputs" / "qmc_case_comparison" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    batch.mkdir(parents=True)
    all_estimates = []
    completed = []
    failures = {}
    summaries = []
    for name, data, audit, observations in sorted(cases, key=lambda case: case_order[Path(case[2]["workbook"])]):
        output = batch / name
        output.mkdir()
        workbook = Path(audit["workbook"])
        copy2(workbook, output / workbook.name)
        assert digest(output / workbook.name) == audit["sha256"]
        provenance = dict(mode="QMC_ONLY", inference_scheme=METHOD, case=name, source_hashes=source_hashes(),
                          worksheet=audit["worksheet"], observations=len(data.t), input_sha256=audit["sha256"],
                          observation_sha256=object_hash(observations),
                          qmc_config_sha256=object_hash(settings["qmc_evidence"]))
        write_json(output / "config_used.json", settings)
        write_json(output / "data_audit.json", audit)
        table(output / "observations.csv", observations)
        print(f"{name} {audit['worksheet']} · {len(data.t)} observations · {output}", flush=True)
        rows, seconds = run_all_qmc(output, settings, data, provenance, False)
        for index, row in enumerate(rows):
            if row.get("error"):
                folder = output / "qmc_runs" / row["model"]
                print(f"{name} {row['model']} retry after {row['error']}", flush=True)
                rows[index] = run_model_qmc(row["model"], folder, settings, data, provenance, True)
        write_json(output / "qmc_evidence.json", rows)
        reps = [dict(model=row["model"], **rep) for row in rows for rep in row["replicates"]]
        if reps:
            table(output / "qmc_evidence_replicates.csv", reps)
        estimates = {row["model"]: row.get("logZ_conditional") for row in rows}
        if set(estimates) != set(MODELS) or any(not isinstance(x, (int, float)) or not isfinite(x)
                                               for x in estimates.values()):
            failures[name] = f"Missing finite QMC estimates. See {output / 'qmc_evidence.json'}"
            print(failures[name], flush=True)
            continue
        weights = conditional_probabilities(estimates, model_prior_probabilities(settings["priors"]))
        results = [dict(model=row["model"], conditional_log_evidence=estimates[row["model"]],
                        conditional_evidence=linear_evidence(estimates[row["model"]]),
                        normalized_qmc_weight=weights[row["model"]],
                        qmc_points=row["total_parameter_points"], power=row["power"],
                        conditional_relative_se=row["conditional_relative_se"],
                        qmc_status=row["status"]) for row in rows]
        results.sort(key=lambda row: row["normalized_qmc_weight"], reverse=True)
        table(output / "qmc_model_estimates.csv", results)
        write_json(output / "qmc_model_estimates.json", dict(**provenance, seconds=seconds, estimates=results))
        all_estimates.extend(dict(case=name, worksheet=audit["worksheet"], **row) for row in results)
        summaries.append(dict(case=name, worksheet=audit["worksheet"], observations=len(data.t),
                              ranked_first=results[0]["model"], first_weight=results[0]["normalized_qmc_weight"],
                              qmc_seconds=seconds))
        completed.append(name)
        print(f"{name} complete in {seconds:.2f} seconds. {results}", flush=True)
    if all_estimates:
        table(batch / "all_qmc_model_estimates.csv", all_estimates)
        table(batch / "case_summary.csv", summaries)
    write_json(batch / "batch_receipt.json", dict(completed=completed, failures=failures))
    raise SystemExit(bool(failures))
