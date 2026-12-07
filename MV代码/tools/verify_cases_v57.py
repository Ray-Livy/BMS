
"""Verify published V5.7 evidence, posterior and batch-summary compatibility."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from run_batch_xlsx import summary_values
from src.evidence import published_evidence_verified
from src.io_utils import object_hash, read, table, write_json
from src.posterior_artifacts import load_failure_time_draws
from src.workflow import source_hashes


def verify(output):
    results = {}
    for file in sorted(output.glob("*/*/run_metadata.json")):
        run = read(file)
        folder = file.parent
        priors = read(folder / "config_used.json")["priors"]
        assert published_evidence_verified(folder, run)
        assert run["source_hashes"] == source_hashes()
        assert run["prior_sha256"] == object_hash(priors)
        summary_values(folder, run, run["prior_sha256"])
        model = folder / "models" / "MINV"
        receipt = read(model / "run.json")
        samples, _ = load_failure_time_draws(model, "MINV")
        low, high = receipt["tf_support"]
        assert np.all((samples > low) & (samples < high))
        status = dict(folder=str(folder.relative_to(ROOT)), status=run["status"],
                      sampling_status=run["sampling_status"], best_model=run["best_model"],
                      best_weight=run["best_conditional_model_selection_weight"],
                      minv_sample_count=len(samples), minv_tf_median=float(np.median(samples)),
                      conditional_logZ={row["model"]: row["logZ_conditional"]
                                        for row in read(folder / "smc_evidence.json")})
        print(run["case_name"], status, flush=True)
        results[run["case_name"]] = status
    assert len(results) == 2
    write_json(output / "verification.json", results)
    receipt = output / "batches" / "v57_verification" / "BATCH_CASES.csv"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    table(receipt, [dict(case_name=name, output=str(ROOT / row["folder"]))
                    for name, row in results.items()])


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())

