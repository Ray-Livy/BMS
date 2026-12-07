"""Compare truncated full-posterior and conditional 95% ArviZ HDIs."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import arviz_stats as az
import numpy as np
from src.io_utils import table
from src.posterior_artifacts import load_failure_time_draws, require_equal_weights


def compare(batch):
    import csv
    with (batch / "all_arviz_valid_failure_time_hdi95.csv").open(encoding="utf-8-sig", newline="") as stream:
        conditional = list(csv.DictReader(stream))
    rows = []
    for record in conditional:
        case, model = record["case"], record["model"]
        folder = batch / case / "posterior" / "models" / model
        values, weights = load_failure_time_draws(folder, model)
        require_equal_weights(values, weights)
        last = float(record["last_observation_time"])
        future = values[values > last]
        assert len(future) == int(record["valid_draws"])
        lo, hi = map(float, az.hdi(values, prob=.95, method="nearest"))
        kept = (future >= lo) & (future <= hi)
        covered = int(np.count_nonzero(kept))
        valid_hdi = [float(record[name]) if record[name] else None for name in ("hdi_lower", "hdi_upper")]
        row = dict(case=case, model=model, last_observation_time=last,
                   full_hdi_lower=lo, full_hdi_upper=hi,
                   clipped_lower=max(lo, last) if hi > last else None,
                   clipped_upper=hi if hi > last else None,
                   clipped_covered_valid_draws=covered, valid_draws=len(future),
                   clipped_conditional_coverage=covered / len(future) if len(future) else None,
                   valid_hdi_lower=valid_hdi[0], valid_hdi_upper=valid_hdi[1],
                   sampling_status=record["sampling_status"])
        rows.append(row)
    assert len(rows) == len(conditional) and rows
    table(batch / "all_arviz_full_vs_clipped_vs_valid_hdi95.csv", rows)
    for r in rows:
        print(r["case"], r["model"], r["clipped_lower"], r["clipped_upper"],
              r["clipped_conditional_coverage"])


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve(strict=True))
