"""Compute ArviZ nearest 95% HDIs from the saved future-only NUTS samples."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import arviz_stats as az
from src.io_utils import read, table
from src.priors import MODELS
from src.posterior_artifacts import load_failure_time_draws, require_equal_weights


def calculate(batch):
    rows = []
    cases = read(batch / "batch_receipt.json")["completed"]
    for case in cases:
        output = batch / case / "posterior"
        metadata = read(output / "posterior_run.json")
        last = read(output / "data_audit.json")["t_last"]
        for model in MODELS:
            folder = output / "models" / model
            times, weights = load_failure_time_draws(folder, model, metadata["completed"][model])
            require_equal_weights(times, weights)
            future = times[times > last]
            if len(future):
                low, high = map(float, az.hdi(future, prob=.95, method="nearest"))
                assert last < low <= high and high <= float(future.max())
            else:
                low = high = None
            rows.append(dict(case=case, model=model, last_observation_time=last, draws=len(times),
                             valid_draws=len(future), valid_mass=len(future) / len(times),
                             hdi_probability=.95, hdi_method="nearest", hdi_lower=low, hdi_upper=high,
                             lower_days_after_last=(low-last if low is not None else None),
                             upper_days_after_last=(high-last if high is not None else None),
                             sampling_status=metadata["statuses"][model], arviz_stats_version=az.__version__))
        table(output / "arviz_valid_failure_time_hdi95.csv", [row for row in rows if row["case"] == case])
    assert len(rows) == len(cases) * len(MODELS) and rows
    table(batch / "all_arviz_valid_failure_time_hdi95.csv", rows)


if __name__ == "__main__":
    calculate(Path(sys.argv[1]).resolve(strict=True))
