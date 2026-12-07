"""Verified failure-time samples shared by diagnostic export tools."""
from pathlib import Path
import numpy as np
from .io_utils import digest, read, require
from .reporting import posterior_archive


def load_failure_time_draws(folder: Path, model: str, filename: str | None = None):
    """Return finite failure-time draws and stored weights after checking provenance."""
    run = read(folder / "run.json")
    recorded_name = run["posterior_file"]
    require(filename is None or filename == recorded_name, f"{model}: posterior filename differs")
    path = folder / recorded_name
    require(digest(path) == run["posterior_sha256"], f"{path}: posterior digest differs")
    _, weights, columns = posterior_archive(path, model)
    times = columns["tf"]
    require(times.size and np.isfinite(times).all(), f"{path}: invalid failure-time values")
    return times, weights


def require_equal_weights(times, weights):
    require(bool(np.all(weights == 1. / len(times))), "ArviZ HDI requires equally weighted samples")
