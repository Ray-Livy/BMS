"""Settings and runtime identity for the native SMC production scheme."""
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from .settings import configure_tensor_cache
from src.io_utils import require

METHOD = "pymc_native_smc_conditional_minv_uniform_slope_oinv_ooa_v57"
INFERENCE_SCHEME = "anchor_conditional_pymc_smc_minv_uniform_slope_oinv_ooa_v57"
PACKAGE, VERSION = "pymc", "6.4.0"
COMPLETED = "SMC_COMPLETED_APPROXIMATE"
WARNING = "SMC_WARNING_HIGH_VARIABILITY"
FAILED = "SMC_FAILED"
VALID = {COMPLETED, WARNING}
DEFAULT_SMC = dict(method=METHOD, draws=1000, chains=4, cores=4, threshold=.5,
                   correlation_threshold=.05, seed_base=930000, blas_cores=1,
                   progressbar=False, max_target_runtime_seconds=None)


def check_runtime():
    try:
        installed = version(PACKAGE)
    except PackageNotFoundError as error:
        raise ValueError(f"PyMC {VERSION} is required. Use the V5.7 environment documented in README.md.") from error
    require(installed == VERSION, f"Use PyMC {VERSION}; found {installed}")


def validate_sampling(cfg):
    require(cfg.keys() == DEFAULT_SMC.keys() and cfg["method"] == METHOD, "Invalid smc_sampling keys or method")
    for key, minimum in dict(draws=5, chains=1, cores=1, blas_cores=1, seed_base=0).items():
        require(type(cfg[key]) is int and cfg[key] >= minimum, f"Invalid SMC {key}")
    require(cfg["cores"] <= cfg["chains"], "SMC cores must be at most chains")
    for key in ("threshold", "correlation_threshold"):
        require(type(cfg[key]) in (int, float) and 0 < cfg[key] < 1, f"Invalid SMC {key}")
    require(type(cfg["progressbar"]) is bool, "Invalid SMC progressbar")
    timeout = cfg["max_target_runtime_seconds"]
    require(timeout is None or type(timeout) in (int, float) and isfinite(timeout) and timeout > 0,
            "Invalid SMC runtime limit")
