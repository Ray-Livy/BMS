"""Production sampler identity and configurable native PyMC NUTS settings."""
from importlib.metadata import version
import os

from src.io_utils import ROOT, require
from src.priors import MODELS

INFERENCE_SCHEME = "anchor_conditional_pymc_nuts_minv_uniform_slope_oinv_ooa_v57"
METHOD = "pymc_native_nuts_minv_uniform_slope_oinv_ooa_v57"
PACKAGE = "pymc"
VERSION = "6.4.0"
THRESHOLDS = dict(max_rhat=1.01, min_bulk_ess=400, min_tail_ess=400,
                  min_bfmi=.30, max_depth_fraction=.01, max_divergences=0)
KEYS = {"method", "package", "version", "chains", "cores", "draws", "tune",
        "target_accept", "max_treedepth", "seeds"}


def check_runtime():
    require(version(PACKAGE) == VERSION, f"Use PyMC {VERSION} in the isolated V5.7 environment")


def validate_sampling(cfg):
    require(set(cfg) == KEYS, "Unexpected posterior_sampling keys")
    require((cfg["method"], cfg["package"], cfg["version"]) == (METHOD, PACKAGE, VERSION),
            "Unsupported sampler identity")
    for name, minimum in dict(chains=4, cores=1, draws=4, tune=1, max_treedepth=1).items():
        require(type(cfg[name]) is int and cfg[name] >= minimum, f"Invalid sampler {name}")
    require(cfg["cores"] <= cfg["chains"], "cores must be at most chains")
    require(type(cfg["target_accept"]) in (int, float) and .5 < cfg["target_accept"] < 1.,
            "Invalid target_accept")
    seeds = cfg["seeds"]
    require(set(seeds) == set(MODELS) and all(type(x) is int and 0 <= x < 2**32 for x in seeds.values())
            and len(set(seeds.values())) == len(MODELS), "Invalid model seed blocks")


def configure_tensor_cache():
    """Keep generated PyTensor code inside the isolated environment."""
    flags = os.environ.get("PYTENSOR_FLAGS", "").strip(",")
    configured = dict(part.split("=", 1) for part in flags.split(",") if "=" in part)
    if "base_compiledir" not in configured:
        cache = ROOT / ".cache" / "pytensor"
        configured["base_compiledir"] = cache.as_posix()
    configured.setdefault("cxx", "")
    os.environ["PYTENSOR_FLAGS"] = ",".join(f"{key}={value}" for key, value in configured.items())
