"""Isolate the compiled PyTensor cache from the original projects."""
import os
from src.io_utils import ROOT


def configure_tensor_cache():
    """Keep generated PyTensor code inside the isolated environment."""
    flags = os.environ.get("PYTENSOR_FLAGS", "").strip(",")
    configured = dict(part.split("=", 1) for part in flags.split(",") if "=" in part)
    if "base_compiledir" not in configured:
        cache = ROOT / ".cache" / "pytensor"
        configured["base_compiledir"] = cache.as_posix()
    configured.setdefault("cxx", "")
    os.environ["PYTENSOR_FLAGS"] = ",".join(f"{key}={value}" for key, value in configured.items())
