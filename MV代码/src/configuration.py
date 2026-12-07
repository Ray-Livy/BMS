"""Read V5.7 configuration and validate prior settings and the SMC budget."""
from copy import deepcopy
from pathlib import Path

import yaml

from src.io_utils import ROOT, absolute_path, require
from src.pymc_backend.smc_settings import INFERENCE_SCHEME, check_runtime, validate_sampling
from src.priors import validate_priors

DEFAULT = ROOT / "config/production.yaml"

def check_api(settings):
    require(settings.get("inference_scheme") == INFERENCE_SCHEME, "Unsupported inference_scheme")
    check_runtime()
    validate_priors(settings["priors"])
    validate_sampling(settings["smc_sampling"])


def sampling_options(cfg):
    return deepcopy(cfg)


def read_config(path: str | Path = DEFAULT) -> dict:
    try:
        cfg = yaml.safe_load(absolute_path(path).read_text(encoding="utf-8"))
        require(set(cfg) == {"inference_scheme", "paths", "priors", "smc_sampling",
                             "performance", "storage"}, "Unexpected configuration sections")
        check_api(cfg)
        paths, performance, storage = (cfg[key] for key in ("paths", "performance", "storage"))
        for key in ("input_root", "output_root"):
            require(isinstance(paths[key], str) and paths[key].strip(), f"Invalid paths.{key}")
            paths[key] = str(absolute_path(paths[key]))
        for key in ("input_files", "sheet_names"):
            value = paths[key]
            require(key == "sheet_names" and value is None or isinstance(value, list)
                    and (value or key == "input_files") and all(isinstance(item, str) and item.strip()
                                                               for item in value), f"Invalid paths.{key}")
        paths["input_files"] = [str(absolute_path(path)) for path in paths["input_files"]]
        require(paths["input_root"] != paths["output_root"], "Input and output directories must differ")
        require(paths["case_name_mode"] in ("auto", "parent_folder", "workbook_stem"), "Invalid case naming mode")
        require(isinstance(paths["xlsx_pattern"], str) and paths["xlsx_pattern"].strip(), "Invalid workbook glob")
        require(type(paths["recursive_search"]) is bool, "recursive_search must be boolean")
        performance.setdefault("smc_max_parallel_targets", 1)
        require(set(performance) == {"monitor_interval_seconds", "limit_blas_threads", "enable_cpu_monitor",
                                     "sheet_timeout_seconds", "smc_max_parallel_targets"},
                "Unexpected performance settings")
        slots = performance["smc_max_parallel_targets"]
        require(type(slots) is int and 1 <= slots <= 9,
                "performance.smc_max_parallel_targets must be an integer from 1 to 9")
        for key in ("monitor_interval_seconds", "sheet_timeout_seconds"):
            require(type(performance[key]) is int and performance[key] > 0, f"Invalid performance.{key}")
        require(type(performance["limit_blas_threads"]) is int and performance["limit_blas_threads"] == 1,
                "Workers require one BLAS thread")
        require(type(performance["enable_cpu_monitor"]) is bool, "enable_cpu_monitor must be boolean")
        require(set(storage) == {"save_figures", "figure_dpi", "save_per_model_duplicate_tables"},
                "Unexpected storage settings")
        require(type(storage["figure_dpi"]) is int and storage["figure_dpi"] > 0, "Invalid figure DPI")
        require(type(storage["save_figures"]) is bool and type(storage["save_per_model_duplicate_tables"]) is bool,
                "Storage flags must be boolean")
        return cfg
    except (KeyError, TypeError, AttributeError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid V5.7 configuration {path}: {error}") from error
