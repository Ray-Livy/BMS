"""Read MS-SMC configuration and validate prior settings and the SMC budget."""
from copy import deepcopy
from pathlib import Path

import yaml

from src.io_utils import ROOT, absolute_path, require
from src.pymc_backend.smc_settings import DEFAULT_SMC, INFERENCE_SCHEME, check_runtime, validate_sampling
from src.priors import validate_priors
from src.units import normalize_units

DEFAULT = ROOT / "config/production.yaml"
SMOKE = ROOT / "config/smoke.yaml"
PRODUCTION_BUDGET_KEYS = ("draws", "chains", "threshold", "correlation_threshold", "blas_cores")


def production_budget_mismatches(settings):
    cfg = settings["smc_sampling"]
    return [f"{key}={cfg[key]!r} (expected {DEFAULT_SMC[key]!r})"
            for key in PRODUCTION_BUDGET_KEYS if cfg[key] != DEFAULT_SMC[key]]


def production_budget(settings):
    return not production_budget_mismatches(settings)


def validate_output_mode(output, mode):
    smoke = any("smoke" in part.casefold() for part in Path(output).parts)
    require(smoke == (mode == "SMOKE"),
            "Use a separate output path containing 'smoke' for SMOKE runs only")


def check_api(settings):
    require(settings.get("inference_scheme") == INFERENCE_SCHEME, "Unsupported inference_scheme")
    check_runtime()
    normalize_units(settings["input"]["units"])
    validate_priors(settings["priors"])
    validate_sampling(settings["smc_sampling"])
    require(settings.get("mode") in {"PRODUCTION","SMOKE"}, "Invalid execution mode")
    if settings["mode"] == "PRODUCTION":
        mismatches = production_budget_mismatches(settings)
        require(not mismatches, "V6 production SMC budget differs: " + ", ".join(mismatches))
    else:
        require(settings["smc_sampling"]["draws"] < DEFAULT_SMC["draws"],
                "SMOKE requires a reduced population budget")


def sampling_options(cfg):
    return deepcopy(cfg)


def read_config(path: str | Path = DEFAULT) -> dict:
    try:
        cfg = yaml.safe_load(absolute_path(path).read_text(encoding="utf-8"))
        require(set(cfg) == {"inference_scheme", "paths", "priors", "smc_sampling",
                             "performance", "storage", "input", "mode"}, "Unexpected configuration sections")
        require(isinstance(cfg["input"], dict) and set(cfg["input"]) == {"units"},
                "input must contain the units mapping")
        cfg["input"]["units"] = normalize_units(cfg["input"]["units"])
        check_api(cfg)
        paths, performance, storage = (cfg[key] for key in ("paths", "performance", "storage"))
        for key in ("input_root", "output_root", "temporary_root"):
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
        require(type(slots) is int and 1 <= slots <= 3,
                "performance.smc_max_parallel_targets must be an integer from 1 to 3")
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
        raise ValueError(f"Invalid MS-SMC configuration {path}: {error}") from error
