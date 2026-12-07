"""Run the production five-model landslide workflow on Excel workbooks."""

import os

from src.resources import THREAD_LIMITS

# Inherit these before any module imports NumPy, SciPy, or scikit-learn.
for variable in THREAD_LIMITS:
    os.environ[variable] = "1"

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import argparse
import json
from collections import defaultdict
from datetime import datetime
from multiprocessing import freeze_support
from pathlib import Path
import re
import shutil
from time import perf_counter_ns
from typing import Sequence

from src.configuration import DEFAULT, check_api, read_config, sampling_options
from src.report import format_metric
from src.workflow import run_case
from src.case_data import CaseData, load_cases, test_case
from src.evidence import formally_completed
from src.io_utils import ROOT, absolute_path, require, table
from src.priors import MODELS
from src.pymc_backend.smc_settings import configure_tensor_cache

from src.workflow import protect_checkpoint_directory


def production_settings(path: str | Path = DEFAULT) -> dict:
    """Load the resolved production settings for an entry point or tool."""
    return sampling_options(read_config(path))


def candidates(directory: Path, recursive: bool, pattern: str) -> list[Path]:
    """Find workbooks while ignoring the lock files created by Excel."""
    paths = directory.rglob(pattern) if recursive else directory.glob(pattern)
    return [
        p.resolve()
        for p in paths
        if p.is_file() and p.suffix.lower() == ".xlsx" and not p.name.startswith("~$")
    ]


def safe_name(value: str) -> str:
    """Return a safe case-directory component for the existing naming rules."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")
    require(name and not Path(name).is_reserved(), f"Invalid Windows case directory: {value}")
    return name


def prepare_cases(
    input_root: Path,
    specified: Sequence[str | Path],
    sheets: Sequence[str] | None,
    mode: str,
    settings: dict | None = None,
) -> list[CaseData]:
    """Discover, validate, and name cases for one CLI invocation."""
    configure_tensor_cache()
    settings = production_settings() if settings is None else settings
    options = settings["paths"]
    pattern = options["xlsx_pattern"]
    paths = sorted(
        (
            (absolute_path(p) for p in specified)
            if specified
            else candidates(input_root, options["recursive_search"], pattern)
        ),
        key=lambda p: str(p).casefold(),
    )
    require(paths, "No case workbooks found")
    require(mode in ("auto", "parent_folder", "workbook_stem"), "Invalid CASE_NAME_MODE")
    require(len({str(p).casefold() for p in paths}) == len(paths), "Duplicate input workbook paths")
    selected_by_parent = defaultdict(set)
    for path in paths:
        selected_by_parent[path.parent].add(path)
    names_seen = {}
    cases = []
    for path in paths:
        loading = perf_counter_ns()
        stem = path.stem.removesuffix("_最终加速阶段")
        parent = path.parent
        use_parent_name = mode == "parent_folder" or (
            mode == "auto"
            and parent != input_root
            and len(selected_by_parent[parent].union(candidates(parent, False, pattern))) == 1
        )
        base = parent.name if use_parent_name else stem
        records = load_cases([path], sheets, priors=settings["priors"])
        read_seconds = (perf_counter_ns() - loading) / 1e9
        for _, data, audit, rows in records:
            label = audit["worksheet"]
            name = safe_name(f"{base}_{label}" if len(records) > 1 else base)
            source = f"{path} / {label}"
            name_key = name.casefold()
            conflict = names_seen.get(name_key)
            require(conflict is None, f"Duplicate case name {name!r}: {conflict} and {source}")
            names_seen[name_key] = source
            checked = perf_counter_ns()
            check = test_case(data, settings["priors"])
            preparation = read_seconds + (perf_counter_ns() - checked) / 1e9
            cases.append(
                (
                    name,
                    data,
                    {
                        **audit,
                        "dataset": name,
                        "case": name,
                        "check": check,
                        "input_preparation_seconds": preparation,
                    },
                    rows,
                )
            )
    return cases


def main() -> int:
    """Resolve CLI overrides, preflight inputs, and dispatch the requested mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Audit inputs and formulas without sampling"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT, help="YAML configuration")
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--xlsx", nargs="+", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--case-name-mode", choices=("auto", "parent_folder", "workbook_stem"))
    parser.add_argument(
        "--resume", type=Path, help="Continue one matching timestamped run directory"
    )
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--sheets", nargs="+")
    select.add_argument("--all-sheets", action="store_true")
    args = parser.parse_args()
    cfg = read_config(args.config)
    paths = cfg["paths"]
    if args.input_root:
        paths["input_root"] = str(absolute_path(args.input_root))
    if args.output_root:
        paths["output_root"] = str(absolute_path(args.output_root))
    if args.xlsx:
        paths["input_files"] = [str(absolute_path(p)) for p in args.xlsx]
    if args.case_name_mode:
        paths["case_name_mode"] = args.case_name_mode
    if args.all_sheets:
        paths["sheet_names"] = None
    elif args.sheets is not None:
        paths["sheet_names"] = args.sheets
    require(paths["input_root"] != paths["output_root"], "Input and output directories must differ")
    print(
        f"Input: {paths['input_root']} ({paths['input_files'] or paths['xlsx_pattern']})\n"
        f"Output: {paths['output_root']}",
        flush=True,
    )
    settings = sampling_options(cfg)
    check_api(settings)
    cases = prepare_cases(
        Path(paths["input_root"]),
        paths["input_files"],
        paths["sheet_names"],
        paths["case_name_mode"],
        settings,
    )
    paths["resolved_inputs"] = sorted({case[2]["workbook"] for case in cases})
    require(
        all(Path(case[2]["workbook"]).parent != Path(paths["output_root"]) for case in cases),
        "Output directory cannot be an input workbook directory",
    )
    for name, _, a, _ in cases:
        counts = ", ".join(
            f"{m}={a['likelihood_policy_by_model'][m]['likelihood_observation_count']}" for m in MODELS
        )
        print(
            f"{name} / {a['workbook']} / {a['worksheet']}: {a['check']}; Time {a['t_min']:g}–{a['t_last']:g}; "
            f"tf support ({a['tf_prior'][0]:g}, {a['tf_prior'][1]:g}); initial inverse velocity y0={a['y0']:.9g}; "
            f"raw sigma_e prior {a['sigma_e_prior_raw']}; likelihood counts {counts}",
            flush=True,
        )
    if args.check:
        print("SMC configuration: " + json.dumps(settings["smc_sampling"], sort_keys=True), flush=True)
        return 0
    output = Path(paths["output_root"])
    if args.resume:
        require(len(cases) == 1, "Resume requires exactly one selected case and sheet")
        target = absolute_path(args.resume)
        require(
            target.parent == output / cases[0][0] and target.name.startswith("run_"),
            "Resume path must be under the selected output root and case",
        )
    results = []
    batch = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for case in cases:
        target = absolute_path(args.resume) if args.resume else output / case[0] / f"run_{batch}"
        result = run_case(target, case, settings, bool(args.resume))
        results.append(result)
        print(f"{result['case_name']} 证据状态 {result['status']}", flush=True)
        if result.get("evidence_blockers"):
            print("发布条件未通过 · " + ", ".join(result["evidence_blockers"]), flush=True)
        for label, model_key, weight_key in (
            ("正式最优模型", "best_model", "best_conditional_model_selection_weight"),
            ("诊断估算首位", "diagnostic_best_model", "diagnostic_best_weight"),
        ):
            if result.get(model_key):
                print(f"{label} · {result[model_key]}  {result[weight_key]:.2%}", flush=True)
                break
        print(f"最终报告 · {target / 'FINAL_REPORT.md'}", flush=True)
    summary_dir = output / "batches" / batch
    summary_dir.mkdir(parents=True, exist_ok=False)
    table(summary_dir / "ALL_CASES_SUMMARY.csv", results)
    lines = [
        "# 案例计算汇总",
        "",
        "SMC 阶段和端到端耗时分别记录。",
        "",
        "| 案例 | 状态 | SMC 墙钟（秒） | 端到端（秒） | 最优模型 | 完整 tf 中位数 | 有效后验质量 | 条件有效 tf 中位数 |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {r['case_name']} | {r['status']} | "
        f"{format_metric(r.get('smc_seconds'), '.3f')} | "
        f"{r['end_to_end_wall_seconds']:.3f} | {r['best_model'] or '—'} | "
        f"{format_metric(r.get('best_tf_median'), '.3f')} | "
        f"{format_metric(r.get('best_tf_posterior_valid_mass'), '.4%')} | "
        f"{format_metric(r.get('best_tf_valid_median'), '.3f')} |"
        for r in results
    )
    (summary_dir / "ALL_CASES_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name in ("ALL_CASES_SUMMARY.csv", "ALL_CASES_REPORT.md"):
        temp = output / f".{batch}_{name}"
        shutil.copyfile(summary_dir / name, temp)
        temp.replace(output / name)
    return int(any(not formally_completed(r) for r in results))


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
