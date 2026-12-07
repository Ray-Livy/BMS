"""Workbook discovery, per-sheet validation, and deterministic case preparation."""
from datetime import date, datetime, time
from pathlib import Path, PureWindowsPath
import re
from time import perf_counter_ns
from typing import TypeAlias

import numpy as np
from openpyxl import load_workbook
from openpyxl.worksheet._reader import WorkSheetParser

from .io_utils import absolute_path, digest, require
from .model_evaluation import likelihood_for, likelihood_metadata
from .models import DIMS, MODELS, PREDICT, valid_domain
from .priors import DEFAULT_TF_OFFSET, time_bounds, transform_for_case
from .time_definition import DisplacementSeries, make_series
from .units import TIME_TO_D, normalize_unit, unit_metadata

CaseData: TypeAlias = tuple[str, DisplacementSeries, dict, list]
SUMMARY_NAME = "results_summary.xlsx"


def candidates(directory, recursive, pattern="*"):
    entries = directory.rglob(pattern) if recursive else directory.glob(pattern)
    return [p.resolve() for p in entries if p.is_file() and p.suffix.lower() == ".xlsx"
            and not p.name.startswith("~$") and p.name.casefold() != SUMMARY_NAME]


def safe_name(value):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")
    require(name and not PureWindowsPath(name).is_reserved(), f"Invalid case directory: {value!r}")
    require(name.casefold() not in {"batches", "figures", "models"}, f"Reserved case directory: {name}")
    return name


def discover(paths):
    root = Path(paths["input_root"])
    forbidden = [Path(paths[key]) for key in ("output_root", "temporary_root")]
    explicit = paths["input_files"]
    listed = ([absolute_path(p) for p in explicit] if explicit else
              candidates(root, paths["recursive_search"], paths["xlsx_pattern"]))
    if explicit:
        require(len({str(p).casefold() for p in listed}) == len(listed), "Duplicate input paths")
    found = {}
    for p in listed:
        allowed = (p.suffix.lower() == ".xlsx" and not p.name.startswith("~$")
                   and p.name.casefold() != SUMMARY_NAME
                   and all(not p.is_relative_to(folder) for folder in forbidden))
        if explicit:
            require(allowed and p.is_file(), f"paths.input_files: invalid workbook {p}")
        if allowed:
            found.setdefault(str(p).casefold(), p)
    require(found, f"No case workbooks found in {root}")
    return sorted(found.values(), key=lambda p: str(p).casefold())


def read_sheet(sheet, unit, *, time_unit="d", workbook=None, report_unit=False):
    units = unit_metadata({"displacement": unit, "time": time_unit})
    unit, time_unit = units["source_displacement_unit"], units["source_time_unit"]
    location = f"{workbook or '<workbook>'} / {sheet.title}"
    iterator = enumerate(sheet.iter_rows(values_only=True), 1)
    _, headers = next(iterator, (1, ()))
    columns = {}
    declared_unit = False
    for index, raw in enumerate(headers):
        if not isinstance(raw, str):
            continue
        match = re.fullmatch(r"(time|s|date)\s*(?:\(([^)]*)\))?", raw.strip(), re.I)
        if not match:
            continue
        label, tag = match.groups()
        label = label.casefold()
        require(label not in columns, f"Duplicate {label} header")
        if tag is not None:
            require(label != "date", f"{location}: unexpected unit in header {raw!r}")
            kind, configured = ("time", time_unit) if label == "time" else ("displacement", unit)
            try:
                header_unit = normalize_unit(kind, tag)
            except ValueError as error:
                raise ValueError(f"{location}: header {raw!r}, configured unit {configured!r}: {error}") from error
            require(header_unit == configured,
                    f"{location}: header {raw!r} declares {header_unit!r}, configured {kind} is {configured!r}")
            declared_unit = True
        columns[label] = index
    require({"time", "s"} <= columns.keys(), "Required Time and S columns missing")
    records = []
    blank_rows = set()
    for row, values in iterator:
        if all(v is None for v in values):
            blank_rows.add(row)
            continue
        t, s = (values[columns[key]] for key in ("time", "s"))
        require(type(t) in (int, float) and type(s) in (int, float),
                f"Excel row {row}: expected numerical Time and S or cached formula values")
        day = values[columns["date"]] if "date" in columns else None
        records.append((row, float(t), float(s), day))
    if blank_rows:
        check_blank_rows(sheet,blank_rows,{columns[key]+1 for key in ("time","s")})
    require(len(records) >= 4, f"At least four observations required (found {len(records)})")
    _, t, s, dates = zip(*records)
    result = make_series(t, s, unit, dates[0], time_unit=time_unit), records
    return (*result, declared_unit) if report_unit else result


def check_blank_rows(sheet, blank_rows, required_columns):
    # data_only conflates uncached formulas with empty cells. Read the raw
    # worksheet from the same open workbook only when an empty row occurs.
    with sheet._get_source() as source:
        raw = WorkSheetParser(source,sheet._shared_strings,data_only=False)
        for row,cells in raw.parse():
            if row in blank_rows:
                require(not any(cell["column"] in required_columns and cell["data_type"] == "f"
                                for cell in cells),
                        f"Excel row {row}: Time or S formula lacks a numeric cache")


def aligned_date_origin(records, elapsed_days):
    """Require the complete Date column to agree with elapsed days within one second."""
    try:
        dates = [datetime.fromisoformat(day.isoformat() if isinstance(day,(date,datetime)) else day)
                 for _,_,_,day in records]
        offsets = [(day-dates[0]).total_seconds()*TIME_TO_D["s"] for day in dates]
        return dates[0] if np.allclose(offsets, elapsed_days,
                                      rtol=0., atol=TIME_TO_D["s"]) else None
    except (ValueError, TypeError, OverflowError):
        return None


def test_case(data, priors=None):
    original_upper = data.T_last_original + DEFAULT_TF_OFFSET
    require(np.isfinite(original_upper)
            and np.nextafter(data.T_last_original, np.inf) < original_upper
            and max(np.spacing(abs(data.T_last_original)), np.spacing(data.t_last)) <= DEFAULT_TF_OFFSET*1e-9,
            "Original tf support cannot represent the continuous 500-day span adequately")
    for model in MODELS:
        cube = np.repeat(np.array([[.5], [.02], [.98]]), DIMS[model], axis=1)
        theta = transform_for_case(model, data, priors)(cube)
        prediction = PREDICT[model](data.t, theta)
        likelihood = likelihood_for(model, data, priors)(theta)
        require(valid_domain(model, theta, data.t_max).all() and prediction.shape == (3, data.n)
                and likelihood.shape == (3,) and np.isfinite(likelihood).all() and np.all(prediction[:, 0] == 0.),
                f"{model}: deterministic preflight failed")
    lower, upper = time_bounds(data, priors)
    require(np.isfinite(data.T0+upper) and data.T0+np.nextafter(lower, np.inf) <= data.T0+upper
            and data.T0+upper > data.T_last_original, "Original tf support cannot be represented")
    return f"{data.n} observations, five model trials passed"


def prepare_cases(settings):
    paths = settings["paths"]
    root = Path(paths["input_root"])
    units = unit_metadata(settings["input"]["units"])
    unit = units["source_displacement_unit"]
    cases, failures = [], []
    names = set()
    for path in discover(paths):
        started = perf_counter_ns()
        try:
            checksum = digest(path)
            workbook = load_workbook(path, read_only=True, data_only=True)
        except Exception as exc:
            failures.append(failure(path, None, None, "DISCOVERY", exc))
            continue
        try:
            use_parent = paths["case_name_mode"] == "parent_folder" or (
                paths["case_name_mode"] == "auto" and path.parent != root
                and len(candidates(path.parent, False)) == 1)
            base = path.parent.name if use_parent else path.stem.removesuffix("_最终加速阶段")
            selected = paths["sheet_names"] or workbook.sheetnames
            initial = (perf_counter_ns()-started)/1e9
            for title in selected:
                name = None
                check_started = perf_counter_ns()
                try:
                    name = safe_name(f"{base}_{title}" if len(workbook.sheetnames) > 1 else base)
                    require(title in workbook.sheetnames, f"Worksheet not found: {title}")
                    require(name.casefold() not in names, f"Duplicate case name: {name}")
                    names.add(name.casefold())
                    data, records, declared = read_sheet(workbook[title], unit,
                        time_unit=units["source_time_unit"], workbook=path, report_unit=True)
                    check = test_case(data, settings["priors"])
                    lo, hi = time_bounds(data, settings["priors"])
                    audit = dict(dataset=name, case=name, case_name=name, workbook=str(path), worksheet=title,
                                 sha256=checksum, n=data.n, likelihood_n=data.n-1, t_last=data.t_last, t_min=0., T0=data.T0,
                                 S0_input=data.S0_input, movement_direction=data.movement_direction,
                                 **units, input_unit=unit, unit_scale_to_m=units["displacement_scale_to_m"],
                                 unit_status="CONFIGURED", unit_source="configuration",
                                 header_unit_consistent=True if declared else None,
                                 T0_raw=float(data.original_time_raw[0]),
                                 T_last_raw=float(data.original_time_raw[-1]),
                                 t_max=data.t_max, T_last_original=data.T_last_original,
                                 tf_prior_relative=[lo, hi], tf_prior_original=[data.T_last_original, data.T_last_original+DEFAULT_TF_OFFSET],
                                 likelihood_policy_by_model={m: likelihood_metadata(m,data) for m in MODELS},
                                 check=check, input_preparation_seconds=initial/len(selected)
                                 + (perf_counter_ns()-check_started)/1e9)
                    date_origin = aligned_date_origin(records, data.t)
                    audit["date_origin_iso"] = date_origin.isoformat() if date_origin else None
                    rows = [dict(Excel_row=row, Time_original=t, S_original=s, **units,
                                 time_original_d=float(td), time_relative_d=float(tr), displacement_relative_m=float(sr),
                                 movement_direction=data.movement_direction,
                                 Date=day.isoformat() if isinstance(day, (date, datetime, time)) else day)
                            for (row,t,s,day),td,tr,sr in zip(records,data.original_time,data.t,data.y)]
                    cases.append((name, data, audit, rows))
                except Exception as exc:
                    failures.append(failure(path, title, name, "PREFLIGHT", exc))
        finally:
            workbook.close()
    return cases, failures


def failure(path, sheet, name, stage, exc, output=None):
    return dict(workbook=str(path), worksheet=sheet, case_name=name, stage=stage,
                status="SUMMARY_FAILED" if stage == "SUMMARY" else "FAILED",
                output=str(output) if output else None, error=str(exc))



