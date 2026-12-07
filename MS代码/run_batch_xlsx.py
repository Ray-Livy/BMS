"""Run every matching Excel worksheet and update the batch results workbook."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import copy
import csv
from datetime import datetime
from fnmatch import fnmatchcase
import json
import os
from math import ceil, isclose, isfinite
from multiprocessing import freeze_support
from pathlib import Path
from shutil import get_terminal_size
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter_ns
import traceback
from unicodedata import combining, east_asian_width

# Import the production entry point before numerical dependencies set up threads.
from run_xlsx import (
    DEFAULT, ROOT, check_api, prepare_cases, production_settings, protect_checkpoint_directory,
    run_case, safe_name,
)
from openpyxl import Workbook, load_workbook
from openpyxl.packaging.custom import StringProperty

from src.case_data import discover as discover_workbooks
from src.io_utils import absolute_path, digest, object_hash, read, require, table, write_json
from src.priors import MODELS
from src.evidence import (FORMAL_CASE_STATUS, PROVISIONAL, formally_completed, published_evidence_verified,
                          reported_conditional_weights)


MODEL_CODES = dict(zip(MODELS, ("MS1", "MS2", "MS3", "MS4", "MS5")))
LEGACY_HEADERS = (
    "序号", "案例名称", "实际失稳时间", "最优模型", "MAP", "LB", "UB",
    *(f"{code}_{label}" for code in MODEL_CODES.values() for label in ("权重", "MAP", "LB", "UB")),
    "计算耗时（min)",
)

# Keep the original full-posterior columns in place for backward compatibility.
# Append a separate, explicitly conditional summary for tf > t_last.
HEADERS = (
    "序号", "案例名称", "实际失稳时间", "锚点条件最优模型", "原始时刻边际众数(d)", "原始时刻95%HDI下界(d)", "原始时刻95%HDI上界(d)",
    *(f"{code}_{label}" for code in MODEL_CODES.values()
      for label in ("锚点条件模型权重", "原始时刻边际众数(d)", "原始95%HDI下界(d)", "原始95%HDI上界(d)")),
    "计算耗时（min)",
    "未来条件最优模型", "未来条件原始时刻边际众数(d)", "未来条件原始时刻95%HDI下界(d)", "未来条件原始时刻95%HDI上界(d)",
    *(f"{code}_{label}" for code in MODEL_CODES.values()
      for label in ("有效后验质量", "锚点及未来条件模型权重", "条件原始时刻边际众数(d)", "条件原始95%HDI下界(d)", "条件原始95%HDI上界(d)", "条件ESS", "条件状态")),
)
COMPLETE = FORMAL_CASE_STATUS
EVIDENCE_PROVISIONAL = PROVISIONAL
WORKER_SCRIPT = Path(__file__).resolve()
SUMMARY_PROPERTY = "MS_evidence_schema"
SUMMARY_PRIORS_PROPERTY = "MS_prior_sha256"
SUMMARY_SCHEMA = "ms_anchor_mh_smc_v6_input_units"


def require_current_summary(workbook, sheet, *, stamp=False, prior_sha256=None):
    properties = workbook.custom_doc_props
    if SUMMARY_PROPERTY in properties.names:
        require(properties[SUMMARY_PROPERTY].value == SUMMARY_SCHEMA,
                "Results_summary.xlsx has a different evidence schema")
    if SUMMARY_PROPERTY not in properties.names or (
            prior_sha256 is not None and SUMMARY_PRIORS_PROPERTY not in properties.names):
        populated = any(cell.value is not None for row in sheet.iter_rows(min_row=2, min_col=4,
                                                                          max_col=len(HEADERS)) for cell in row)
        require(not populated, "Results_summary.xlsx has weights without a matching prior identity. "
                               "Use a new output root or a blank template.")
    if prior_sha256 is not None and SUMMARY_PRIORS_PROPERTY in properties.names:
        require(properties[SUMMARY_PRIORS_PROPERTY].value == prior_sha256,
                "Results_summary.xlsx uses different priors. Use a new output root or a blank template.")
    if stamp:
        if SUMMARY_PROPERTY not in properties.names:
            properties.append(StringProperty(name=SUMMARY_PROPERTY, value=SUMMARY_SCHEMA))
        if prior_sha256 is not None and SUMMARY_PRIORS_PROPERTY not in properties.names:
            properties.append(StringProperty(name=SUMMARY_PRIORS_PROPERTY, value=prior_sha256))


def sheet_timeout_limit(settings):
    """Maximum wall time for one worksheet."""
    return settings["performance"]["sheet_timeout_seconds"]


def bar(completed, total, *, width=12, unicode=True):
    filled = width * completed // max(total, 1)
    full, empty = ("━", "─") if unicode else ("#", "-")
    return f"[{full * filled}{empty * (width - filled)}]"


def terminal_width(text):
    return sum(0 if combining(char) else 2 if east_asian_width(char) in "WF" else 1 for char in text)


def fit_line(text, width, ellipsis):
    if terminal_width(text) <= width:
        return text
    remaining = width - terminal_width(ellipsis)
    if remaining < 0:
        return ""
    prefix = []
    for char in text:
        remaining -= terminal_width(char)
        if remaining < 0:
            break
        prefix.append(char)
    return "".join(prefix) + ellipsis


def clock_text(seconds):
    minutes, second = divmod(max(0, int(seconds)), 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:d}:{minute:02d}:{second:02d}" if hour else f"{minute:02d}:{second:02d}"


MODEL_PHASE = {
    "MCMC_QUEUED": "等",
    "MCMC_RUNNING": "采",
    "MCMC_CONVERGED": "成",
    "MCMC_PROVISIONAL": "暂",
    "MCMC_FAILED": "败",
    "SMC_RUNNING": "采",
    "SMC_QUEUED": "等",
    "REPORTING": "报",
}


class BatchProgress:
    """Keep two live terminal lines and one plain-text snapshot in redirected logs."""

    def __init__(self, stream):
        self.stream = stream
        self.interactive = stream.isatty()
        if self.interactive and os.name == "nt":
            from ctypes import byref, windll
            from ctypes.wintypes import DWORD, HANDLE
            from msvcrt import get_osfhandle

            mode = DWORD()
            handle = HANDLE(get_osfhandle(stream.fileno()))
            self.interactive = bool(
                windll.kernel32.GetConsoleMode(handle, byref(mode))
                and windll.kernel32.SetConsoleMode(handle, mode.value | 0x0004)
            )
        self.lines = None
        encoding = stream.encoding or "utf-8"
        try:
            "━─…".encode(encoding)
        except UnicodeEncodeError:
            self.unicode = False
        else:
            self.unicode = True

    def show(self, finished, total, failures, label, models, elapsed, state, timeout,
             *, timeouts=0, unreadable=0, pending=0, model_states=None):
        # Leave the last column unused so a full-width line cannot wrap before cursor-up.
        width = get_terminal_size().columns - 1 if self.interactive else 120
        ellipsis = "…" if self.unicode else "."
        failed = failures - timeouts - unreadable
        passed = finished - failed - timeouts - pending
        counts = f"成功 {passed}  失败 {failed}  超时 {timeouts}"
        if pending:
            counts += f"  待验证 {pending}"
        if unreadable:
            counts += f"  读取失败 {unreadable}"
        percent = f"{finished / total:.0%}" if total else "—" if self.unicode else "-"
        batch_bar = bar(finished, total, unicode=self.unicode)
        first = f"批次 {finished}/{total} 工作表  {batch_bar} {percent}  {counts}"
        if terminal_width(first) > width:
            first = f"批次 {finished}/{total}  {percent}  {counts}"
        timer = f"用时 {clock_text(elapsed)}  剩余 {clock_text(ceil(timeout - elapsed))}"
        model_bar = bar(models, len(MODELS), width=len(MODELS), unicode=self.unicode)
        second = f"{state}  模型 {models}/{len(MODELS)} {model_bar}  {timer}"
        if terminal_width(second) > width:
            second = f"{state}  模型 {models}/{len(MODELS)}  {timer}"
        if label:
            label = "".join(char if char.isprintable() else " " for char in label)
            second += f"  |  {label}"
        if model_states:
            phases = " ".join(f"{model}:{MODEL_PHASE.get(model_states.get(model, {}).get('stage'), '等')}"
                              for model in MODELS)
            with_phases = f"{second}  |  {phases}"
            if terminal_width(with_phases) <= width:
                second = with_phases
        lines = tuple(fit_line(line, width, ellipsis) for line in (first, second))
        if self.interactive and lines != self.lines:
            prefix = "\x1b[2F" if self.lines else ""
            self.stream.write(f"{prefix}\x1b[2K{lines[0]}\n\x1b[2K{lines[1]}\n")
            self.stream.flush()
        self.lines = lines

    def finish(self):
        if self.lines and not self.interactive:
            print(*self.lines, sep="\n", file=self.stream, flush=True)


def prepare_sheet(input_root, workbook, worksheet, name, settings):
    _, data, audit, rows = prepare_cases(
        input_root, [workbook], [worksheet], "workbook_stem", settings
    )[0]
    return name, data, {**audit, "case": name, "dataset": name}, rows


def execute_sheet(request):
    """Validate and run one sheet inside the isolated worker process."""
    stage = "PREFLIGHT"
    try:
        target = Path(request["target"])
        settings = request["settings"]
        case = prepare_sheet(Path(request["input_root"]), Path(request["workbook"]),
                             request["worksheet"], target.parent.name, settings)
        stage = "SAMPLING"
        return {"result": run_case(target, case, settings, False)}
    except Exception as exc:
        return dict(stage=stage, error=str(exc), traceback=traceback.format_exc())


@contextmanager
def windows_sheet_job(process):
    """Attach the waiting worker before it can spawn any children."""
    from ctypes import WinDLL, WinError, get_last_error
    from ctypes.wintypes import BOOL, HANDLE, LPCWSTR, LPVOID, UINT
    import _winapi

    kernel = WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [LPVOID, LPCWSTR]
    kernel.CreateJobObjectW.restype = HANDLE
    kernel.AssignProcessToJobObject.argtypes = [HANDLE, HANDLE]
    kernel.AssignProcessToJobObject.restype = BOOL
    kernel.TerminateJobObject.argtypes = [HANDLE, UINT]
    kernel.TerminateJobObject.restype = BOOL
    kernel.CloseHandle.argtypes = [HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise WinError(get_last_error())
    try:
        handle = _winapi.OpenProcess(0x0100 | 0x0001, False, process.pid)  # SET_QUOTA | TERMINATE
        try:
            if not kernel.AssignProcessToJobObject(job, handle):
                raise WinError(get_last_error())
        finally:
            _winapi.CloseHandle(handle)
        try:
            yield
        finally:
            if not kernel.TerminateJobObject(job, 1):
                raise WinError(get_last_error())
    finally:
        kernel.CloseHandle(job)


@contextmanager
def sheet_process(request_file, response_file, log):
    windows = os.name == "nt"
    options = ({"creationflags": subprocess.CREATE_NO_WINDOW} if windows
               else {"start_new_session": True})
    process = subprocess.Popen(
        [sys.executable, str(WORKER_SCRIPT), "--sheet-worker", str(request_file), str(response_file)],
        stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **options,
    )
    try:
        if windows:
            with windows_sheet_job(process):
                process.stdin.write(b"1")
                process.stdin.close()
                yield process
        else:
            try:
                process.stdin.write(b"1")
                process.stdin.close()
                yield process
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    finally:
        if process.poll() is None:
            process.kill()
        process.stdin.close()
        process.wait(timeout=15)


class SheetTimeout(TimeoutError):
    pass


def run_sheet(request, log_path, timeout, on_progress):
    """Run a sheet with a wall-clock limit and redirect its console output."""
    target = Path(request["target"])
    with TemporaryDirectory(dir=log_path.parent) as temporary, log_path.open("wb") as log:
        request_file = Path(temporary) / "request.json"
        response_file = Path(temporary) / "response.json"
        write_json(request_file, request)
        started = (perf_counter_ns() / 1e9)
        with sheet_process(request_file, response_file, log) as process:
            while process.poll() is None:
                elapsed = (perf_counter_ns() / 1e9) - started
                if elapsed >= timeout:
                    raise SheetTimeout(f"Sheet exceeded {timeout:g} seconds")
                try:
                    states = read(target / "worker_progress.json")
                except (FileNotFoundError, PermissionError):
                    states = {}
                on_progress(states, elapsed)
                try:
                    process.wait(timeout=min(1., timeout - elapsed))
                except subprocess.TimeoutExpired:
                    continue
            require(process.returncode == 0, f"Sheet worker exited with code {process.returncode}; see {log_path}")
            return read(response_file)


def discover(paths, *, explicit_pattern=None):
    """Read worksheet names for the same workbook selection as the single CLI."""
    selected_files = discover_workbooks(paths)
    if paths["input_files"] and explicit_pattern is not None:
        selected_files = [p for p in selected_files if fnmatchcase(p.name.casefold(), explicit_pattern.casefold())]
        require(selected_files, f"No configured input files match {explicit_pattern!r}")
    jobs = []
    failures = []
    sheet_names = paths["sheet_names"]
    selected = set(sheet_names) if sheet_names is not None else None
    matched = set()
    for path in selected_files:
        try:
            workbook = load_workbook(path, read_only=True)
            try:
                sheets = [sheet.title for sheet in workbook.worksheets]
            finally:
                workbook.close()
            require(sheets, f"No worksheets found in {path}")
        except Exception as exc:
            failures.append(dict(workbook=str(path), worksheet=None, case_name=None, stage="DISCOVERY",
                                 output=None, error=str(exc), traceback=traceback.format_exc()))
            continue
        base = path.stem.removesuffix("_最终加速阶段")
        for sheet in sheets:
            if selected is None or sheet in selected:
                matched.add(sheet)
                jobs.append((path, sheet, f"{base}_{sheet}" if len(sheets) > 1 else base))
    missing = sorted(selected - matched) if selected is not None else []
    require(not missing, f"No matching workbook contains the selected worksheet(s): {', '.join(missing)}")
    return selected_files, jobs, failures


def model_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_model = {row["model"]: row for row in rows}
    require(len(rows) == len(MODELS) and set(by_model) == set(MODELS),
            f"Expected one row for each model in {path}")
    return by_model


def prediction(row, *, allow_empty=False):
    """Return MAP and the lower/upper endpoints of every 95% HDI segment."""
    raw_center = row.get("Tf_original_d_map")
    raw_segments = row.get("Tf_original_d_hdi95")
    if raw_center in (None, "") or raw_segments in (None, "", "null", "None"):
        require(allow_empty, "Missing MAP or 95% HDI")
        return None, None, None
    center = float(raw_center)
    segments = json.loads(raw_segments) if isinstance(raw_segments, str) else raw_segments
    require(isfinite(center) and segments, "Missing finite MAP or 95% HDI")
    pairs = [(float(lower), float(upper)) for lower, upper in segments]
    require(all(isfinite(lower) and isfinite(upper) and lower <= upper for lower, upper in pairs),
            "Invalid 95% HDI endpoints")
    if len(pairs) == 1:
        return center, *pairs[0]
    lowers, uppers = zip(*pairs)
    return center, "; ".join(map(str, lowers)), "; ".join(map(str, uppers))


def summary_values(output, result, prior_sha256):
    """Build full and tf>t_last conditional summaries for the batch workbook.

    The conditional model probability follows Bayes' rule:
        w_j(F) proportional to w_j(anchor) * P(F | data used by M_j, M_j),
    where F is the physical-validity event tf > t_last.
    """
    metadata = read(output/"run_metadata.json")
    require(object_hash(read(output/"config_used.json")["priors"]) == prior_sha256,
            "Case evidence uses different priors")
    require(formally_completed(result) and published_evidence_verified(output,metadata),
            "Case has no validated SMC model weights")
    checksums = {name: sha for sha,name in (
        line.split("  ",1) for line in (output/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines())}
    for artifact in ("data_audit.json", "failure_time_posterior_summary.csv",
                     "failure_time_posterior_valid_summary.csv"):
        require(checksums.get(artifact)==digest(output/artifact), f"Run artifact hash differs: {artifact}")
    probabilities = model_rows(output / "model_evidence_and_probabilities.csv")
    full_times = model_rows(output / "failure_time_posterior_summary.csv")
    valid_times = model_rows(output / "failure_time_posterior_valid_summary.csv")

    weights = reported_conditional_weights(probabilities)
    require(all(isfinite(weight) and 0 <= weight <= 1 for weight in weights.values()) and
            isclose(sum(weights.values()), 1.0, rel_tol=0, abs_tol=1e-12),
            "Invalid anchor-conditional model selection weights")

    full_predictions = {model: prediction(full_times[model]) for model in MODELS}
    evidence_winner = result["best_model"]
    require(evidence_winner in MODELS, f"Unknown evidence-selected model: {evidence_winner!r}")
    require(isclose(weights[evidence_winner], max(weights.values()), rel_tol=0, abs_tol=1e-15),
            "Best model disagrees with anchor-conditional model selection weights")

    valid_mass = {}
    valid_predictions = {}
    valid_ess = {}
    valid_status = {}
    t_last = None
    audit_path = output / "data_audit.json"
    if audit_path.is_file():
        audit = read(audit_path)
        t_last = float(audit["T_last_original"])
        require(isfinite(t_last), "Nonfinite t_last in data_audit.json")

    for model in MODELS:
        row = valid_times[model]
        require(row.get("conditional_on") == "tf > t_last",
                f"Unexpected physical-validity conditioning rule for {model}")
        mass = float(row["valid_mass"])
        invalid_mass = float(row["invalid_mass"])
        require(isfinite(mass) and isfinite(invalid_mass) and
                0 <= mass <= 1 and 0 <= invalid_mass <= 1 and
                isclose(mass + invalid_mass, 1.0, rel_tol=0, abs_tol=1e-10),
                f"Invalid physical-validity posterior mass for {model}")
        valid_mass[model] = mass
        valid_ess[model] = float(row["valid_weight_ess"])
        require(isfinite(valid_ess[model]) and valid_ess[model] >= 0,
                f"Invalid conditional posterior ESS for {model}")
        valid_status[model] = row.get("status") or "UNKNOWN"
        valid_predictions[model] = prediction(row, allow_empty=(mass == 0))
        if mass == 0:
            require(valid_predictions[model][0] is None,
                    f"{model} has zero valid posterior mass but nonempty conditional statistics")
        if mass > 0:
            center, lower, upper = valid_predictions[model]
            require(center is not None, f"Missing conditional posterior summary for {model}")
            if t_last is not None:
                require(center > t_last, f"Conditional MAP for {model} is not later than t_last")
                raw_segments = json.loads(row["Tf_original_d_hdi95"])
                require(all(float(lo) >= t_last - 1e-10 for lo, _ in raw_segments),
                        f"Conditional HDI for {model} extends before t_last")

    # Condition the model probabilities on future physical validity.
    unnormalized = {model: weights[model] * valid_mass[model] for model in MODELS}
    normalizer = sum(unnormalized.values())
    if normalizer > 0.:
        conditional_weights = {model: unnormalized[model] / normalizer for model in MODELS}
        future_winner = max(MODELS, key=conditional_weights.get)
        future_values = (MODEL_CODES[future_winner], *valid_predictions[future_winner])
    else:
        # Anchor-conditional weights still exist even when the future event has zero mass.
        conditional_weights = dict.fromkeys(MODELS)
        future_values = (None, None, None, None)

    seconds = float(result["five_model_smc_active_parallel_wall_seconds"])
    require(isfinite(seconds) and seconds >= 0, "Invalid five-model SMC active time")

    values = [
        MODEL_CODES[evidence_winner], *full_predictions[evidence_winner],
    ]
    for model in MODELS:
        values.extend((weights[model], *full_predictions[model]))
    values.append(seconds / 60)
    values.extend(future_values)
    for model in MODELS:
        values.extend((valid_mass[model], conditional_weights[model],
                       *valid_predictions[model], valid_ess[model], valid_status[model]))
    require(len(values) == len(HEADERS) - 3,
            f"Internal summary column mismatch: {len(values)} values for {len(HEADERS) - 3} columns")
    return tuple(values)


def migrate_legacy_summary(path):
    """Upgrade the old Results_summary.xlsx header in place without moving old columns."""
    if not path.is_file():
        return
    workbook = load_workbook(path)
    try:
        require("Sheet1" in workbook.sheetnames, "Results_summary.xlsx must contain Sheet1")
        sheet = workbook["Sheet1"]
        current = tuple(sheet.cell(1, col).value for col in range(1, len(HEADERS) + 1))
        if current == HEADERS:
            require_current_summary(workbook, sheet)
            return
        legacy = tuple(sheet.cell(1, col).value for col in range(1, len(LEGACY_HEADERS) + 1))
        require(legacy == LEGACY_HEADERS,
                "Results_summary.xlsx has unsupported headers; back up the workbook and check its first row")
        require(
            all(sheet.cell(row, col).value is None
                for row in range(2, sheet.max_row + 1) for col in range(4, len(LEGACY_HEADERS) + 1)),
            "Historical model probabilities are present. Use a new output root for anchor-conditional results.",
        )
        extra_header_values = [sheet.cell(1, col).value
                               for col in range(len(LEGACY_HEADERS) + 1, sheet.max_column + 1)
                               if sheet.cell(1, col).value is not None]
        require(not extra_header_values,
                "Legacy Results_summary.xlsx contains additional named columns; migrate them manually before running")
        extra_data = [
            (row, col) for row in range(2, sheet.max_row + 1)
            for col in range(len(LEGACY_HEADERS) + 1, sheet.max_column + 1)
            if sheet.cell(row, col).value is not None
        ]
        require(not extra_data,
                "Legacy Results_summary.xlsx contains data in unnamed columns; back it up and migrate those columns before running")

        old_last_col = len(LEGACY_HEADERS)
        appended_sources = [4, 5, 6, 7]
        for index in range(len(MODEL_CODES)):
            old_start = 8 + index * 4
            appended_sources.extend((old_start, old_start, old_start + 1,
                                     old_start + 2, old_start + 3, old_start, old_start))
        appended_start = old_last_col + 1
        for offset, source_col in enumerate(appended_sources):
            destination_col = appended_start + offset
            for row in range(1, sheet.max_row + 1):
                source = sheet.cell(row, source_col)
                destination = sheet.cell(row, destination_col)
                if source.has_style:
                    destination._style = copy(source._style)
                if source.number_format:
                    destination.number_format = source.number_format
                if row == 1:
                    destination.value = HEADERS[old_last_col + offset]
                else:
                    destination.value = None
        for col, header in enumerate(HEADERS[:old_last_col], 1):
            sheet.cell(1, col).value = header

        with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as staging:
            staged = Path(staging.name)
        try:
            workbook.save(staged)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    finally:
        workbook.close()


def template_rows(sheet):
    headings = tuple(sheet.cell(1, column).value for column in range(1, len(HEADERS) + 1))
    require(headings == HEADERS, "Results_summary.xlsx has unexpected summary headers in Sheet1")
    existing = {}
    blank = []
    for index, row in enumerate(sheet.iter_rows(min_row=2, max_col=len(HEADERS)), 2):
        name = row[1].value
        if name is None:
            require(all(cell.value is None for cell in row[2:]),
                    f"Summary row {index} has values but no case name")
            blank.append(index)
        else:
            key = str(name).casefold()
            require(key not in existing, f"Duplicate case in summary template: {name}")
            existing[key] = index
    return existing, blank


def update_summary(path, updates, prior_sha256):
    """Create or update the workbook while preserving recorded failure times."""
    exists = path.exists()
    workbook = load_workbook(path) if exists else Workbook()
    try:
        if exists:
            sheet = workbook["Sheet1"]
        else:
            sheet = workbook.active
            sheet.title = "Sheet1"
            sheet.append(HEADERS)
        require_current_summary(workbook, sheet, stamp=True, prior_sha256=prior_sha256)
        existing, blank = template_rows(sheet)
        style_row = blank[-1] if blank else sheet.max_row
        next_row = sheet.max_row + 1
        available = iter(blank)
        for name, values in updates.items():
            row = existing.get(name.casefold())
            if row is None:
                row = next(available, None)
                if row is None:
                    row = next_row
                    next_row += 1
                    for column in range(1, len(HEADERS) + 1):
                        sheet.cell(row, column)._style = copy(sheet.cell(style_row, column)._style)
                sheet.cell(row, 1, row - 1)
                cell = sheet.cell(row, 2, name)
                cell.data_type = "s"
            for column, value in enumerate(values, 4):
                sheet.cell(row, column).value = value

        with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as staging:
            staged = Path(staging.name)
        try:
            workbook.save(staged)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    finally:
        workbook.close()


def append_case_receipt(path, receipt):
    """Persist each completed worksheet before starting the next one."""
    if not path.exists():
        table(path, [receipt])
    else:
        with path.open("a", encoding="utf-8", newline="") as stream:
            csv.DictWriter(stream, fieldnames=list(receipt)).writerow(receipt)


def refresh_summary(output_root, priors):
    """Rebuild Excel rows from verified results calculated with the requested priors."""
    prior_sha256 = object_hash(priors)
    output_root = output_root.resolve()
    cases = {}
    for receipt in sorted(output_root.glob("batches/*/BATCH_CASES.csv"), reverse=True):
        with receipt.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("case_name") and row.get("output"):
                    cases.setdefault(row["case_name"].casefold(), []).append(row)
    updates, errors = {}, []
    for attempts in cases.values():
        for row in attempts:
            archived = Path(row["output"].replace("\\", "/"))
            if not archived.name.startswith("run_") or not archived.parent.name:
                continue
            run = output_root / archived.parent.name / archived.name
            if run.resolve() != run or not (run / "run_metadata.json").is_file():
                continue
            try:
                metadata = read(run / "run_metadata.json")
                if (metadata.get("mode") != "PRODUCTION" or
                        metadata.get("case_name") != run.parent.name or
                        safe_name(row["case_name"]) != run.parent.name or not formally_completed(metadata)):
                    continue
                if object_hash(read(run / "config_used.json")["priors"]) != prior_sha256:
                    continue
                updates[row["case_name"]] = summary_values(run, metadata, prior_sha256)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                errors.append((run, str(exc)))
                continue
            break
    applied = 0
    if updates:
        template = output_root / "Results_summary.xlsx"
        try:
            with protect_checkpoint_directory(output_root):
                migrate_legacy_summary(template)
                update_summary(template, updates, prior_sha256)
            applied = len(updates)
        except (OSError, ValueError) as exc:
            errors.append((template, str(exc)))
    print(f"Refreshed {applied} verified case(s); {len(cases) - len(updates)} without a verified result.")
    for run, error in errors:
        print(f"FAILED [SUMMARY] {run}: {error}")
    return int(not applied or bool(errors))


def run_batch(input_root, output_root, settings, *, check=False, pattern=None,
              sheet_timeout=None):
    """Run the production workflow sheet by sheet and keep a batch receipt."""
    input_root, output_root = input_root.resolve(), output_root.resolve()
    require(not output_root.is_relative_to(input_root), "Output directory must be outside the input directory")
    sheet_timeout = sheet_timeout_limit(settings) if sheet_timeout is None else sheet_timeout
    require(isfinite(sheet_timeout) and sheet_timeout > 0, "Sheet timeout must be finite and positive")
    check_api(settings)
    from src.configuration import validate_output_mode
    if not check:
        validate_output_mode(output_root, settings["mode"])
    prior_sha256 = object_hash(settings["priors"])
    paths = {**settings["paths"], "input_root": str(input_root), "output_root": str(output_root),
             "xlsx_pattern": settings["paths"]["xlsx_pattern"] if pattern is None else pattern,
             "case_name_mode": "workbook_stem"}
    _, jobs, failures = discover(paths, explicit_pattern=pattern)
    template = output_root / "Results_summary.xlsx"
    if not check and template.exists():
        with protect_checkpoint_directory(output_root):
            migrate_legacy_summary(template)
            workbook = load_workbook(template)
            try:
                sheet = workbook["Sheet1"]
                require_current_summary(workbook, sheet, prior_sha256=prior_sha256)
                template_rows(sheet)
            finally:
                workbook.close()
    batch = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    batch_dir = output_root / "batches" / batch
    if not check:
        batch_dir.mkdir(parents=True, exist_ok=False)
    updates = {}
    names_count = Counter(name.casefold() for _, _, name in jobs)
    output_names = {}
    for path, title, label in jobs:
        try:
            output_name = safe_name(label)
        except ValueError:
            continue
        output_names[label] = output_name
    output_count = Counter(output_names[label].casefold() for _, _, label in jobs if label in output_names)

    progress = BatchProgress(sys.stdout) if not check else None
    unreadable = len(failures)
    timeouts = pending = 0
    if progress and not jobs:
        progress.show(0, 0, len(failures), "", 0, 0, "无可执行的工作表", sheet_timeout,
                      unreadable=unreadable)
    for finished, (path, title, label) in enumerate(jobs):
        if check:
            print(f"{path.name} / {title}", flush=True)
        models_done = 0
        display_label = f"{path.stem.removesuffix('_最终加速阶段')} / {title}"
        started = (perf_counter_ns() / 1e9)

        def show(states, elapsed):
            nonlocal models_done
            stages = {record["stage"] for record in states.values()}
            finished_states = {"SMC_COMPLETED_APPROXIMATE", "SMC_WARNING_HIGH_VARIABILITY"}
            models_done = sum(record["stage"] in finished_states for record in states.values())
            if "REPORTING" in stages:
                state = "生成报告"
            elif "SMC_RUNNING" in stages:
                state = "PyMC SMC 后验和条件证据"
            else:
                state = "预检 / 启动"
            progress.show(finished, len(jobs), len(failures), display_label, models_done, elapsed,
                          state, sheet_timeout, timeouts=timeouts, unreadable=unreadable, pending=pending,
                          model_states=states)

        receipt = dict(workbook=str(path), worksheet=title, case_name=label, status="FAILED", output=None,
                       log=None, elapsed_seconds=None, error=None,
                       sampling_status=None, conditional_weight_status=None,
                       five_model_smc_active_parallel_wall_seconds=None, smc_seconds=None,
                       evidence_blockers=None)
        stage = "PREFLIGHT"
        child_traceback = None
        try:
            if progress:
                show({}, 0.)
            require(names_count[label.casefold()] == 1, f"Duplicate case label: {label}")
            name = safe_name(label)
            require(output_count[name.casefold()] == 1, f"Duplicate case output directory: {name}")
            if check:
                case = prepare_sheet(input_root, path, title, name, settings)
                print(f"{case[2]['check']}; {case[2]['source_time_unit']}/{case[2]['source_displacement_unit']} ({case[2]['unit_status']})", flush=True)
                continue

            stage = "SAMPLING"
            target = output_root / name / f"run_{batch}"
            log_path = batch_dir / f"sheet_{finished + 1:04}.log"
            receipt.update(output=str(target), log=str(log_path))
            case_paths = {**paths, "input_files": [str(path)], "resolved_inputs": [str(path)],
                          "sheet_names": [title]}
            request = dict(input_root=str(input_root), workbook=str(path), worksheet=title,
                           target=str(target), settings={**settings, "paths": case_paths})
            response = run_sheet(request, log_path, sheet_timeout, show)
            if "error" in response:
                stage, child_traceback = response["stage"], response["traceback"]
                raise ValueError(response["error"])
            result = response["result"]
            for key in ("sampling_status", "conditional_weight_status", "five_model_smc_active_parallel_wall_seconds",
                        "smc_seconds", "evidence_blockers"):
                receipt[key] = result.get(key)
            if result.get("sampling_status") in {"SMC_COMPLETED_APPROXIMATE","SMC_WARNING_HIGH_VARIABILITY"}:
                models_done = len(MODELS)
            if result["status"] == EVIDENCE_PROVISIONAL:
                if settings["mode"] != "SMOKE" or models_done != len(MODELS):
                    pending += 1
                receipt.update(status=EVIDENCE_PROVISIONAL, error=", ".join(result["evidence_blockers"]))
                continue
            if not formally_completed(result):
                if result["status"].startswith("CONDITIONAL_EVIDENCE_"):
                    receipt["status"] = result["status"]
                    stage = "EVIDENCE"
                detail = target / "execution_failures.json"
                if detail.is_file():
                    raise ValueError(f"{result['status']}: {json.dumps(read(detail), ensure_ascii=False)}")
                raise ValueError(result["status"])
            models_done = len(MODELS)
            stage = "SUMMARY"
            updates[label] = summary_values(target, result, prior_sha256)
            receipt["status"] = COMPLETE
        except Exception as exc:
            timed_out = isinstance(exc, SheetTimeout)
            if timed_out:
                timeouts += 1
                stage = receipt["status"] = "TIMEOUT"
            receipt["error"] = str(exc)
            failure = dict(workbook=str(path), worksheet=title, case_name=label, stage=stage,
                           output=receipt["output"], log=receipt["log"], error=str(exc),
                           traceback=child_traceback or traceback.format_exc())
            if timed_out:
                failure.update(timeout_seconds=sheet_timeout, elapsed_seconds=(perf_counter_ns() / 1e9) - started)
                write_json(batch_dir / f"sheet_{finished + 1:04}_timeout.json", failure)
            failures.append(failure)
        finally:
            if progress:
                elapsed = (perf_counter_ns() / 1e9) - started
                receipt["elapsed_seconds"] = elapsed
                append_case_receipt(batch_dir / "BATCH_CASES.csv", receipt)
                state = {COMPLETE: "\u5b8c\u6210", "TIMEOUT": "\u8d85\u65f6\u8df3\u8fc7",
                         EVIDENCE_PROVISIONAL: "证据暂定"}.get(receipt["status"], "\u5931\u8d25")
                progress.show(finished + 1, len(jobs), len(failures), display_label, models_done, elapsed, state,
                              sheet_timeout, timeouts=timeouts, unreadable=unreadable, pending=pending)

    if check:
        print(f"预检结束  工作表 {len(jobs)}  通过 {len(jobs) - len(failures) + unreadable}"
              f"  失败 {len(failures) - unreadable}  读取失败 {unreadable}", flush=True)
        for failure in failures:
            print(f"FAILED [{failure['stage']}] {failure['workbook']} / {failure['worksheet']}: {failure['error']}",
                  flush=True)
    else:
        if updates:
            try:
                with protect_checkpoint_directory(output_root):
                    migrate_legacy_summary(template)
                    update_summary(template, updates, prior_sha256)
            except (OSError, ValueError) as exc:
                failures.append(dict(stage="WORKBOOK_UPDATE", output=str(template),
                                     error=str(exc), traceback=traceback.format_exc()))
                print(f"FAILED [WORKBOOK_UPDATE] {exc}", flush=True)
        write_json(batch_dir / "BATCH_FAILURES.json", failures)
        progress.finish()
    return int(bool(failures or pending))


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--sheet-worker":
        if sys.stdin.buffer.read(1) != b"1":
            return 1
        write_json(Path(sys.argv[3]), execute_sheet(read(Path(sys.argv[2]))))
        return 0

    # A redirected Windows stream may use a legacy encoding for international case names.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Audit selected input sheets without sampling or writing")
    mode.add_argument("--refresh-summary", action="store_true",
                      help="Refresh Excel from the latest SMC-validated batch runs without sampling")
    parser.add_argument("--config", type=Path, help="YAML configuration")
    parser.add_argument("--smoke", action="store_true", help="Batch SMOKE without publishing formal Excel rows")
    parser.add_argument("--input-root", type=Path, help="Directory containing input workbooks")
    parser.add_argument("--output-root", type=Path, help="Directory for batch outputs")
    parser.add_argument("--pattern", help="Workbook filename glob (default: paths.xlsx_pattern in YAML)")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--sheets", nargs="+", help="Select worksheet names across matching workbooks")
    select.add_argument("--all-sheets", action="store_true", help="Override configured worksheet selection")
    parser.add_argument("--timeout-minutes", type=float,
                        help="Whole worksheet timeout in minutes (default: configured sheet_timeout_seconds / 60)")
    args = parser.parse_args()
    if args.timeout_minutes is not None and (not isfinite(args.timeout_minutes * 60) or args.timeout_minutes <= 0):
        parser.error("--timeout-minutes must be finite and positive")
    from src.configuration import SMOKE
    settings = production_settings(args.config or (SMOKE if args.smoke else DEFAULT))
    require(args.smoke == (settings["mode"] == "SMOKE"), "--smoke and configuration mode must agree")
    paths = settings["paths"]
    output_root = absolute_path(args.output_root or paths["output_root"])
    if args.refresh_summary:
        require(not args.smoke, "Formal Excel refresh requires production mode")
        return refresh_summary(output_root, settings["priors"])
    if args.all_sheets or args.sheets is not None:
        paths["sheet_names"] = args.sheets
    input_root = absolute_path(args.input_root or paths["input_root"])
    timeout = None if args.timeout_minutes is None else args.timeout_minutes * 60
    return run_batch(input_root, output_root, settings, check=args.check, pattern=args.pattern, sheet_timeout=timeout)


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
