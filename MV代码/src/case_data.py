"""Excel case loading and validation for the five-model workflow."""

from datetime import datetime
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import numpy as np
from openpyxl import load_workbook

from .io_utils import digest, require
from .model_evaluation import (
    PREDICT,
    likelihood_metadata,
    posterior_likelihood_for,
    posterior_observation_indices,
    oinv_monotonicity_margin,
    time_bounds,
    transform_for_case,
)
from .priors import MODELS, case_bounds, effective_priors, failure_time_from_samples, minv_q_bounds, names, sigma_e_bounds, tf_prior_spec
from .time_definition import Acceleration

HEADERS = ("Date", "Time", "S", "V", "1/V")
UNIT_STATUS = "UNIT_CONFIRMED"
TIME_UNIT = "d"
VELOCITY_UNIT = "mm/d"
INVERSE_VELOCITY_UNIT = "d/mm"
INVERSE_VELOCITY_SLOPE_UNIT = "1/mm"
CaseData = tuple[str, Acceleration, dict[str, Any], list[dict[str, Any]]]


def load_cases(
    workbooks: Iterable[Path],
    sheet_names: Sequence[str] | None = None,
    *,
    priors: dict[str, Any] | None = None,
) -> list[CaseData]:
    """Read selected worksheets and audit observations in their original order."""
    priors = effective_priors(priors)
    anchor, _ = tf_prior_spec(priors)
    slope_prior = priors["models"]["OINV"]["physical_slope_prior"]
    cases = []
    seen = set()
    for path in workbooks:
        case = path.stem.removesuffix("_最终加速阶段")
        require(path.suffix.lower() == ".xlsx", f"{path}: expected an .xlsx workbook")
        workbook_hash = digest(path)
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            titles = workbook.sheetnames if sheet_names is None else sheet_names
            missing = sorted(set(titles) - set(workbook.sheetnames))
            require(not missing, f"{path.name}: missing sheets {missing}")
            for title in titles:
                sheet = workbook[title]
                case_id = (
                    case if len(workbook.sheetnames) == 1 else f"{case}_{sheet.title.rstrip('#')}"
                )
                case_id = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", case_id).strip(" .")
                require(
                    case_id and not Path(case_id).is_reserved(), f"Invalid case name: {case_id}"
                )
                require(case_id.casefold() not in seen, f"Duplicate case name: {case_id}")
                seen.add(case_id.casefold())
                values = iter(sheet.values)
                header, records = next(values, ()), list(values)
                require(tuple(header[:5]) == HEADERS, f"{case_id}: unexpected columns")
                while records and all(item is None for item in records[-1]):
                    records.pop()
                require(
                    len(records) >= 2
                    and all(
                        len(row) >= 5
                        and isinstance(row[0], datetime)
                        and all(type(x) in (float, int) and np.isfinite(x) for x in row[1:5])
                        for row in records
                    ),
                    f"{case_id}: missing or invalid observations",
                )
                t, s, v, cached = np.asarray([row[1:5] for row in records], dtype=float).T
                require(
                    t[0] > 0 and np.all(np.diff(t) > 0), f"{case_id}: Time must strictly increase"
                )
                require(np.all(v > 0), f"{case_id}: invalid velocity")
                y = 1 / v
                dates = [row[0] for row in records]
                delta = np.array([(day - dates[0]).total_seconds() / 86400 for day in dates])
                require(
                    np.all(np.diff(delta) > 0) and np.max(np.abs(t - t[0] - delta)) <= 1e-6,
                    f"{case_id}: Date and Time disagree",
                )
                require(
                    np.allclose(y, cached, rtol=1e-12, atol=0), f"{case_id}: Excel inverse mismatch"
                )
                y0 = float(y[0])
                require(np.isfinite(y0) and y0 > 0, f"{case_id}: invalid first inverse velocity")
                data = Acceleration(t, y, float(t[0]), float(t[-1]), y0)
                tf_prior = time_bounds(data, priors)
                audit = dict(
                    dataset=case_id,
                    case=case,
                    worksheet=sheet.title,
                    workbook=str(path),
                    sha256=workbook_hash,
                    n=len(t),
                    start_date=dates[0].isoformat(),
                    end_date=dates[-1].isoformat(),
                    t_min=data.t_min,
                    t_last=data.t_last,
                    t_ooa=data.t_min,
                    T_K=data.t_min,
                    T_O=data.t_min,
                    y0=data.y0,
                    residual_definition="y_i - prediction_i",
                    error_distribution="iid_normal_zero_mean",
                    sigma_e_interpretation="raw_inverse_velocity_standard_deviation",
                    sigma_e_unit=INVERSE_VELOCITY_UNIT,
                    sigma_e_prior_raw=list(sigma_e_bounds(data, priors)),
                    raw_observation_count=len(t),
                    anchor_index=0,
                    anchor_time=data.t_min,
                    anchor_y0=data.y0,
                    likelihood_policy_by_model={m: likelihood_metadata(m, data, priors) for m in MODELS},
                    time_shift_applied=False,
                    time_unit=TIME_UNIT,
                    velocity_unit=VELOCITY_UNIT,
                    inverse_velocity_unit=INVERSE_VELOCITY_UNIT,
                    inverse_velocity_slope_unit=INVERSE_VELOCITY_SLOPE_UNIT,
                    velocity_unit_status=UNIT_STATUS,
                    oinv_physical_slope_prior=slope_prior,
                    tf_prior_lower_reference=anchor,
                    tf_prior=list(tf_prior),
                    inv_prior_domain_fraction=1.0,
                    minv_q_prior=list(minv_q_bounds(data, priors)),
                    oinv_time_origin="OOA",
                    inverse_max_abs_difference=float(np.max(np.abs(y - cached))),
                    date_time_max_difference_days=float(np.max(np.abs(t - t[0] - delta))),
                )
                rows = [
                    dict(
                        Date=d.isoformat(),
                        Time=ti,
                        S=si,
                        V=vi,
                        inverse_velocity=yi,
                        excel_inverse_velocity=ci,
                    )
                    for d, ti, si, vi, yi, ci in zip(dates, t, s, v, y, cached)
                ]
                cases.append((case_id, data, audit, rows))
        finally:
            workbook.close()
    require(bool(cases), "No case worksheets selected")
    return cases


def _check_gaussian(model, data, theta, loglike):
    prediction = PREDICT[model](data.t, theta, data)
    assert np.all(np.isfinite(prediction))
    residual = data.y - prediction
    sd = theta[-1]
    selected = residual[posterior_observation_indices(model, len(data.t))]
    manual = np.sum(-np.log(np.sqrt(2 * np.pi) * sd) - 0.5 * (selected / sd) ** 2)
    np.testing.assert_allclose(loglike(theta), manual, rtol=2e-15, atol=1e-10)
    return residual


def test_case(data: Acceleration, priors: dict[str, Any] | None = None) -> str:
    """Check the configured transformations and likelihood without sampling."""
    rng = np.random.default_rng(64081)
    lo, hi = time_bounds(data, priors)
    assert data.y0 == data.y[0] and data.t_min == data.t[0]
    assert data.t_last == data.t[-1]
    _, offset = tf_prior_spec(priors)
    assert lo == data.t_last
    np.testing.assert_allclose(hi - lo, offset, rtol=0, atol=np.spacing(hi))
    sigma_low, sigma_high = sigma_e_bounds(data, priors)
    for model in MODELS:
        dim = len(names(model))
        cube = rng.uniform(0.003, 0.997, (1000, dim))
        transform, loglike = transform_for_case(model, data, priors), posterior_likelihood_for(
            model, data, priors
        )
        theta = transform(cube)
        lower, upper = case_bounds(model, data, priors)
        assert (lower[-1], upper[-1]) == (sigma_low, sigma_high)
        np.testing.assert_allclose(theta, lower + (upper - lower) * cube, rtol=0, atol=0)
        np.testing.assert_array_equal(transform(np.array([np.zeros(dim), np.ones(dim)])),
                                      [np.nextafter(lower, upper), np.nextafter(upper, lower)])
        np.testing.assert_array_equal(theta[:60], [transform(point) for point in cube[:60]])
        np.testing.assert_array_equal(loglike(theta[:60]), [loglike(point) for point in theta[:60]])
        times = failure_time_from_samples(model, theta, data, priors)
        assert np.all((lo < times) & (times < hi))
        if model == "MINV":
            duration = data.t_last - data.t_min
            np.testing.assert_array_equal([lower[0], upper[0]],
                                          [data.y0 / (hi - data.t_min), data.y0 / duration])
            assert posterior_observation_indices(model, len(data.t)) == range(1, len(data.t))
            curves = PREDICT[model](data.t, theta, data)
            assert np.all(np.isfinite(curves) & (curves > 0))
            np.testing.assert_array_equal(curves[:, 0], np.full(len(theta), data.y0))
        else:
            index = names(model).index("tf")
            assert (lower[index], upper[index]) == (lo, hi)
        for bound, direction in ((lower, -np.inf), (upper, np.inf)):
            for index in range(dim):
                boundary = theta[0].copy()
                boundary[index] = bound[index]
                assert loglike(boundary) == -np.inf
                boundary[index] = np.nextafter(bound[index], direction)
                assert loglike(boundary) == -np.inf
        if model == "OINV":
            assert np.all(oinv_monotonicity_margin(theta, data) > 0)
        for point, tf in zip(theta[:4], times[:4]):
            prediction_at_failure = PREDICT[model](np.array([tf]), point, data)[0]
            tolerance = 4 * np.spacing(tf) * point[0] if model == "MINV" else 0.0
            assert abs(prediction_at_failure) <= tolerance
            _check_gaussian(model, data, point, loglike)
    return (f"{len(data.t)} observations, 5 models, all case checks passed; "
            "INV prior real-domain fraction=100.0000%")
