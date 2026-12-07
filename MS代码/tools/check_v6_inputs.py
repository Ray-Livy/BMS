"""Check the V6 input changes without running a sampler."""
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from openpyxl import Workbook

from run_batch_xlsx import discover
from src.case_data import aligned_date_origin, read_sheet
from src.configuration import DEFAULT, SMOKE, read_config
from src.model_evaluation import likelihood_for, likelihood_metadata
from src.models import DIMS, MODELS, PREDICT
from src.priors import time_bounds, transform_for_case
from src.time_definition import make_series, original_tf_support, series_from_observations
from src.units import normalize_units


def reject(function, *expected):
    try:
        function()
    except ValueError as error:
        assert all(fragment in str(error) for fragment in expected), str(error)
    else:
        raise AssertionError(f"Expected rejection: {expected}")


def main():
    production, smoke = read_config(DEFAULT), read_config(SMOKE)
    assert production["mode"] == "PRODUCTION" and smoke["mode"] == "SMOKE"
    assert production["input"]["units"] == smoke["input"]["units"] == {"displacement": "mm", "time": "d"}
    assert production["smc_sampling"]["draws"] == 12500 and production["smc_sampling"]["chains"] == 4
    assert normalize_units({"displacement": " CM ", "time": " M "}) == {"displacement": "cm", "time": "min"}
    for bad in ({}, {"displacement": "mm"}, {"time": "d"}, {"displacement": "kg", "time": "d"},
                {"displacement": "mm", "time": ""}, {"displacement": 1, "time": "d"},
                {"displacement": "mm", "time": "fortnight"}, {"displacement": "mm", "time": "d", "legacy": []}):
        reject(lambda: normalize_units(bad), "input.units")

    t_days = np.array([10., 10.25, 10.5, 11.])
    y_metres = np.array([1., 1.004, 1.003, 1.012])
    reference = make_series(t_days, y_metres*1000, "mm")
    priors = production["priors"]
    params = {model: transform_for_case(model, reference, priors)(np.full(DIMS[model], .5)) for model in MODELS}
    prediction_error = likelihood_error = 0.
    for displacement, time, disp_factor, time_factor in (
            ("mm", "d", 1000, 1), ("cm", "h", 100, 24),
            ("m", "min", 1, 1440), ("mm", "s", 1000, 86400)):
        raw = t_days*time_factor
        data = make_series(raw, y_metres*disp_factor, displacement, time_unit=time)
        np.testing.assert_array_equal(data.original_time_raw, raw)
        np.testing.assert_allclose(data.original_time, t_days, rtol=0, atol=1e-14)
        np.testing.assert_allclose(data.t, t_days-10, rtol=0, atol=1e-14)
        np.testing.assert_allclose(data.y, y_metres-1, rtol=0, atol=1e-14)
        assert (data.T0, data.T_last_original, data.t_last, data.t_max) == (10., 11., 1., 1.)
        assert (data.t[0], data.y[0]) == (0., 0.)
        lower, upper = time_bounds(data, priors)
        assert upper-lower == 500.
        assert original_tf_support(data, np.array([lower, lower+.01, upper])).tolist() == [False, True, False]
        origin = datetime(2025, 1, 1, 12)
        dated = [(i, t, s, origin+timedelta(days=float(offset)))
                 for i, (t, s, offset) in enumerate(zip(raw, y_metres, t_days-10))]
        assert aligned_date_origin(dated, data.t) == origin
        dated[-1] = (*dated[-1][:3], dated[-1][3]+timedelta(seconds=2))
        assert aligned_date_origin(dated, data.t) is None
        for model, theta in params.items():
            assert likelihood_metadata(model, data)["likelihood_observation_count"] == data.n-1
            expected = PREDICT[model](reference.t, theta, reference)
            actual = PREDICT[model](data.t, theta, data)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
            prediction_error = max(prediction_error, float(np.max(np.abs(actual-expected))))
            expected = likelihood_for(model, reference, priors)(theta)
            actual = likelihood_for(model, data, priors)(theta)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            likelihood_error = max(likelihood_error, abs(actual-expected))
    print(f"Four unit pairs / five models: max prediction error {prediction_error:.3g} m,"
          f" max log-likelihood error {likelihood_error:.3g}")

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Series"
    sheet.append(("Time(m)", "S(cm)"))
    for t, s in zip(t_days*1440, y_metres*100):
        sheet.append((float(t), float(s)))
    data, _, declared = read_sheet(sheet, "cm", time_unit="min", workbook="fixture.xlsx", report_unit=True)
    assert declared and data.source_time_unit == "min"
    reject(lambda: read_sheet(sheet, "cm", time_unit="d", workbook="fixture.xlsx"),
           "fixture.xlsx", "Series", "Time(m)", "'min'", "'d'")
    reject(lambda: read_sheet(sheet, "mm", time_unit="min", workbook="fixture.xlsx"),
           "fixture.xlsx", "Series", "S(cm)", "'cm'", "'mm'")
    workbook.close()

    reversed_motion = make_series(t_days, [100, 96, 97, 88], "mm")
    assert reversed_motion.movement_direction == "negative_flipped"
    np.testing.assert_allclose(reversed_motion.y, [0, .004, .003, .012], atol=1e-14)
    assert make_series(t_days, [100, 96, 97, 100], "mm").movement_direction == "zero_net"
    rows = [dict(Time_original=t, S_original=s) for t, s in zip(t_days, [100, 96, 97, 88])]
    legacy = series_from_observations(rows, {"input_unit": "mm"})
    np.testing.assert_array_equal(legacy.t, reversed_motion.t)
    np.testing.assert_array_equal(legacy.y, reversed_motion.y)

    paths = deepcopy(production["paths"])
    _, jobs, failures = discover(paths)
    assert not failures and {item[0].name for item in jobs} == {"Abbotsford_最终加速阶段.xlsx"}
    brienz, = Path(paths["input_root"]).rglob("Brienz_最终加速阶段.xlsx")
    paths.update(input_files=[str(brienz)], sheet_names=["R725"])
    _, jobs, failures = discover(paths)
    assert not failures and [(file, sheet) for file, sheet, _ in jobs] == [(brienz, "R725")]
    print("YAML, unit rejection, header conflicts, dates, support, direction, legacy reads and explicit batch input passed.")


if __name__ == "__main__":
    main()
