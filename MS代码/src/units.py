"""Declared Excel units and the model's fixed metre/day conversion."""

DISPLACEMENT_TO_M = {"mm": .001, "cm": .01, "m": 1.}
TIME_TO_D = {"d": 1., "h": 1/24, "min": 1/1440, "s": 1/86400}
TIME_ALIASES = dict(day="d", days="d", 天="d", hour="h", hours="h", hr="h",
                    hrs="h", m="min", minute="min", minutes="min",
                    second="s", seconds="s", sec="s")


def normalize_unit(kind, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"input.units.{kind} must be a nonempty unit string, got {value!r}")
    unit = value.strip().casefold()
    if kind == "time":
        unit = TIME_ALIASES.get(unit, unit)
    scales = TIME_TO_D if kind == "time" else DISPLACEMENT_TO_M
    if unit not in scales:
        raise ValueError(f"Invalid input.units.{kind} {value!r}; expected {', '.join(scales)}")
    return unit


def normalize_units(units):
    if not isinstance(units, dict) or set(units) != {"displacement", "time"}:
        raise ValueError("input.units must contain exactly displacement and time")
    return {kind: normalize_unit(kind, units[kind]) for kind in ("displacement", "time")}


def unit_metadata(units):
    units = normalize_units(units)
    d, t = units["displacement"], units["time"]
    return dict(source_displacement_unit=d, source_time_unit=t,
                displacement_scale_to_m=DISPLACEMENT_TO_M[d], time_scale_to_d=TIME_TO_D[t])


def configured_units_match(audit, units):
    declared = unit_metadata(units)
    return (audit.get("unit_status") == "CONFIGURED"
            and audit.get("unit_source") == "configuration"
            and (audit.get("header_unit_consistent") is None or audit["header_unit_consistent"] is True)
            and all(audit.get(key) == value for key, value in declared.items()))
