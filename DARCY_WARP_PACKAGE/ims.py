"""Groundwater IMS stopping settings in native units, independent of physical inputs."""

from math import isfinite
from pathlib import Path

# NumericalSolution.sln_setouter and ImsLinearSettings.preset_config (6.8.2).
_PRESETS = {"SIMPLE": (.001, 25, 50), "MODERATE": (.01, 50, 100),
            "COMPLEX": (.1, 100, 500)}
NORMS = ("INFINITY", "STRICT", "L2NORM_RCLOSE", "RELATIVE_RCLOSE",
         "L2NORM_RELATIVE_RCLOSE")


def _number(value):
    return float(str(value).replace("D", "E").replace("d", "e"))


def resolve(records):
    complexity = records.get("COMPLEXITY", ["SIMPLE"])[0].upper()
    if complexity not in _PRESETS:
        raise ValueError("Unknown IMS complexity")
    dv, outer, inner = _PRESETS[complexity]
    result = {"complexity": complexity, "inherited": []}
    for key, default in (("outer_dvclose", dv), ("inner_dvclose", dv),
                         ("inner_rclose", .1), ("outer_maximum", outer),
                         ("inner_maximum", inner)):
        data = records.get(key.upper())
        if data is None:
            result["inherited"].append(key)
            number = default
        else:
            number = _number(data[0])
        if not isfinite(number) or number <= 0:
            raise ValueError(f"Invalid IMS {key}")
        if key.endswith("maximum"):
            if number != int(number):
                raise ValueError("Invalid IMS iteration limit")
            number = int(number)
        result[key] = number
    rc = records.get("INNER_RCLOSE", [])
    option = rc[1].upper() if len(rc) > 1 else "INFINITY"
    if option not in NORMS:
        raise ValueError(f"Unsupported IMS residual option {option}")
    result["norm"] = option
    return result


def read(simulation):
    """Read authored controls before FloPy supplies defaults or drops aliases."""
    ims = simulation.get_package("ims")
    if ims is None:
        return None
    from .mf6_import import _data

    records = {}
    source = Path(simulation.sim_path) / ims.filename
    if source.is_file():
        for line in source.read_text().splitlines():
            fields = line.split("#", 1)[0].split("!", 1)[0].split()
            if len(fields) > 1:
                records[fields[0].upper().replace("_HCLOSE", "_DVCLOSE")] = fields[1:]
    for key in ("complexity", "outer_dvclose", "inner_dvclose", "outer_maximum", "inner_maximum"):
        value = _data(ims, key)
        if value is not None:
            records.setdefault(key.upper(), [str(value)])
    if "INNER_RCLOSE" not in records:
        value = _data(ims, "rcloserecord")
        if value is not None and len(value):
            fields = [str(x) for x in value[0] if x is not None and str(x).lower() != "nan"]
            if fields and fields[0].upper() == "INNER_RCLOSE":
                fields.pop(0)
            records["INNER_RCLOSE"] = fields
    return resolve(records)


def vector(settings):
    return (settings["outer_dvclose"], settings["inner_dvclose"],
            settings["inner_rclose"], NORMS.index(settings["norm"]))


def inner_passed(limits, iterations, change, residual):
    """An IMS early linear return (-1) cannot close the outer iteration."""
    _, dv, rc, kind = limits
    if not (isfinite(change) and isfinite(residual) and change >= 0 and residual >= 0):
        return False
    if residual == 0:
        return True
    if kind == 2:
        return change <= dv or residual <= rc
    if kind == 3:
        return change <= dv
    return change <= dv and residual <= rc and (kind != 1 or iterations == 1)


def structurally_valid(checks):
    """Only quantitative closure may differ under imported IMS controls."""
    return (checks["input_valid"] and checks["boundary_condition_valid"]
            and checks["physical_metrics_valid"] and checks["ungrounded_current_components"] == 0)
