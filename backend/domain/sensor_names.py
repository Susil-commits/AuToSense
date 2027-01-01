"""Physical channel names and units for NASA C-MAPSS turbofan telemetry.

Source:
    Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). "Damage Propagation Modeling
    for Aircraft Engine Run-to-Failure Simulation." PHM 2008, and the accompanying
    C-MAPSS dataset documentation (`readme.txt`, NASA Ames Prognostics Data Repository).
    Operating settings correspond to altitude (ft), Mach number, and throttle resolver angle
    (TRA, deg); sensor symbols/units follow the standard C-MAPSS channel table.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChannelInfo:
    key: str
    symbol: str
    label: str
    unit: str | None


OP_CHANNEL_INFO: dict[str, ChannelInfo] = {
    "op1": ChannelInfo("op1", "alt", "altitude setting (op 1)", "ft"),
    "op2": ChannelInfo("op2", "MN", "Mach number setting (op 2)", None),
    "op3": ChannelInfo("op3", "TRA", "throttle resolver angle (op 3)", "deg"),
}

SENSOR_CHANNEL_INFO: dict[str, ChannelInfo] = {
    "s1": ChannelInfo("s1", "T2", "total temperature at fan inlet (sensor 1)", "°R"),
    "s2": ChannelInfo("s2", "T24", "LPC outlet temperature (sensor 2)", "°R"),
    "s3": ChannelInfo("s3", "T30", "HPC outlet temperature (sensor 3)", "°R"),
    "s4": ChannelInfo("s4", "T50", "LPT outlet temperature (sensor 4)", "°R"),
    "s5": ChannelInfo("s5", "P2", "fan inlet pressure (sensor 5)", "psia"),
    "s6": ChannelInfo("s6", "P15", "bypass-duct total pressure (sensor 6)", "psia"),
    "s7": ChannelInfo("s7", "P30", "HPC outlet total pressure (sensor 7)", "psia"),
    "s8": ChannelInfo("s8", "Nf", "physical fan speed (sensor 8)", "rpm"),
    "s9": ChannelInfo("s9", "Nc", "physical core speed (sensor 9)", "rpm"),
    "s10": ChannelInfo("s10", "epr", "engine pressure ratio P50/P2 (sensor 10)", None),
    "s11": ChannelInfo("s11", "Ps30", "HPC outlet static pressure (sensor 11)", "psia"),
    "s12": ChannelInfo("s12", "phi", "fuel flow to Ps30 ratio (sensor 12)", "pps/psi"),
    "s13": ChannelInfo("s13", "NRf", "corrected fan speed (sensor 13)", "rpm"),
    "s14": ChannelInfo("s14", "NRc", "corrected core speed (sensor 14)", "rpm"),
    "s15": ChannelInfo("s15", "BPR", "bypass ratio (sensor 15)", None),
    "s16": ChannelInfo("s16", "farB", "burner fuel-air ratio (sensor 16)", None),
    "s17": ChannelInfo("s17", "htBleed", "bleed enthalpy (sensor 17)", None),
    "s18": ChannelInfo("s18", "Nf_dmd", "demanded fan speed (sensor 18)", "rpm"),
    "s19": ChannelInfo("s19", "PCNfR_dmd", "demanded corrected fan speed (sensor 19)", "rpm"),
    "s20": ChannelInfo("s20", "W31", "HPT coolant bleed (sensor 20)", "lbm/s"),
    "s21": ChannelInfo("s21", "W32", "LPT coolant bleed (sensor 21)", "lbm/s"),
}

ALL_CHANNEL_INFO: dict[str, ChannelInfo] = {**OP_CHANNEL_INFO, **SENSOR_CHANNEL_INFO}


def describe_feature(feature_name: str, include_unit: bool = False) -> str:
    """Resolve a raw or rolling C-MAPSS feature name to a readable physical description.

    Examples:
        "s3"           -> "HPC outlet temperature (sensor 3)"
        "s3_roll_mean" -> "recent average of HPC outlet temperature (sensor 3)"
        "s11_roll_std" -> "recent variability of HPC outlet static pressure (sensor 11)"
    """
    prefix: str | None = None
    base_name = feature_name
    if feature_name.endswith("_roll_mean"):
        base_name = feature_name.removesuffix("_roll_mean")
        prefix = "recent average of "
    elif feature_name.endswith("_roll_std"):
        base_name = feature_name.removesuffix("_roll_std")
        prefix = "recent variability of "

    info = ALL_CHANNEL_INFO.get(base_name)
    if info is None:
        raise KeyError(f"Unknown C-MAPSS feature name: '{feature_name}'")

    label = info.label
    if include_unit and info.unit:
        label = f"{label} [{info.unit}]"
    return f"{prefix}{label}" if prefix else label
