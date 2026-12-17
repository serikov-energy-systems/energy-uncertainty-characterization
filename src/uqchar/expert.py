"""Baseline characterisation in the style usually found in scenario studies: a fixed range and a flat or triangular
distribution on it. The ranges below are ASSUMED conventions, not taken from a single source."""
from __future__ import annotations
from scipy import stats

# (relative low, relative high) of the base value for symmetric 'plus or minus' ranges, or absolute ranges
RELATIVE = {
    "capex_solar": (0.8, 1.2), "capex_onwind": (0.8, 1.2), "capex_offwind": (0.8, 1.2), "capex_battery": (0.8, 1.2),
    "capex_ocgt": (0.8, 1.2), "capex_ccgt": (0.8, 1.2),
    "gas_price": (0.5, 1.5), "demand_scale": (0.9, 1.1),
}
ABSOLUTE = {"co2_price": (40.0, 150.0), "wacc": (0.04, 0.10)}


def expert_marginals(base: dict) -> dict:
    """Uniform marginals on the expert ranges."""
    out = {}
    for k, (lo, hi) in RELATIVE.items():
        out[k] = stats.uniform(loc=base[k] * lo, scale=base[k] * (hi - lo))
    for k, (lo, hi) in ABSOLUTE.items():
        out[k] = stats.uniform(loc=lo, scale=hi - lo)
    return out
