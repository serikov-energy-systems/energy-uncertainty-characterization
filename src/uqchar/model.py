"""Host energy-system model: single-node greenfield German power system, capacity expansion with PyPSA.

A deliberately small model (one weather year 2018, one node, 6-hourly steps) so that hundreds of runs take minutes.
Costs: PyPSA technology-data v0.16.0 (2030 column), as published. Everything else is assumed and stated in README.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"

# base values of the uncertain inputs (units in comments)
BASE = {
    "capex_solar": 683.1,      # EUR/kW, technology-data v0.16.0
    "capex_onwind": 1383.3,    # EUR/kW
    "capex_offwind": 2115.0,   # EUR/kW
    "capex_battery": 189.9,    # EUR/kWh (energy part; inverter fixed 213.9 EUR/kW)
    "capex_ocgt": 581.4,       # EUR/kW
    "capex_ccgt": 1108.7,      # EUR/kW
    "gas_price": 35.0,         # EUR/MWh_th, assumed (TTF front month averaged 36.2 in 2025)
    "co2_price": 80.0,         # EUR/t, assumed
    "wacc": 0.07,              # assumed, as in the weather-years study
    "demand_scale": 1.0,       # multiplier on the 2018 load profile (assumed)
}
FOM = {"solar": 1.9495, "onwind": 1.2167, "offwind": 2.3185, "ocgt": 1.7795, "ccgt": 3.3494}   # %/year
LIFE = {"solar": 40, "onwind": 30, "offwind": 30, "battery": 25, "ocgt": 25, "ccgt": 25, "inverter": 10}
VOM = {"onwind": 1.8033, "offwind": 0.0267, "solar": 0.0134, "ocgt": 6.0111, "ccgt": 5.6104}   # EUR/MWh
EFF = {"ocgt": 0.41, "ccgt": 0.58}
EF_GAS = 0.198              # t CO2 / MWh_th
INVERTER = 213.9            # EUR/kW, FOM 0.3375 %
POTENTIAL_MW = {"solar": 400_000, "onwind": 200_000, "offwind": 70_000}     # assumed
VOLL = 10_000.0             # EUR/MWh load shedding, assumed
CAP_NAMES = ["solar", "onwind", "offwind", "battery", "ocgt", "ccgt"]


def annuity(r: float, n: float) -> float:
    return r / (1 - (1 + r) ** -n)


def host_data(step: int = 6) -> pd.DataFrame:
    df = pd.read_csv(PROC / "host_2018.csv", index_col=0, parse_dates=True)
    return df.resample(f"{step}h").mean()


def capital_costs(p: dict) -> dict:
    a = lambda life: annuity(p["wacc"], life)
    cc = {
        "solar": p["capex_solar"] * 1e3 * (a(LIFE["solar"]) + FOM["solar"] / 100),
        "onwind": p["capex_onwind"] * 1e3 * (a(LIFE["onwind"]) + FOM["onwind"] / 100),
        "offwind": p["capex_offwind"] * 1e3 * (a(LIFE["offwind"]) + FOM["offwind"] / 100),
        "ocgt": p["capex_ocgt"] * 1e3 * (a(LIFE["ocgt"]) + FOM["ocgt"] / 100),
        "ccgt": p["capex_ccgt"] * 1e3 * (a(LIFE["ccgt"]) + FOM["ccgt"] / 100),
        "battery_power": INVERTER * 1e3 * (a(LIFE["inverter"]) + 0.003375),
        "battery_energy": p["capex_battery"] * 1e3 * a(LIFE["battery"]),
    }
    cc["battery"] = cc["battery_power"] + 4 * cc["battery_energy"]       # 4-hour battery, EUR/MW/a
    return cc


def build(p: dict, step: int = 6, caps: dict | None = None):
    """Build the PyPSA network. If caps is given, capacities are fixed (dispatch-only problem)."""
    import pypsa
    d = host_data(step)
    n = pypsa.Network()
    n.set_snapshots(d.index.tz_localize(None))
    n.snapshot_weightings.loc[:, :] = float(step)
    cc = capital_costs(p)
    n.add("Bus", "DE")
    n.add("Load", "load", bus="DE", p_set=(d["load_mw"] * p["demand_scale"]).values)
    n.add("Generator", "shed", bus="DE", p_nom=1e7, marginal_cost=VOLL)
    gas_mc = lambda t: p["gas_price"] / EFF[t] + EF_GAS / EFF[t] * p["co2_price"] + VOM[t]
    spec = {
        "solar": dict(p_max_pu=d["solar"].values, marginal_cost=VOM["solar"]),
        "onwind": dict(p_max_pu=d["onwind"].values, marginal_cost=VOM["onwind"]),
        "offwind": dict(p_max_pu=d["offwind"].values, marginal_cost=VOM["offwind"]),
        "ocgt": dict(marginal_cost=gas_mc("ocgt")),
        "ccgt": dict(marginal_cost=gas_mc("ccgt")),
    }
    for g, kw in spec.items():
        if caps is None:
            n.add("Generator", g, bus="DE", p_nom_extendable=True, capital_cost=cc[g],
                  p_nom_max=POTENTIAL_MW.get(g, np.inf), **kw)
        else:
            n.add("Generator", g, bus="DE", p_nom=caps[g], **kw)
    sk = dict(efficiency_store=0.96 ** 0.5, efficiency_dispatch=0.96 ** 0.5, max_hours=4, cyclic_state_of_charge=True)
    if caps is None:
        n.add("StorageUnit", "battery", bus="DE", p_nom_extendable=True, capital_cost=cc["battery"], **sk)
    else:
        n.add("StorageUnit", "battery", bus="DE", p_nom=caps["battery"], **sk)
    return n


def solve(p: dict, step: int = 6, caps: dict | None = None) -> dict:
    """Solve and return total annual system cost (EUR), capacities (MW), shares and shedding."""
    logging.getLogger("pypsa").setLevel(logging.ERROR)
    logging.getLogger("linopy").setLevel(logging.ERROR)
    n = build(p, step, caps)
    status, cond = n.optimize(solver_name="highs", solver_options={"threads": 1, "log_to_console": False})
    if status != "ok":
        raise RuntimeError(f"solve failed: {status} {cond}")
    w = n.snapshot_weightings.generators
    gen = n.generators_t.p.mul(w, axis=0).sum()
    cost = float(n.objective) + (0.0 if caps is None else _fixed_cost(p, caps))
    out = {"cost": cost}
    for g in ["solar", "onwind", "offwind", "ocgt", "ccgt"]:
        out[f"cap_{g}"] = float(n.generators.at[g, "p_nom_opt" if caps is None else "p_nom"])
        out[f"gen_{g}"] = float(gen[g])
    out["cap_battery"] = float(n.storage_units.at["battery", "p_nom_opt" if caps is None else "p_nom"])
    out["shed"] = float(gen["shed"])
    out["demand"] = float(n.loads_t.p_set["load"].mul(w).sum())
    out["fossil_share"] = (out["gen_ocgt"] + out["gen_ccgt"]) / out["demand"]
    out["energy_cost"] = out["cost"] / out["demand"]          # EUR/MWh
    return out


def _fixed_cost(p: dict, caps: dict) -> float:
    cc = capital_costs(p)
    return sum(caps[g] * cc[g] for g in CAP_NAMES)
