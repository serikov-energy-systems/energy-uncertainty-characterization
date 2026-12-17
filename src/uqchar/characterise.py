"""Assemble the input distributions of the host model under the characterisation methods compared in the study."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from . import bayes, expert, sampling

# Gas price cap, EUR/MWh: twice the highest annual average of the TTF front month in the data (2022: 133). Applied to all
# data-based sets so that no single extreme draw decides a comparison.
GAS_CAP = 270.0
CAPEX = ["capex_solar", "capex_onwind", "capex_offwind", "capex_battery", "capex_ocgt", "capex_ccgt"]
CAPEX_TECH = {"capex_solar": "solar", "capex_onwind": "onwind", "capex_offwind": "offwind",
              "capex_battery": "battery storage", "capex_ocgt": "OCGT", "capex_ccgt": "CCGT"}


class RelativeLog:
    """Marginal base * exp(T), T a frozen scipy distribution of the log error."""
    def __init__(self, base: float, dist, cap: float = np.inf):
        self.base, self.dist, self.cap = base, dist, cap

    def ppf(self, u):
        return np.minimum(self.base * np.exp(self.dist.ppf(u)), self.cap)


class Empirical:
    """Marginal given by a simulated sample (inverse empirical CDF)."""
    def __init__(self, sample, cap: float = np.inf):
        self.s = np.sort(np.minimum(np.asarray(sample, float), cap))

    def ppf(self, u):
        return np.quantile(self.s, np.clip(u, 0, 1))


def _nig(d: dict) -> bayes.NIG:
    return bayes.NIG(d["drift"], d["v"], d["a"], d["b"])


def marginals(method: str, base: dict, ch: dict, gas_samples=None) -> tuple[dict, pd.DataFrame | None]:
    """Return (marginals, correlation matrix or None) for method in A, B, B_indep, B_bias, C."""
    m = expert.expert_marginals(base)
    if method == "A":
        return m, None
    h = ch["h_star"]
    cap = _nig(ch["capex"])
    for k in CAPEX:
        m[k] = RelativeLog(base[k], cap.predictive(h, with_drift=False))
    m["demand_scale"] = RelativeLog(base["demand_scale"], _nig(ch["eia::Electricity sales"]).predictive(h, with_drift=False))
    gas = _nig(ch["eia::NG price"])
    m["gas_price"] = RelativeLog(base["gas_price"], gas.predictive(h, with_drift=(method == "B_bias")), GAS_CAP)
    if method == "C":
        m["gas_price"] = Empirical(gas_samples, GAS_CAP)
    corr = None
    if method != "B_indep":
        names = list(m)
        c = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
        cm = pd.DataFrame(ch["capex_corr"])
        for a in CAPEX:
            for b in CAPEX:
                c.loc[a, b] = cm.loc[CAPEX_TECH[a], CAPEX_TECH[b]]
        corr = c
    return m, corr


def draw(method: str, base: dict, ch: dict, n: int, seed: int = 0, gas_samples=None) -> pd.DataFrame:
    m, corr = marginals(method, base, ch, gas_samples)
    return sampling.sample(m, n, corr, seed)
