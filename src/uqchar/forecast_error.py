"""Empirical forecast-error distributions by horizon, with fit checks.

Errors are log ratios y = log(actual / projected), so that they are scale free and additive over time.
The working model is a random walk with drift in the log ratio: y_h ~ distribution with location mu*h and scale s*sqrt(h).
Standardised errors z = y / sqrt(h) are then comparable across horizons and can be pooled.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats


def standardise(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.asarray(y, float) / np.sqrt(np.asarray(h, float))


def by_horizon(df: pd.DataFrame, value: str = "log_ratio", horizon: str = "horizon") -> pd.DataFrame:
    """Mean, standard deviation and count of the error per horizon (the 'error fan' of a forecast)."""
    g = df.groupby(horizon)[value].agg(["size", "mean", "std"])
    return g.rename(columns={"size": "n"})


@dataclass
class Fit:
    family: str
    params: tuple
    loglik: float
    k: int
    n: int

    @property
    def aic(self) -> float:
        return 2 * self.k - 2 * self.loglik

    @property
    def bic(self) -> float:
        return self.k * np.log(self.n) - 2 * self.loglik

    def frozen(self):
        return {"normal": stats.norm, "t": stats.t, "laplace": stats.laplace}[self.family](*self.params)


def fit_family(z: np.ndarray, family: str) -> Fit:
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if family == "normal":
        params = stats.norm.fit(z); ll = stats.norm.logpdf(z, *params).sum(); k = 2
    elif family == "t":
        params = stats.t.fit(z); ll = stats.t.logpdf(z, *params).sum(); k = 3
    elif family == "laplace":
        params = stats.laplace.fit(z); ll = stats.laplace.logpdf(z, *params).sum(); k = 2
    else:
        raise ValueError(family)
    return Fit(family, tuple(params), float(ll), k, len(z))


def compare_families(z: np.ndarray, families=("normal", "t", "laplace")) -> pd.DataFrame:
    rows = []
    for f in families:
        fit = fit_family(z, f)
        ks = stats.kstest(z, fit.frozen().cdf)
        rows.append({"family": f, "loglik": fit.loglik, "aic": fit.aic, "bic": fit.bic, "ks_stat": ks.statistic,
                     "ks_p": ks.pvalue, "params": fit.params})
    return pd.DataFrame(rows).sort_values("bic").reset_index(drop=True)


def pit(z: np.ndarray, fit: Fit) -> np.ndarray:
    """Probability integral transform: uniform on [0, 1] if the fitted distribution is calibrated."""
    return fit.frozen().cdf(np.asarray(z, float))


def interval_coverage(y: np.ndarray, centre: np.ndarray, scale: np.ndarray, ppf, levels=(0.5, 0.8, 0.9)) -> dict:
    """Share of observations inside the central predictive interval of the given level."""
    out = {}
    for lv in levels:
        q = ppf(0.5 + lv / 2)
        out[lv] = float(np.mean(np.abs(np.asarray(y) - centre) <= q * scale))
    return out
