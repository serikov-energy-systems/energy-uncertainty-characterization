"""Latin hypercube sampling with rank correlation imposed by the Iman-Conover method."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import qmc


def lhs_uniform(n: int, d: int, seed: int = 0) -> np.ndarray:
    return qmc.LatinHypercube(d=d, seed=seed).random(n)


def iman_conover(u: np.ndarray, corr: np.ndarray, seed: int = 0) -> np.ndarray:
    """Reorder each column of u so that its rank correlation is close to corr, keeping every marginal exactly.

    u: (n, d) sample (any marginals). corr: (d, d) target correlation matrix (positive definite).
    """
    n, d = u.shape
    rng = np.random.default_rng(seed)
    # van der Waerden scores, shuffled per column
    scores = stats.norm.ppf(np.arange(1, n + 1) / (n + 1))
    s = np.column_stack([rng.permutation(scores) for _ in range(d)])
    s = (s - s.mean(0)) / s.std(0)
    q = np.linalg.cholesky(nearest_psd_corr(np.corrcoef(s, rowvar=False)))   # sample correlation is singular when n <= d
    p = np.linalg.cholesky(corr)
    target = s @ np.linalg.inv(q).T @ p.T
    out = np.empty_like(u)
    for j in range(d):
        order = np.argsort(np.argsort(target[:, j]))
        out[:, j] = np.sort(u[:, j])[order]
    return out


def nearest_psd_corr(c: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    w, v = np.linalg.eigh((c + c.T) / 2)
    w = np.clip(w, eps, None)
    m = v @ np.diag(w) @ v.T
    dinv = np.diag(1 / np.sqrt(np.diag(m)))
    return dinv @ m @ dinv


def sample(marginals: dict, n: int, corr: pd.DataFrame | None = None, seed: int = 0) -> pd.DataFrame:
    """Draw n samples from independent marginals (frozen scipy distributions) with an LHS design, then impose corr."""
    names = list(marginals)
    u = lhs_uniform(n, len(names), seed)
    x = np.column_stack([marginals[k].ppf(u[:, j]) for j, k in enumerate(names)])
    if corr is not None:
        c = nearest_psd_corr(corr.loc[names, names].to_numpy())
        x = iman_conover(x, c, seed + 1)
    return pd.DataFrame(x, columns=names)
