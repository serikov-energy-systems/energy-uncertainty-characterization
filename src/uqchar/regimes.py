"""Hidden Markov regime models for price series (Gaussian emissions on log prices), with BIC selection and simulation."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from hmmlearn.hmm import GaussianHMM


@dataclass
class RegimeModel:
    hmm: GaussianHMM
    k: int
    bic: float
    order: np.ndarray          # state index sorted by mean level, low to high

    @property
    def means(self) -> np.ndarray:
        return self.hmm.means_[self.order, 0]

    @property
    def sds(self) -> np.ndarray:
        return np.sqrt(self.hmm.covars_[self.order, 0, 0])

    @property
    def transmat(self) -> np.ndarray:
        t = self.hmm.transmat_
        return t[np.ix_(self.order, self.order)]

    def stationary(self) -> np.ndarray:
        w, v = np.linalg.eig(self.transmat.T)
        s = np.real(v[:, np.argmax(np.real(w))])
        return s / s.sum()

    def smoothed(self, x: np.ndarray) -> np.ndarray:
        return self.hmm.predict_proba(np.asarray(x).reshape(-1, 1))[:, self.order]

    def viterbi(self, x: np.ndarray) -> np.ndarray:
        inv = np.empty_like(self.order); inv[self.order] = np.arange(len(self.order))
        return inv[self.hmm.predict(np.asarray(x).reshape(-1, 1))]


def fit_hmm(x: np.ndarray, k: int, seed: int = 0, n_init: int = 10) -> RegimeModel:
    """Best of n_init random starts by log-likelihood; BIC computed with the full parameter count."""
    x = np.asarray(x, float).reshape(-1, 1)
    best = None
    for i in range(n_init):
        m = GaussianHMM(n_components=k, covariance_type="diag", n_iter=500, tol=1e-6, random_state=seed + i,
                        min_covar=1e-4)
        try:
            m.fit(x)
            ll = m.score(x)
        except Exception:
            continue
        if best is None or ll > best[1]:
            best = (m, ll)
    m, ll = best
    n_par = k * k - 1 + 2 * k          # transition rows (k-1 free each plus k-1 initial) + means + variances
    bic = n_par * np.log(len(x)) - 2 * ll
    return RegimeModel(m, k, float(bic), np.argsort(m.means_[:, 0]))


def select_k(x: np.ndarray, ks=(1, 2, 3, 4), seed: int = 0):
    """Fit k = 1..4 states; returns (list of models, best by BIC)."""
    models = []
    for k in ks:
        if k == 1:
            mu, sd = float(np.mean(x)), float(np.std(x))
            ll = float(np.sum(-0.5 * np.log(2 * np.pi * sd ** 2) - (np.asarray(x) - mu) ** 2 / (2 * sd ** 2)))
            m = GaussianHMM(n_components=1, covariance_type="diag"); m.startprob_ = np.array([1.0])
            m.transmat_ = np.array([[1.0]]); m.means_ = np.array([[mu]]); m.covars_ = np.array([[sd ** 2]])
            m.n_features = 1
            models.append(RegimeModel(m, 1, float(2 * np.log(len(x)) - 2 * ll), np.array([0])))
        else:
            models.append(fit_hmm(x, k, seed))
    best = min(models, key=lambda r: r.bic)
    return models, best


def simulate_level(model: RegimeModel, state_probs: np.ndarray, n_weeks: int, n_paths: int, seed: int = 0,
                   avg_weeks: int = 52) -> np.ndarray:
    """Simulate the regime chain forward from the given state distribution and return the annual average price level.

    The level of week t is exp(mu_k + sd_k * z) with independent z; the annual average is taken over the last avg_weeks
    weeks, so regime changes inside the final year are kept while the within-regime noise averages out.
    """
    rng = np.random.default_rng(seed)
    T, mu, sd = model.transmat, model.means, model.sds
    cum = np.cumsum(T, axis=1)
    state = rng.choice(model.k, size=n_paths, p=state_probs / state_probs.sum())
    out = np.zeros(n_paths)
    for t in range(n_weeks):
        u = rng.random(n_paths)
        state = (u[:, None] > cum[state]).sum(axis=1).clip(max=model.k - 1)
        if t >= n_weeks - avg_weeks:
            out += np.exp(mu[state] + sd[state] * rng.standard_normal(n_paths))
    return out / avg_weeks


# ---------------------------------------------------------------------------------------------------------------
# Mean-reverting prices with hidden regimes in the shocks
# A Gaussian HMM on price LEVELS gives near-absorbing states on a short, trending sample and then says that the
# next decade looks like the last crisis. Instead the log price follows a mean-reverting step
#     x_{t+1} - x_t = a + b * x_t + e_t ,      kappa = -b, long-run mean mu = -a / b
# and the shocks e_t come from a hidden Markov model (calm, stressed, ...). Regimes then change the volatility and
# the drift of the shocks, while the mean reversion keeps the level anchored.
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class OUHMM:
    a: float
    b: float
    regimes: RegimeModel      # on the residuals e_t

    @property
    def kappa(self) -> float:
        return -self.b

    @property
    def mu(self) -> float:
        return -self.a / self.b


def fit_ou_hmm(x: np.ndarray, k: int | None = None, ks=(1, 2, 3), seed: int = 0):
    """Fit the mean-reverting step by least squares and an HMM (k states, or best BIC over ks) to its residuals."""
    x = np.asarray(x, float)
    dx, lag = np.diff(x), x[:-1]
    b, a = np.polyfit(lag, dx, 1)
    e = dx - (a + b * lag)
    if k is None:
        models, best = select_k(e, ks=ks, seed=seed)
    else:
        best, models = fit_hmm(e, k, seed), None
    return OUHMM(float(a), float(b), best), models, e


def simulate_ou_level(m: OUHMM, x0: float, state_probs: np.ndarray, n_weeks: int, n_paths: int, seed: int = 0,
                      avg_weeks: int = 52) -> np.ndarray:
    """Annual average price level (average of exp(x) over the last avg_weeks weeks) for n_paths simulated paths."""
    rng = np.random.default_rng(seed)
    r = m.regimes
    cum = np.cumsum(r.transmat, axis=1)
    state = rng.choice(r.k, size=n_paths, p=state_probs / state_probs.sum())
    x = np.full(n_paths, float(x0))
    acc = np.zeros(n_paths)
    for t in range(n_weeks):
        u = rng.random(n_paths)
        state = (u[:, None] > cum[state]).sum(axis=1).clip(max=r.k - 1)
        x = x + m.a + m.b * x + r.means[state] + r.sds[state] * rng.standard_normal(n_paths)
        if t >= n_weeks - avg_weeks:
            acc += np.exp(x)
    return acc / avg_weeks
