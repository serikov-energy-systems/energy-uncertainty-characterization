"""Conjugate Bayesian regression (normal-inverse-gamma) for forecast errors that grow with the horizon.

Model: z_i = y_i / sqrt(h_i) = x_i * beta + eps_i,  x_i = sqrt(h_i),  eps_i ~ N(0, sigma^2)
i.e. y_i ~ N(beta * h_i, sigma^2 * h_i): a drift beta per year and a random-walk variance sigma^2 per year.
Prior: beta | sigma^2 ~ N(m0, sigma^2 V0), sigma^2 ~ InvGamma(a0, b0). The posterior is of the same family, so updating with
new data in one step or in several steps gives the same result (tested).
Posterior predictive of y at horizon h*: location-scale Student t with 2*a_n degrees of freedom.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import stats


@dataclass(frozen=True)
class NIG:
    m: float          # posterior mean of the drift per year
    v: float          # scale factor of the drift variance (beta variance = sigma^2 * v)
    a: float          # inverse-gamma shape
    b: float          # inverse-gamma scale

    @classmethod
    def weak_prior(cls, m0: float = 0.0, v0: float = 100.0, a0: float = 1.0, b0: float = 0.01) -> "NIG":
        return cls(m0, v0, a0, b0)

    def update(self, y, h) -> "NIG":
        y, h = np.asarray(y, float), np.asarray(h, float)
        x, z = np.sqrt(h), y / np.sqrt(h)
        prec0 = 1.0 / self.v
        prec_n = prec0 + float(x @ x)
        v_n = 1.0 / prec_n
        m_n = v_n * (prec0 * self.m + float(x @ z))
        a_n = self.a + len(z) / 2
        b_n = self.b + 0.5 * (float(z @ z) + prec0 * self.m ** 2 - prec_n * m_n ** 2)
        return NIG(m_n, v_n, a_n, b_n)

    def sigma_mean(self) -> float:
        """Posterior mean of the volatility per sqrt(year), E[sigma^2]^0.5 (a > 1 required)."""
        return float(np.sqrt(self.b / (self.a - 1)))

    def predictive(self, h_star: float, with_drift: bool = True):
        """Frozen Student-t posterior predictive of the log error at horizon h_star."""
        x = np.sqrt(h_star)
        loc = (self.m * h_star) if with_drift else 0.0
        scale = np.sqrt(self.b / self.a * (1.0 + x * x * self.v)) * x
        return stats.t(df=2 * self.a, loc=loc, scale=scale)

    def predictive_interval(self, h_star: float, level: float = 0.9, with_drift: bool = True):
        d = self.predictive(h_star, with_drift)
        return d.ppf(0.5 - level / 2), d.ppf(0.5 + level / 2)
