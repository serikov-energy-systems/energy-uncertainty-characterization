"""Characterise the inputs of the host model from data: forecast-error distributions, Bayesian updating, regimes.

Writes results/characterisation.json, results/fit_checks.csv, results/hmm_*.csv, results/gas_hmm_samples.csv and figures.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from uqchar import forecast_error as fe, bayes, regimes

ROOT = Path(__file__).resolve().parents[1]
PROC, RES, FIG = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
H_STAR = 9.0            # planning horizon in years (2035 seen from 2026), assumed
LEVELS = (0.5, 0.8, 0.9)
out: dict = {"h_star": H_STAR}

# ---------------------------------------------------------------- 1. forecast errors (EIA)
eia = pd.read_csv(PROC / "eia_errors.csv")
checks = []
for series in ["NG price", "Electricity sales", "Electricity price", "Coal price", "Energy consumption"]:
    d = eia[eia.series == series]
    z = fe.standardise(d.log_ratio.values, d.horizon.values)
    cmp_ = fe.compare_families(z)
    prior = bayes.NIG.weak_prior()
    post = prior.update(d.log_ratio.values, d.horizon.values)
    # held-out check: fit on vintages up to 2013, test on 2014 onwards
    tr, te = d[d.vintage <= 2013], d[d.vintage >= 2014]
    p_tr = prior.update(tr.log_ratio.values, tr.horizon.values)
    cov = {}
    for lv in LEVELS:
        inside = []
        for y, h in zip(te.log_ratio.values, te.horizon.values):
            lo, hi = p_tr.predictive_interval(h, lv)
            inside.append(lo <= y <= hi)
        cov[lv] = float(np.mean(inside))
    # naive baseline for the same test set: constant +-50% range on the level (log(1.5) around 0), the usual expert range
    naive = float(np.mean(np.abs(te.log_ratio.values) <= np.log(1.5)))
    checks.append({"series": series, "n": len(d), "best_family_bic": cmp_.iloc[0]["family"],
                   "ks_p_normal": float(cmp_[cmp_.family == "normal"].ks_p.iloc[0]),
                   "ks_p_t": float(cmp_[cmp_.family == "t"].ks_p.iloc[0]),
                   "drift_per_year": post.m, "sigma_per_sqrt_year": post.sigma_mean(),
                   "n_test": len(te), "cov50": cov[0.5], "cov80": cov[0.8], "cov90": cov[0.9],
                   "naive_pm50pct_cov": naive})
    out[f"eia::{series}"] = {"drift": post.m, "v": post.v, "a": post.a, "b": post.b, "sigma": post.sigma_mean()}
pd.DataFrame(checks).to_csv(RES / "fit_checks.csv", index=False)

# ---------------------------------------------------------------- 2. technology cost revisions
cx = pd.read_csv(PROC / "capex_vintages.csv", parse_dates=["release_date"])
tags = cx.drop_duplicates("tag").set_index("tag").release_date
latest = tags.idxmax()
techs = ["solar", "onwind", "offwind", "battery storage", "OCGT", "CCGT"]
piv = cx.pivot(index="tag", columns="tech", values="value").loc[:, techs]
piv["date"] = tags
piv = piv.sort_values("date")
rev = np.log(piv[techs].loc[latest] / piv[techs]).drop(latest)            # log(latest / vintage)
hrs = ((tags[latest] - piv["date"]) / pd.Timedelta(days=365.25)).drop(latest)
rows = [(t, tag, float(hrs[tag]), float(rev.loc[tag, t])) for tag in rev.index for t in techs]
rv = pd.DataFrame(rows, columns=["tech", "tag", "horizon", "log_ratio"])
rv.to_csv(RES / "capex_revisions.csv", index=False)
post_c = bayes.NIG.weak_prior().update(rv.log_ratio.values, rv.horizon.values)
out["capex"] = {"drift": post_c.m, "v": post_c.v, "a": post_c.a, "b": post_c.b, "sigma": post_c.sigma_mean(),
                "n": len(rv), "latest": latest, "note": "currency year differs between releases; revisions mix inflation and re-estimation"}
cmat = rev.corr()
cmat.to_csv(RES / "capex_revision_corr.csv")
out["capex_corr"] = cmat.round(4).to_dict()
# effective information: the six technologies move together, so the pooled sample is far from independent
out["capex"]["mean_pairwise_corr"] = float((cmat.values.sum() - 6) / 30)

# ---------------------------------------------------------------- 3. regimes (HMM on shocks of a mean-reverting log price)
ttf = pd.read_csv(PROC / "ttf_weekly.csv", index_col=0, parse_dates=True)["ttf"].clip(lower=1.0)
x = np.log(ttf.values)
ou, models, e = regimes.fit_ou_hmm(x, ks=(1, 2, 3, 4), seed=0)
best = ou.regimes
pd.DataFrame([{"k": m.k, "bic": m.bic} for m in models]).to_csv(RES / "hmm_ttf_bic.csv", index=False)
states = best.viterbi(e)
reg = pd.DataFrame({"ttf": ttf.values[1:], "state": states}, index=ttf.index[1:])
reg.to_csv(RES / "hmm_ttf_states.csv")
summary = pd.DataFrame({"shock_mean_per_week": best.means, "shock_sd_per_week": best.sds,
                        "stationary": best.stationary(), "share_of_weeks": [np.mean(states == i) for i in range(best.k)]})
summary.to_csv(RES / "hmm_ttf_regimes.csv")
pd.DataFrame(best.transmat).to_csv(RES / "hmm_ttf_transmat.csv", index=False)
seeds = {}
for s_ in (0, 1000, 2000, 3000):
    m_ = regimes.fit_hmm(e, best.k, seed=s_)
    seeds[s_] = np.round(m_.sds, 4).tolist()
out["hmm"] = {"k": best.k, "kappa_per_week": ou.kappa, "half_life_weeks": float(np.log(2) / ou.kappa),
              "long_run_level_eur_mwh": float(np.exp(ou.mu)), "shock_mean": best.means.tolist(),
              "shock_sd": best.sds.tolist(), "stationary": best.stationary().tolist(),
              "transmat": best.transmat.tolist(), "seed_sds": seeds, "bic": {m.k: m.bic for m in models}, "weeks": len(x)}
top = best.k - 1
crisis = reg.loc["2021-09-01":"2022-12-31"]
out["hmm"]["crisis_share_in_top_vol_state"] = float((crisis.state == top).mean())
out["hmm"]["share_of_other_weeks_in_top_vol_state"] = float((reg.drop(crisis.index).state == top).mean())
sp = best.smoothed(e)[-1]
out["hmm"]["current_state_probs"] = sp.tolist()
# the long-run level is not identified by nine years of data: report the OLS estimate with its standard error and
# anchor the simulation at the planning base value (35 EUR/MWh), keeping kappa and the shock regimes from the data
import statsmodels.api as sm
ols = sm.OLS(np.diff(x), sm.add_constant(x[:-1])).fit()
a_, b_ = ols.params; cov_ = ols.cov_params()
mu_hat = -a_ / b_
g_ = np.array([-1 / b_, a_ / b_ ** 2])
se_mu = float(np.sqrt(g_ @ cov_ @ g_))
out["hmm"]["mu_ols_level"] = float(np.exp(mu_hat)); out["hmm"]["mu_ols_se_log"] = se_mu
out["hmm"]["kappa_se"] = float(ols.bse[1])
MU_ANCHOR = float(np.log(35.0))
anch = regimes.OUHMM(a=-ou.b * MU_ANCHOR, b=ou.b, regimes=ou.regimes)
out["hmm"]["anchor_level"] = 35.0
sim = regimes.simulate_ou_level(anch, x[-1], sp, n_weeks=int(H_STAR * 52), n_paths=20000, seed=11)
pd.DataFrame({"gas_price": sim}).to_csv(RES / "gas_hmm_samples.csv", index=False)
# the same without regimes (one state), for comparison
ou1, _, _ = regimes.fit_ou_hmm(x, k=1)
anch1 = regimes.OUHMM(a=-ou1.b * MU_ANCHOR, b=ou1.b, regimes=ou1.regimes)
sim1 = regimes.simulate_ou_level(anch1, x[-1], np.array([1.0]), int(H_STAR * 52), 20000, seed=11)
q = (0.05, 0.25, 0.5, 0.75, 0.95)
out["hmm"]["sim_quantiles"] = {str(v): float(np.quantile(sim, v)) for v in q}
out["hmm"]["sim_quantiles_one_state"] = {str(v): float(np.quantile(sim1, v)) for v in q}
anch2 = regimes.OUHMM(a=-2 * ou.b * MU_ANCHOR, b=2 * ou.b, regimes=ou.regimes)       # kappa doubled (sensitivity)
sim2 = regimes.simulate_ou_level(anch2, x[-1], sp, int(H_STAR * 52), 20000, seed=11)
out["hmm"]["sim_quantiles_kappa_x2"] = {str(v): float(np.quantile(sim2, v)) for v in q}
from sklearn.mixture import GaussianMixture
lg = np.log(sim).reshape(-1, 1)
out["hmm"]["sim_mixture_bic"] = {k_: float(GaussianMixture(k_, random_state=0).fit(lg).bic(lg)) for k_ in (1, 2, 3)}
out["hmm"]["sim_skew_log"] = float(stats.skew(np.log(sim)))
ttf = ttf.iloc[1:]; states_plot = states

# German day-ahead power price, 2023-2025 only (three years: a robustness check, not used in the application)
da = pd.read_csv(PROC / "de_da_weekly.csv", index_col=0)["da_price"]
xd = np.log(da.clip(lower=5).values)
ou_d, md, _ = regimes.fit_ou_hmm(xd, ks=(1, 2), seed=0)
out["hmm_da"] = {"weeks": len(xd), "k": ou_d.regimes.k, "kappa_per_week": ou_d.kappa, "shock_sd": ou_d.regimes.sds.tolist(),
                 "bic": {m.k: m.bic for m in md}}

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
d = eia[eia.series == "NG price"]
g = fe.by_horizon(d)
ax[0].scatter(d.horizon, d.log_ratio, s=8, c="0.6")
ax[0].plot(g.index, g["mean"], c="C3", label="mean")
ax[0].fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color="C3", alpha=.2, label="+- 1 sd")
ax[0].axhline(0, c="k", lw=.6); ax[0].set_xlabel("projection horizon (years)")
ax[0].set_ylabel("log(actual / projected)"); ax[0].set_title("EIA AEO, US natural gas price"); ax[0].legend(frameon=False)
ax[1].scatter(rv.horizon, rv.log_ratio, s=10, c=pd.factorize(rv.tech)[0], cmap="tab10")
ax[1].axhline(0, c="k", lw=.6); ax[1].set_xlabel("years before the latest release")
ax[1].set_title("technology-data: revision of 2030 capex")
ax[2].plot(ttf.index, ttf.values, c="0.5", lw=.8)
cols = ["#2a9d8f", "#e9c46a", "#e76f51", "#264653"]
for i in range(best.k):
    ax[2].scatter(ttf.index[states_plot == i], ttf.values[states_plot == i], s=6, c=cols[i], label=f"shock regime {i+1}: sd {best.sds[i]*100:.1f}% per week")
ax[2].set_yscale("log"); ax[2].set_ylabel("EUR/MWh"); ax[2].set_title(f"TTF weekly, {best.k}-regime HMM on shocks"); ax[2].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "characterisation.png", dpi=140)

(RES / "characterisation.json").write_text(json.dumps(out, indent=1, default=float))
print(pd.DataFrame(checks).round(3).to_string())
print(json.dumps({k: out[k] for k in ("capex", "hmm", "hmm_da")}, indent=1, default=float))
