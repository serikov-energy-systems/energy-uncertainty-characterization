"""Analysis of the Monte Carlo and regret results: distributions, decisions, Morris screening, value of information.

Writes results/*.csv/json and figures/*.png. Every number quoted in README comes from these files.
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from uqchar import characterise, model

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
METHODS = ["A", "B", "B_indep", "B_bias", "C"]
NAMES = {"A": "A expert ranges", "B": "B forecast errors", "B_indep": "B without correlation",
         "B_bias": "B with gas bias", "C": "C B + HMM gas"}
CAPS = ["solar", "onwind", "offwind", "battery", "ocgt", "ccgt"]
mc = {m: pd.read_csv(RES / f"mc_{m}.csv").dropna(subset=["cost"]) for m in METHODS}
out: dict = {}

# ------------------------------------------------------------- 1. distributions
rows = []
for m, d in mc.items():
    r = {"method": m, "n": len(d), "cost_mean_bn": d.cost.mean() / 1e9, "cost_sd_bn": d.cost.std() / 1e9,
         "cost_p5_bn": d.cost.quantile(.05) / 1e9, "cost_p95_bn": d.cost.quantile(.95) / 1e9,
         "eur_mwh_mean": d.energy_cost.mean(), "eur_mwh_p5": d.energy_cost.quantile(.05), "eur_mwh_p95": d.energy_cost.quantile(.95),
         "fossil_share_mean": d.fossil_share.mean(), "fossil_share_p5": d.fossil_share.quantile(.05),
         "fossil_share_p95": d.fossil_share.quantile(.95)}
    for g in CAPS:
        c = d[f"cap_{g}"] / 1e3
        r[f"{g}_GW_mean"], r[f"{g}_GW_p5"], r[f"{g}_GW_p50"], r[f"{g}_GW_p95"] = c.mean(), c.quantile(.05), c.median(), c.quantile(.95)
    rows.append(r)
dist = pd.DataFrame(rows).set_index("method")
dist.round(3).to_csv(RES / "mc_summary.csv")

# ------------------------------------------------------------- 2. decisions that change
dec = {"offshore wind built (>1 GW)": lambda d: d.cap_offwind > 1e3,
       "battery built (>1 GW)": lambda d: d.cap_battery > 1e3,
       "gas capacity > 40 GW (OCGT+CCGT)": lambda d: d.cap_ocgt + d.cap_ccgt > 40e3,
       "gas capacity < 20 GW": lambda d: d.cap_ocgt + d.cap_ccgt < 20e3,
       "solar > onshore wind capacity": lambda d: d.cap_solar > d.cap_onwind,
       "fossil share of energy > 30%": lambda d: d.fossil_share > .3,
       "fossil share of energy < 10%": lambda d: d.fossil_share < .1}
drows = []
for name, f in dec.items():
    drows.append({"decision": name} | {m: float(f(d).mean()) for m, d in mc.items()})
pd.DataFrame(drows).round(3).to_csv(RES / "decision_frequencies.csv", index=False)
# the ranking of technologies by installed capacity, share of runs with each ordering of the three renewables
rk = {}
for m, d in mc.items():
    order = d[["cap_solar", "cap_onwind", "cap_offwind"]].rank(axis=1, ascending=False).astype(int)
    rk[m] = order.astype(str).agg("".join, axis=1).value_counts(normalize=True).round(3).to_dict()
(RES / "technology_rank_orders.json").write_text(json.dumps(rk, indent=1))
# distribution distance between methods
dr = []
for g in CAPS + ["fossil_share", "energy_cost"]:
    col = f"cap_{g}" if g in CAPS else g
    for m in ["B", "C", "B_bias"]:
        a, b = mc["A"][col], mc[m][col]
        dr.append({"output": g, "vs_A": m, "ks": stats.ks_2samp(a, b).statistic, "p5_95_width_ratio": (b.quantile(.95) - b.quantile(.05)) / max(1e-9, (a.quantile(.95) - a.quantile(.05))),
                   "median_shift": float(b.median() - a.median())})
pd.DataFrame(dr).round(4).to_csv(RES / "distribution_distances.csv", index=False)

# ------------------------------------------------------------- 3. Spearman correlation of inputs with outputs (B)
inp = list(model.BASE)
cor = pd.DataFrame({o: [stats.spearmanr(mc["B"][i], mc["B"][o])[0] for i in inp]
                    for o in ["energy_cost", "fossil_share", "cap_solar", "cap_onwind", "cap_battery", "cap_ccgt", "cap_ocgt"]}, index=inp)
cor.round(3).to_csv(RES / "spearman_B.csv")

# ------------------------------------------------------------- 4. Morris screening on B (computed by 07_morris.py)
mp = RES / "morris_B.csv"
if mp.exists():
    mo = pd.read_csv(mp)
    out["morris_top"] = {o: mo[mo.output == o].sort_values("mu_star", ascending=False).head(4)[["input", "mu_star"]].round(3).values.tolist()
                         for o in mo.output.unique()}

# ------------------------------------------------------------- 5. plans against scenarios: regret, EVPI, cross-characterisation
rp = RES / "regret_matrix.csv"
if rp.exists():
    rm = pd.read_csv(rp)
    scen = pd.read_csv(RES / "scenarios.csv", index_col=0)
    plans = pd.read_csv(RES / "plans.csv", index_col=0)
    C = rm.pivot(index="plan", columns="scenario", values="cost")
    ws = scen["ws_cost"]
    R = C.sub(ws, axis=1)                                # regret of each plan in each scenario, EUR
    sets = {m: [s for s in scen.index if s.startswith(m) and not s.startswith("B_")] for m in ["A", "B", "C"]}
    res5 = {}
    for m, cols in sets.items():
        Rm = R[cols]
        mean_plan = Rm.mean(axis=1).idxmin()
        minimax_plan = Rm.max(axis=1).idxmin()
        res5[m] = {"n_scen": len(cols), "ws_mean_bn": float(ws[cols].mean() / 1e9),
                   "best_mean_plan": mean_plan, "evpi_bn": float(Rm.loc[mean_plan].mean() / 1e9),
                   "evpi_pct": float(100 * Rm.loc[mean_plan].mean() / ws[cols].mean()),
                   "base_plan_regret_bn": float(Rm.loc["base"].mean() / 1e9),
                   "minimax_plan": minimax_plan, "minimax_max_regret_bn": float(Rm.loc[minimax_plan].max() / 1e9),
                   "mean_plan_max_regret_bn": float(Rm.loc[mean_plan].max() / 1e9),
                   "minimax_mean_regret_bn": float(Rm.loc[minimax_plan].mean() / 1e9)}
    out["regret"] = res5
    # a plan chosen under one characterisation, judged in worlds drawn from another
    cross = []
    for chosen in sets:
        p = R[sets[chosen]].mean(axis=1).idxmin()
        for world in sets:
            cross.append({"plan_chosen_under": chosen, "world": world, "plan": p,
                          "mean_regret_bn": float(R.loc[p, sets[world]].mean() / 1e9),
                          "mean_regret_pct": float(100 * R.loc[p, sets[world]].mean() / ws[sets[world]].mean()),
                          "p95_regret_bn": float(R.loc[p, sets[world]].quantile(.95) / 1e9)})
    pd.DataFrame(cross).round(4).to_csv(RES / "cross_characterisation_regret.csv", index=False)
    # partial EVPI per input in world B: tercile split, best plan inside each tercile against best overall
    cols = sets["B"]
    Rb, Cb = R[cols], C[cols]
    overall = Cb.mean(axis=1).min()
    evppi = []
    for i in inp:
        v = scen.loc[cols, i].astype(float)
        grp = pd.qcut(v, 3, labels=False, duplicates="drop")
        cond = np.mean([Cb[grp.index[grp == g]].mean(axis=1).min() * (grp == g).mean() for g in sorted(grp.unique())]) * len(sorted(grp.unique()))
        # the line above weights terciles by their share; rewrite explicitly
        tot = 0.0
        for g in sorted(grp.unique()):
            idx = grp.index[grp == g]
            tot += Cb[idx].mean(axis=1).min() * len(idx) / len(cols)
        evppi.append({"input": i, "evppi_bn": float((overall - tot) / 1e9), "evppi_pct_of_ws": float(100 * (overall - tot) / ws[cols].mean())})
    pd.DataFrame(evppi).sort_values("evppi_bn", ascending=False).round(4).to_csv(RES / "evppi_B_terciles.csv", index=False)
    pd.DataFrame(R.mean(axis=1)).to_csv(RES / "plan_mean_regret.csv")

(RES / "analysis.json").write_text(json.dumps(out, indent=1, default=float))
print(dist.round(2).T.to_string())
print(pd.DataFrame(drows).round(2).to_string())
print(json.dumps(out, indent=1, default=float)[:3000])

# ------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
cols_m = {"A": "#264653", "B": "#e76f51", "C": "#2a9d8f"}
for a, (g, ttl) in zip(ax, [("cap_solar", "solar (GW)"), ("cap_onwind", "onshore wind (GW)"), ("cap_battery", "battery power (GW)"),
                             ("cap_ccgt", "CCGT (GW)")]):
    for m in ["A", "B", "C"]:
        v = mc[m][g] / 1e3
        a.hist(v, bins=25, histtype="step", lw=1.6, color=cols_m[m], density=True, label=NAMES[m])
    a.set_title(ttl); a.set_yticks([])
ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "capacity_distributions.png", dpi=140)
