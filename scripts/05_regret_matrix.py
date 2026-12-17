"""Cost of fixed capacity plans under sampled scenarios (dispatch-only problems) for the decision analysis.

Plans: the plan optimal at the base inputs, plus 12 plans taken from each characterisation (optimal plans of scenarios spread
over the range of the system cost per MWh). Scenarios: 60 further draws from each of A, B and C. Result: results/regret_matrix.csv
with the cost of every plan in every scenario. The optimal cost of each scenario (wait-and-see) is in the mc_*.csv files.
"""
from __future__ import annotations
import sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from uqchar import model

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SETS = ["A", "B", "C"]
K, S = 12, 60
INPUTS = list(model.BASE)


def run(args):
    warnings.filterwarnings("ignore")
    plan_id, scen_id, p, caps = args
    try:
        return plan_id, scen_id, model.solve(p, step=6, caps=caps)["cost"]
    except Exception:
        return plan_id, scen_id, float("nan")


def main() -> None:
    rng = np.random.default_rng(5)
    mc = {m: pd.read_csv(RES / f"mc_{m}.csv") for m in SETS}
    plans, scens = {}, {}
    base = model.solve(model.BASE, 6)
    plans["base"] = {g: base[f"cap_{g}"] for g in model.CAP_NAMES}
    for m, df in mc.items():
        d = df.dropna(subset=["cost"]).reset_index(drop=True)
        order = d["energy_cost"].argsort().values
        pick = order[np.linspace(0, len(d) - 1, K).round().astype(int)]
        for i in pick:
            plans[f"{m}{i}"] = {g: float(d.loc[i, f"cap_{g}"]) for g in model.CAP_NAMES}
        rest = np.setdiff1d(np.arange(len(d)), pick)
        for i in rng.choice(rest, S, replace=False):
            scens[f"{m}{i}"] = {k: float(d.loc[i, k]) for k in INPUTS} | {"ws_cost": float(d.loc[i, "cost"])}
    pd.DataFrame(plans).T.to_csv(RES / "plans.csv")
    pd.DataFrame(scens).T.to_csv(RES / "scenarios.csv")
    jobs = [(pid, sid, {k: sp[k] for k in INPUTS}, caps) for sid, sp in scens.items() for pid, caps in plans.items()]
    t = time.time()
    with Pool(6) as pool:
        res = pool.map(run, jobs, chunksize=12)
    df = pd.DataFrame(res, columns=["plan", "scenario", "cost"])
    df.to_csv(RES / "regret_matrix.csv", index=False)
    print(len(jobs), "dispatch runs", round(time.time() - t), "s, failed", int(df.cost.isna().sum()))


if __name__ == "__main__":
    main()
