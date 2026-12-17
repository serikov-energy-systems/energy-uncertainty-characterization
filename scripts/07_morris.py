"""Morris elementary-effects screening of the host model on the B distributions (inputs treated as independent).

Each input varies between the 2nd and 98th percentile of its B marginal. mu_star is the mean absolute elementary effect.
"""
from __future__ import annotations
import json, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from SALib.sample import morris as msample
from SALib.analyze import morris as manalyze
from uqchar import characterise, model

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUTPUTS = ["energy_cost", "fossil_share", "cap_solar", "cap_onwind", "cap_battery", "cap_ccgt"]


def run(p):
    warnings.filterwarnings("ignore")
    try:
        r = model.solve(p, step=6)
        return [r[o] for o in OUTPUTS]
    except Exception:
        return [np.nan] * len(OUTPUTS)


def main(r: int = 16) -> None:
    ch = json.loads((RES / "characterisation.json").read_text())
    m, _ = characterise.marginals("B", model.BASE, ch)
    names = list(m)
    problem = {"num_vars": len(names), "names": names, "bounds": [[0.02, 0.98]] * len(names)}
    x = msample.sample(problem, N=r, num_levels=4, seed=7)
    phys = np.column_stack([m[k].ppf(x[:, j]) for j, k in enumerate(names)])
    with Pool(6) as pool:
        y = np.array(pool.map(run, [dict(zip(names, row)) for row in phys], chunksize=4))
    rows = []
    for j, o in enumerate(OUTPUTS):
        ok = ~np.isnan(y[:, j])
        if not ok.all():
            continue
        s = manalyze.analyze(problem, x, y[:, j], num_levels=4, seed=7)
        for i, n in enumerate(names):
            rows.append({"output": o, "input": n, "mu_star": s["mu_star"][i], "mu_star_conf": s["mu_star_conf"][i], "sigma": s["sigma"][i]})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "morris_B.csv", index=False)
    print(len(x), "runs; failures:", int(np.isnan(y).any(axis=1).sum()))


if __name__ == "__main__":
    main()
