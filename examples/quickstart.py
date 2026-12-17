"""Characterise one input from data, sample it together with others and run the host model.

Run from the repository root after `pip install -e .` and the data scripts 01-03:   python examples/quickstart.py
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from uqchar import bayes, forecast_error as fe, characterise, model

root = Path(__file__).resolve().parents[1]

# 1. characterise the gas price from forecast errors of US projections (EIA retrospective)
eia = pd.read_csv(root / "data/processed/eia_errors.csv")
d = eia[eia.series == "NG price"]
post = bayes.NIG.weak_prior().update(d.log_ratio.values, d.horizon.values)
lo, hi = post.predictive_interval(9, 0.9, with_drift=False)
print(f"90% interval of the gas price error at 9 years: x{np.exp(lo):.2f} to x{np.exp(hi):.2f}")
print(fe.compare_families(fe.standardise(d.log_ratio.values, d.horizon.values))[["family", "bic", "ks_p"]])

# 2. sample all inputs under method B (data-based, correlated capital costs) and run the model on the first three of 20 draws
ch = json.loads((root / "results/characterisation.json").read_text())
x = characterise.draw("B", model.BASE, ch, n=20, seed=0)
for _, row in x.head(3).iterrows():
    r = model.solve(row.to_dict(), step=6)
    print(f"gas {row.gas_price:5.1f} EUR/MWh -> system cost {r['energy_cost']:.1f} EUR/MWh, "
          f"solar {r['cap_solar']/1e3:.0f} GW, onshore {r['cap_onwind']/1e3:.0f} GW, CCGT {r['cap_ccgt']/1e3:.0f} GW")
