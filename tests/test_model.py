import json
from pathlib import Path
import numpy as np
from uqchar import model, characterise

RES = Path(__file__).resolve().parents[1] / "results"


def test_fixed_capacity_dispatch_reproduces_optimum():
    r = model.solve(model.BASE, step=12)
    caps = {g: r[f"cap_{g}"] for g in model.CAP_NAMES}
    r2 = model.solve(model.BASE, step=12, caps=caps)
    assert abs(r2["cost"] - r["cost"]) / r["cost"] < 1e-4
    assert r["shed"] == 0 and r["demand"] > 4e8


def test_higher_gas_price_lowers_fossil_share():
    lo = model.solve(dict(model.BASE, gas_price=20.0), step=12)
    hi = model.solve(dict(model.BASE, gas_price=90.0), step=12)
    assert hi["fossil_share"] < lo["fossil_share"]
    assert hi["cost"] > lo["cost"]


def test_methods_build_distributions_with_expected_properties():
    ch = json.loads((RES / "characterisation.json").read_text())
    gas = np.exp(np.random.default_rng(0).normal(3.5, 0.6, 5000))
    a = characterise.draw("A", model.BASE, ch, 400, seed=1)
    b = characterise.draw("B", model.BASE, ch, 400, seed=1)
    c = characterise.draw("C", model.BASE, ch, 400, seed=1, gas_samples=gas)
    assert set(a.columns) == set(model.BASE) == set(b.columns)
    assert a.gas_price.min() >= 17.4 and a.gas_price.max() <= 52.6           # expert range 50-150% of 35
    assert b.gas_price.max() <= characterise.GAS_CAP
    assert np.corrcoef(b.capex_solar, b.capex_onwind)[0, 1] > 0.8              # correlated cost revisions
    assert abs(np.corrcoef(a.capex_solar, a.capex_onwind)[0, 1]) < 0.15        # independent under method A
    assert c.gas_price.median() > 0
