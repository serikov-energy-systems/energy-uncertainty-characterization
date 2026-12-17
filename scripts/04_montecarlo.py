"""Monte Carlo of the host model under each characterisation (A expert, B data, B_indep, B_bias, C data + HMM gas)."""
from __future__ import annotations
import json, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
from uqchar import characterise, model

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
METHODS = ["A", "B", "B_indep", "B_bias", "C"]


def run_one(p: dict) -> dict:
    warnings.filterwarnings("ignore")
    try:
        return model.solve(p, step=6)
    except Exception as e:           # keep going, record the failure
        return {"cost": float("nan"), "error": str(e)}


def main() -> None:
    ch = json.loads((RES / "characterisation.json").read_text())
    gas = pd.read_csv(RES / "gas_hmm_samples.csv")["gas_price"].values
    with Pool(6) as pool:
        for meth in METHODS:
            f = RES / f"mc_{meth}.csv"
            if f.exists():
                continue
            x = characterise.draw(meth, model.BASE, ch, N, seed=123, gas_samples=gas)
            t = time.time()
            rows = pool.map(run_one, [dict(r) for r in x.to_dict("records")], chunksize=4)
            df = pd.concat([x, pd.DataFrame(rows)], axis=1)
            df.to_csv(f, index=False)
            print(meth, N, "runs", round(time.time() - t), "s, failed:", int(df["cost"].isna().sum()), flush=True)


if __name__ == "__main__":
    main()
