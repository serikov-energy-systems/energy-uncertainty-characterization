"""Turn raw downloads into small processed tables under data/processed.

Outputs
  eia_errors.csv      series, vintage, target_year, horizon, projected, actual, log_ratio (log actual/projected)
  capex_vintages.csv  tech, tag, release_date, value (investment, 2030 column of each release, as published)
  ttf_weekly.csv      weekly mean of the front-month TTF close (EUR/MWh)
  de_da_weekly.csv    weekly mean German day-ahead price 2023-2025 (EUR/MWh), copied from the power-market study
  host_2018.csv       hourly DE onshore, offshore, PV capacity factors and load (MW), 2018
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
SIBLINGS = Path.home()          # sibling repositories on the author's machine (see README, "Data")

EIA_SHEETS = {"NG price": "US natural gas price (wellhead-type, 2022$/MMBtu as published)",
              "Coal price": "US coal price", "Electricity price": "US retail electricity price",
              "Electricity sales": "US electricity sales", "Energy consumption": "US primary energy consumption",
              "Solar generation": "US solar generation", "Wind generation": "US wind generation"}


def eia_errors() -> pd.DataFrame:
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import openpyxl
        wb = openpyxl.load_workbook(RAW / "eia_aeo_retrospective.xlsx", data_only=True)
    for sheet in EIA_SHEETS:
        ws = wb[sheet]
        data = list(ws.iter_rows(values_only=True))
        header = data[1]
        vint = {j: int(h) for j, h in enumerate(header) if j >= 2 and isinstance(h, (int, float))}
        for r in data[2:]:
            if not isinstance(r[0], (int, float)) or r[1] is None:
                continue
            year, actual = int(r[0]), float(r[1])
            for j, v in vint.items():
                p = r[j]
                if p is None or not isinstance(p, (int, float)) or p <= 0 or actual <= 0:
                    continue
                h = year - v
                if h < 1:
                    continue
                rows.append((sheet, v, year, h, float(p), actual, float(np.log(actual / p))))
    df = pd.DataFrame(rows, columns=["series", "vintage", "target_year", "horizon", "projected", "actual", "log_ratio"])
    df.to_csv(OUT / "eia_errors.csv", index=False)
    return df


def capex() -> pd.DataFrame:
    dates = json.loads((RAW / "techdata_tag_dates.json").read_text())
    want = {"solar": ("solar", "solar-utility"), "onwind": ("onwind",), "offwind": ("offwind",),
            "battery storage": ("battery storage",), "OCGT": ("OCGT",), "CCGT": ("CCGT",),
            "electrolysis": ("electrolysis",)}
    rows = []
    for tag, date in dates.items():
        c = pd.read_csv(RAW / "techdata" / f"{tag}.csv")
        c = c[c.parameter == "investment"]
        for name, alts in want.items():
            for a in alts:
                s = c[c.technology == a]
                if len(s):
                    rows.append((name, tag, date[:10], float(s.value.iloc[0]), str(s.unit.iloc[0])))
                    break
    df = pd.DataFrame(rows, columns=["tech", "tag", "release_date", "value", "unit"])
    df.to_csv(OUT / "capex_vintages.csv", index=False)
    return df


def prices() -> None:
    d = json.load(open(SIBLINGS / "eu-gas-storage-valuation/data/raw/ttf_front_month.json"))["chart"]["result"][0]
    s = pd.Series(d["indicators"]["quote"][0]["close"], index=pd.to_datetime(d["timestamp"], unit="s")).dropna()
    s.resample("W").mean().dropna().rename("ttf").to_csv(OUT / "ttf_weekly.csv")
    import duckdb
    c = duckdb.connect(str(SIBLINGS / "de-power-market-ppa/data/market.duckdb"), read_only=True)
    h = c.sql("select ts_utc, price from hourly").df()
    h["ts_utc"] = pd.to_datetime(h["ts_utc"], utc=True)
    h.set_index("ts_utc")["price"].resample("W").mean().dropna().rename("da_price").to_csv(OUT / "de_da_weekly.csv")


def host() -> None:
    r = SIBLINGS / "eu-weather-years-pypsa/data/raw"
    n = pd.read_csv(r / "ninja_pv_wind_profiles_singleindex.csv", parse_dates=["time"],
                    usecols=["time", "DE_pv_national_current", "DE_wind_onshore_current", "DE_wind_offshore_current"])
    n = n[(n.time >= "2018-01-01") & (n.time < "2019-01-01")].set_index("time")
    n.columns = ["solar", "onwind", "offwind"]
    ld = pd.read_csv(r / "time_series_60min_singleindex.csv", parse_dates=["utc_timestamp"],
                     usecols=["utc_timestamp", "DE_load_actual_entsoe_transparency"]).set_index("utc_timestamp")
    ld = ld.loc["2018-01-01":"2018-12-31 23:00", "DE_load_actual_entsoe_transparency"].rename("load_mw")
    ld.index = n.index[: len(ld)] if len(ld) == len(n) else ld.index
    df = n.join(ld.rename("load_mw"), how="left")
    df["load_mw"] = df["load_mw"].interpolate()
    assert len(df) == 8760 and df.isna().sum().sum() == 0, (len(df), df.isna().sum())
    df.to_csv(OUT / "host_2018.csv")


if __name__ == "__main__":
    e = eia_errors(); c = capex(); prices(); host()
    print("eia rows", len(e), e.series.nunique(), "series; capex rows", len(c))
