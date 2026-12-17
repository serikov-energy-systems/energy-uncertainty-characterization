"""Download the open inputs (EIA retrospective, PyPSA technology-data vintages) into data/raw."""
from __future__ import annotations
import json, sys, urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
TAGS = ["v0.3.0", "v0.4.0", "v0.5.0", "v0.6.0", "v0.7.0", "v0.8.0", "v0.9.0", "v0.10.0", "v0.11.0",
        "v0.12.0", "v0.13.0", "v0.14.0", "v0.15.0", "v0.16.0"]


def get(url: str, out: Path) -> None:
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "uqchar-research"})
    out.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    print("downloaded", out.name, out.stat().st_size, "bytes")


def main() -> None:
    get("https://www.eia.gov/outlooks/aeo/retrospective/excel/retrospective_charts.xlsx", RAW / "eia_aeo_retrospective.xlsx")
    for t in TAGS:
        get(f"https://raw.githubusercontent.com/PyPSA/technology-data/{t}/outputs/costs_2030.csv", RAW / "techdata" / f"{t}.csv")
    dates = {}
    for t in TAGS:
        req = urllib.request.Request(f"https://api.github.com/repos/PyPSA/technology-data/git/ref/tags/{t}",
                                     headers={"User-Agent": "uqchar-research"})
        ref = json.load(urllib.request.urlopen(req, timeout=60))["object"]
        req = urllib.request.Request(ref["url"], headers={"User-Agent": "uqchar-research"})
        obj = json.load(urllib.request.urlopen(req, timeout=60))
        if "tagger" in obj:           # annotated tag
            req = urllib.request.Request(obj["object"]["url"], headers={"User-Agent": "uqchar-research"})
            obj = json.load(urllib.request.urlopen(req, timeout=60))
            dates[t] = obj["committer"]["date"]
        else:
            dates[t] = obj["committer"]["date"]
    (RAW / "techdata_tag_dates.json").write_text(json.dumps(dates, indent=1))
    print(dates)


if __name__ == "__main__":
    sys.exit(main())
