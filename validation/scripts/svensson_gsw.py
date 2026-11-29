# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Transcribe the Federal Reserve's Svensson Treasury curve into
validation/reference/svensson_gsw_feds200628.csv.

    uv run validation/scripts/svensson_gsw.py [--until 2026-11-20] [--input feds200628.csv]

The dataset is Gurkaynak, Sack and Wright (2007), "The U.S. Treasury yield
curve: 1961 to the present", updated daily by the Federal Reserve Board at
https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv. Its
columns BETA0 to BETA3, TAU1 and TAU2 are the Nelson-Siegel-Svensson
parameters of each day's curve (in percent and years) and SVENY01 to SVENY30
the continuously compounded zero-coupon yields they give at 1 to 30 years,
rounded as published.

The file keeps, from 1990 on, the first day of each year on which every
parameter and the 30-year yield are published (holidays carry NA), and the
last such day up to `--until`, so a rerun on a later download reproduces it
unless the Board revises past days. www.federalreserve.gov is refused from
cloud sessions; the 2026-11-29 file was read in a browser on the user's
computer and checked against this script's selection by its SHA-256
(`--input` reads a downloaded copy instead of fetching).
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
OUT = Path(__file__).resolve().parents[1] / "reference" / "svensson_gsw_feds200628.csv"
HEADER = (
    "# Federal Reserve, The U.S. Treasury Yield Curve: 1961 to the Present "
    "(Gurkaynak, Sack and Wright 2007), feds200628.csv as published on {published}; "
    "the first full day of each year from 1990 and the last day; parameters and "
    "continuously compounded zero yields in percent"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", default="2026-11-20")
    parser.add_argument("--published", default="2026-11-29")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.input:
        text = args.input.read_text()
    else:
        request = urllib.request.Request(
            URL, headers={"User-Agent": "prospicio-validation"}
        )
        text = urllib.request.urlopen(request).read().decode()
    lines = [line.strip() for line in io.StringIO(text) if line.strip()]
    start = next(i for i, line in enumerate(lines) if line.startswith("Date,"))
    header = lines[start].split(",")
    want = ["Date", "BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
    want += [f"SVENY{m:02d}" for m in range(1, 31)]
    index = [header.index(w) for w in want]
    rows = [line.split(",") for line in lines[start + 1 :]]
    rows = [
        r
        for r in rows
        if r[header.index("BETA0")] != "NA"
        and r[header.index("SVENY30")] != "NA"
        and r[0] <= args.until
    ]
    years: set[str] = set()
    kept = []
    for r in rows:
        year = r[0][:4]
        if int(year) >= 1990 and year not in years:
            years.add(year)
            kept.append(r)
    if kept[-1][0] != rows[-1][0]:
        kept.append(rows[-1])
    body = [",".join(want)] + [",".join(r[i] for i in index) for r in kept]
    OUT.write_text(
        HEADER.format(published=args.published) + "\n" + "\n".join(body) + "\n"
    )


if __name__ == "__main__":
    main()
