#!/usr/bin/env python3
"""
fetch_metar_backfill.py
========================
Backfills the ground-truth METAR label into data/comparison_log.csv.

log_comparison.py logs the Open-Meteo forecast + the CNN's prediction the
moment they're knowable, but the real METAR observation for that hour
publishes with a ~20-50 min delay via IEM. Run this AFTER enough time has
passed for METAR to be available -- it pulls observations for the logged
date range from IEM's ASOS request service and merges the nearest-in-time
label into the log, the same way get_images.py's merge() matches images
to labels.

Safe to re-run: it re-fetches the full covered range and re-merges every
row each time, so rows that had no METAR yet (published later) get filled
in on a later run.

USAGE
-----
  python fetch_metar_backfill.py
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from get_images import load_metar, nearest, MAX_MATCH_GAP_MIN

STATION = "LOWW"
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
METAR_CACHE = Path("src/tabels/LOWW_live.csv")
LOG_PATH = Path("data/comparison_log.csv")


def fetch_metar_range(start_utc, end_utc, station=STATION):
    params = {
        "data": "all",
        "tz": "Etc/UTC",
        "format": "comma",
        "latlon": "no",
        "missing": "null",
        "trace": "null",
        "direct": "no",
        "station": station,
        "year1": start_utc.year, "month1": start_utc.month, "day1": start_utc.day,
        "year2": end_utc.year, "month2": end_utc.month, "day2": end_utc.day,
    }
    r = requests.get(IEM_URL, params=params, timeout=60)
    r.raise_for_status()
    return r.text


def main():
    if not LOG_PATH.exists():
        sys.exit(f"{LOG_PATH} not found -- run log_comparison.py first.")

    rows = list(csv.DictReader(LOG_PATH.open()))
    if not rows:
        sys.exit(f"{LOG_PATH} is empty.")

    timestamps = [datetime.fromisoformat(r["timestamp_utc"]) for r in rows]
    start = min(timestamps) - timedelta(days=1)
    end = max(timestamps) + timedelta(days=1)

    print(f"Fetching {STATION} METAR {start.date()} .. {end.date()} from IEM...")
    csv_text = fetch_metar_range(start, end)
    METAR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    METAR_CACHE.write_text(csv_text)
    print(f"Saved -> {METAR_CACHE}")

    obs_times, obs_labels = load_metar(METAR_CACHE, timezone.utc)
    print(f"Loaded {len(obs_times)} labelled METAR observations")

    matched = 0
    for row in rows:
        t = datetime.fromisoformat(row["timestamp_utc"])
        label, gap = nearest(obs_times, obs_labels, t)
        if label is not None and gap is not None and gap <= MAX_MATCH_GAP_MIN:
            row["metar_label"] = label
            row["metar_gap_min"] = f"{gap:.0f}"
            matched += 1
        else:
            row["metar_label"] = ""
            row["metar_gap_min"] = ""

    fieldnames = list(rows[0].keys())
    with LOG_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Matched {matched}/{len(rows)} rows within {MAX_MATCH_GAP_MIN} min -> {LOG_PATH}")


if __name__ == "__main__":
    main()
