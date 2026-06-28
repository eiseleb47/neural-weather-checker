#!/usr/bin/env python3
"""
get_images.py
=============
Scrapes sky images from the foto-webcam.eu Vienna ("wien") camera archive and
merges them with a METAR CSV (downloaded from IEM) into a labelled dataset:
data/labels.csv  (columns: image_path, utc_time, label).

Handles BOTH METAR CSV formats:
  * parsed columns  -> uses skyc1..skyc4 and/or wxcodes
  * raw string only -> parses the 'metar' text column directly

Re-running the scrape RESUMES: images already on disk are kept and skipped,
so you can stop and continue later without re-downloading.

USAGE
-----
  pip install requests astral
  python get_images.py --probe                       # verify URL pattern
  python get_images.py --metar LOWW.csv              # scrape + merge
  python get_images.py --merge-only --metar LOWW.csv # merge existing images
"""

from __future__ import annotations

import argparse
import bisect
import csv
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
CAM = "wien"
LAT, LON = 48.21, 16.37
LOCAL_TZ = ZoneInfo("Europe/Vienna")

START = datetime(2025, 6, 21)             # inclusive  (match your CSV range)
END = datetime(2026, 6, 21)              # inclusive

FRAME_MINUTES = [0]
IMG_VARIANT = "hd"
ARCHIVE_URL = ("https://www.foto-webcam.eu/webcam/{cam}/"
               "{y:04d}/{m:02d}/{d:02d}/{hh:02d}{mm:02d}_{var}.jpg")

DAYLIGHT_BUFFER_MIN = 30
FALLBACK_DAY_HOURS = (7, 18)
MAX_MATCH_GAP_MIN = 30

REQUEST_PAUSE_S = 0.5
USER_AGENT = "weather-cnn-experiment/0.1 (personal research)"
MIN_IMAGE_BYTES = 3000                     # smaller => treat as dead/outage frame

OUT_DIR = Path("data")
IMG_DIR = OUT_DIR / "images"
MANIFEST = OUT_DIR / "images_manifest.csv"
LABELS = OUT_DIR / "labels.csv"

# --------------------------------------------------------------------------
# METAR -> class mapping
# --------------------------------------------------------------------------
_COVER_RANK = {"CLR": 0, "SKC": 0, "NSC": 0, "NCD": 0, "CAVOK": 0,
               "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 5}
_RANK_TO_CLASS = {0: "clear", 1: "clear", 2: "partly_cloudy",
                  3: "cloudy", 4: "overcast", 5: "fog"}


def _classify(cover_rank, wx):
    wx = (wx or "").upper()
    if "TS" in wx:
        return "thunderstorm"
    if "SN" in wx or "SG" in wx:
        return "snow"
    if "RA" in wx or "DZ" in wx:
        return "rain"
    if "FG" in wx:
        return "fog"
    return _RANK_TO_CLASS.get(cover_rank)


def metar_to_label(skyc_values, wxcodes):
    """For PARSED IEM columns (skyc1..4 + wxcodes)."""
    ranks = [_COVER_RANK[v.strip().upper()] for v in skyc_values
             if v and v.strip().upper() in _COVER_RANK]
    if not ranks:
        return None
    return _classify(max(ranks), wxcodes)


# Parser for RAW metar strings (when only the 'metar' column was exported).
_CLOUD_RE = re.compile(r'^(FEW|SCT|BKN|OVC|VV)(\d{3}|///)(CB|TCU)?$')
_CLEAR_TOKENS = {"CAVOK", "SKC", "CLR", "NSC", "NCD"}
_WX_RE = re.compile(r'^(VC|[-+])?(MI|PR|BC|DR|BL|SH|TS|FZ)?'
                    r'(DZ|RA|SN|SG|IC|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PY|PO|SQ|FC|SS|DS)+$')
_TREND_RE = re.compile(r'\b(TEMPO|BECMG|NOSIG|RMK)\b')
_RAW_RANK = {"FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 5}


def metar_string_to_label(raw):
    """For RAW metar text. Only the MAIN body is read -- TEMPO/BECMG/RMK
    forecast trends and 'RE..' recent-weather groups are ignored."""
    if not raw:
        return None
    m = _TREND_RE.search(raw)
    body = raw[:m.start()] if m else raw
    cover, have_cloud, wx = 0, False, []
    for tok in body.split():
        if tok in _CLEAR_TOKENS:
            have_cloud = True
            continue
        cm = _CLOUD_RE.match(tok)
        if cm:
            have_cloud = True
            cover = max(cover, _RAW_RANK[cm.group(1)])
            continue
        if tok.startswith("RE"):          # recent weather, not current
            continue
        if _WX_RE.match(tok):
            wx.append(tok)
    if not have_cloud and not wx:
        return None
    return _classify(cover, " ".join(wx))


# --------------------------------------------------------------------------
# Daylight bounds (UTC)
# --------------------------------------------------------------------------
def daylight_bounds_utc(day):
    try:
        from astral import LocationInfo
        from astral.sun import sun
        loc = LocationInfo("Vienna", "Austria", "Europe/Vienna", LAT, LON)
        s = sun(loc.observer, date=day, tzinfo=timezone.utc)
        return s["sunrise"], s["sunset"]
    except Exception:
        base = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
        return (base.replace(hour=FALLBACK_DAY_HOURS[0]),
                base.replace(hour=FALLBACK_DAY_HOURS[1]))


# --------------------------------------------------------------------------
# Scraping (resumable)
# --------------------------------------------------------------------------
def build_url(local_dt):
    return ARCHIVE_URL.format(cam=CAM, y=local_dt.year, m=local_dt.month,
                              d=local_dt.day, hh=local_dt.hour,
                              mm=local_dt.minute, var=IMG_VARIANT)


def probe():
    sample = (datetime.now(LOCAL_TZ) - timedelta(days=2)).replace(
        hour=12, minute=FRAME_MINUTES[0], second=0, microsecond=0)
    url = build_url(sample)
    print("Probing:", url)
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        ct = r.headers.get("content-type", "")
        print(f"  HTTP {r.status_code} | {ct} | {len(r.content)} bytes")
        if r.status_code == 200 and "image" in ct:
            print("  OK -- pattern looks correct.")
        else:
            print("  Not an image. Fix IMG_VARIANT, the minute, or the tz assumption (open the URL in a browser).")
    except requests.RequestException as e:
        print("  request failed:", e)


def scrape():
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    rows, saved, skipped, tried = [], 0, 0, 0
    day = START
    while day <= END:
        d_saved = d_skipped = 0
        sr, ss = daylight_bounds_utc(day)
        sr += timedelta(minutes=DAYLIGHT_BUFFER_MIN)
        ss -= timedelta(minutes=DAYLIGHT_BUFFER_MIN)
        for hh in range(0, 24):
            for mm in FRAME_MINUTES:
                local_dt = datetime(day.year, day.month, day.day, hh, mm,
                                    tzinfo=LOCAL_TZ)
                utc_dt = local_dt.astimezone(timezone.utc)
                if not (sr <= utc_dt <= ss):
                    continue
                sub = IMG_DIR / f"{local_dt:%Y-%m-%d}"
                path = sub / f"{local_dt:%H%M}.jpg"

                # RESUME: already downloaded -> keep, record, don't re-fetch
                if path.exists() and path.stat().st_size >= MIN_IMAGE_BYTES:
                    rows.append((str(path), local_dt.isoformat(), utc_dt.isoformat()))
                    skipped += 1
                    d_skipped += 1
                    continue

                tried += 1
                try:
                    r = session.get(build_url(local_dt), timeout=30)
                except requests.RequestException:
                    continue
                if (r.status_code != 200
                        or "image" not in r.headers.get("content-type", "")
                        or len(r.content) < MIN_IMAGE_BYTES):
                    continue
                sub.mkdir(exist_ok=True)
                path.write_bytes(r.content)
                rows.append((str(path), local_dt.isoformat(), utc_dt.isoformat()))
                saved += 1
                d_saved += 1
                time.sleep(REQUEST_PAUSE_S)
        print(f"{day.date()}: +{d_saved} new, {d_skipped} already present "
              f"(totals: {saved} new / {skipped} skipped)")
        day += timedelta(days=1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "local_time", "utc_time"])
        w.writerows(rows)
    print(f"\nManifest has {len(rows)} images "
          f"({saved} downloaded this run, {skipped} already present) -> {MANIFEST}")
    return len(rows)


# --------------------------------------------------------------------------
# Merge images <-> METAR by nearest timestamp
# --------------------------------------------------------------------------
def _parse_valid(s, tz):
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=tz).astimezone(timezone.utc)
        except ValueError:
            continue
    return None


def load_metar(path, tz):
    lines = [ln for ln in Path(path).read_text().splitlines()
             if ln and not ln.startswith("#")]
    reader = csv.DictReader(lines)
    cols = reader.fieldnames or []
    if "valid" not in cols:
        sys.exit(f"'valid' column not found in {path}. Columns: {cols}")
    sky_cols = [c for c in cols if c.startswith("skyc")]
    has_parsed = bool(sky_cols) or "wxcodes" in cols
    has_raw = "metar" in cols
    if not (has_parsed or has_raw):
        sys.exit("CSV has neither skyc*/wxcodes columns nor a 'metar' column.")
    print("Label source:", "parsed columns" if has_parsed else "raw 'metar' text")

    times, labels = [], []
    for row in reader:
        dt = _parse_valid(row.get("valid", ""), tz)
        if dt is None:
            continue
        if has_parsed:
            label = metar_to_label([row.get(c) for c in sky_cols], row.get("wxcodes"))
        else:
            label = metar_string_to_label(row.get("metar"))
        if label is None:
            continue
        times.append(dt)
        labels.append(label)
    order = sorted(range(len(times)), key=lambda i: times[i])
    return [times[i] for i in order], [labels[i] for i in order]


def nearest(obs_times, obs_labels, t):
    if not obs_times:
        return None, None
    i = bisect.bisect_left(obs_times, t)
    best, gap = None, None
    for j in (i - 1, i):
        if 0 <= j < len(obs_times):
            g = abs((obs_times[j] - t).total_seconds()) / 60.0
            if gap is None or g < gap:
                best, gap = obs_labels[j], g
    return best, gap


def merge(metar_path, metar_tz):
    if not MANIFEST.exists():
        sys.exit(f"{MANIFEST} not found -- run the scrape first.")
    obs_times, obs_labels = load_metar(metar_path, ZoneInfo(metar_tz))
    print(f"Loaded {len(obs_times)} labelled observations")

    matched, dropped = 0, 0
    with MANIFEST.open() as f_in, LABELS.open("w", newline="") as f_out:
        w = csv.writer(f_out)
        w.writerow(["image_path", "utc_time", "label", "gap_min"])
        for row in csv.DictReader(f_in):
            t = datetime.fromisoformat(row["utc_time"])
            label, gap = nearest(obs_times, obs_labels, t)
            if label is None or gap is None or gap > MAX_MATCH_GAP_MIN:
                dropped += 1
                continue
            w.writerow([row["image_path"], row["utc_time"], label, f"{gap:.0f}"])
            matched += 1
    from collections import Counter
    counts = Counter(row["label"] for row in csv.DictReader(LABELS.open()))
    print(f"Matched {matched} images, dropped {dropped} (no obs within "
          f"{MAX_MATCH_GAP_MIN} min)")
    print("Class counts:", dict(counts))
    print(f"Wrote -> {LABELS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--metar", help="path to your IEM METAR CSV (enables merge)")
    ap.add_argument("--metar-tz", default="UTC",
                    help="timezone of the METAR 'valid' column (default UTC)")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    if args.probe:
        probe()
        return
    if not args.merge_only:
        scrape()
    if args.metar:
        merge(args.metar, args.metar_tz)
    elif args.merge_only:
        sys.exit("--merge-only requires --metar")


if __name__ == "__main__":
    main()
