#!/usr/bin/env python3
"""
log_comparison.py
==================
Meant to be run hourly (via cron) during Vienna daylight hours. Each run:

  1. Skips silently if it's outside daylight (mirrors get_images.py's window).
  2. Fetches the newest foto-webcam.eu 'wien' frame -- same source/variant/
     resolution the CNN was trained on (see windy_webcam_fetcher.ipynb).
  3. Classifies it with BOTH trained models: the from-scratch CNN
     (best_weather_cnn.keras) and the transfer-learning model
     (best_weather_transfer.keras, EfficientNetV2-B0). The transfer model
     is optional -- if its file is absent, that column is logged blank.
  4. Queries the Open-Meteo forecast API (free, no key, no shuffling --
     unlike Windy's Point Forecast API on the free tier, which randomly
     perturbs every response) for the same lat/lon across several NWP
     models in a single request, and maps each to the same 8-class
     vocabulary via nwp_labeling.nwp_to_label.
  5. Appends one row to data/comparison_log.csv.

Ground truth (METAR) is filled in later, separately, by
fetch_metar_backfill.py -- forecast APIs have no historical-forecast
endpoint, so this script only captures what's knowable *now*.

USAGE
-----
  python log_comparison.py
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import csv

import numpy as np
import requests

from get_images import daylight_bounds_utc, DAYLIGHT_BUFFER_MIN
from nwp_labeling import CLASSES, nwp_to_label

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
LAT, LON = 48.21, 16.37
LOCAL_TZ = ZoneInfo("Europe/Vienna")

# foto-webcam.eu fetch (mirrors get_images.py / windy_webcam_fetcher.ipynb).
FW_CAM, FW_VARIANT = "wien", "hd"
FW_URL = ("https://www.foto-webcam.eu/webcam/{cam}/"
          "{y:04d}/{m:02d}/{d:02d}/{hh:02d}{mm:02d}_{var}.jpg")
FW_HEADERS = {"User-Agent": "weather-cnn-experiment/0.1 (personal research)"}
FW_MIN_BYTES = 3000
FW_MAX_LOOKBACK_MIN = 180

FETCHED_DIR = Path("data/fetched")

# CNNs. Two models classify the same frame: the from-scratch CNN and the
# transfer-learning model (EfficientNetV2-B0, see weather_modeling_transfer.ipynb).
MODEL_PATH = "best_weather_cnn.keras"
TRANSFER_MODEL_PATH = "best_weather_transfer.keras"
IMG_H, IMG_W = 135, 240

# Open-Meteo forecast API -- free, no API key, no per-request shuffling.
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_MODELS = {
    "icon_eu": "dwd_icon_eu",
    "icon_d2": "dwd_icon_d2",
    "icon_global": "dwd_icon_global",
    "gfs": "gfs_global",
    "ecmwf": "ecmwf_ifs025",
}
OPEN_METEO_PARAMS = ["cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
                      "precipitation", "snowfall", "showers", "cape", "visibility"]

LOG_PATH = Path("data/comparison_log.csv")
LOG_HEADER = ["timestamp_utc", "image_path",
              "model_pred", "model_confidence",
              "transfer_pred", "transfer_confidence",
              "om_icon_eu", "om_icon_d2", "om_icon_global", "om_gfs", "om_ecmwf"]


# --------------------------------------------------------------------------
# foto-webcam.eu fetch (ported from windy_webcam_fetcher.ipynb cell 13)
# --------------------------------------------------------------------------
def _fw_url(dt):
    return FW_URL.format(cam=FW_CAM, y=dt.year, m=dt.month, d=dt.day,
                          hh=dt.hour, mm=dt.minute, var=FW_VARIANT)


def fetch_latest_fotowebcam(max_lookback_min=FW_MAX_LOOKBACK_MIN):
    now = datetime.now(LOCAL_TZ).replace(second=0, microsecond=0)
    now -= timedelta(minutes=now.minute % 10)
    for step in range(0, max_lookback_min + 1, 10):
        dt = now - timedelta(minutes=step)
        r = requests.get(_fw_url(dt), headers=FW_HEADERS, timeout=30)
        if (r.status_code == 200
                and "image" in r.headers.get("content-type", "")
                and len(r.content) >= FW_MIN_BYTES):
            return dt, r.content
    raise RuntimeError(f"No foto-webcam frame found in the last {max_lookback_min} min")


def save_frame(img_bytes, fetched_at_utc):
    FETCHED_DIR.mkdir(parents=True, exist_ok=True)
    path = FETCHED_DIR / f"webcam_{fetched_at_utc:%Y%m%dT%H%M%SZ}.jpg"
    path.write_bytes(img_bytes)
    return path


# --------------------------------------------------------------------------
# CNN inference
# --------------------------------------------------------------------------
def classify_image(path, model):
    import tensorflow as tf  # deferred: slow import, only needed here
    img = tf.io.decode_jpeg(tf.io.read_file(str(path)), channels=3)
    img = tf.image.resize(img, [IMG_H, IMG_W]) / 255.0
    probs = model.predict(img[None, ...], verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx])


def classify_image_transfer(path, model):
    # The transfer model bakes Resizing + EfficientNetV2 normalization inside,
    # so it takes a raw decoded frame at ANY size, in [0,255] -- no /255 here.
    import tensorflow as tf  # deferred: slow import, only needed here
    img = tf.cast(tf.io.decode_jpeg(tf.io.read_file(str(path)), channels=3), tf.float32)
    probs = model.predict(img[None, ...], verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx])


# --------------------------------------------------------------------------
# Open-Meteo NWP queries (one request covers every model)
# --------------------------------------------------------------------------
def query_all_nwp_models():
    empty = {key: None for key in OPEN_METEO_MODELS}
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ",".join(OPEN_METEO_PARAMS),
        "models": ",".join(OPEN_METEO_MODELS.values()),
        "timezone": "UTC",
        "forecast_days": 1,
    }
    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=30).json()
    except requests.RequestException as e:
        print(f"  open-meteo request failed: {e}")
        return empty

    hourly = resp.get("hourly")
    if not hourly:
        print(f"  open-meteo: no data returned: {resp}")
        return empty

    times = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in hourly["time"]]
    now_utc = datetime.now(timezone.utc)
    idx = min(range(len(times)), key=lambda i: abs((times[i] - now_utc).total_seconds()))

    labels = {}
    for key, model_id in OPEN_METEO_MODELS.items():
        def field(name, _model_id=model_id):
            vals = hourly.get(f"{name}_{_model_id}")
            return vals[idx] if vals else None

        labels[key] = nwp_to_label(
            lclouds=field("cloud_cover_low"), mclouds=field("cloud_cover_mid"),
            hclouds=field("cloud_cover_high"), precip=field("precipitation"),
            snow_precip=field("snowfall"), conv_precip=field("showers"),
            cape=field("cape"), visibility=field("visibility"),
        )
    return labels


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def append_log_row(timestamp_utc, image_path, pred_class, pred_conf,
                   transfer_class, transfer_conf, nwp_labels):
    is_new = not LOG_PATH.exists()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(LOG_HEADER)
        w.writerow([
            timestamp_utc.isoformat(), str(image_path),
            pred_class, f"{pred_conf:.4f}",
            transfer_class if transfer_class is not None else "",
            f"{transfer_conf:.4f}" if transfer_conf is not None else "",
            nwp_labels.get("icon_eu"), nwp_labels.get("icon_d2"),
            nwp_labels.get("icon_global"), nwp_labels.get("gfs"), nwp_labels.get("ecmwf"),
        ])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    now_local = datetime.now(LOCAL_TZ)
    now_utc = now_local.astimezone(timezone.utc)

    sr, ss = daylight_bounds_utc(now_local.date())
    sr += timedelta(minutes=DAYLIGHT_BUFFER_MIN)
    ss -= timedelta(minutes=DAYLIGHT_BUFFER_MIN)
    if not (sr <= now_utc <= ss):
        print(f"{now_utc.isoformat()}: outside daylight window "
              f"({sr.isoformat()} - {ss.isoformat()}), skipping.")
        return

    try:
        fw_local_dt, fw_img = fetch_latest_fotowebcam()
    except RuntimeError as e:
        print(f"Image fetch failed: {e}")
        return
    img_path = save_frame(fw_img, now_utc)
    print(f"Fetched frame from {fw_local_dt:%Y-%m-%d %H:%M} Vienna -> {img_path}")

    try:
        import tensorflow as tf
        weather_model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:
        print(f"Could not load {MODEL_PATH}: {e}")
        return
    pred_class, pred_conf = classify_image(img_path, weather_model)
    print(f"CNN prediction: {pred_class} ({pred_conf:.1%})")

    # Transfer model is optional -- log blanks (don't crash) if it's not there yet.
    transfer_class, transfer_conf = None, None
    try:
        import tensorflow as tf
        transfer_model = tf.keras.models.load_model(TRANSFER_MODEL_PATH)
        transfer_class, transfer_conf = classify_image_transfer(img_path, transfer_model)
        print(f"Transfer prediction: {transfer_class} ({transfer_conf:.1%})")
    except Exception as e:
        print(f"Transfer model unavailable ({TRANSFER_MODEL_PATH}): {e} -- logging blank.")

    nwp_labels = query_all_nwp_models()
    print(f"Open-Meteo labels: {nwp_labels}")

    append_log_row(now_utc, img_path, pred_class, pred_conf,
                   transfer_class, transfer_conf, nwp_labels)
    print(f"Logged -> {LOG_PATH}")


if __name__ == "__main__":
    main()
