"""
nwp_labeling.py
================
Maps NWP forecast fields (from Open-Meteo -- see log_comparison.py) to the
same 8-class weather vocabulary used for METAR-derived labels (see
get_images.py's metar_to_label / _classify).

NWP models give continuous fields (cloud % per layer, precip amounts, CAPE,
visibility) rather than METAR's discrete sky-cover codes, so the mapping is
built from thresholds instead of a lookup table. Cloud thresholds are chosen
to line up with the oktas ranges get_images.py's _COVER_RANK already encodes
(FEW=1-2/8=12-25%, SCT=3-4/8=37-50%, BKN=5-7/8=62-87%, OVC=8/8=100%), but
they -- and the precip/CAPE/visibility overrides -- are a best-effort
heuristic: there's no historical forecast data for this exact pipeline to
calibrate against. Revisit once comparison_log.csv has enough rows to
eyeball disagreements against the real METAR label.
"""

CLASSES = ["clear", "partly_cloudy", "cloudy", "overcast",
           "fog", "rain", "snow", "thunderstorm"]

# Cloud-cover-% thresholds (inclusive upper bound of each bucket).
CLEAR_MAX = 25
PARTLY_CLOUDY_MAX = 50
CLOUDY_MAX = 87
# above CLOUDY_MAX -> overcast

FOG_VISIBILITY_M = 1000        # standard meteorological fog threshold
THUNDERSTORM_CAPE_JKG = 500    # weak-to-moderate instability onset


def nwp_to_label(lclouds=None, mclouds=None, hclouds=None, precip=None,
                  snow_precip=None, conv_precip=None, cape=None,
                  visibility=None):
    """Map one NWP forecast timestep to the 8-class vocabulary.

    Every argument may be None (field missing, e.g. not on your API tier) --
    that override is simply skipped rather than raising. Returns None if
    there isn't even enough data to bucket the cloud cover.
    """
    if conv_precip is not None and cape is not None \
            and conv_precip > 0 and cape >= THUNDERSTORM_CAPE_JKG:
        return "thunderstorm"
    if snow_precip is not None and snow_precip > 0:
        return "snow"
    if precip is not None and precip > 0:
        return "rain"
    if visibility is not None and visibility < FOG_VISIBILITY_M:
        return "fog"

    layers = [v for v in (lclouds, mclouds, hclouds) if v is not None]
    if not layers:
        return None
    cover = max(layers)
    if cover <= CLEAR_MAX:
        return "clear"
    if cover <= PARTLY_CLOUDY_MAX:
        return "partly_cloudy"
    if cover <= CLOUDY_MAX:
        return "cloudy"
    return "overcast"
