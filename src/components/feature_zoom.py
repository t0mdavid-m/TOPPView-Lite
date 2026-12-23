"""Zoom of the peak map onto a feature's bounding box.

The peak map (an OpenMS-Insight Heatmap with the default zoom identifier)
shows a zoom set in its state; ``{"x", "y"}`` is the range of each axis, and
the Heatmap reads ``xRange``/``yRange`` on the server to pick its resolution.
"""

from typing import Any, Dict, List, Optional

# The Heatmap's default zoom identifier, used by the peak map
PEAK_MAP_ZOOM = "heatmap_zoom"

# Smallest window shown around a feature: a feature box is often a fraction of
# a minute and a few m/z wide, too small to see its surroundings
MIN_RT_SPAN = 1.0  # minutes
MIN_MZ_SPAN = 5.0  # Th
# Margin on each side, as a fraction of the box's span
MARGIN = 0.5


def _window(lo: float, hi: float, min_span: float) -> List[float]:
    lo, hi = min(lo, hi), max(lo, hi)
    margin = (hi - lo) * MARGIN
    lo, hi = lo - margin, hi + margin
    if hi - lo < min_span:
        center = (lo + hi) / 2
        lo, hi = center - min_span / 2, center + min_span / 2
    return [float(lo), float(hi)]


def feature_zoom(feature: Dict[str, Any]) -> Optional[Dict[str, List[float]]]:
    """The peak map zoom showing one feature (RT in minutes on x, m/z on y).

    ``feature`` holds ``rt_start``, ``rt_end``, ``mz_start`` and ``mz_end``
    (a row of the features parquet); a box that is missing falls back to the
    centroid (``rt``, ``mz``). None when neither is known.
    """
    def pick(lo_key: str, hi_key: str, center_key: str) -> Optional[List[float]]:
        lo, hi = feature.get(lo_key), feature.get(hi_key)
        if lo is not None and hi is not None and hi >= lo > 0:
            return [lo, hi]
        center = feature.get(center_key)
        if center is not None and center > 0:
            return [center, center]
        return None

    rt = pick("rt_start", "rt_end", "rt")
    mz = pick("mz_start", "mz_end", "mz")
    if rt is None or mz is None:
        return None
    x = _window(rt[0], rt[1], MIN_RT_SPAN)
    y = _window(mz[0], mz[1], MIN_MZ_SPAN)
    return {"x": x, "y": y, "xRange": x, "yRange": y}
