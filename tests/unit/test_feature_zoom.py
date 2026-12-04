"""Zoom of the peak map onto a clicked feature."""

import pytest

from src.components.feature_zoom import MIN_MZ_SPAN, MIN_RT_SPAN, PEAK_MAP_ZOOM, feature_zoom


def test_identifier_is_the_heatmap_default():
    from openms_insight import Heatmap
    import inspect

    default = inspect.signature(Heatmap.__init__).parameters["zoom_identifier"].default
    assert PEAK_MAP_ZOOM == default


def test_large_box_gets_a_margin_on_each_side():
    zoom = feature_zoom({"rt_start": 20.0, "rt_end": 24.0, "mz_start": 500.0, "mz_end": 520.0})
    assert zoom["x"] == pytest.approx([18.0, 26.0])
    assert zoom["y"] == pytest.approx([490.0, 530.0])
    assert zoom["xRange"] == zoom["x"] and zoom["yRange"] == zoom["y"]


def test_small_box_is_widened_around_its_center():
    zoom = feature_zoom({"rt_start": 25.0, "rt_end": 25.2, "mz_start": 600.0, "mz_end": 601.5})
    assert zoom["x"][1] - zoom["x"][0] == pytest.approx(MIN_RT_SPAN)
    assert sum(zoom["x"]) / 2 == pytest.approx(25.1)
    assert zoom["y"][1] - zoom["y"][0] == pytest.approx(MIN_MZ_SPAN)
    assert sum(zoom["y"]) / 2 == pytest.approx(600.75)


def test_missing_box_falls_back_to_the_centroid():
    zoom = feature_zoom({"rt": 30.0, "mz": 700.0, "rt_start": None, "rt_end": None,
                         "mz_start": None, "mz_end": None})
    assert zoom["x"] == pytest.approx([30.0 - MIN_RT_SPAN / 2, 30.0 + MIN_RT_SPAN / 2])
    assert zoom["y"] == pytest.approx([700.0 - MIN_MZ_SPAN / 2, 700.0 + MIN_MZ_SPAN / 2])


def test_nothing_known_gives_no_zoom():
    assert feature_zoom({"rt": None, "mz": 700.0}) is None
    assert feature_zoom({}) is None


def test_zoom_is_understood_by_the_heatmap():
    from openms_insight.core.zoom import normalize_zoom

    zoom = feature_zoom({"rt_start": 20.0, "rt_end": 24.0, "mz_start": 500.0, "mz_end": 520.0})
    assert normalize_zoom(zoom) == {"x": zoom["x"], "y": zoom["y"]}
