"""Filter dialog options of the features table."""

from unittest import mock

import pytest

import src.components.factory as factory
import src.components.feature_filters as feature_filters
from src.components.feature_filters import feature_table_filters


def _needs_presets():
    if not feature_filters._table_accepts("filter_presets"):
        pytest.skip("openms-insight older than 0.7.6")


def test_charge_presets():
    _needs_presets()
    presets = {p["id"]: p for p in feature_table_filters()["filter_presets"]}
    assert presets["z1"]["column"] == "charge" and presets["z1"]["op"] == "=="
    assert presets["z1"]["value"] == 1
    assert presets["z2plus"]["op"] == ">=" and presets["z2plus"]["value"] == 2
    assert presets["z_unknown"]["value"] == 0


def test_thresholds_on_the_table_columns():
    _needs_presets()
    numeric = feature_table_filters()["numeric_filters"]
    assert set(numeric) == {"intensity", "quality", "charge", "rt", "mz"}
    assert all(entry["op"] in (">=", "<=") for entry in numeric.values())


def test_presets_are_valid_for_the_installed_insight():
    _needs_presets()
    from openms_insight.core.filter_presets import normalize_filter_presets

    normalized = normalize_filter_presets(feature_table_filters()["filter_presets"])
    assert [p["id"] for p in normalized] == ["z1", "z2plus", "z_unknown"]
    assert not any(p["default"] for p in normalized)


def test_filters_keep_the_right_features():
    _needs_presets()
    import polars as pl
    from openms_insight.core.filter_presets import normalize_filter_presets, preset_expression

    features = pl.DataFrame({"charge": [0, 1, 2, 3, 6]})
    kept = {
        p["id"]: features.filter(preset_expression(p))["charge"].to_list()
        for p in normalize_filter_presets(feature_table_filters()["filter_presets"])
    }
    assert kept == {"z1": [1], "z2plus": [2, 3, 6], "z_unknown": [0]}


def test_no_options_for_an_older_insight(monkeypatch):
    monkeypatch.setattr(feature_filters, "_table_accepts", lambda name: False)
    assert feature_table_filters() == {}


def test_feature_table_gets_the_filters_and_a_new_cache_id():
    with mock.patch.object(factory, "Table") as table:
        factory.create_feature_table("f.parquet", "/cache", file_id="f")
    kwargs = table.call_args.kwargs
    assert kwargs["cache_id"] == "f_feature_table_v2"
    for key, value in feature_table_filters().items():
        assert kwargs[key] == value


def test_intensity_suggestions_have_short_labels():
    _needs_presets()
    suggestions = feature_table_filters()["numeric_filters"]["intensity"]["suggestions"]
    assert [s["value"] for s in suggestions] == [1e5, 1e6, 1e7]
    assert all(s["label"].startswith("≥ 1e") for s in suggestions)
