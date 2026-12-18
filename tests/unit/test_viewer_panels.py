"""The viewer's component catalog and its layout."""

from src.components.viewer_panels import (
    CATALOG,
    DEFAULT_LAYOUT,
    PANELS,
    editor_catalog,
)
from src.layout_manager import validate_layout


def test_every_catalog_entry_has_a_panel():
    assert {c["name"] for c in CATALOG} == set(PANELS)


def test_default_layout_is_valid_for_the_editor():
    assert validate_layout([DEFAULT_LAYOUT], editor_catalog()) == ""
    placed = {name for row in DEFAULT_LAYOUT for name in row}
    assert placed == set(PANELS)


def test_editor_catalog_says_when_a_component_shows():
    labels = {c["name"]: c["label"] for c in editor_catalog()}
    assert labels["peak_map"] == "Peak map"
    assert "idXML" in labels["id_table"]
    assert "featureXML" in labels["features"]


def test_each_experiment_has_its_own_keys():
    from pathlib import Path
    from src.components.viewer_panels import ViewerContext

    def ctx(index):
        return ViewerContext(
            workspace=Path("."), selected_file=Path("run.mzML"), paths={}, im_info={},
            file_id="run", cache_path="", state_manager=None, ms_components={}, index=index,
        )

    # The first experiment keeps the keys of a viewer with one file
    assert ctx(0).file_key == "run" and ctx(0).key("viewer_tools") == "viewer_tools"
    assert ctx(1).file_key == "run_e1" and ctx(1).key("viewer_tools") == "viewer_tools_e1"
    # Two experiments of a five-file layout validate
    assert validate_layout([DEFAULT_LAYOUT, DEFAULT_LAYOUT], editor_catalog()) == ""


def test_id_markers_sit_at_the_precursor_in_minutes():
    import math

    import polars as pl

    from src.components.viewer_panels import id_markers

    ids = pl.LazyFrame(
        {
            "id_idx": [0, 1, 2],
            "rt": [120.0, math.nan, 30.0],
            "precursor_mz": [500.25, 600.0, 450.5],
            "sequence_display": ["PEPTIDE", "LOST", "M[+15.995]K"],
            "charge": [2, 3, 1],
        }
    )
    markers = id_markers(ids)
    # An identification without an RT has no place on the map
    assert markers["id_idx"].to_list() == [0, 2]
    assert markers["rt_min"].to_list() == [2.0, 0.5]
    assert markers["precursor_mz"].to_list() == [500.25, 450.5]
    assert markers["label"].to_list() == ["PEPTIDE (2+)", "M[+15.995]K (1+)"]


def test_markers_only_with_an_insight_that_draws_them():
    from src.components.viewer_panels import _draws_markers

    class Old:
        pass

    class WithBoxesOnly:
        def set_boxes(self, boxes):
            pass

    class New:
        def set_markers(self, markers, x_column="x", y_column="y", show_text=False):
            pass

    assert not _draws_markers(Old())
    assert not _draws_markers(WithBoxesOnly())
    assert _draws_markers(New())


def test_identification_scan_is_its_linked_spectrum():
    import polars as pl

    from src.components.viewer_panels import identification_scan

    ids = pl.LazyFrame({"id_idx": [0, 1], "scan_id": [287, -1]})
    assert identification_scan(ids, 0) == 287
    # Not linked to a spectrum, or not there at all
    assert identification_scan(ids, 1) is None
    assert identification_scan(ids, 5) is None
