"""Fragment annotations stored with the identifications of an idXML."""

import polars as pl
import pyopenms as oms
import pytest

from src.preprocessing.stored_annotations import (
    annotate_peaks,
    ensure_stored_annotations,
    read_stored_annotations,
)


def _write_idxml(path, annotations_per_id):
    peptide_ids = oms.PeptideIdentificationList()
    for annotations in annotations_per_id:
        hit = oms.PeptideHit()
        hit.setSequence(oms.AASequence.fromString("PEPTIDE"))
        hit.setCharge(2)
        peak_annotations = []
        for mz, label in annotations:
            ann = oms.PeptideHit_PeakAnnotation()
            ann.mz = mz
            ann.annotation = label
            ann.charge = 1
            ann.intensity = 1.0
            peak_annotations.append(ann)
        hit.setPeakAnnotations(peak_annotations)
        pep_id = oms.PeptideIdentification()
        pep_id.setHits([hit])
        pep_id.setIdentifier("run")
        peptide_ids.push_back(pep_id)
    protein_id = oms.ProteinIdentification()
    protein_id.setIdentifier("run")
    oms.IdXMLFile().store(str(path), [protein_id], peptide_ids)


def test_read_returns_first_hit_annotations(tmp_path):
    path = tmp_path / "ids.idXML"
    _write_idxml(path, [[(100.0, "b2+"), (200.0, "y1+")], [], [(300.0, "MI:C'+")]])
    df = read_stored_annotations(path)
    assert df["id_idx"].to_list() == [0, 0, 2]
    assert df["label"].to_list() == ["b2+", "y1+", "MI:C'+"]
    assert df["ann_mz"].to_list() == pytest.approx([100.0, 200.0, 300.0])


def test_annotations_land_on_the_closest_peak_within_tolerance():
    annotations = pl.DataFrame(
        {"id_idx": [0, 0, 0, 0], "ann_mz": [100.01, 100.02, 250.0, 400.0],
         "label": ["b2+", "a2+", "y2+", "far"]}
    )
    id_df = pl.DataFrame({"id_idx": [0, 1], "scan_id": [7, 8]})
    peaks = pl.DataFrame(
        {"scan_id": [7, 7, 7, 8], "mass": [250.0, 100.0, 300.0, 100.0],
         "intensity": [5.0, 10.0, 1.0, 3.0]}
    )
    out = annotate_peaks(annotations, id_df, peaks, tolerance=0.05)
    # Every peak of the annotated spectrum, sorted by m/z; scan 8 has no annotations.
    assert out["mz"].to_list() == [100.0, 250.0, 300.0]
    assert out["label"].to_list() == ["b2+ / a2+", "y2+", ""]
    assert out["matched"].to_list() == [True, True, False]
    assert out["intensity"].to_list() == [10.0, 5.0, 1.0]


def test_ppm_tolerance_and_unlinked_identifications():
    annotations = pl.DataFrame(
        {"id_idx": [0, 0, 1], "ann_mz": [1000.01, 500.1, 100.0], "label": ["y8+", "b4+", "b1+"]}
    )
    id_df = pl.DataFrame({"id_idx": [0, 1], "scan_id": [3, 0]})
    peaks = pl.DataFrame({"scan_id": [3, 3], "mass": [1000.0, 500.0], "intensity": [1.0, 2.0]})
    out = annotate_peaks(annotations, id_df, peaks, tolerance=20, tolerance_ppm=True)
    # 10 ppm off: kept; 200 ppm off: dropped; identification 1 has no spectrum.
    assert out["id_idx"].unique().to_list() == [0]
    assert dict(zip(out["mz"].to_list(), out["label"].to_list())) == {500.0: "", 1000.0: "y8+"}


def test_no_annotations_give_an_empty_table():
    out = annotate_peaks(
        pl.DataFrame(schema={"id_idx": pl.Int64, "ann_mz": pl.Float64, "label": pl.Utf8}),
        pl.DataFrame({"id_idx": [0], "scan_id": [1]}),
        pl.DataFrame({"scan_id": [1], "mass": [1.0], "intensity": [1.0]}),
    )
    assert out.is_empty()
    assert set(out.columns) == {"id_idx", "mz", "intensity", "matched", "label"}


def test_ensure_writes_once_and_rebuilds_after_the_idxml_changes(tmp_path):
    import os
    idxml = tmp_path / "ids.idXML"
    _write_idxml(idxml, [[(100.0, "b2+")]])
    ids = tmp_path / "identifications.parquet"
    pl.DataFrame({"id_idx": [0], "scan_id": [1]}).write_parquet(ids)
    peaks = tmp_path / "peaks.parquet"
    pl.DataFrame({"scan_id": [1, 1], "mass": [100.0, 200.0], "intensity": [1.0, 2.0]}).write_parquet(peaks)
    paths, id_paths = {"spectrum_plot": peaks}, {"identifications": ids}

    out, rebuilt = ensure_stored_annotations(idxml, paths, id_paths, {"fragment_mass_tolerance": 0.02})
    assert rebuilt
    assert pl.read_parquet(out)["matched"].to_list() == [True, False]
    assert ensure_stored_annotations(idxml, paths, id_paths)[1] is False

    later = out.stat().st_mtime + 10
    os.utime(idxml, (later, later))
    assert ensure_stored_annotations(idxml, paths, id_paths)[1] is True
