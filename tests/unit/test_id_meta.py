"""Meta values of identifications and their first hits (src/preprocessing/id_meta.py)."""

import os
import time

import polars as pl
import pyopenms as oms
import pytest

from src.preprocessing.id_meta import (
    ensure_id_meta,
    extract_id_meta,
    get_meta_path,
    read_meta_titles,
)


def _hit(sequence, score, meta=None):
    hit = oms.PeptideHit()
    hit.setSequence(oms.AASequence.fromString(sequence))
    hit.setScore(score)
    hit.setCharge(2)
    evidence = oms.PeptideEvidence()
    evidence.setProteinAccession("P1")
    hit.setPeptideEvidences([evidence])
    for key, value in (meta or {}).items():
        hit.setMetaValue(key, value)
    return hit


def _write_idxml(path):
    protein = oms.ProteinIdentification()
    protein.setIdentifier("run")
    protein_hit = oms.ProteinHit()
    protein_hit.setAccession("P1")
    protein.setHits([protein_hit])

    peptide_ids = oms.PeptideIdentificationList()
    specs = [
        # id meta, hits (sequence, score, meta)
        ({"spectrum_reference": "scan=1"}, [("PEPTIDE", 0.9, {"q-value": 0.001, "target_decoy": "target"}),
                                           ("PEPTIDA", 0.5, {"q-value": 0.2})]),
        ({}, [("ELVISK", 0.4, {"q-value": 0.03, "MS:1002252": 12})]),
        ({"spectrum_reference": "scan=3"}, [("SAMPLER", 0.3, {"target_decoy": "decoy"})]),
    ]
    for i, (id_meta, hits) in enumerate(specs):
        pep_id = oms.PeptideIdentification()
        pep_id.setIdentifier("run")
        pep_id.setRT(10.0 * (i + 1))
        pep_id.setMZ(500.0 + i)
        pep_id.setHits([_hit(*h) for h in hits])
        for key, value in id_meta.items():
            pep_id.setMetaValue(key, value)
        peptide_ids.push_back(pep_id)
    oms.IdXMLFile().store(str(path), [protein], peptide_ids)


@pytest.fixture
def idxml(tmp_path):
    path = tmp_path / "sample.idXML"
    _write_idxml(path)
    return path


def test_one_row_per_identification_one_column_per_key(idxml):
    frame, titles = extract_id_meta(idxml)
    assert frame["id_idx"].to_list() == [0, 1, 2]
    by_title = {title: frame[f"meta_{i}"] for i, title in enumerate(titles)}
    # identification keys first, then those of the first hit only
    assert titles[0] == "spectrum_reference (ID)"
    assert "q-value (hit)" in titles and "target_decoy (hit)" in titles
    assert by_title["spectrum_reference (ID)"].to_list() == ["scan=1", None, "scan=3"]
    assert by_title["q-value (hit)"].dtype == pl.Float64
    q_values = by_title["q-value (hit)"].to_list()
    assert q_values[:2] == pytest.approx([0.001, 0.03])
    assert q_values[2] is None
    assert by_title["MS:1002252 (hit)"].dtype == pl.Int64
    assert by_title["target_decoy (hit)"].to_list() == ["target", None, "decoy"]


def test_written_once_and_again_when_idxml_is_newer(idxml, tmp_path):
    id_paths = {"identifications": tmp_path / "cache" / "identifications.parquet"}
    meta_path, rebuilt = ensure_id_meta(idxml, id_paths)
    assert rebuilt and meta_path == get_meta_path(id_paths) and meta_path.exists()
    titles = read_meta_titles(meta_path)
    assert len(titles) == len(pl.read_parquet(meta_path).columns) - 1

    _, rebuilt = ensure_id_meta(idxml, id_paths)
    assert not rebuilt

    later = time.time() + 5
    os.utime(idxml, (later, later))
    _, rebuilt = ensure_id_meta(idxml, id_paths)
    assert rebuilt


def test_idxml_without_meta_values(tmp_path):
    path = tmp_path / "plain.idXML"
    protein = oms.ProteinIdentification()
    protein.setIdentifier("run")
    protein_hit = oms.ProteinHit()
    protein_hit.setAccession("P1")
    protein.setHits([protein_hit])
    peptide_ids = oms.PeptideIdentificationList()
    pep_id = oms.PeptideIdentification()
    pep_id.setIdentifier("run")
    pep_id.setHits([_hit("PEPTIDE", 1.0)])
    peptide_ids.push_back(pep_id)
    oms.IdXMLFile().store(str(path), [protein], peptide_ids)

    frame, titles = extract_id_meta(path)
    # idXML store may add its own keys; none of them come from the test
    assert frame.height == 1
    assert all(title.endswith(("(ID)", "(hit)")) for title in titles)
