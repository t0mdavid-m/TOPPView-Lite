"""Tests for every peptide hit of an identification (src/preprocessing/peptide_hits.py)."""

import os
import time
from unittest.mock import patch

import polars as pl
import pyopenms as oms

from src.preprocessing.peptide_hits import (
    ensure_peptide_hits,
    extract_peptide_hits,
    get_hits_path,
    hit_counts,
)


def _hit(sequence, score, charge=2, decoy=False, accession="P1"):
    hit = oms.PeptideHit()
    hit.setSequence(oms.AASequence.fromString(sequence))
    hit.setScore(score)
    hit.setCharge(charge)
    hit.setMetaValue("target_decoy", "decoy" if decoy else "target")
    evidence = oms.PeptideEvidence()
    evidence.setProteinAccession(accession)
    hit.setPeptideEvidences([evidence])
    return hit


def _write_idxml(path):
    protein = oms.ProteinIdentification()
    protein.setIdentifier("run")
    for accession in ("P1", "DECOY_P1"):
        protein_hit = oms.ProteinHit()
        protein_hit.setAccession(accession)
        protein.insertHit(protein_hit)
    peptides = oms.PeptideIdentificationList()
    first = oms.PeptideIdentification()
    first.setIdentifier("run")
    first.setRT(60.0)
    first.setMZ(500.0)
    first.setHits([_hit("PEPTIDEK", 0.9), _hit("PEPTIDER", 0.5, decoy=True, accession="DECOY_P1"),
                   _hit("PEPC(Carbamidomethyl)IDEK", 0.2, charge=3)])
    empty = oms.PeptideIdentification()
    empty.setIdentifier("run")
    single = oms.PeptideIdentification()
    single.setIdentifier("run")
    single.setHits([_hit("ELVISK", 0.7)])
    peptides.push_back(first)
    peptides.push_back(empty)
    peptides.push_back(single)
    oms.IdXMLFile().store(str(path), [protein], peptides)


def test_extract_peptide_hits(tmp_path):
    idxml = tmp_path / "sample.idXML"
    _write_idxml(idxml)
    hits = extract_peptide_hits(idxml)

    assert hits["hit_id"].to_list() == [0, 1, 2, 3]
    # id_idx is the position in the idXML, as in identifications.parquet (the
    # idXML writer leaves out the identification without hits)
    assert hits["id_idx"].to_list() == [0, 0, 0, 1]
    assert hits["rank"].to_list() == [1, 2, 3, 1]
    assert hits["sequence"][2] == "PEPC(Carbamidomethyl)IDEK"
    assert hits["sequence_display"][2] == "PEPC[+57.02]IDEK"
    assert hits["charge"].to_list() == [2, 2, 3, 2]
    assert hits["delta_score"].round(6).to_list() == [0.0, -0.4, -0.7, 0.0]
    assert hits["target_decoy"].to_list() == ["target", "decoy", "target", "target"]
    assert hits["protein_accession"][1] == "DECOY_P1"


def test_ensure_peptide_hits_caches(tmp_path):
    idxml = tmp_path / "sample.idXML"
    _write_idxml(idxml)
    id_paths = {"identifications": tmp_path / "ids" / "identifications.parquet"}

    path, rebuilt = ensure_peptide_hits(idxml, id_paths)
    assert rebuilt and path == get_hits_path(id_paths) and path.exists()
    assert path.name == "peptide_hits.parquet"
    assert pl.read_parquet(path).height == 4

    _, rebuilt = ensure_peptide_hits(idxml, id_paths)
    assert not rebuilt

    future = time.time() + 10
    os.utime(idxml, (future, future))
    _, rebuilt = ensure_peptide_hits(idxml, id_paths)
    assert rebuilt


def test_hit_counts(tmp_path):
    idxml = tmp_path / "sample.idXML"
    _write_idxml(idxml)
    path, _ = ensure_peptide_hits(idxml, {"identifications": tmp_path / "identifications.parquet"})
    assert hit_counts(path, 0) == 3
    assert hit_counts(path, 1) == 1
    assert hit_counts(path, 7) == 0
    assert hit_counts(path, None) == 0


@patch("src.components.factory.Table")
def test_peptide_hits_table(mock_table, tmp_path):
    from src.components.factory import PEPTIDE_HITS_TABLE_ID, create_peptide_hits_table

    create_peptide_hits_table("hits.parquet", str(tmp_path), "file1", regenerate_cache=True)
    kwargs = mock_table.call_args.kwargs
    assert kwargs["cache_id"] == f"file1_{PEPTIDE_HITS_TABLE_ID}"
    assert kwargs["filters"] == {"identification": "id_idx"}
    # Its own selection identifier: picking a lower hit must not change the
    # identification the spectrum and sequence view show
    assert kwargs["interactivity"] == {"peptide_hit": "hit_id"}
    assert kwargs["index_field"] == "hit_id"
    assert kwargs["regenerate_cache"] is True
    assert [c["field"] for c in kwargs["column_definitions"]][:3] == ["rank", "sequence_display", "score"]
