"""Every peptide hit of each identification, not only the best one.

``identifications.parquet`` keeps the first hit of each peptide identification,
which is what the spectrum, sequence view and mirror show. This module writes
all hits to ``peptide_hits.parquet`` next to it, so the viewer can list the
runner-up candidates of the selected identification with their scores.

The file is written on first use and again when the idXML is newer, so caches
made before it existed need no rebuild.
"""

from pathlib import Path
from typing import Optional

import polars as pl
import pyopenms as oms

from src.preprocessing.identification import sequence_to_mass_shift_format

HITS_SCHEMA = {
    "hit_id": pl.Int64,
    "id_idx": pl.Int64,
    "rank": pl.Int32,
    "sequence": pl.Utf8,
    "sequence_display": pl.Utf8,
    "charge": pl.Int32,
    "score": pl.Float64,
    "delta_score": pl.Float64,
    "target_decoy": pl.Utf8,
    "protein_accession": pl.Utf8,
}


def get_hits_path(id_paths: dict) -> Path:
    """``peptide_hits.parquet`` in the identification cache folder."""
    return Path(id_paths["identifications"]).parent / "peptide_hits.parquet"


def _meta(hit, key: str) -> str:
    if hit.metaValueExists(key):
        value = hit.getMetaValue(key)
        return value.decode() if isinstance(value, bytes) else str(value)
    return ""


def extract_peptide_hits(idxml_path: Path) -> pl.DataFrame:
    """One row per peptide hit, ranked within its identification.

    ``id_idx`` is the identification's position in the idXML, as in
    ``identifications.parquet``. Hits keep the order of the file (the search
    engine's ranking); ``delta_score`` is a hit's score minus the first hit's.
    """
    protein_ids: list = []
    peptide_ids = oms.PeptideIdentificationList()
    oms.IdXMLFile().load(str(Path(idxml_path).resolve()), protein_ids, peptide_ids)

    rows = {name: [] for name in HITS_SCHEMA}
    hit_id = 0
    for idx, pep_id in enumerate(peptide_ids):
        hits = pep_id.getHits()
        if not hits:
            continue
        best = hits[0].getScore()
        for rank, hit in enumerate(hits, start=1):
            sequence = hit.getSequence().toString()
            rows["hit_id"].append(hit_id)
            rows["id_idx"].append(idx)
            rows["rank"].append(rank)
            rows["sequence"].append(sequence)
            rows["sequence_display"].append(sequence_to_mass_shift_format(sequence))
            rows["charge"].append(hit.getCharge())
            rows["score"].append(float(hit.getScore()))
            rows["delta_score"].append(float(hit.getScore()) - float(best))
            rows["target_decoy"].append(_meta(hit, "target_decoy"))
            rows["protein_accession"].append(
                ";".join(ev.getProteinAccession() for ev in hit.getPeptideEvidences())
            )
            hit_id += 1
    return pl.DataFrame(rows, schema=HITS_SCHEMA)


def hits_cache_is_valid(idxml_path: Path, hits_path: Path) -> bool:
    try:
        return Path(hits_path).stat().st_mtime > Path(idxml_path).stat().st_mtime
    except FileNotFoundError:
        return False


def ensure_peptide_hits(idxml_path: Path, id_paths: dict) -> tuple[Path, bool]:
    """Write ``peptide_hits.parquet`` if it is missing or older than the idXML.

    Returns its path and whether it was (re)written.
    """
    hits_path = get_hits_path(id_paths)
    if hits_cache_is_valid(idxml_path, hits_path):
        return hits_path, False
    hits_path.parent.mkdir(parents=True, exist_ok=True)
    extract_peptide_hits(idxml_path).write_parquet(hits_path)
    return hits_path, True


def hit_counts(hits_path: Path, id_idx: Optional[int]) -> int:
    """Number of hits of one identification (0 when none is selected)."""
    if id_idx is None:
        return 0
    return (
        pl.scan_parquet(hits_path).filter(pl.col("id_idx") == id_idx).select(pl.len()).collect().item()
    )
