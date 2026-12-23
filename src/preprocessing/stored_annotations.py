"""Fragment annotations stored with the identifications of an idXML.

Some search and rescoring tools write the fragment ions they matched into the
idXML, as the ``fragment_annotation`` of each peptide hit (for example immonium
ions, internal fragments or cross-linked ions that the viewer's own b/y
matching does not produce). This module reads those annotations for the first
hit of each identification and puts them on the peaks of its spectrum:

``stored_annotations.parquet`` holds one row per peak of every annotated
spectrum, keyed by ``id_idx`` (the identification's position in the idXML),
with ``mz``, ``intensity``, ``matched`` and ``label`` (the annotations of a peak
joined by " / ", empty when none matched).
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import polars as pl
import pyopenms as oms

ANNOTATION_COLUMNS = {
    "id_idx": pl.Int64,
    "ann_mz": pl.Float64,
    "label": pl.Utf8,
}

PEAK_COLUMNS = {
    "id_idx": pl.Int64,
    "mz": pl.Float64,
    "intensity": pl.Float64,
    "matched": pl.Boolean,
    "label": pl.Utf8,
}


def get_stored_annotations_path(id_paths: dict) -> Path:
    """The annotated peaks, next to the identification cache."""
    return Path(id_paths["identifications"]).parent / "stored_annotations.parquet"


def read_stored_annotations(idxml_path: Path) -> pl.DataFrame:
    """The fragment annotations of each identification's first hit.

    Returns ``id_idx``, ``ann_mz`` and ``label``, one row per annotation.
    """
    protein_ids = []
    peptide_ids = oms.PeptideIdentificationList()
    oms.IdXMLFile().load(str(Path(idxml_path).resolve()), protein_ids, peptide_ids)
    rows = {"id_idx": [], "ann_mz": [], "label": []}
    for idx, pep_id in enumerate(peptide_ids):
        hits = pep_id.getHits()
        if not hits:
            continue
        for annotation in hits[0].getPeakAnnotations():
            label = annotation.annotation
            if isinstance(label, bytes):
                label = label.decode("utf-8", errors="replace")
            label = str(label).strip()
            if not label:
                continue
            rows["id_idx"].append(idx)
            rows["ann_mz"].append(float(annotation.mz))
            rows["label"].append(label)
    return pl.DataFrame(rows, schema=ANNOTATION_COLUMNS)


def annotate_peaks(
    annotations: pl.DataFrame,
    id_df: pl.DataFrame,
    peaks: pl.DataFrame,
    tolerance: float = 0.05,
    tolerance_ppm: bool = False,
) -> pl.DataFrame:
    """Put each stored annotation on the closest peak of its spectrum.

    Args:
        annotations: ``id_idx``, ``ann_mz``, ``label`` from read_stored_annotations.
        id_df: Identifications with ``id_idx`` and ``scan_id`` (0 when not linked).
        peaks: Peaks with ``scan_id``, ``mass`` (m/z) and ``intensity``.
        tolerance: Largest distance from an annotation to its peak.
        tolerance_ppm: Whether ``tolerance`` is in ppm.

    Returns every peak of each annotated, linked identification's spectrum,
    with ``matched`` and ``label`` set on the peaks an annotation lies on.
    """
    if annotations.is_empty():
        return pl.DataFrame(schema=PEAK_COLUMNS)
    linked = (
        id_df.filter(pl.col("scan_id") > 0)
        .select("id_idx", "scan_id")
        .filter(pl.col("id_idx").is_in(annotations["id_idx"].unique().to_list()))
    )
    spectra = {
        scan_id: frame.sort("mass")
        for (scan_id,), frame in peaks.filter(
            pl.col("scan_id").is_in(linked["scan_id"].unique().to_list())
        ).group_by(["scan_id"])
    }
    by_id = {id_idx: frame for (id_idx,), frame in annotations.group_by(["id_idx"])}

    parts = []
    for id_idx, scan_id in linked.iter_rows():
        spectrum = spectra.get(scan_id)
        if spectrum is None or spectrum.is_empty():
            continue
        mz = spectrum["mass"].cast(pl.Float64).to_numpy()
        labels = [[] for _ in range(len(mz))]
        for ann_mz, label in by_id[id_idx].select("ann_mz", "label").iter_rows():
            peak = _closest(mz, ann_mz)
            limit = tolerance * ann_mz / 1e6 if tolerance_ppm else tolerance
            if abs(mz[peak] - ann_mz) <= limit and label not in labels[peak]:
                labels[peak].append(label)
        parts.append(
            pl.DataFrame(
                {
                    "id_idx": [id_idx] * len(mz),
                    "mz": mz,
                    "intensity": spectrum["intensity"].cast(pl.Float64).to_numpy(),
                    "matched": [bool(l) for l in labels],
                    "label": [" / ".join(l) for l in labels],
                },
                schema=PEAK_COLUMNS,
            )
        )
    if not parts:
        return pl.DataFrame(schema=PEAK_COLUMNS)
    return pl.concat(parts)


def _closest(sorted_mz: np.ndarray, value: float) -> int:
    """Index of the value in ``sorted_mz`` closest to ``value``."""
    i = int(np.searchsorted(sorted_mz, value))
    if i == 0:
        return 0
    if i >= len(sorted_mz):
        return len(sorted_mz) - 1
    return i if sorted_mz[i] - value < value - sorted_mz[i - 1] else i - 1


def stored_annotations_cache_is_valid(idxml_path: Path, out_path: Path, identifications_path: Path) -> bool:
    """The cache is valid while it is newer than the idXML and the identification cache."""
    try:
        written = Path(out_path).stat().st_mtime
        return written >= Path(idxml_path).stat().st_mtime and written >= Path(
            identifications_path
        ).stat().st_mtime
    except FileNotFoundError:
        return False


def ensure_stored_annotations(
    idxml_path: Path,
    paths: dict,
    id_paths: dict,
    search_params: Optional[dict] = None,
) -> Tuple[Path, bool]:
    """Write ``stored_annotations.parquet`` if it is missing or out of date.

    Returns its path and whether it was (re)written.
    """
    out_path = get_stored_annotations_path(id_paths)
    if stored_annotations_cache_is_valid(idxml_path, out_path, id_paths["identifications"]):
        return out_path, False
    params = search_params or {}
    annotations = read_stored_annotations(idxml_path)
    id_df = pl.read_parquet(id_paths["identifications"], columns=["id_idx", "scan_id"])
    peaks = pl.read_parquet(paths["spectrum_plot"], columns=["scan_id", "mass", "intensity"])
    annotated = annotate_peaks(
        annotations,
        id_df,
        peaks,
        tolerance=float(params.get("fragment_mass_tolerance", 0.05)),
        tolerance_ppm=bool(params.get("fragment_mass_tolerance_ppm", False)),
    )
    annotated.write_parquet(out_path)
    return out_path, True
