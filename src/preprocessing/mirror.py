"""Mirror view data: experimental spectrum against the theoretical spectrum of an ID.

For every identification linked to a spectrum, pyOpenMS' TheoreticalSpectrumGenerator
produces the fragment ladder of the peptide: b/y ions by default, any of a/b/c/x/y/z on
request, optionally with their neutral losses (H2O, NH3, and the side-chain losses of
K/R/N/Q; drawn at half height). Each theoretical ion is matched to the
nearest experimental peak within the search's fragment tolerance. The result is one
parquet file that the Insight MirrorPlot reads:

- experimental rows (top half): ``mirror_top_id`` = id_idx, ``mirror_bottom_id`` = -1
- theoretical rows (bottom half): ``mirror_top_id`` = -1, ``mirror_bottom_id`` = id_idx

``matched`` marks annotated peaks and ``label`` holds the ion names, written with
subscript positions and superscript charges (``y₃-H₂O²⁺``). Theoretical
intensities are scaled to the base peak of the experimental spectrum so both halves
share one axis. A second, small file holds the matched / total ion counts per ID
(ladder ions only; matched neutral-loss ions are counted apart).

Each choice of ion types and losses is cached in files of its own, so switching back is
instant; the default (b/y, no losses) is ``mirror_v2.parquet`` and
``mirror_summary_v2.parquet``. The ``_v2`` names leave caches with the earlier plain
labels (``y3++``) behind, so they are written again.
"""

import re
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import polars as pl
import pyopenms as oms

ALL_ION_TYPES = ("a", "b", "c", "x", "y", "z")
ION_TYPES = ("b", "y")  # the default
#: Height of a neutral-loss ion relative to the ladder ions in the theoretical half.
LOSS_HEIGHT = 0.5
MAX_FRAGMENT_CHARGE = 2

MIRROR_SCHEMA = {
    "mirror_peak_id": pl.Int64,
    "mirror_top_id": pl.Int64,
    "mirror_bottom_id": pl.Int64,
    "mz": pl.Float64,
    "intensity": pl.Float64,
    "matched": pl.Boolean,
    "label": pl.Utf8,
}

SUMMARY_SCHEMA = {
    "id_idx": pl.Int64,
    "matched_ions": pl.Int64,
    "total_ions": pl.Int64,
    "coverage": pl.Float64,
    "matched_losses": pl.Int64,
}


def normalize_ion_types(ion_types: Optional[Iterable[str]]) -> tuple:
    """The chosen ion types in a/b/c/x/y/z order, unknown ones left out."""
    chosen = set(ion_types if ion_types is not None else ION_TYPES)
    return tuple(ion for ion in ALL_ION_TYPES if ion in chosen)


def tolerance_tag(tolerance: Optional[tuple] = None) -> str:
    """Name of a fragment tolerance chosen in the viewer ('' = the search's own).

    ``tolerance`` is ``(value, ppm)``; ``(0.02, False)`` becomes ``tol0p02da``,
    ``(10, True)`` ``tol10ppm``.
    """
    if tolerance is None:
        return ""
    value, ppm = tolerance
    return "tol" + f"{float(value):g}".replace(".", "p").replace("-", "m") + ("ppm" if ppm else "da")


def variant_tag(
    ion_types: Optional[Iterable[str]] = None,
    losses: bool = False,
    tolerance: Optional[tuple] = None,
) -> str:
    """Name of a choice of ion types, losses and tolerance in file names and cache ids ('' = default)."""
    ions = normalize_ion_types(ion_types)
    parts = []
    if ions != ION_TYPES or losses:
        parts.append("".join(ions) + ("_losses" if losses else ""))
    if tolerance is not None:
        parts.append(tolerance_tag(tolerance))
    return "_".join(parts)


def search_tolerance(search_params: Optional[dict] = None) -> tuple:
    """The search's fragment tolerance as ``(value, ppm)``, 0.05 Da when it names none."""
    params = search_params or {}
    return (
        float(params.get("fragment_mass_tolerance", 0.05) or 0.05),
        bool(params.get("fragment_mass_tolerance_ppm", False)),
    )


_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def ion_label(name: str) -> str:
    """A readable ion name: ``y3-H2O1++`` becomes ``y₃-H₂O²⁺``, ``b8-H3N1+`` ``b₈-NH₃⁺``.

    The position and the atom counts of a loss are subscripts, the charge a
    superscript (``⁺`` alone for 1+).
    """
    match = re.fullmatch(r"([a-z])(\d+)(.*?)(\++)", name)
    if not match:
        return name
    ion, position, loss, plus = match.groups()
    loss = re.sub(r"([A-Z][a-z]?)1(?!\d)", r"\1", loss).replace("-H3N", "-NH3")
    charge = len(plus)
    return (
        ion
        + position.translate(_SUBSCRIPT)
        + loss.translate(_SUBSCRIPT)
        + (str(charge).translate(_SUPERSCRIPT) if charge > 1 else "")
        + "⁺"
    )


def ion_types_label(ion_types: Optional[Iterable[str]] = None) -> str:
    """``b/y`` for the caption and the plot title."""
    return "/".join(normalize_ion_types(ion_types))


def get_mirror_paths(
    paths: dict,
    ion_types: Optional[Iterable[str]] = None,
    losses: bool = False,
    tolerance: Optional[tuple] = None,
) -> dict:
    """Mirror cache files of a choice of ion types, next to the other component inputs.

    ``tolerance`` (``(value, ppm)``) is a fragment tolerance chosen in place of the
    search's; None keeps the search's.
    """
    components_dir = Path(paths["spectrum_plot"]).parent
    tag = variant_tag(ion_types, losses, tolerance)
    suffix = f"_{tag}" if tag else ""
    return {
        "mirror": components_dir / f"mirror_v2{suffix}.parquet",
        "summary": components_dir / f"mirror_summary_v2{suffix}.parquet",
    }


def mirror_cache_is_valid(mirror_paths: dict, identifications_path: Path) -> bool:
    """The cache is valid while it is newer than the identification cache."""
    try:
        id_mtime = Path(identifications_path).stat().st_mtime
        return all(Path(p).stat().st_mtime >= id_mtime for p in mirror_paths.values())
    except FileNotFoundError:
        return False


def _make_generator(
    ion_types: Optional[Iterable[str]] = None, losses: bool = False
) -> oms.TheoreticalSpectrumGenerator:
    tsg = oms.TheoreticalSpectrumGenerator()
    params = tsg.getParameters()
    chosen = normalize_ion_types(ion_types)
    for ion in ALL_ION_TYPES:
        params.setValue(f"add_{ion}_ions", "true" if ion in chosen else "false")
    params.setValue("add_losses", "true" if losses else "false")
    params.setValue("add_metainfo", "true")
    tsg.setParameters(params)
    return tsg


def theoretical_ions(
    tsg: oms.TheoreticalSpectrumGenerator, sequence: str, charge: int
) -> tuple[np.ndarray, list[str]]:
    """Return m/z values and ion names (e.g. ``y3++``) of a peptide's fragment ladder."""
    try:
        aa_seq = oms.AASequence.fromString(sequence)
    except Exception:
        return np.empty(0), []
    if aa_seq.size() < 2:
        return np.empty(0), []
    max_charge = max(1, min(MAX_FRAGMENT_CHARGE, int(charge or 1) - 1))
    spec = oms.MSSpectrum()
    tsg.getSpectrum(spec, aa_seq, 1, max_charge)
    mz, _ = spec.get_peaks()
    names: list[str] = []
    for arr in spec.getStringDataArrays():
        if arr.getName() == "IonNames":
            names = [n.decode() if isinstance(n, bytes) else str(n) for n in arr]
            break
    if len(names) != len(mz):
        names = [""] * len(mz)
    return np.asarray(mz, dtype=float), names


def match_ions(
    exp_mz: np.ndarray,
    theo_mz: np.ndarray,
    tolerance: float,
    tolerance_ppm: bool,
) -> np.ndarray:
    """For each theoretical m/z, the index of the nearest experimental peak in tolerance, else -1.

    ``exp_mz`` must be sorted ascending.
    """
    result = np.full(len(theo_mz), -1, dtype=np.int64)
    if len(exp_mz) == 0 or len(theo_mz) == 0:
        return result
    pos = np.searchsorted(exp_mz, theo_mz)
    left = np.clip(pos - 1, 0, len(exp_mz) - 1)
    right = np.clip(pos, 0, len(exp_mz) - 1)
    nearest = np.where(
        np.abs(exp_mz[left] - theo_mz) <= np.abs(exp_mz[right] - theo_mz), left, right
    )
    diff = np.abs(exp_mz[nearest] - theo_mz)
    allowed = theo_mz * tolerance * 1e-6 if tolerance_ppm else np.full(len(theo_mz), tolerance)
    hit = diff <= allowed
    result[hit] = nearest[hit]
    return result


def build_mirror_data(
    id_df: pl.DataFrame,
    peaks: pl.DataFrame,
    tolerance: float = 0.05,
    tolerance_ppm: bool = False,
    ion_types: Optional[Iterable[str]] = None,
    losses: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build mirror rows and per-ID match summary.

    Args:
        id_df: Identifications with id_idx, sequence, charge and scan_id (linked).
        peaks: Peaks with scan_id, mass (m/z) and intensity.
        tolerance: Fragment mass tolerance.
        tolerance_ppm: Whether the tolerance is in ppm.
        ion_types: Ion types of the theoretical ladder (default b and y).
        losses: Whether to add the neutral losses of the ladder ions.
    """
    linked = id_df.filter(pl.col("scan_id") > 0).select("id_idx", "sequence", "charge", "scan_id")
    if linked.height == 0:
        return pl.DataFrame(schema=MIRROR_SCHEMA), pl.DataFrame(schema=SUMMARY_SCHEMA)

    scan_ids = linked["scan_id"].unique().to_list()
    scan_peaks = (
        peaks.filter(pl.col("scan_id").is_in(scan_ids))
        .select("scan_id", "mass", "intensity")
        .sort("scan_id", "mass")
        .partition_by("scan_id", as_dict=True)
    )

    tsg = _make_generator(ion_types, losses)
    columns: dict[str, list] = {key: [] for key in MIRROR_SCHEMA}
    summary: dict[str, list] = {key: [] for key in SUMMARY_SCHEMA}
    next_peak_id = 0

    for id_idx, sequence, charge, scan_id in linked.iter_rows():
        exp = scan_peaks.get((scan_id,))
        exp_mz = exp["mass"].to_numpy().astype(float) if exp is not None else np.empty(0)
        exp_int = exp["intensity"].to_numpy().astype(float) if exp is not None else np.empty(0)
        theo_mz, theo_names = theoretical_ions(tsg, sequence, charge)
        theo_names = [ion_label(name) for name in theo_names]
        is_loss = np.array(["-" in name for name in theo_names], dtype=bool)
        hits = match_ions(exp_mz, theo_mz, tolerance, tolerance_ppm)

        exp_labels: list[list[str]] = [[] for _ in range(len(exp_mz))]
        for theo_idx, exp_idx in enumerate(hits):
            if exp_idx >= 0:
                exp_labels[exp_idx].append(theo_names[theo_idx])

        n_exp, n_theo = len(exp_mz), len(theo_mz)
        base_peak = float(exp_int.max()) if n_exp else 1.0

        columns["mirror_peak_id"].extend(range(next_peak_id, next_peak_id + n_exp + n_theo))
        next_peak_id += n_exp + n_theo
        columns["mirror_top_id"].extend([id_idx] * n_exp + [-1] * n_theo)
        columns["mirror_bottom_id"].extend([-1] * n_exp + [id_idx] * n_theo)
        columns["mz"].extend(exp_mz.tolist() + theo_mz.tolist())
        columns["intensity"].extend(
            exp_int.tolist() + np.where(is_loss, base_peak * LOSS_HEIGHT, base_peak).tolist()
        )
        columns["matched"].extend([bool(lbls) for lbls in exp_labels] + (hits >= 0).tolist())
        columns["label"].extend(
            [" / ".join(lbls) for lbls in exp_labels]
            + [name if hit >= 0 else "" for name, hit in zip(theo_names, hits)]
        )

        ladder = ~is_loss
        matched = int((hits[ladder] >= 0).sum())
        total = int(ladder.sum())
        summary["id_idx"].append(id_idx)
        summary["matched_ions"].append(matched)
        summary["total_ions"].append(total)
        summary["coverage"].append(100.0 * matched / total if total else 0.0)
        summary["matched_losses"].append(int((hits[is_loss] >= 0).sum()))

    return (
        pl.DataFrame(columns, schema=MIRROR_SCHEMA),
        pl.DataFrame(summary, schema=SUMMARY_SCHEMA),
    )


def ensure_mirror_input(
    paths: dict,
    id_paths: dict,
    search_params: Optional[dict] = None,
    status_callback: Optional[Callable[[str], None]] = None,
    ion_types: Optional[Iterable[str]] = None,
    losses: bool = False,
    tolerance: Optional[tuple] = None,
) -> tuple[dict, bool]:
    """Write the mirror cache of a choice of ion types if it is missing or older than the IDs.

    Ions are matched within the search's fragment tolerance, or within ``tolerance``
    (``(value, ppm)``) when one is given; each tolerance has its own cache.
    Returns the mirror paths and whether the files were (re)written.
    """
    mirror_paths = get_mirror_paths(paths, ion_types, losses, tolerance)
    if mirror_cache_is_valid(mirror_paths, id_paths["identifications"]):
        return mirror_paths, False

    if status_callback:
        status_callback("Generating theoretical spectra...")
    value, ppm = tolerance if tolerance is not None else search_tolerance(search_params)
    id_df = pl.read_parquet(id_paths["identifications"])
    peaks = pl.read_parquet(paths["spectrum_plot"], columns=["scan_id", "mass", "intensity"])
    mirror_df, summary_df = build_mirror_data(
        id_df,
        peaks,
        tolerance=float(value),
        tolerance_ppm=bool(ppm),
        ion_types=ion_types,
        losses=losses,
    )
    mirror_df.write_parquet(mirror_paths["mirror"])
    summary_df.write_parquet(mirror_paths["summary"])
    return mirror_paths, True
