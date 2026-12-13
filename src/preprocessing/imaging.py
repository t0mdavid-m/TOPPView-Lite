"""Mass spectrometry imaging (imzML).

An imzML file (with its binary ``.ibd`` beside it) holds one spectrum per
pixel. It is read with pyOpenMS' ``ImzMLFile`` and written as an mzML file
into the workspace's mzML folder, so every panel of the viewer works on it:
each pixel becomes a spectrum whose retention time is its index (imzML has no
retention time) and which keeps its position as the user parameters
``imzml:x`` / ``imzml:y``. Extraction copies these into the ``pixel_x`` /
``pixel_y`` columns of ``metadata.parquet``.

The ion image panel then shows, per pixel, the summed intensity of every peak
(TIC image) or of the peaks within a tolerance of one m/z (ion image).
"""

import hashlib
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import polars as pl

IMZML_DIR_NAME = "imzML-files"
PIXEL_COLUMNS = ("pixel_x", "pixel_y")
DEFAULT_PPM = 10.0


def imzml_dir(workspace: Path) -> Path:
    return Path(workspace, IMZML_DIR_NAME)


def find_pairs(directory: Path) -> Dict[str, Dict[str, Optional[Path]]]:
    """The imzML files of a folder by stem, with their .ibd (None if missing)."""
    found: Dict[str, Dict[str, Optional[Path]]] = {}
    if not directory.exists():
        return found
    for path in sorted(directory.iterdir()):
        suffix = path.suffix.lower()
        if suffix not in (".imzml", ".ibd"):
            continue
        entry = found.setdefault(path.stem, {"imzML": None, "ibd": None})
        entry["imzML" if suffix == ".imzml" else "ibd"] = path
    return found


def convert_imzml_to_mzml(imzml_path: Path, mzml_path: Path) -> int:
    """Write an imzML file (its .ibd beside it) as mzML. Returns the pixel count.

    Each pixel's spectrum gets its index as retention time (seconds) and at
    least MS level 1 (the reader leaves 0); peaks of zero intensity, which
    some centroiders leave, are dropped.
    """
    from pyopenms import ImzMLFile, MSImagingExperiment, MzMLFile

    imaging = MSImagingExperiment()
    ImzMLFile().load(str(Path(imzml_path).resolve()), imaging)
    exp = imaging.getMSExperiment()
    spectra = exp.getSpectra()
    if not spectra:
        raise ValueError(f"{Path(imzml_path).name} holds no spectra")
    for index, spectrum in enumerate(spectra):
        spectrum.setRT(float(index))
        if spectrum.getMSLevel() < 1:
            spectrum.setMSLevel(1)
        _, intensity = spectrum.get_peaks()
        keep = np.asarray(intensity) > 0
        if len(keep) and not keep.all():
            # select() keeps the float data arrays aligned with the peaks
            spectrum.select(np.flatnonzero(keep).tolist())
    exp.setSpectra(spectra)
    mzml_path.parent.mkdir(parents=True, exist_ok=True)
    MzMLFile().store(str(mzml_path), exp)
    return len(spectra)


def convert_pairs(workspace: Path, mzml_dir: Path) -> List[str]:
    """Convert every complete imzML/ibd pair without a newer mzML. Returns messages."""
    messages = []
    for stem, pair in find_pairs(imzml_dir(workspace)).items():
        if pair["imzML"] is None or pair["ibd"] is None:
            missing = ".ibd" if pair["ibd"] is None else ".imzML"
            messages.append(f"{stem}: waiting for its {missing} file")
            continue
        target = mzml_dir / f"{stem}.mzML"
        newest = max(pair["imzML"].stat().st_mtime, pair["ibd"].stat().st_mtime)
        if target.exists() and target.stat().st_mtime >= newest:
            continue
        try:
            pixels = convert_imzml_to_mzml(pair["imzML"], target)
        except Exception as err:  # the reader raises plain RuntimeErrors
            messages.append(f"{stem}: could not be read ({err})")
            continue
        messages.append(f"{stem}: {pixels:,} pixels added as {target.name}")
    return messages


def pixel_position(spectrum) -> tuple:
    """(x, y) of an imaging spectrum, or (-1, -1) for any other spectrum."""
    if spectrum.metaValueExists("imzml:x") and spectrum.metaValueExists("imzml:y"):
        return int(spectrum.getMetaValue("imzml:x")), int(spectrum.getMetaValue("imzml:y"))
    return -1, -1


def has_pixels(paths: dict) -> bool:
    """True when the file's spectra are pixels of an image."""
    metadata = paths["metadata"]
    if not metadata.exists():
        return False
    frame = pl.scan_parquet(metadata)
    if "pixel_x" not in frame.collect_schema().names():
        return False
    return frame.filter(pl.col("pixel_x") >= 0).select(pl.len()).collect().item() > 0


def mz_window(mz: float, ppm: float) -> tuple:
    delta = abs(mz) * ppm * 1e-6
    return mz - delta, mz + delta


def ion_image_name(mz: Optional[float], ppm: float) -> str:
    """File stem / cache id part of one image (``tic`` for the TIC image)."""
    if mz is None:
        return "tic"
    return f"mz{mz:.4f}_ppm{ppm:g}".replace(".", "p")


def create_ion_image(paths: dict, mz: Optional[float], ppm: float = DEFAULT_PPM) -> Path:
    """Write one image (``scan_id``, ``pixel_x``, ``pixel_y``, ``intensity``).

    With ``mz`` None the intensity is the pixel's summed intensity (TIC),
    else the summed intensity of its peaks within ``ppm`` of ``mz``. Every
    pixel is listed, those without such a peak with 0. Written once per
    image next to the other component inputs.
    """
    out = paths["heatmap_input"].parent / f"ion_image_{ion_image_name(mz, ppm)}.parquet"
    if out.exists() and out.stat().st_mtime >= paths["peaks"].stat().st_mtime:
        return out
    pixels = (
        pl.scan_parquet(paths["metadata"])
        .filter(pl.col("pixel_x") >= 0)
        .select("scan_id", *PIXEL_COLUMNS)
    )
    peaks = pl.scan_parquet(paths["peaks"])
    if mz is not None:
        lo, hi = mz_window(mz, ppm)
        peaks = peaks.filter(pl.col("mass").is_between(lo, hi))
    sums = peaks.group_by("scan_id").agg(
        pl.col("intensity").cast(pl.Float64).sum().alias("intensity")
    )
    image = (
        pixels.join(sums, on="scan_id", how="left")
        .with_columns(pl.col("intensity").fill_null(0.0))
        .sort("scan_id")
        .collect()
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    image.write_parquet(out)
    return out


def peak_mz(paths: dict, peak_id: Optional[int]) -> Optional[float]:
    """m/z of a peak by its ``peak_id``, or None."""
    if peak_id is None:
        return None
    row = (
        pl.scan_parquet(paths["peaks"])
        .filter(pl.col("peak_id") == int(peak_id))
        .select("mass")
        .collect()
    )
    return float(row["mass"][0]) if row.height else None


MEAN_SPECTRUM_BIN_PPM = 5.0
# A peak of the mean spectrum is identified by its m/z in units of 1e-6, so a
# selection names its m/z directly
MEAN_PEAK_SCALE = 1_000_000


def mean_spectrum_name(bin_ppm: float) -> str:
    return f"mean_spectrum_ppm{bin_ppm:g}".replace(".", "p")


def create_mean_spectrum(paths: dict, bin_ppm: float = MEAN_SPECTRUM_BIN_PPM) -> Path:
    """Write the mean and maximum spectrum over every pixel of an imaging file.

    Peaks are binned on an m/z grid ``bin_ppm`` wide (bins grow with m/z). Each
    bin with a peak gives a row with ``peak_id`` (its m/z × ``MEAN_PEAK_SCALE``,
    see ``mean_peak_mz``), ``mz`` (the intensity-weighted m/z of its peaks),
    ``mean`` (summed intensity divided by the number of pixels) and ``max``
    (the highest intensity in any pixel). Written once per bin width.
    """
    out = paths["heatmap_input"].parent / f"{mean_spectrum_name(bin_ppm)}.parquet"
    if out.exists() and out.stat().st_mtime >= paths["peaks"].stat().st_mtime:
        return out
    pixels = (
        pl.scan_parquet(paths["metadata"])
        .filter(pl.col("pixel_x") >= 0)
        .select("scan_id")
        .collect()
    )
    n_pixels = max(pixels.height, 1)
    peaks = (
        pl.scan_parquet(paths["peaks"])
        .join(pixels.lazy(), on="scan_id", how="semi")
        .filter(pl.col("intensity") > 0)
        .select(pl.col("mass").cast(pl.Float64), pl.col("intensity").cast(pl.Float64))
    )
    min_mz = peaks.select(pl.col("mass").min()).collect().item()
    out.parent.mkdir(parents=True, exist_ok=True)
    if min_mz is None:
        pl.DataFrame(
            schema={"peak_id": pl.Int64, "mz": pl.Float64, "mean": pl.Float64, "max": pl.Float64}
        ).write_parquet(out)
        return out
    step = float(np.log1p(bin_ppm * 1e-6))
    spectrum = (
        peaks.with_columns(
            ((pl.col("mass") / min_mz).log() / step).floor().cast(pl.Int64).alias("bin")
        )
        .group_by("bin")
        .agg(
            ((pl.col("mass") * pl.col("intensity")).sum() / pl.col("intensity").sum()).alias("mz"),
            (pl.col("intensity").sum() / n_pixels).alias("mean"),
            pl.col("intensity").max().alias("max"),
        )
        .with_columns((pl.col("mz") * MEAN_PEAK_SCALE).round().cast(pl.Int64).alias("peak_id"))
        .select("peak_id", "mz", "mean", "max")
        .sort("mz")
        .collect()
    )
    spectrum.write_parquet(out)
    return out


def mean_peak_mz(peak_id: Optional[int]) -> Optional[float]:
    """m/z of a peak of the mean spectrum by its ``peak_id``, or None."""
    if peak_id is None:
        return None
    return int(peak_id) / MEAN_PEAK_SCALE


# Colors of the ions of an overlay, in the order they are added
OVERLAY_COLORS = (
    (255, 60, 60),    # red
    (60, 255, 60),    # green
    (80, 140, 255),   # blue
    (255, 200, 50),   # amber
    (255, 80, 220),   # magenta
    (80, 240, 240),   # cyan
    (255, 140, 60),   # orange
    (180, 100, 255),  # violet
)


def overlay_color(index: int) -> str:
    """CSS color of the ``index``-th ion of an overlay."""
    r, g, b = OVERLAY_COLORS[index % len(OVERLAY_COLORS)]
    return f"#{r:02x}{g:02x}{b:02x}"


def create_ion_overlay(paths: dict, ions: List[tuple]) -> Path:
    """Write the overlay of several ion images (one color per ion).

    ``ions`` lists ``(mz, ppm)`` or ``(mz, ppm, color)``, ``color`` an index
    into ``OVERLAY_COLORS`` (default: the ion's position). Each ion image is
    scaled to its 99th percentile (its strongest pixels saturate), tinted with
    its color and the colors are added. Columns: ``scan_id``,
    ``pixel_x``, ``pixel_y``, ``intensity`` (the scaled images summed) and
    ``color`` (a CSS color). Written once per list of ions.
    """
    ions = [(*ion[:2], ion[2] if len(ion) > 2 else i) for i, ion in enumerate(ions)]
    key = ";".join(f"{ion_image_name(float(mz), float(ppm))}c{c}" for mz, ppm, c in ions)
    digest = hashlib.sha1(key.encode()).hexdigest()[:12]
    out = paths["heatmap_input"].parent / f"ion_overlay_{digest}.parquet"
    if out.exists() and out.stat().st_mtime >= paths["peaks"].stat().st_mtime:
        return out
    base = None
    rgb = None
    total = None
    for mz, ppm, color in ions:
        image = pl.read_parquet(create_ion_image(paths, float(mz), float(ppm)))
        if base is None:
            base = image.select("scan_id", *PIXEL_COLUMNS)
            rgb = np.zeros((image.height, 3))
            total = np.zeros(image.height)
        values = image["intensity"].to_numpy().astype(float)
        top = np.percentile(values, 99) if values.size else 0.0
        if top <= 0:
            top = values.max() if values.size else 0.0
        scaled = np.clip(values / top, 0.0, 1.0) if top > 0 else np.zeros_like(values)
        rgb += scaled[:, None] * np.array(OVERLAY_COLORS[color % len(OVERLAY_COLORS)])
        total += scaled
    if base is None:
        raise ValueError("an overlay needs at least one ion")
    channels = np.clip(np.rint(rgb), 0, 255).astype(int)
    colors = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in channels]
    overlay = base.with_columns(
        pl.Series("intensity", total), pl.Series("color", colors)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    overlay.write_parquet(out)
    return out
