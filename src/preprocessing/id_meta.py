"""Meta values of each identification and of its first peptide hit.

Search engines and rescoring tools store their own scores and flags as meta
values (q-value, PEP, target/decoy, engine scores). ``identifications.parquet``
keeps only the main score, so this module writes them to ``id_meta.parquet``
next to it, one row per identification (``id_idx``) and one column per key.
The Identifications table shows them as extra columns when asked.

Keys of the identification are labelled "(ID)", keys of its first hit "(hit)".
Column names in the parquet are ``meta_0``, ``meta_1``, ... so that keys with
characters a table field cannot hold (``:``, ``.``, spaces) still work; the
titles are kept in ``META_TITLES_KEY`` of the file's metadata.

The file is written on first use and again when the idXML is newer, so caches
made before it existed need no rebuild.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import polars as pl
import pyarrow.parquet as pq
import pyopenms as oms

META_TITLES_KEY = b"toppview_meta_titles"


def get_meta_path(id_paths: dict) -> Path:
    """``id_meta.parquet`` in the identification cache folder."""
    return Path(id_paths["identifications"]).parent / "id_meta.parquet"


def _plain(value):
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, (int, float, str)) or value is None:
        return value
    return str(value)


def _meta_values(obj) -> Dict[str, object]:
    keys: list = []
    obj.getKeys(keys)
    out = {}
    for key in keys:
        name = key.decode() if isinstance(key, bytes) else str(key)
        out[name] = _plain(obj.getMetaValue(key))
    return out


def _column(values: List[object]) -> pl.Series:
    """One meta key as a column: numbers stay numbers, anything mixed is text."""
    present = [v for v in values if v is not None]
    if present and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
        if all(isinstance(v, int) for v in present):
            return pl.Series(values, dtype=pl.Int64)
        return pl.Series([None if v is None else float(v) for v in values], dtype=pl.Float64)
    return pl.Series([None if v is None else str(v) for v in values], dtype=pl.Utf8)


def extract_id_meta(idxml_path: Path) -> Tuple[pl.DataFrame, List[str]]:
    """Meta values per identification and the column titles.

    ``id_idx`` is the identification's position in the idXML, as in
    ``identifications.parquet``; identifications without hits are left out
    there and here. Columns follow the titles: identification keys first,
    then hit keys, each sorted by name.
    """
    protein_ids: list = []
    peptide_ids = oms.PeptideIdentificationList()
    oms.IdXMLFile().load(str(Path(idxml_path).resolve()), protein_ids, peptide_ids)

    rows: List[Tuple[int, Dict[str, object], Dict[str, object]]] = []
    id_keys: set = set()
    hit_keys: set = set()
    for idx, pep_id in enumerate(peptide_ids):
        hits = pep_id.getHits()
        if not hits:
            continue
        id_meta = _meta_values(pep_id)
        hit_meta = _meta_values(hits[0])
        id_keys.update(id_meta)
        hit_keys.update(hit_meta)
        rows.append((idx, id_meta, hit_meta))

    columns = [("id", key) for key in sorted(id_keys)] + [("hit", key) for key in sorted(hit_keys)]
    data = {"id_idx": pl.Series([idx for idx, _, _ in rows], dtype=pl.Int64)}
    titles = []
    for i, (where, key) in enumerate(columns):
        values = [(id_meta if where == "id" else hit_meta).get(key) for _, id_meta, hit_meta in rows]
        data[f"meta_{i}"] = _column(values)
        titles.append(f"{key} ({'ID' if where == 'id' else 'hit'})")
    return pl.DataFrame(data), titles


def meta_cache_is_valid(idxml_path: Path, meta_path: Path) -> bool:
    try:
        return Path(meta_path).stat().st_mtime > Path(idxml_path).stat().st_mtime
    except FileNotFoundError:
        return False


def ensure_id_meta(idxml_path: Path, id_paths: dict) -> Tuple[Path, bool]:
    """Write ``id_meta.parquet`` if it is missing or older than the idXML.

    Returns its path and whether it was (re)written.
    """
    meta_path = get_meta_path(id_paths)
    if meta_cache_is_valid(idxml_path, meta_path):
        return meta_path, False
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    frame, titles = extract_id_meta(idxml_path)
    table = frame.to_arrow()
    metadata = dict(table.schema.metadata or {})
    metadata[META_TITLES_KEY] = json.dumps(titles).encode()
    pq.write_table(table.replace_schema_metadata(metadata), meta_path)
    return meta_path, True


def read_meta_titles(meta_path: Path) -> List[str]:
    """Column titles of ``meta_0``, ``meta_1``, ... in order."""
    metadata = pq.read_schema(meta_path).metadata or {}
    raw = metadata.get(META_TITLES_KEY)
    return json.loads(raw) if raw else []
