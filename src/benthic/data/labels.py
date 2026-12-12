"""SeafloorCharacter label decoding and VAT (.tif.vat.dbf) cross-validation.

Implements docs/specs/01-data.md §3.2 (Cochrane, 2008).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyogrio.raw
import rasterio

from benthic.common import load_config

DISK_NODATA: int = 255
MEMORY_IGNORE_INDEX: int = -1
MOD_DIVISOR: int = 10


def verify_vat_dbf(vat_path: str | Path) -> list[dict[str, int]]:
    """Read a ``.tif.vat.dbf`` table and verify ``VALUE % 10 == SUBSTRATE`` for every row.

    Raises:
        FileNotFoundError: If ``vat_path`` does not exist.
        ValueError: If required columns are missing or any row violates ``VALUE % 10 == SUBSTRATE``.
    """
    path = Path(vat_path)
    if not path.is_file():
        raise FileNotFoundError(f"VAT table not found: {path}")

    meta, _fids, _geom, field_data = pyogrio.raw.read(str(path), read_geometry=False)
    field_names = [str(f) for f in meta["fields"]]
    lower_to_idx = {name.lower(): idx for idx, name in enumerate(field_names)}

    if "value" not in lower_to_idx or "substrate" not in lower_to_idx:
        raise ValueError(
            f"VAT {path} must contain VALUE and SUBSTRATE columns; found {field_names}."
        )

    values = field_data[lower_to_idx["value"]]
    substrates = field_data[lower_to_idx["substrate"]]

    rows: list[dict[str, int]] = []
    mismatches: list[tuple[int, int]] = []
    for raw_val, raw_sub in zip(values, substrates, strict=True):
        val_int = int(raw_val)
        sub_int = int(raw_sub)
        if val_int % MOD_DIVISOR != sub_int:
            mismatches.append((val_int, sub_int))
        rows.append({"VALUE": val_int, "SUBSTRATE": sub_int})

    if mismatches:
        raise ValueError(
            f"VAT mismatch in {path}: expected VALUE % 10 == SUBSTRATE, "
            f"mismatched pairs (VALUE, SUBSTRATE) = {mismatches}."
        )
    return rows


def _resolve_block_override(
    label_map: dict[str, Any],
    block_name: str | None = None,
    src_path: Path | None = None,
) -> dict[str, Any]:
    """Return optional ``block_overrides`` entry matching ``block_name`` or ``src_path``."""
    overrides = label_map.get("block_overrides") or {}
    if not isinstance(overrides, dict):
        return {}
    if block_name is not None:
        entry = overrides.get(block_name)
        return entry if isinstance(entry, dict) else {}
    if src_path is not None:
        parts = set(src_path.parts)
        for key, entry in overrides.items():
            if key in parts and isinstance(entry, dict):
                return entry
    return {}


def decode_label_array(
    raw_values: np.ndarray,
    label_map: dict[str, Any],
    raw_nodata: float | int | None = None,
    block_name: str | None = None,
) -> np.ndarray:
    """Decode raw SeafloorCharacter ``VALUE`` pixels into disk class IDs (uint8, nodata=255)."""
    disk_nodata = int(label_map.get("label_file", {}).get("nodata", DISK_NODATA))
    nodata_values = label_map.get("raw_decoding", {}).get("nodata_values", [0, 255])
    substrate_to_class = {
        int(k): int(v) for k, v in label_map["substrate_to_class"].items()
    }
    block_override = _resolve_block_override(label_map, block_name=block_name)
    ignore_substrates = {int(c) for c in block_override.get("ignore_substrate", [])}
    for ign in ignore_substrates:
        substrate_to_class.pop(ign, None)

    arr = np.asarray(raw_values)
    out = np.full(arr.shape, disk_nodata, dtype=np.uint8)

    valid = np.ones(arr.shape, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        valid &= np.isfinite(arr)
    if raw_nodata is not None:
        if isinstance(raw_nodata, float) and np.isnan(raw_nodata):
            valid &= ~np.isnan(arr)
        else:
            valid &= arr != raw_nodata

    for nd_val in nodata_values:
        valid &= arr != nd_val
    valid &= arr >= 0

    if not np.any(valid):
        return out

    valid_vals = arr[valid].astype(np.int64, copy=False)
    substrates = valid_vals % MOD_DIVISOR

    decoded_valid = np.full(valid_vals.shape, disk_nodata, dtype=np.uint8)
    for sub_code, cls_id in substrate_to_class.items():
        decoded_valid[substrates == sub_code] = np.uint8(cls_id)

    out[valid] = decoded_valid
    return out


def disk_to_memory_labels(
    disk_labels: np.ndarray,
    disk_nodata: int = DISK_NODATA,
    ignore_index: int = MEMORY_IGNORE_INDEX,
) -> np.ndarray:
    """Convert disk ``uint8`` labels (nodata=255) to in-memory ``int64`` labels (ignore=-1)."""
    arr = np.asarray(disk_labels)
    out = arr.astype(np.int64, copy=True)
    out[arr == disk_nodata] = ignore_index
    return out


def decode_label_raster(
    src_tif_path: str | Path,
    label_map_path: str | Path,
    vat_path: str | Path | None = None,
    out_tif_path: str | Path | None = None,
    block_name: str | None = None,
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, int]]]:
    """Verify VAT, decode a native-resolution (2 m) SeafloorCharacter GeoTIFF, and return array.

    Args:
        src_tif_path: Path to raw SeafloorCharacter GeoTIFF.
        label_map_path: Path to ``configs/label_map.yaml``.
        vat_path: Optional explicit path to ``.tif.vat.dbf``; defaults to ``<src>.vat.dbf``.
        out_tif_path: Optional path to write the decoded uint8 GeoTIFF.
        block_name: Optional block name for ``block_overrides`` (inferred from path if omitted).

    Returns:
        Tuple of ``(decoded_uint8_array, updated_rasterio_profile, vat_rows)``.
    """
    src_path = Path(src_tif_path)
    resolved_vat = (
        Path(vat_path)
        if vat_path is not None
        else Path(f"{src_path}.vat.dbf")
    )
    vat_rows = verify_vat_dbf(resolved_vat)
    label_map = load_config(label_map_path)
    disk_nodata = int(label_map.get("label_file", {}).get("nodata", DISK_NODATA))

    resolved_block = block_name
    if resolved_block is None:
        overrides = label_map.get("block_overrides") or {}
        if isinstance(overrides, dict):
            parts = set(src_path.parts)
            for key in overrides:
                if key in parts:
                    resolved_block = str(key)
                    break

    with rasterio.open(src_path) as src:
        raw = src.read(1)
        profile = src.profile.copy()
        raw_nodata = src.nodata

    decoded = decode_label_array(
        raw,
        label_map=label_map,
        raw_nodata=raw_nodata,
        block_name=resolved_block,
    )
    profile.update(dtype="uint8", count=1, nodata=disk_nodata)

    if out_tif_path is not None:
        out_p = Path(out_tif_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_p, "w", **profile) as dst:
            dst.write(decoded, 1)

    return decoded, profile, vat_rows
