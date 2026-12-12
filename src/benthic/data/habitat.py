"""Habitat polygon attribute table (.dbf) inventory without rasterization or mapping.

Implements docs/specs/01-data.md §3.4 (habitat_polygons).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyogrio.raw

DEFAULT_TARGET_FIELDS: tuple[str, ...] = ("Ind", "Hab_Type", "Sed")


def inspect_habitat_dbf(
    dbf_path: str | Path,
    target_fields: tuple[str, ...] = DEFAULT_TARGET_FIELDS,
) -> dict[str, Any]:
    """Read a habitat polygon ``.dbf`` (or ``.shp``) and inventory field names & unique values."""
    path = Path(dbf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Habitat attribute table not found: {path}")

    meta, _fids, _geom, field_data = pyogrio.raw.read(str(path), read_geometry=False)
    field_names = [str(f) for f in meta["fields"]]
    lower_to_actual = {name.lower(): (idx, name) for idx, name in enumerate(field_names)}
    num_records = int(len(field_data[0])) if len(field_data) > 0 else 0

    summaries: dict[str, Any] = {}
    for target in target_fields:
        match = lower_to_actual.get(target.lower())
        if match is None:
            summaries[target] = {
                "present": False,
                "actual_field_name": None,
                "num_unique": 0,
                "value_counts": {},
            }
            continue

        col_idx, actual_name = match
        raw_col = field_data[col_idx]
        cleaned = [
            "<NULL>"
            if v is None or (isinstance(v, float) and np.isnan(v))
            else (str(v).strip() or "<EMPTY>")
            for v in raw_col
        ]
        counts = dict(Counter(cleaned).most_common())
        summaries[target] = {
            "present": True,
            "actual_field_name": actual_name,
            "num_unique": len(counts),
            "value_counts": counts,
        }

    return {
        "path": str(path),
        "filename": path.name,
        "num_records": num_records,
        "fields": field_names,
        "target_fields": summaries,
    }
