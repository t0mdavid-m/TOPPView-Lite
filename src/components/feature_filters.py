"""Filters of the features table: charge, intensity, quality, RT and m/z.

They are openms-insight ``Table`` options (``filter_presets`` and
``numeric_filters``, from 0.7.6) and part of the table's cache
configuration, so a change here needs a new cache id in ``create_feature_table``.
"""

import inspect
from typing import Any, Dict

from openms_insight import Table


def _table_accepts(name: str) -> bool:
    return name in inspect.signature(Table.__init__).parameters


def feature_table_filters() -> Dict[str, Any]:
    """Filter dialog options of the features table.

    Ready-made filters by charge, and thresholds for intensity, quality, RT
    and m/z. No options when the installed openms-insight predates them.
    """
    if not _table_accepts("filter_presets"):
        return {}
    presets = [
        {"id": "z1", "label": "Singly charged (z = 1)", "column": "charge", "op": "==", "value": 1},
        {"id": "z2plus", "label": "Multiply charged (z ≥ 2)", "column": "charge", "op": ">=",
         "value": 2, "help": "Typical for peptides"},
        {"id": "z_unknown", "label": "Charge unknown (z = 0)", "column": "charge", "op": "==",
         "value": 0},
    ]
    numeric = {
        "intensity": {"op": ">=", "suggestions": [
            {"value": 1e5, "label": "≥ 1e5"},
            {"value": 1e6, "label": "≥ 1e6"},
            {"value": 1e7, "label": "≥ 1e7"},
        ]},
        "quality": {"op": ">=", "suggestions": [0.5, 0.8, 0.9]},
        "charge": {"op": ">=", "suggestions": [1, 2, 3, 5]},
        "rt": {"op": ">="},
        "mz": {"op": ">="},
    }
    return {"filter_presets": presets, "numeric_filters": numeric}
