"""Crop knowledge base loader and schema validator for all 32 crops."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import config

REQUIRED_KNOWLEDGE_FIELDS = [
    "N_req_kg_ha",
    "P2O5_req_kg_ha",
    "K2O_req_kg_ha",
    "season",
    "best_sowing_months",
    "stage_days",
    "total_water_mm",
    "ph_min",
    "ph_max",
    "min_safe_temp_c",
    "erosion_practices",
    "source_url",
    "notes",
]


@lru_cache(maxsize=1)
def load_crop_knowledge(path: Path = config.CROP_KNOWLEDGE_JSON) -> dict[str, dict[str, Any]]:
    """Load and validate crop_knowledge.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for crop, entry in data.items():
        for field in REQUIRED_KNOWLEDGE_FIELDS:
            if field not in entry:
                raise ValueError(f"Crop '{crop}' missing required field '{field}'")
    return data


def get_crop_info(crop: str, path: Path = config.CROP_KNOWLEDGE_JSON) -> dict[str, Any]:
    """Return agronomic knowledge for a single crop (case-insensitive)."""
    kb = load_crop_knowledge(path)
    key = crop.strip().lower()
    if key not in kb:
        raise KeyError(f"Crop '{crop}' not found in crop_knowledge.json")
    return kb[key]
