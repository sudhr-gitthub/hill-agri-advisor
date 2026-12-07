"""Tests for location JSON loading and dynamic extensibility."""

import json
from pathlib import Path

from src.data.locations import get_location_by_id, load_locations


def test_load_locations_and_extensibility(tmp_path: Path) -> None:
    sample = [
        {
            "id": "test_hill",
            "name": "Test Hill",
            "lat": 11.1,
            "lon": 76.8,
            "district": "Nilgiris",
            "elevation_m": 1650.0,
            "type": "hill",
        }
    ]
    json_path = tmp_path / "locations.json"
    json_path.write_text(json.dumps(sample), encoding="utf-8")

    loaded = load_locations(json_path)
    assert len(loaded) == 1
    assert get_location_by_id("test_hill", json_path)["elevation_m"] == 1650.0
