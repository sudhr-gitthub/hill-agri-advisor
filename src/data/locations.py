"""Location registry and Open-Meteo elevation lookup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

import config

DEFAULT_LOCATIONS: list[dict[str, Any]] = [
    {
        "id": "coimbatore",
        "name": "Coimbatore",
        "lat": 11.0168,
        "lon": 76.9558,
        "district": "Coimbatore",
        "type": "plain",
    },
    {
        "id": "ooty",
        "name": "Ooty",
        "lat": 11.4064,
        "lon": 76.6932,
        "district": "Nilgiris",
        "type": "hill",
    },
    {
        "id": "coonoor",
        "name": "Coonoor",
        "lat": 11.3530,
        "lon": 76.7959,
        "district": "Nilgiris",
        "type": "hill",
    },
    {
        "id": "kodaikanal",
        "name": "Kodaikanal",
        "lat": 10.2381,
        "lon": 77.4892,
        "district": "Dindigul",
        "type": "hill",
    },
    {
        "id": "yercaud",
        "name": "Yercaud",
        "lat": 11.7753,
        "lon": 78.2092,
        "district": "Salem",
        "type": "hill",
    },
    {
        "id": "kolli_hills",
        "name": "Kolli Hills",
        "lat": 11.2467,
        "lon": 78.3367,
        "district": "Namakkal",
        "type": "hill",
    },
    {
        "id": "valparai",
        "name": "Valparai",
        "lat": 10.3270,
        "lon": 76.9510,
        "district": "Coimbatore",
        "type": "hill",
    },
]


def fetch_elevation_m(lat: float, lon: float) -> float:
    """Fetch elevation in metres from Open-Meteo Elevation API."""
    resp = requests.get(
        config.OPEN_METEO_ELEVATION_URL,
        params={"latitude": lat, "longitude": lon},
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    elevations = payload.get("elevation")
    if not elevations:
        raise ValueError(f"No elevation returned for ({lat}, {lon}): {payload}")
    return round(float(elevations[0]), 1)


def build_locations_json(
    dest: Path = config.LOCATIONS_JSON, force: bool = False
) -> list[dict[str, Any]]:
    """Create or load locations.json with elevations from Open-Meteo."""
    if dest.exists() and not force:
        return load_locations(dest)

    records: list[dict[str, Any]] = []
    for loc in DEFAULT_LOCATIONS:
        elev = fetch_elevation_m(loc["lat"], loc["lon"])
        records.append(
            {
                "id": loc["id"],
                "name": loc["name"],
                "lat": loc["lat"],
                "lon": loc["lon"],
                "district": loc["district"],
                "elevation_m": elev,
                "type": loc["type"],
            }
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def load_locations(path: Path = config.LOCATIONS_JSON) -> list[dict[str, Any]]:
    """Load locations from JSON so new locations only require editing the JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data)


def get_location_by_id(location_id: str, path: Path = config.LOCATIONS_JSON) -> dict[str, Any]:
    """Return a single location dictionary by its id."""
    for loc in load_locations(path):
        if loc["id"] == location_id:
            return loc
    raise KeyError(f"Unknown location_id: {location_id}")


def main() -> int:
    locs = build_locations_json()
    for loc in locs:
        print(f"{loc['id']:12s} | {loc['name']:12s} | {loc['type']:5s} | {loc['elevation_m']} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
