"""Country metadata and centroid lookup derived from world.geojson and OWID data."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Tuple

from src.config import WORLD_GEOJSON_PATH


def _ring_centroid(coords: List[List[float]]) -> Tuple[float, float]:
    """Compute simple bounding-box/vertex mean centroid for a polygon outer ring."""
    if not coords:
        return 0.0, 0.0
    xs = [float(pt[0]) for pt in coords]
    ys = [float(pt[1]) for pt in coords]
    return round(sum(xs) / len(xs), 3), round(sum(ys) / len(ys), 3)


def _feature_centroid(geometry: Dict[str, Any]) -> Tuple[float, float]:
    """Compute representative (lon, lat) centroid from GeoJSON Polygon/MultiPolygon."""
    gtype = geometry.get("type", "")
    coords = geometry.get("coordinates", [])
    if gtype == "Polygon" and coords:
        return _ring_centroid(coords[0])
    if gtype == "MultiPolygon" and coords:
        # Use the largest polygon ring by vertex count for representative country center
        largest_ring = max((poly[0] for poly in coords if poly), key=len, default=[])
        return _ring_centroid(largest_ring)
    return 0.0, 0.0


# Common aliases between OWID names and Natural Earth GeoJSON names
NAME_ALIASES = {
    "United States": "USA",
    "United Kingdom": "England",
    "Russia": "Russia",
    "South Korea": "South Korea",
    "Democratic Republic of Congo": "Democratic Republic of the Congo",
    "Tanzania": "United Republic of Tanzania",
    "Czechia": "Czech Republic",
}


@lru_cache(maxsize=1)
def load_country_directory() -> List[Dict[str, Any]]:
    """Return sorted list of countries with ISO3 code and (lon, lat) centroid."""
    if not WORLD_GEOJSON_PATH.exists():
        return [
            {"iso_code": "IND", "name": "India", "lon": 78.96, "lat": 20.59},
            {"iso_code": "USA", "name": "United States", "lon": -95.71, "lat": 37.09},
            {"iso_code": "GBR", "name": "United Kingdom", "lon": -3.43, "lat": 55.37},
            {"iso_code": "BRA", "name": "Brazil", "lon": -51.92, "lat": -14.23},
            {"iso_code": "DEU", "name": "Germany", "lon": 10.45, "lat": 51.16},
            {"iso_code": "JPN", "name": "Japan", "lon": 138.25, "lat": 36.20},
        ]

    geo = json.loads(WORLD_GEOJSON_PATH.read_text(encoding="utf-8"))
    countries: List[Dict[str, Any]] = []
    seen = set()
    for feat in geo.get("features", []):
        iso = str(feat.get("id", "")).strip()
        props = feat.get("properties", {})
        name = str(props.get("name", iso)).strip()
        if name == "USA":
            name = "United States"
        elif name == "England":
            name = "United Kingdom"
        if not iso or iso in seen:
            continue
        seen.add(iso)
        lon, lat = _feature_centroid(feat.get("geometry", {}))
        countries.append(
            {
                "iso_code": iso,
                "name": name,
                "lon": lon,
                "lat": lat,
            }
        )

    countries.sort(key=lambda c: c["name"])
    return countries


def resolve_country(country_name_or_iso: str) -> Dict[str, Any]:
    """Resolve a country name or ISO code to canonical metadata + coordinates."""
    query = country_name_or_iso.strip().lower()
    directory = load_country_directory()
    for entry in directory:
        if entry["name"].lower() == query or entry["iso_code"].lower() == query:
            return entry
    alias = NAME_ALIASES.get(country_name_or_iso.strip(), "").lower()
    if alias:
        for entry in directory:
            if entry["name"].lower() == alias:
                return entry
    return {"iso_code": "IND", "name": country_name_or_iso.strip() or "India", "lon": 78.96, "lat": 20.59}
