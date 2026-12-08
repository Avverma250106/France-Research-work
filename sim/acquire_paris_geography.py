"""Acquire and select a reproducible six-site Paris Belib station snapshot."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BELIB_DATASET = (
    "belib-points-de-recharge-pour-vehicules-electriques-donnees-statiques"
)
ARRONDISSEMENTS_DATASET = "arrondissements"
PARIS_API = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets"
BELIB_SOURCE_URL = (
    "https://opendata.paris.fr/explore/dataset/"
    "belib-points-de-recharge-pour-vehicules-electriques-donnees-statiques/"
)
ARRONDISSEMENTS_SOURCE_URL = (
    "https://opendata.paris.fr/explore/dataset/arrondissements/"
)

# Keep the previous actor index order while assigning each actor to a distinct
# real Paris site in the corresponding broad part of the city.
AGENT_TARGETS = (
    ("belib_site_01", 2.385, 48.839),
    ("belib_site_02", 2.368, 48.867),
    ("belib_site_03", 2.326, 48.835),
    ("belib_site_04", 2.268, 48.872),
    ("belib_site_05", 2.322, 48.889),
    ("belib_site_06", 2.375, 48.823),
)
LEGACY_FORECAST_ENTITY_IDS = (
    "paris_bercy",
    "paris_republique",
    "paris_montparnasse",
    "paris_la_defense",
    "paris_batignolles",
    "paris_ivry",
)

# Preserve the existing modeled one-hour limits. Belib point-level nominal
# power is retained as metadata and is not treated as verified site capacity.
MODELED_SITE_CAPACITIES_KW = (120.0, 100.0, 160.0, 90.0, 75.0, 110.0)
MIN_SITE_SEPARATION_METERS = 1500.0
MAX_SITE_COORDINATE_SPREAD_METERS = 30.0
PAGE_SIZE = 100


def _request_json(url: str) -> dict[str, Any]:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": "ParisEVTwin/1.0",
        },
    )
    with urlopen(request, timeout=60) as response:
        body = response.read()
        if response.headers.get("Content-Encoding", "").casefold() == "gzip":
            body = gzip.decompress(body)
    payload = json.loads(body.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object from {url}.")
    return payload


def fetch_dataset_records(dataset_id: str) -> list[dict[str, Any]]:
    """Fetch every page from the official Paris Data Explore API."""
    records: list[dict[str, Any]] = []
    offset = 0
    expected_total: int | None = None
    while expected_total is None or offset < expected_total:
        query = urlencode({"limit": PAGE_SIZE, "offset": offset})
        payload = _request_json(
            f"{PARIS_API}/{dataset_id}/records?{query}"
        )
        total = payload.get("total_count")
        page = payload.get("results")
        if not isinstance(total, int) or not isinstance(page, list):
            raise ValueError(f"Unexpected records response for dataset {dataset_id}.")
        if expected_total is not None and total != expected_total:
            raise ValueError(
                f"Dataset {dataset_id} changed while paginating "
                f"({expected_total} to {total} records). Retry the acquisition."
            )
        expected_total = total
        if not page and offset < expected_total:
            raise RuntimeError(
                f"Paris Data returned an empty page at offset {offset} of "
                f"{expected_total} for {dataset_id}."
            )
        records.extend(page)
        offset += len(page)
    if len(records) != expected_total:
        raise ValueError(
            f"Incomplete dataset {dataset_id}: received {len(records)} "
            f"of {expected_total} records."
        )
    return records


def _geometry(feature: Mapping[str, Any]) -> Mapping[str, Any]:
    geometry = feature.get("geometry", feature)
    if not isinstance(geometry, Mapping):
        raise ValueError("Administrative boundary has no geometry object.")
    return geometry


def _point_in_ring(lon: float, lat: float, ring: Sequence[Sequence[float]]) -> bool:
    inside = False
    if len(ring) < 4:
        return False
    previous_lon, previous_lat = ring[-1]
    for current_lon, current_lat in ring:
        cross = (lon - previous_lon) * (current_lat - previous_lat) - (
            lat - previous_lat
        ) * (current_lon - previous_lon)
        if abs(cross) < 1e-12 and (
            min(previous_lon, current_lon) - 1e-12
            <= lon
            <= max(previous_lon, current_lon) + 1e-12
            and min(previous_lat, current_lat) - 1e-12
            <= lat
            <= max(previous_lat, current_lat) + 1e-12
        ):
            return True
        if (current_lat > lat) != (previous_lat > lat):
            crossing_lon = (
                (previous_lon - current_lon)
                * (lat - current_lat)
                / (previous_lat - current_lat)
                + current_lon
            )
            if lon < crossing_lon:
                inside = not inside
        previous_lon, previous_lat = current_lon, current_lat
    return inside


def point_in_boundary(
    lon: float, lat: float, boundary_features: Iterable[Mapping[str, Any]]
) -> bool:
    """Return whether a WGS84 point lies in the union of boundary features."""
    for feature in boundary_features:
        geometry = _geometry(feature)
        geometry_type = geometry.get("type")
        coordinates = geometry.get("coordinates")
        if not isinstance(coordinates, list):
            continue
        polygons = (
            [coordinates]
            if geometry_type == "Polygon"
            else coordinates
            if geometry_type == "MultiPolygon"
            else []
        )
        for polygon in polygons:
            if (
                polygon
                and _point_in_ring(lon, lat, polygon[0])
                and not any(
                    _point_in_ring(lon, lat, hole) for hole in polygon[1:]
                )
            ):
                return True
    return False


def _distance_meters(
    lon1: float, lat1: float, lon2: float, lat2: float
) -> float:
    mean_latitude = math.radians((lat1 + lat2) / 2.0)
    return math.hypot(
        (lon1 - lon2) * 111_320.0 * math.cos(mean_latitude),
        (lat1 - lat2) * 111_320.0,
    )


def _number_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def active_station_sites(
    records: Iterable[Mapping[str, Any]],
    boundary_features: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Group in-service charging points by station and validate their sites."""
    active_by_station: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if str(record.get("statut_pdc", "")).strip().casefold() != "en service":
            continue
        station_id = str(record.get("id_station_local", "")).strip()
        if station_id:
            active_by_station[station_id].append(record)

    sites: list[dict[str, Any]] = []
    for station_id, points in sorted(active_by_station.items()):
        valid_points = [
            point
            for point in points
            if isinstance(point.get("coordonneesxy"), Mapping)
            and point["coordonneesxy"].get("lon") is not None
            and point["coordonneesxy"].get("lat") is not None
        ]
        if not valid_points:
            continue
        coordinates = [
            (
                float(point["coordonneesxy"]["lon"]),
                float(point["coordonneesxy"]["lat"]),
            )
            for point in valid_points
        ]
        if any(
            not (-180 <= lon <= 180 and -90 <= lat <= 90)
            for lon, lat in coordinates
        ):
            continue
        lon = sum(point[0] for point in coordinates) / len(coordinates)
        lat = sum(point[1] for point in coordinates) / len(coordinates)
        if max(
            _distance_meters(lon, lat, point_lon, point_lat)
            for point_lon, point_lat in coordinates
        ) > MAX_SITE_COORDINATE_SPREAD_METERS:
            continue
        if not point_in_boundary(lon, lat, boundary_features):
            continue

        pdc_records: dict[str, Mapping[str, Any]] = {}
        for point in valid_points:
            pdc_id = str(point.get("id_pdc_local", "")).strip()
            if pdc_id:
                pdc_records[pdc_id] = point
        if not pdc_records:
            continue
        representative = valid_points[0]
        sites.append(
            {
                "id_station_local": station_id,
                "nom_station": representative.get("nom_station"),
                "adresse_station": representative.get("adresse_station"),
                "arrondissement": representative.get("arrondissement"),
                "lon": lon,
                "lat": lat,
                "active_pdc_ids": sorted(pdc_records),
                "n_points": len(pdc_records),
                "power_ratings_kw_by_pdc": {
                    pdc_id: _number_or_none(
                        pdc_records[pdc_id].get("puissance_nominale")
                    )
                    for pdc_id in sorted(pdc_records)
                },
                "source_data_update_dates": sorted(
                    {
                        str(point["date_maj"])
                        for point in valid_points
                        if point.get("date_maj")
                    }
                ),
            }
        )
    return sites


def select_six_sites(
    candidates: Sequence[Mapping[str, Any]],
    *,
    min_separation_meters: float = MIN_SITE_SEPARATION_METERS,
    targets: Sequence[tuple[str, float, float]] = AGENT_TARGETS,
) -> list[dict[str, Any]]:
    """Choose one distinct site nearest each fixed actor-index target."""
    if len(targets) != 6:
        raise ValueError("Exactly six actor targets are required.")
    selected: list[dict[str, Any]] = []
    for internal_id, target_lon, target_lat in targets:
        ranked = sorted(
            candidates,
            key=lambda site: (
                _distance_meters(
                    float(site["lon"]),
                    float(site["lat"]),
                    target_lon,
                    target_lat,
                ),
                str(site["id_station_local"]),
            ),
        )
        choice = next(
            (
                site
                for site in ranked
                if all(
                    site["id_station_local"] != chosen["source_station_id"]
                    and _distance_meters(
                        float(site["lon"]),
                        float(site["lat"]),
                        float(chosen["lon"]),
                        float(chosen["lat"]),
                    )
                    >= min_separation_meters
                    for chosen in selected
                )
            ),
            None,
        )
        if choice is None:
            raise ValueError(
                f"Could not select six distinct sites at least "
                f"{min_separation_meters:.0f} m apart; blocked at {internal_id}."
            )
        selected.append(
            {
                "id": internal_id,
                "entity_id": LEGACY_FORECAST_ENTITY_IDS[len(selected)],
                "legacy_forecast_entity_id": (
                    LEGACY_FORECAST_ENTITY_IDS[len(selected)]
                ),
                "agent_index": len(selected),
                "source_station_id": choice["id_station_local"],
                "source_station_name": choice["nom_station"],
                "label": choice["nom_station"],
                "address": choice["adresse_station"],
                "arrondissement": choice["arrondissement"],
                "lon": float(choice["lon"]),
                "lat": float(choice["lat"]),
                "n_points": int(choice["n_points"]),
                "active_pdc_ids": list(choice["active_pdc_ids"]),
                "power_ratings_kw_by_pdc": dict(
                    choice["power_ratings_kw_by_pdc"]
                ),
                "rated_kw": MODELED_SITE_CAPACITIES_KW[len(selected)],
                "capacity_source": "synthetic_modeled_assumption",
                "data_source": BELIB_SOURCE_URL,
                "source_data_update_dates": list(
                    choice["source_data_update_dates"]
                ),
            }
        )
    if len({site["source_station_id"] for site in selected}) != 6:
        raise ValueError("Selected Belib sites must have six distinct official IDs.")
    if len({site["id"] for site in selected}) != 6:
        raise ValueError("Selected sites must have six distinct internal IDs.")
    return selected


def acquire(output_dir: Path) -> dict[str, Any]:
    belib_records = fetch_dataset_records(BELIB_DATASET)
    boundary_records = fetch_dataset_records(ARRONDISSEMENTS_DATASET)
    boundary_features = [
        record["geom"]
        for record in boundary_records
        if isinstance(record.get("geom"), Mapping)
    ]
    if len(boundary_features) != 20:
        raise ValueError(
            f"Expected 20 Paris arrondissement geometries, got "
            f"{len(boundary_features)}."
        )
    candidates = active_station_sites(belib_records, boundary_features)
    selected = select_six_sites(candidates)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    snapshot_date = retrieved_at[:10]
    latest_update = max(
        (
            str(record["date_maj"])
            for record in belib_records
            if record.get("date_maj")
        ),
        default=None,
    )
    metadata = {
        "schema_version": 1,
        "retrieved_at_utc": retrieved_at,
        "snapshot_date": snapshot_date,
        "latest_source_data_update": latest_update,
        "belib_source_url": BELIB_SOURCE_URL,
        "belib_dataset_id": BELIB_DATASET,
        "belib_record_count": len(belib_records),
        "belib_active_point_count": sum(
            str(record.get("statut_pdc", "")).strip().casefold()
            == "en service"
            for record in belib_records
        ),
        "active_station_site_count_inside_paris_boundary": len(candidates),
        "arrondissements_source_url": ARRONDISSEMENTS_SOURCE_URL,
        "arrondissements_dataset_id": ARRONDISSEMENTS_DATASET,
        "arrondissements_record_count": len(boundary_records),
        "station_capacity_note": (
            "rated_kw retains the prior synthetic modeled site capacity. "
            "Per-PDC puissance_nominale values are metadata only; shared "
            "station power limits are not published by this snapshot."
        ),
        "license": "Paris Data Open Database License (ODbL)",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "belib_snapshot.json").write_text(
        json.dumps(
            {
                "metadata": metadata,
                "records": belib_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "arrondissements.geojson").write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": boundary_features,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "stations.json").write_text(
        json.dumps(
            {"metadata": metadata, "stations": selected},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/paris_geography"),
    )
    args = parser.parse_args()
    metadata = acquire(args.output_dir)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
