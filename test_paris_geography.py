import json

import pytest

from sim.stations import build_paris_belib
from sim.acquire_paris_geography import (
    active_station_sites,
    select_six_sites,
)


BOUNDARY = [
    {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [
                    [2.0, 48.0],
                    [3.0, 48.0],
                    [3.0, 49.0],
                    [2.0, 49.0],
                    [2.0, 48.0],
                ]
            ],
        },
    }
]


def belib_point(station_id, point_id, status, lon, lat):
    return {
        "id_station_local": station_id,
        "id_pdc_local": point_id,
        "statut_pdc": status,
        "nom_station": f"Station {station_id}",
        "adresse_station": f"{station_id} Rue de Test, Paris",
        "arrondissement": "1er Arrondissement",
        "coordonneesxy": {"lon": lon, "lat": lat},
        "puissance_nominale": "7",
        "date_maj": "2026-12-01",
    }


def test_active_station_sites_groups_points_and_rejects_outside_boundary():
    records = [
        belib_point("S1", "P1", "En service", 2.2, 48.2),
        belib_point("S1", "P2", "En service", 2.2, 48.2),
        belib_point("S1", "P3", "En test", 2.2, 48.2),
        belib_point("S2", "P4", "En service", 3.2, 48.2),
    ]

    sites = active_station_sites(records, BOUNDARY)

    assert len(sites) == 1
    assert sites[0]["id_station_local"] == "S1"
    assert sites[0]["n_points"] == 2
    assert sites[0]["active_pdc_ids"] == ["P1", "P2"]
    assert sites[0]["power_ratings_kw_by_pdc"] == {"P1": 7.0, "P2": 7.0}


def test_six_site_selection_preserves_agent_order_and_official_ids():
    targets = tuple(
        (f"agent_{index:02d}", 2.2 + index * 0.02, 48.2 + index * 0.02)
        for index in range(1, 7)
    )
    candidates = [
        {
            "id_station_local": f"official_{index}",
            "nom_station": f"Verified station {index}",
            "adresse_station": f"{index} Rue Test",
            "arrondissement": f"{index}e Arrondissement",
            "lon": lon,
            "lat": lat,
            "n_points": index,
            "active_pdc_ids": [f"point_{index}"],
            "power_ratings_kw_by_pdc": {f"point_{index}": 7.0},
            "source_data_update_dates": ["2026-12-01"],
        }
        for index, (_, lon, lat) in enumerate(targets, start=1)
    ]

    selected = select_six_sites(
        candidates,
        min_separation_meters=1000,
        targets=targets,
    )

    assert [site["id"] for site in selected] == [
        f"agent_{index:02d}" for index in range(1, 7)
    ]
    assert [site["agent_index"] for site in selected] == list(range(6))
    assert [site["source_station_id"] for site in selected] == [
        f"official_{index}" for index in range(1, 7)
    ]
    assert len({site["source_station_id"] for site in selected}) == 6
    assert all(
        site["capacity_source"] == "synthetic_modeled_assumption"
        for site in selected
    )


def test_six_site_selection_fails_instead_of_reusing_a_site():
    target = (("agent_01", 2.2, 48.2),)
    with pytest.raises(ValueError, match="Exactly six actor targets"):
        select_six_sites([], targets=target)


def test_existing_registry_loader_preserves_real_site_order_and_capacity_disclosure(tmp_path):
    registry_path = tmp_path / "stations.json"
    boundary_path = tmp_path / "boundary.geojson"
    stations = [
        {
            "id": f"belib_site_{index + 1:02d}",
            "entity_id": f"paris_profile_{index + 1}",
            "legacy_forecast_entity_id": f"paris_profile_{index + 1}",
            "agent_index": index,
            "source_station_id": f"FR*V75*PPX{index:02d}",
            "label": f"Paris site {index + 1}",
            "address": f"{index + 1} Rue de Test, Paris",
            "arrondissement": "1er Arrondissement",
            "lon": 2.2 + index * 0.01,
            "lat": 48.2 + index * 0.01,
            "n_points": index + 1,
            "rated_kw": 75 + index,
            "capacity_source": "synthetic_modeled_assumption",
        }
        for index in range(6)
    ]
    registry_path.write_text(
        json.dumps({
            "metadata": {"snapshot_date": "2026-12-01"},
            "stations": stations,
        }),
        encoding="utf-8",
    )
    boundary_path.write_text(
        json.dumps({"features": BOUNDARY}),
        encoding="utf-8",
    )

    sites, loaded, metadata = build_paris_belib(registry_path, boundary_path)

    assert [site["id"] for site in loaded] == [
        f"belib_site_{index + 1:02d}" for index in range(6)
    ]
    assert [site["entity_id"] for site in sites] == [
        station["legacy_forecast_entity_id"] for station in stations
    ]
    assert [site["source_station_id"] for site in loaded] == [
        station["source_station_id"] for station in stations
    ]
    assert all(
        station["capacity_source"] == "synthetic_modeled_assumption"
        for station in loaded
    )
    assert metadata["snapshot_date"] == "2026-12-01"
