import pytest

from sim.infrastructure import (
    GRID_CAPACITY_KW,
    SOLAR_RATED_KW,
    WIND_RATED_KW,
    SyntheticInfrastructure,
)


STATIONS = [
    {"id": "st000", "label": "Bercy 01", "lon": 2.380444505974291, "lat": 48.85237370261682},
    {"id": "st014", "label": "Republique 01", "lon": 2.3599998728181384, "lat": 48.87197520958654},
    {"id": "st026", "label": "Montparnasse 01", "lon": 2.312361121423814, "lat": 48.84680919419099},
    {"id": "st036", "label": "La Defense 01", "lon": 2.266329784408411, "lat": 48.87457447845974},
    {"id": "st052", "label": "Batignolles 01", "lon": 2.295479518515355, "lat": 48.876835399885785},
    {"id": "st061", "label": "Ivry 01", "lon": 2.3796337110801082, "lat": 48.80641363330287},
]


def test_synthetic_generation_is_deterministic_bounded_and_solar_is_zero_at_night():
    night = SyntheticInfrastructure.generation("2025-07-14T00:00:00Z")
    day = SyntheticInfrastructure.generation("2025-07-14T10:00:00Z")
    repeated = SyntheticInfrastructure.generation("2025-07-14T10:00:00Z")

    assert night["solar_kwh"] == 0
    assert night["wind_kwh"] > 0
    assert day == repeated
    assert day["solar_kwh"] > 0
    assert day["renewable_generation_kwh"] <= SOLAR_RATED_KW + WIND_RATED_KW
    assert day["renewable_generation_kwh"] <= 100
    assert day["grid_capacity_kwh"] == GRID_CAPACITY_KW


def test_infrastructure_is_labeled_synthetic_and_maps_all_stations():
    model = SyntheticInfrastructure(STATIONS)
    payload = model.static_payload()

    assert payload["mode"] == "synthetic_model"
    assert "not real Paris assets" in payload["label"]
    assert {asset["asset_type"] for asset in payload["assets"]} >= {
        "solar", "wind", "substation", "charging_station"
    }
    assert {asset["id"] for asset in payload["assets"]
            if asset["asset_type"] == "charging_station"} == {
        station["id"] for station in STATIONS
    }
    assert all(asset["synthetic"] for asset in payload["assets"])
    assert payload["renewable_capacity_kw"] == 100
    assert payload["grid_capacity_kw"] == 350


def test_completed_feeder_flows_reconcile_with_station_energy():
    model = SyntheticInfrastructure(STATIONS)
    generation = SyntheticInfrastructure.generation("2025-07-14T10:00:00Z")
    station_energy = {
        station["id"]: {
            "energy_served": 3.0,
            "renewable_used": 1.0,
            "grid_used": 2.0,
        }
        for station in STATIONS
    }
    flows = model.hourly_feeder_flows(station_energy, generation)
    station_flow = [
        row for feeder_id, row in flows.items()
        if feeder_id.startswith("substation-to-")
    ]

    assert sum(row["renewable_kwh"] for row in station_flow) == pytest.approx(6.0)
    assert sum(row["grid_kwh"] for row in station_flow) == pytest.approx(12.0)
    assert sum(row["energy_kwh"] for row in station_flow) == pytest.approx(18.0)
    assert sum(row["energy_kwh"] for row in station_flow) == pytest.approx(
        sum(row["energy_served"] for row in station_energy.values())
    )
    solar_flow = flows["solar-demo-to-substation"]["energy_kwh"]
    wind_flow = flows["wind-demo-to-substation"]["energy_kwh"]
    assert solar_flow == pytest.approx(generation["solar_kwh"])
    assert wind_flow == pytest.approx(generation["wind_kwh"])
