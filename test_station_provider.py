import asyncio
import json
import math
import urllib.error

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from sim import stations
from sim import engine as sim_engine
from sim import server as sim_server
from sim import station_provider
from sim.station_provider import (
    load_station_catalog,
    normalize_overpass_elements,
    parse_power_kw,
    select_spatially_distributed,
)

BBOX = (48.80, 2.20, 48.92, 2.46)


def _road_network_for(stations):
    graph = nx.MultiDiGraph()
    coordinates = [
        (float(station["lon"]), float(station["lat"]))
        for station in stations
    ]
    min_lon, max_lon = min(x for x, _ in coordinates) - 0.02, max(
        x for x, _ in coordinates
    ) + 0.02
    min_lat, max_lat = min(y for _, y in coordinates) - 0.02, max(
        y for _, y in coordinates
    ) + 0.02
    grid = {}
    rows, columns = 12, 12
    for row in range(rows):
        for column in range(columns):
            node_id = 1000 + row * columns + column
            point = (
                min_lon + column * (max_lon - min_lon) / (columns - 1),
                min_lat + row * (max_lat - min_lat) / (rows - 1),
            )
            grid[(row, column)] = (node_id, point)
            graph.add_node(node_id, lon=point[0], lat=point[1])

    def connect(start_id, start, end_id, end, way_id):
        distance = math.hypot(
            (end[0] - start[0]) * 111_000,
            (end[1] - start[1]) * 111_000,
        )
        for source_id, source, target_id, target, suffix in (
            (start_id, start, end_id, end, "f"),
            (end_id, end, start_id, start, "r"),
        ):
            graph.add_edge(
                source_id, target_id, key=f"{way_id}:{suffix}",
                length_m=distance, highway="residential", name="fixture street",
                maxspeed="30", speed_kph=30, access="yes", way_id=way_id,
                segment_index=0, geometry=[list(source), list(target)],
            )

    way_id = 0
    for row in range(rows):
        for column in range(columns):
            node_id, point = grid[(row, column)]
            for neighbor in (
                grid.get((row, column + 1)),
                grid.get((row + 1, column)),
            ):
                if neighbor:
                    connect(node_id, point, neighbor[0], neighbor[1], way_id)
                    way_id += 1
    station_access = {}
    for index, station in enumerate(stations):
        station_node = 10_000 + index
        point = (float(station["lon"]), float(station["lat"]))
        graph.add_node(station_node, lon=point[0], lat=point[1])
        nearest = min(
            grid.values(),
            key=lambda entry: (entry[1][0] - point[0]) ** 2
            + (entry[1][1] - point[1]) ** 2,
        )
        connect(
            station_node, point, nearest[0], nearest[1], way_id
        )
        way_id += 1
        source_id = str(station.get("source_station_id") or station["id"])
        station_access[str(station["id"])] = {
            "station_id": str(station["id"]),
            "source_station_id": source_id,
            "actual_coordinates": [point[0], point[1]],
            "access_node_id": station_node,
            "access_coordinates": [point[0], point[1]],
            "connector_distance_m": 0.0,
            "maximum_connector_distance_m": 150.0,
        }
    return sim_engine.RoadNetwork(graph, station_access=station_access)


def _belib_fixture():
    stations_list = [
        {
            "id": f"belib_site_{index + 1:02d}",
            "entity_id": (
                "paris_bercy", "paris_republique", "paris_montparnasse",
                "paris_la_defense", "paris_batignolles", "paris_ivry",
            )[index],
            "legacy_forecast_entity_id": (
                "paris_bercy", "paris_republique", "paris_montparnasse",
                "paris_la_defense", "paris_batignolles", "paris_ivry",
            )[index],
            "agent_index": index,
            "source_station_id": f"FR*V75*PPX{index:02d}",
            "label": f"Paris Belib site {index + 1}",
            "address": f"{index + 1} Rue de Test, Paris",
            "arrondissement": "12e Arrondissement",
            "lon": 2.30 + index * 0.01,
            "lat": 48.83 + index * 0.01,
            "n_points": index + 2,
            "power_ratings_kw_by_pdc": {
                f"point_{index}_{point}": 7.0 for point in range(index + 2)
            },
            "rated_kw": (120, 100, 160, 90, 75, 110)[index],
            "capacity_source": "synthetic_modeled_assumption",
        }
        for index in range(6)
    ]
    sites = [
        {
            "entity_id": station["entity_id"],
            "label": station["label"],
            "lon": station["lon"],
            "lat": station["lat"],
            "n_stations": 1,
        }
        for station in stations_list
    ]
    return sites, stations_list, {"snapshot_date": "2026-12-08"}


def _geocoder(_config):
    return {
        "query": "Paris, France",
        "display_name": "Paris, France",
        "country_code": "fr",
        "osm_type": "relation",
        "osm_id": 1,
        "bbox": list(BBOX),
    }


def _elements():
    return [
        {
            "type": "node",
            "id": 1,
            "lat": 48.81,
            "lon": 2.21,
            "tags": {
                "amenity": "charging_station",
                "name": "Slow charger",
                "socket:type2:output": "22 kW",
                "capacity": "2",
            },
        },
        {
            "type": "node",
            "id": 2,
            "lat": 48.91,
            "lon": 2.45,
            "tags": {
                "amenity": "charging_station",
                "name": "Fast charger",
                "socket:ccs:output": "50 kW",
            },
        },
        {
            "type": "way",
            "id": 3,
            "center": {"lat": 48.86, "lon": 2.33},
            "tags": {"amenity": "charging_station"},
        },
        {
            "type": "node",
            "id": 4,
            "lat": 48.86,
            "lon": 2.33,
            "tags": {"amenity": "charging_station"},
        },
        {
            "type": "node",
            "id": 5,
            "lat": 49.2,
            "lon": 2.33,
            "tags": {"amenity": "charging_station"},
        },
        {
            "type": "node",
            "id": 6,
            "lat": 48.87,
            "lon": 2.35,
            "tags": {"amenity": "parking"},
        },
    ]


def test_parse_power_only_accepts_explicit_wattage_units():
    assert parse_power_kw({"socket:output": "22000 W"}) == 22.0
    assert parse_power_kw({"output": "11 kW; 7.4 kW"}) == 11.0
    assert parse_power_kw({"output": "230 V"}) is None


def test_normalization_validates_bounds_and_deduplicates_same_coordinates():
    records = normalize_overpass_elements(_elements(), BBOX)

    assert [station["id"] for station in records] == [
        "osm_node_1",
        "osm_node_2",
        "osm_node_4",
    ]
    assert records[0]["rated_kw"] == 22.0
    assert records[0]["capacity_source"] == "socket:type2:output"
    assert records[0]["n_points"] == 2
    assert records[2]["rated_kw"] is None


def test_station_selection_is_spatially_distributed_and_deterministic():
    normalized = normalize_overpass_elements(
        _elements(), BBOX
    )
    first = select_spatially_distributed(
        normalized, 2, BBOX
    )
    second = select_spatially_distributed(
        list(reversed(normalized)), 2, BBOX
    )

    assert [station["id"] for station in first] == [
        station["id"] for station in second
    ]
    selected = {station["id"] for station in first}
    assert "osm_node_4" in selected
    assert len(selected & {"osm_node_1", "osm_node_2"}) == 1


def test_cache_is_used_without_network_and_preserves_capacity_tags(tmp_path):
    cache = tmp_path / "paris.json"
    calls = []

    def fetcher(_bbox):
        calls.append(True)
        return _elements()

    initial = load_station_catalog(
        "paris",
        cache_path=cache,
        max_stations=10,
        fetcher=fetcher,
        geocoder=_geocoder,
    )
    cached = load_station_catalog(
        "paris",
        cache_path=cache,
        max_stations=10,
        fetcher=lambda _bbox: pytest.fail("cache should avoid network"),
    )

    assert calls == [True]
    assert initial["cache_used"] is False
    assert cached["cache_used"] is True
    assert cached["fetched_at_utc"] == initial["fetched_at_utc"]
    assert cached["stations"][0]["rated_kw"] == 22.0
    saved = json.loads(cache.read_text(encoding="utf-8"))
    assert saved["attribution"] == "© OpenStreetMap contributors"


def test_missing_cache_and_network_returns_actionable_error(tmp_path):
    with pytest.raises(RuntimeError, match="no cache exists"):
        load_station_catalog(
            "paris",
            cache_path=tmp_path / "missing.json",
            fetcher=lambda _bbox: (_ for _ in ()).throw(OSError("offline")),
            geocoder=_geocoder,
        )


def test_unverified_acn_and_sap_locations_are_not_guessed():
    for dataset in ("acn", "sap"):
        with pytest.raises(ValueError, match="not configured"):
            load_station_catalog(dataset, cache_path="unused.json")


def test_overpass_rate_limit_retries_before_failing(monkeypatch):
    calls = []

    def rate_limited(request, timeout):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url, 429, "Too Many Requests", {}, None
        )

    monkeypatch.setattr(station_provider.urllib.request, "urlopen", rate_limited)
    monkeypatch.setattr(station_provider, "_last_overpass_request", 0.0)
    monkeypatch.setattr(station_provider.time, "sleep", lambda _delay: None)

    with pytest.raises(RuntimeError, match="rate limit"):
        station_provider._fetch_overpass_tile(
            (48.80, 2.20, 48.81, 2.21), timeout=1
        )

    assert len(calls) == station_provider.OVERPASS_RETRIES


def test_insufficient_catalog_is_not_cached(tmp_path):
    cache = tmp_path / "paris.json"
    with pytest.raises(ValueError, match="No cache was written"):
        load_station_catalog(
            "paris",
            cache_path=cache,
            max_stations=6,
            require_minimum=True,
            fetcher=lambda _bbox: _elements(),
            geocoder=_geocoder,
        )
    assert not cache.exists()


def test_dataset_selector_rejects_acn_and_sap_without_verified_locations():
    for dataset in ("acn", "sap"):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(
                sim_server.select_station_dataset(
                    {"dataset": dataset, "mode": "osm"}
                )
            )
        assert getattr(exc.value, "status_code", None) == 422
        assert "coordinates" in str(exc.value.detail)


def test_dataset_metadata_maps_to_the_matching_city_and_profile():
    expected = {
        "paris": ("Paris, France", "paris"),
        "boulder": ("Boulder, Colorado, United States", "boulder"),
        "palo_alto": ("Palo Alto, California, United States", "palo_alto"),
        "dundee": ("Dundee, Scotland, United Kingdom", "dundee"),
        "perth": ("Perth, Perth and Kinross, Scotland, United Kingdom", "perth"),
    }
    for dataset, (place_query, entity_id) in expected.items():
        config = station_provider.DATASET_CONFIG[dataset]
        assert config["place_query"] == place_query
        assert config["profile_entity_id"] == entity_id
        assert config["profile_file"]
    assert station_provider.DATASET_CONFIG["acn"]["place_query"] is None
    assert station_provider.DATASET_CONFIG["sap"]["place_query"] is None


def test_dataset_options_mark_real_and_synthetic_availability():
    real = asyncio.run(sim_server.station_datasets("osm"))
    synthetic = asyncio.run(sim_server.station_datasets("synthetic"))
    real_options = {item["id"]: item["available"] for item in json.loads(real.body)["datasets"]}
    synthetic_options = {
        item["id"]: item["available"] for item in json.loads(synthetic.body)["datasets"]
    }

    assert all(real_options[name] for name in ("paris", "boulder", "palo_alto", "dundee", "perth"))
    assert not real_options["acn"]
    assert not real_options["sap"]
    assert synthetic_options == {
        name: name == "paris" for name in station_provider.DATASET_CONFIG
    }


def test_default_startup_uses_paris_belib_sites_and_preserves_six_agents(
    monkeypatch,
):
    class Model:
        meta = {}
        data_source = "test model"

    class Controller:
        def __init__(self, controlled_stations, **_kwargs):
            self.station_ids = tuple(station["id"] for station in controlled_stations)

    monkeypatch.delenv("SIM_STATION_MODE", raising=False)
    monkeypatch.delenv("SIM_DATASET", raising=False)
    monkeypatch.setattr(
        sim_server, "load_forecast_model",
        lambda *_args, **_kwargs: Model(),
    )
    monkeypatch.setattr(sim_engine, "MAPPOController", Controller)
    sites, belib_stations, metadata = _belib_fixture()
    monkeypatch.setattr(
        stations, "build_paris_belib",
        lambda: (sites, belib_stations, metadata),
    )
    monkeypatch.setattr(
        sim_engine.RoadNetwork, "load",
        lambda: _road_network_for(belib_stations),
    )
    monkeypatch.setattr(
        stations,
        "build_osm",
        lambda *_args, **_kwargs: pytest.fail("synthetic startup must not call Overpass"),
    )

    _, engine = sim_server._boot()

    assert engine.station_mode == "synthetic"
    assert engine.geography["station_source"] == "paris_data_belib"
    assert engine.geography["demand_source"] == "synthetic_profile"
    actual_coordinates = {
        station["id"]: (station["lon"], station["lat"])
        for station in engine.stations
    }
    expected_coordinates = {
        station["id"]: (station["lon"], station["lat"])
        for station in belib_stations
    }
    assert set(actual_coordinates) == set(expected_coordinates)
    assert [station["source_station_id"] for station in engine.stations] == [
        station["source_station_id"] for station in belib_stations
    ]
    for station_id, coordinates in expected_coordinates.items():
        assert actual_coordinates[station_id] == pytest.approx(coordinates)


def test_station_dataset_default_mode_is_synthetic_without_an_engine(monkeypatch):
    monkeypatch.setitem(sim_server.state, "engine", None)
    monkeypatch.delenv("SIM_STATION_MODE", raising=False)

    response = asyncio.run(sim_server.station_datasets())

    payload = json.loads(response.body)
    assert payload["mode"] == "synthetic"
    assert {item["id"]: item["available"] for item in payload["datasets"]}[
        "paris"
    ]


def test_dataset_selector_replaces_engine_only_after_new_engine_is_ready(monkeypatch):
    model = type("Model", (), {"data_source": "real"})()
    existing = type("Engine", (), {"dataset": "paris"})()
    replacement = type(
        "Engine",
        (),
        {
            "dataset": "boulder",
            "sites": [],
            "stations": [],
            "geography": {"dataset": "boulder"},
            "routed": False,
            "mappo": type("Controller", (), {"station_ids": ()})(),
        },
    )()
    monkeypatch.setitem(sim_server.state, "model", model)
    monkeypatch.setitem(sim_server.state, "engine", existing)
    monkeypatch.setitem(sim_server.state, "clients", set())
    monkeypatch.setattr(
        sim_server, "_engine_for", lambda *_args: replacement
    )

    response = asyncio.run(
        sim_server.select_station_dataset({"dataset": "boulder", "mode": "osm"})
    )

    assert sim_server.state["engine"] is replacement
    assert json.loads(response.body)["dataset"] == "boulder"


def test_real_geometry_uses_dataset_level_profile(monkeypatch):
    catalog = {
        "dataset": "paris",
        "dataset_label": "Paris, France",
        "provider": "OpenStreetMap Overpass",
        "timezone": "Europe/Paris",
        "stations": [
            {
                "id": f"osm_node_{index}",
                "label": f"Charger {index}",
                "lon": 2.25 + index * 0.025,
                "lat": 48.82 + index * 0.018,
                "rated_kw": None,
                "n_points": 1,
                "capacity_source": "unknown",
                "n_points_source": "default 1",
                "access": "not tagged",
            }
            for index in range(6)
        ],
    }
    monkeypatch.setattr(stations, "load_station_catalog", lambda *_args, **_kw: catalog)

    sites, points, metadata = stations.build_osm("paris")

    assert len(sites) == 1
    assert len(points) == 6
    assert {site["entity_id"] for site in sites} == {"paris"}
    assert {point["profile_entity_id"] for point in points} == {"paris"}
    assert all(point["id"].startswith("osm_node_") for point in points)
    assert metadata["provider"] == "OpenStreetMap Overpass"


@pytest.mark.parametrize(
    ("dataset", "profile_entity"),
    [
        ("paris", "paris"),
        ("boulder", "boulder"),
        ("palo_alto", "palo_alto"),
        ("dundee", "dundee"),
        ("perth", "perth"),
    ],
)
def test_osm_catalog_stations_use_their_dataset_profile(
    monkeypatch, dataset, profile_entity
):
    catalog = {
        "dataset": dataset,
        "stations": [
            {
                "id": f"osm_{dataset}_{index}",
                "label": f"Charger {index}",
                "lon": float(index),
                "lat": float(index),
                "rated_kw": 7.4,
                "n_points": 1,
            }
            for index in range(6)
        ],
    }
    monkeypatch.setattr(stations, "load_station_catalog", lambda *_args, **_kw: catalog)

    sites, selected, _ = stations.build_osm(dataset)

    assert len(selected) == 6
    assert {station["id"] for station in selected} == {
        f"osm_{dataset}_{index}" for index in range(6)
    }
    assert {station["entity_id"] for station in selected} == {profile_entity}
    assert sites[0]["entity_id"] == profile_entity


def test_engine_uses_osm_points_without_changing_forecast_feature_boundary(monkeypatch):
    catalog = {
        "dataset": "paris",
        "dataset_label": "Paris, France",
        "provider": "OpenStreetMap Overpass",
        "region": "France",
        "timezone": "Europe/Paris",
        "stations": [
            {
                "id": f"osm_node_{index}",
                "label": f"Charger {index}",
                "lon": 2.30 + index * 0.01,
                "lat": 48.84 + index * 0.01,
                "rated_kw": 22.0,
                "n_points": 2,
                "capacity_source": "socket:type2:output",
                "n_points_source": "capacity tag",
                "access": "yes",
                "operator": "Example",
            }
            for index in range(6)
        ],
    }
    monkeypatch.setattr(
        stations, "load_station_catalog", lambda *_args, **_kwargs: catalog
    )
    monkeypatch.setattr(
        sim_engine.RoadNetwork, "load",
        lambda: _road_network_for(catalog["stations"]),
    )

    class RecordingModel:
        meta = {"expanding_state": {}}

        def predict(self, rows):
            self.rows = rows.copy()
            return [0.0] * len(rows), [0.0] * len(rows)

    model = RecordingModel()
    engine = sim_engine.Engine(model, station_mode="osm", dataset="paris")
    engine._close_hour()

    assert {station["id"] for station in engine.stations} == {
        f"osm_node_{index}" for index in range(6)
    }
    assert set(engine.mappo.station_ids) == {station["id"] for station in engine.stations}
    assert engine.initial_mappo_frame["forecast_hour"] == engine.now.isoformat()
    assert engine.buffer.source_dataset == "paris"
    assert engine.buffer.region == "France"
    assert "target" not in model.rows.columns
    assert "sessions_started" not in model.rows.columns
    assert "sessions_started_lag24h" in model.rows.columns


def test_real_mode_does_not_fall_back_to_synthetic_stations(monkeypatch):
    monkeypatch.setattr(
        stations,
        "build_osm",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("OSM catalog unavailable")
        ),
    )
    monkeypatch.setattr(
        stations,
        "build",
        lambda *_args, **_kwargs: pytest.fail(
            "real mode must not fall back to synthetic geometry"
        ),
    )
    model = type("Model", (), {"meta": {}})()

    with pytest.raises(RuntimeError, match="OSM catalog unavailable"):
        sim_engine.Engine(model, station_mode="osm", dataset="paris")


def test_historical_profiles_follow_dataset_metadata():
    from sim.demand_profiles import HistoricalDemandProfile

    expected = {
        "paris": "paris",
        "boulder": "boulder",
        "palo_alto": "palo_alto",
        "dundee": "dundee",
        "perth": "perth",
    }
    for dataset, entity_id in expected.items():
        profile = HistoricalDemandProfile.load(dataset)
        assert profile.entity_id == entity_id
        assert profile.sessions["source_dataset"].eq(dataset).all()
        assert profile.arrival_rate(12, False) >= 0
        duration, energy = profile.sample_session(
            np.random.default_rng(42), 12, False
        )
        assert duration > 0
        assert energy > 0


def test_next_hour_forecast_features_use_only_closed_hours():
    import pipeline as pipeline
    from sim.demand_profiles import HistoricalDemandProfile
    from sim.features_rt import FeatureBuffer

    profile = HistoricalDemandProfile.load("paris")
    hourly, sessions, prior = profile.warmup()
    buffer = FeatureBuffer(
        [profile.entity_id],
        source_dataset="paris",
        region=profile.region,
    )
    buffer.warm(hourly, sessions, prior=prior)
    origin = buffer.last_hour()
    rows = buffer.feature_rows_for_next_hour()
    row = rows.iloc[0]
    target_hour = origin + pd.Timedelta(hours=1)
    lag_hour = target_hour - pd.Timedelta(hours=24)
    expected_lag = int(
        profile.sessions["connect_time_utc"].dt.floor("h").eq(lag_hour).sum()
    )

    assert pd.Timestamp(row["hour"]) == target_hour
    assert row[pipeline.SESSION_COUNT_FEATURE] == expected_lag
    assert "sessions_started" not in rows.columns
    pipeline.validate_forecast_feature_leakage(
        pipeline.design_matrix(rows, columns=None)
    )


def test_saved_mappo_checkpoint_runs_with_catalog_station_ids():
    from types import MethodType

    from sim.mappo_runtime import MAPPOController
    from marl.environment import OBSERVATION_FIELDS
    from marl.mappo import observations_to_array

    stations = [
        {
            "id": f"osm_node_{index}",
            "rated_kw": 22.0,
            "n_points": 1,
        }
        for index in range(6)
    ]
    controller = MAPPOController(stations)
    calls = []
    act_local = controller.agent.act_local

    def tracked_act_local(self, agent_index, local_observation, **kwargs):
        calls.append(agent_index)
        return act_local(agent_index, local_observation, **kwargs)

    controller.agent.act_local = MethodType(tracked_act_local, controller.agent)
    station_ids = controller.station_ids
    demand = {station_id: 1.0 for station_id in station_ids}
    forecast = {station_id: 1.2 for station_id in station_ids}

    first = controller.advance(demand, forecast)
    observations = controller.environment.observe(forecast)
    observation_array = observations_to_array(
        observations, station_ids, OBSERVATION_FIELDS
    )
    second = controller.advance(demand, forecast)

    assert observation_array.shape == (6, 6)
    assert first["station_ids"] == list(station_ids)
    assert first["agent_ids"] == list(station_ids)
    assert set(first["next_hour_plan"]) == set(station_ids)
    completed = second["completed_step"]
    assert completed["time_step"] == 1
    assert set(completed["allocations"]) == set(station_ids)
    assert set(second["renewable_allocation"]) == set(station_ids)
    assert set(second["grid_allocation"]) == set(station_ids)
    assert controller.agent.num_agents == 6
    assert controller.agent.observation_size == len(OBSERVATION_FIELDS) == 6
    assert controller.agent.action_size == 2
    assert calls == list(range(6)) * 2
    assert sum(
        row["renewable"] for row in completed["allocations"].values()
    ) <= controller.environment.config.renewable_availability + 1e-6
    assert sum(
        row["grid"] for row in completed["allocations"].values()
    ) <= controller.environment.config.grid_capacity + 1e-6
    assert completed["time_step"] == controller.environment.time_step
    assert all(
        set(action) == {"renewable", "grid"}
        for action in first["next_hour_plan"].values()
    )


def test_engine_strategy_switch_resets_pending_action():
    engine = sim_engine.Engine.__new__(sim_engine.Engine)
    engine.allocation_strategy = "mappo"
    reset_calls = []
    engine.mappo = type(
        "Controller", (), {"reset": lambda self: reset_calls.append(True)}
    )()
    engine._pending_allocation_action = {"s1": {"renewable": 2.0, "grid": 1.0}}
    engine._pending_allocation_forecast = {"s1": 3.0}
    engine._pending_strategy_metrics = {"strategy": "mappo"}
    engine.completed_status = {
        "available": True,
        "state": "completed",
        "strategy": "mappo",
        "time_step": 8,
    }
    engine.last_frame = {"type": "hour"}

    assert engine.set_allocation_strategy("mappo") == "mappo"
    assert reset_calls == [True]
    assert engine._pending_allocation_action is None
    assert engine._pending_allocation_forecast is None
    assert engine._pending_strategy_metrics is None
    assert engine.last_frame is None
    assert engine.completed_status == {
        "available": False,
        "state": "waiting",
        "strategy": "mappo",
        "time_step": None,
    }


def test_engine_rejects_proportional_strategy():
    engine = sim_engine.Engine.__new__(sim_engine.Engine)

    with pytest.raises(ValueError, match="only supported allocation strategy"):
        engine.set_allocation_strategy("proportional")


def test_mappo_inference_failure_does_not_fall_back():
    class Controller:
        def plan_action(self, _current, _forecast, **_kwargs):
            raise RuntimeError("actor inference failed")

    engine = sim_engine.Engine.__new__(sim_engine.Engine)
    engine.allocation_strategy = "mappo"
    engine.mappo = Controller()
    engine.hour_start = pd.Timestamp("2025-01-06T00:00:00Z")
    engine.infrastructure = type(
        "Infrastructure", (),
        {"generation": lambda self, _time: {
            "renewable_generation_kwh": 10.0,
            "solar_kwh": 6.0,
            "wind_kwh": 4.0,
        }},
    )()

    with pytest.raises(RuntimeError, match="actor inference failed"):
        engine._allocation_action({"station-1": 1.0}, {"station-1": 2.0})


def test_mappo_inference_failure_stops_loop_and_is_broadcast(monkeypatch):
    class Engine:
        def advance(self, _wall_dt):
            raise sim_engine.MAPPOInferenceError(
                "MAPPO inference failed: actor unavailable"
            )

    messages = []

    async def broadcast(payload):
        messages.append(payload)

    monkeypatch.setitem(sim_server.state, "engine", Engine())
    monkeypatch.setitem(sim_server.state, "status", "running")
    monkeypatch.setitem(sim_server.state, "error", None)
    monkeypatch.setitem(sim_server.state, "tick_errors", 0)
    monkeypatch.setattr(sim_server, "_broadcast", broadcast)

    asyncio.run(sim_server._loop())

    assert sim_server.state["status"] == "failed"
    assert sim_server.state["error"] == (
        "MAPPO inference failed: actor unavailable"
    )
    assert messages == [{"type": "error", "message": sim_server.state["error"]}]


def test_mappo_inference_failure_broadcasts_completed_step_before_error(monkeypatch):
    completed_frame = {
        "type": "hour",
        "completed_status": {
            "available": True,
            "state": "completed",
            "strategy": "mappo",
            "time_step": 1,
        },
    }

    class Engine:
        def advance(self, _wall_dt):
            raise sim_engine.MAPPOInferenceError(
                "MAPPO inference failed: actor unavailable",
                completed_frame=completed_frame,
            )

        def positions(self):
            return {"type": "positions"}

    messages = []

    async def broadcast(payload):
        messages.append(payload)

    monkeypatch.setitem(sim_server.state, "engine", Engine())
    monkeypatch.setitem(sim_server.state, "status", "running")
    monkeypatch.setitem(sim_server.state, "error", None)
    monkeypatch.setitem(sim_server.state, "tick_errors", 0)
    monkeypatch.setitem(sim_server.state, "clients", {"test-client"})
    monkeypatch.setattr(sim_server, "_broadcast", broadcast)

    asyncio.run(sim_server._loop())

    assert [message["type"] for message in messages] == [
        "positions", "hour", "error"
    ]
    assert messages[1]["completed_status"]["available"] is True
    assert messages[1]["completed_status"]["time_step"] == 1
    assert sim_server.state["status"] == "failed"


def test_first_mappo_step_initializes_environment_resources():
    from marl.config import MARLConfig
    from marl.environment import EnergyManagementEnv

    station_ids = ("station-1",)
    environment = EnergyManagementEnv(
        MARLConfig(
            station_ids=station_ids,
            station_capacities={"station-1": 10.0},
            renewable_availability=100.0,
            grid_capacity=350.0,
        )
    )
    action = {"station-1": {"renewable": 2.0, "grid": 1.0}}

    class Controller:
        def __init__(self):
            self.station_ids = station_ids
            self.capacities = {"station-1": 10.0}
            self.environment = environment

        def plan_action(self, current, forecast, *, renewable_available=100.0):
            if not self.environment._reset:
                self.environment.reset(
                    current, forecast, renewable_available=renewable_available
                )
            return action

    class Infrastructure:
        def generation(self, _timestamp):
            return {
                "solar_kwh": 6.0,
                "wind_kwh": 4.0,
                "renewable_generation_kwh": 10.0,
                "renewable_capacity_kw": 100.0,
                "grid_capacity_kwh": 350.0,
                "synthetic": True,
            }

        def hourly_feeder_flows(self, _station_energy, _generation):
            return {}

    engine = sim_engine.Engine.__new__(sim_engine.Engine)
    engine.mappo = Controller()
    engine.allocation_strategy = "mappo"
    engine._pending_allocation_action = None
    engine._pending_allocation_forecast = None
    engine._pending_strategy_metrics = None
    engine.hour_start = pd.Timestamp("2025-01-06T00:00:00Z")
    engine.infrastructure = Infrastructure()
    engine.station_points = {"station-1": 1}

    executed_action, metrics = engine._execute_strategy_step(
        {"station-1": 3.0},
        {"station-1": 4.0},
    )

    assert environment.renewable_available == 10.0
    assert environment.grid_capacity == 350.0
    assert environment.current_grid_load == 0.0
    assert executed_action == action
    assert metrics["strategy"] == "mappo"
    assert engine.completed_status["available"] is False
    assert engine.completed_status["time_step"] is None

    _, completed_metrics = engine._execute_strategy_step(
        {"station-1": 3.0},
        {"station-1": 4.0},
    )
    allocation = completed_metrics["allocations"]["station-1"]
    station_energy = completed_metrics["station_energy"]["station-1"]
    assert engine.completed_status == {
        "available": True,
        "state": "completed",
        "strategy": "mappo",
        "time_step": 1,
    }
    assert station_energy["actual_demand"] == pytest.approx(3.0)
    assert station_energy["energy_served"] + station_energy["unserved_energy"] == pytest.approx(3.0)
    assert station_energy["renewable_used"] == pytest.approx(
        min(allocation["renewable"], 3.0)
    )
    assert station_energy["grid_used"] == pytest.approx(
        min(allocation["grid"], max(3.0 - allocation["renewable"], 0.0))
    )
    assert station_energy["actual_demand"] == pytest.approx(
        station_energy["energy_served"] + station_energy["unserved_energy"]
    )
    assert sum(
        row["energy_served"] for row in completed_metrics["station_energy"].values()
    ) == pytest.approx(completed_metrics["actual_energy_served"])
    assert sum(
        row["unserved_energy"] for row in completed_metrics["station_energy"].values()
    ) == pytest.approx(completed_metrics["actual_unserved"])
    assert completed_metrics["generation"]["renewable_generation_kwh"] == 10.0


def test_inference_failure_after_environment_step_retains_completed_metrics():
    from marl.config import MARLConfig
    from marl.environment import EnergyManagementEnv

    station_ids = ("station-1",)
    environment = EnergyManagementEnv(
        MARLConfig(
            station_ids=station_ids,
            station_capacities={"station-1": 10.0},
            renewable_availability=100.0,
            grid_capacity=350.0,
        )
    )
    action = {"station-1": {"renewable": 2.0, "grid": 1.0}}

    class Controller:
        def __init__(self):
            self.station_ids = station_ids
            self.capacities = {"station-1": 10.0}
            self.environment = environment
            self.calls = 0

        def plan_action(
            self, current, forecast, *, renewable_available=100.0
        ):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("actor inference failed")
            self.environment.reset(
                current, forecast, renewable_available=renewable_available
            )
            return action

    engine = sim_engine.Engine.__new__(sim_engine.Engine)
    engine.mappo = Controller()
    engine.allocation_strategy = "mappo"
    engine._pending_allocation_action = None
    engine._pending_allocation_forecast = None
    engine._pending_strategy_metrics = None
    engine.completed_status = {
        "available": False,
        "state": "waiting",
        "strategy": "mappo",
        "time_step": None,
    }
    engine.hour_start = pd.Timestamp("2025-01-06T00:00:00Z")
    engine.infrastructure = type(
        "Infrastructure", (),
        {
            "generation": lambda self, _time: {
                "renewable_generation_kwh": 10.0,
                "solar_kwh": 6.0,
                "wind_kwh": 4.0,
            },
            "hourly_feeder_flows": lambda self, _energy, _generation: {},
        },
    )()
    engine.station_points = {"station-1": 1}

    engine._execute_strategy_step({"station-1": 3.0}, {"station-1": 4.0})
    with pytest.raises(sim_engine.MAPPOInferenceError, match="actor inference failed"):
        engine._execute_strategy_step({"station-1": 3.0}, {"station-1": 4.0})

    assert environment.time_step == 1
    assert engine.completed_status["available"] is True
    assert engine.completed_status["time_step"] == 1
    assert engine._pending_strategy_metrics["time_step"] == 1


def test_mappo_observes_and_enforces_dynamic_renewable_generation():
    from sim.mappo_runtime import MAPPOController

    stations = [
        {"id": f"agent-{index}", "rated_kw": 22.0, "n_points": 1}
        for index in range(6)
    ]
    controller = MAPPOController(stations)
    demand = {station["id"]: 8.0 for station in stations}
    forecast = {station["id"]: 10.0 for station in stations}

    controller.plan_action(demand, forecast, renewable_available=0.0)
    assert controller.environment.renewable_available == 0.0
    _, _, completed = controller.environment.step(
        controller._pending_action,
        controller._pending_forecast,
        lambda: dict(demand),
        forecast_source="model",
        renewable_available_next=17.5,
    )

    assert completed["renewable_available"] == 0.0
    assert completed["renewable_allocated"] == pytest.approx(0.0)
    assert completed["renewable_used"] == pytest.approx(0.0)
    assert controller.environment.renewable_available == 17.5


def test_allocation_strategy_route_updates_engine_runtime(monkeypatch):
    engine = type(
        "Engine",
        (),
        {"allocation_strategy": "mappo", "set_allocation_strategy": lambda self, strategy: setattr(self, "allocation_strategy", strategy) or strategy},
    )()
    monkeypatch.setitem(sim_server.state, "engine", engine)
    monkeypatch.setattr(sim_server, "_broadcast", lambda payload: None)

    response = asyncio.run(sim_server.select_allocation_strategy({"strategy": "mappo"}))

    body = json.loads(response.body)
    assert body["strategy"] == "mappo"
    assert body["controller"] == "mappo"
    assert body["completed_status"]["available"] is False
    assert body["completed_status"]["strategy"] == "mappo"
    assert engine.allocation_strategy == "mappo"
    assert body["available"] == ["mappo"]


def test_allocation_strategy_route_rejects_proportional(monkeypatch):
    engine = type(
        "Engine",
        (),
        {
            "allocation_strategy": "mappo",
            "set_allocation_strategy": lambda self, strategy: pytest.fail(
                f"unexpected strategy switch: {strategy}"
            ),
        },
    )()
    monkeypatch.setitem(sim_server.state, "engine", engine)

    with pytest.raises(HTTPException) as error:
        asyncio.run(sim_server.select_allocation_strategy(
            {"strategy": "proportional"}
        ))

    assert error.value.status_code == 422
