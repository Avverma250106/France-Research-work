from collections import deque

import numpy as np
import networkx as nx
import pandas as pd
import pytest

from sim import engine as sim_engine
from sim.engine import (
    TRIP_SPEED_KPH,
    Engine,
    Session,
    Vehicle,
    _distance_m,
)
from sim.roads import RoadNetwork
from sim.stations import build as build_stations


def _distance_to_segment(point, start, end):
    latitude = np.radians((start[1] + end[1] + point[1]) / 3)
    scale_x = 111_320 * np.cos(latitude)
    scale_y = 111_320
    px, py = point[0] * scale_x, point[1] * scale_y
    ax, ay = start[0] * scale_x, start[1] * scale_y
    bx, by = end[0] * scale_x, end[1] * scale_y
    dx, dy = bx - ax, by - ay
    ratio = 0.0 if dx == dy == 0 else max(
        0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy))
    )
    nearest = (ax + ratio * dx, ay + ratio * dy)
    return float(np.hypot(px - nearest[0], py - nearest[1]))


def _scheduled_engine(seed):
    engine = Engine.__new__(Engine)
    engine.rng = np.random.default_rng(seed)
    engine.timezone = "UTC"
    engine.sites = [{"entity_id": "entity-1"}]
    engine.demand_profile = None
    engine.by_entity = {
        "entity-1": [{
            "id": "st000",
            "entity_id": "entity-1",
            "lon": 2.380444505974291,
            "lat": 48.85237370261682,
        }]
    }
    engine.synthetic_road = RoadNetwork.synthetic(engine.by_entity["entity-1"])
    engine.road = engine.synthetic_road
    station = engine.by_entity["entity-1"][0]
    nearest = min(
        engine.road.G.nodes,
        key=lambda node: _distance_m(
            (station["lon"], station["lat"]),
            (
                engine.road.G.nodes[node]["lon"],
                engine.road.G.nodes[node]["lat"],
            ),
        ),
    )
    station["lon"] = engine.road.G.nodes[nearest]["lon"]
    station["lat"] = engine.road.G.nodes[nearest]["lat"]
    engine.origins = [
        engine.road.origin_points()[index] for index in (20, 120, 240)
    ]
    engine.routing_failures = 0
    engine.pending = deque()
    engine.now = pd.Timestamp("2025-01-06T00:00:00Z")
    return engine


def _trip_signature(engine):
    return [
        (
            trip[0],
            trip[1],
            trip[2],
            trip[3]["id"],
            tuple(tuple(point) for point in trip[4]),
            trip[5],
        )
        for trip in engine.pending
    ]


def test_vehicle_follows_route_distance_with_bounded_continuous_progress():
    start = pd.Timestamp("2025-01-06T00:00:00Z")
    path = [[2.30, 48.85], [2.31, 48.85], [2.31, 48.86]]
    speed_kph = 25.0
    vehicle = Vehicle("v1", path, start, "st000", "entity-1", None, speed_kph)
    first_segment_seconds = _distance_m(path[0], path[1]) / (speed_kph / 3.6)

    midpoint, progress, bearing = vehicle.pose(
        start + pd.Timedelta(seconds=first_segment_seconds / 2)
    )

    assert midpoint[0] == pytest.approx(2.305, abs=1e-6)
    assert midpoint[1] == pytest.approx(48.85, abs=1e-6)
    assert progress == pytest.approx(_distance_m(path[0], midpoint), abs=0.1)
    assert bearing == pytest.approx(90.0, abs=0.1)

    previous_progress = progress
    previous_time = start + pd.Timedelta(seconds=first_segment_seconds / 2)
    for elapsed in (first_segment_seconds, first_segment_seconds + 20, first_segment_seconds + 40):
        now = start + pd.Timedelta(seconds=elapsed)
        position, next_progress, _ = vehicle.pose(now)
        assert next_progress >= previous_progress
        assert next_progress - previous_progress <= (
            speed_kph / 3.6 * (now - previous_time).total_seconds() + 0.1
        )
        assert min(
            _distance_to_segment(position, a, b)
            for a, b in zip(path, path[1:])
        ) < 0.1
        previous_progress = next_progress
        previous_time = now

    vehicle.pose(vehicle.arrive - pd.Timedelta(seconds=44))
    assert vehicle.state == "arriving"
    assert vehicle.arrive - start == pd.Timedelta(
        seconds=max(1.0, vehicle.route_length_m / (speed_kph / 3.6))
    )
    assert TRIP_SPEED_KPH[0] <= vehicle.speed_kph <= TRIP_SPEED_KPH[1]


def test_synthetic_road_graph_is_connected_and_produces_varied_routes():
    sites, all_stations = build_stations()
    stations = [
        next(station for station in all_stations if station["entity_id"] == site["entity_id"])
        for site in sites
    ]
    network = RoadNetwork.synthetic(stations, seed=19)
    repeat = RoadNetwork.synthetic(stations, seed=19)
    target = network.G.nodes[135]
    target_coordinates = (target["lon"], target["lat"])
    origins = network.origin_points()
    routes = [
        network.route(tuple(origins[index]), target_coordinates)
        for index in (20, 120, 240)
    ]

    assert nx.is_weakly_connected(network.G)
    assert network.routing_mode == "synthetic_network"
    assert routes == [
        repeat.route(tuple(origins[index]), (target["lon"], target["lat"]))
        for index in (20, 120, 240)
    ]
    assert all(route and len(route) > 3 for route in routes)
    assert len({tuple(tuple(point) for point in route) for route in routes}) == 3


def test_scheduled_trips_are_sorted_speed_bounded_and_seed_reproducible(monkeypatch):
    monkeypatch.setattr(sim_engine.synth, "arrival_rate", lambda *args, **kwargs: 8.0)
    first = _scheduled_engine(2026)
    second = _scheduled_engine(2026)

    first._schedule_hour(first.now)
    second._schedule_hour(second.now)

    assert _trip_signature(first) == _trip_signature(second)
    assert list(first.pending) == sorted(first.pending, key=lambda trip: trip[0])
    assert all(
        TRIP_SPEED_KPH[0] <= trip[5] <= TRIP_SPEED_KPH[1]
        for trip in first.pending
    )
    for depart, arrive, _, _, path, speed in first.pending:
        expected_seconds = sum(
            _distance_m(a, b) for a, b in zip(path, path[1:])
        ) / (speed / 3.6)
        assert (arrive - depart).total_seconds() == pytest.approx(
            expected_seconds, abs=0.1
        )


def test_vehicle_stays_at_station_while_charging_then_departs_as_same_vehicle():
    start = pd.Timestamp("2025-01-06T00:00:00Z")
    station = [2.380444505974291, 48.85237370261682]
    session = Session(
        "entity-1", "st000", start, start + pd.Timedelta(hours=1), 12.0
    )
    vehicle = Vehicle(
        "v1",
        [[2.34, 48.86], station],
        start - pd.Timedelta(minutes=1),
        "st000",
        "entity-1",
        session,
        25.0,
    )
    session.connect = vehicle.arrive
    session.end = vehicle.arrive + pd.Timedelta(hours=1)
    session.vehicle_id = vehicle.id

    engine = Engine.__new__(Engine)
    engine.rng = np.random.default_rng(42)
    engine.now = vehicle.arrive
    engine.vehicles = {vehicle.id: vehicle}
    engine.pending = deque()
    engine.active = []
    engine.hour_sessions = []
    engine.station_xy = {"st000": tuple(station)}
    engine.road = RoadNetwork.synthetic([{
        "id": "st000", "lon": station[0], "lat": station[1]
    }])
    engine.origins = [
        engine.road.origin_points()[index] for index in (0, 250)
    ]
    engine.routing_failures = 0
    engine.vid = 1
    engine.frame = 0
    engine._routes_dirty = False
    engine.station_points = {"st000": 1}
    engine.station_queues = {"st000": deque()}
    engine.stations_by_id = {"st000": {"id": "st000"}}

    engine._drain()
    charging_frame = engine.positions()
    charging_vehicle = charging_frame["vehicles"][0]

    assert charging_vehicle["id"] == "v1"
    assert charging_vehicle["state"] == "charging"
    assert charging_vehicle["station_id"] == "st000"
    assert charging_vehicle["lon"] == pytest.approx(station[0], abs=1e-6)
    assert charging_vehicle["lat"] == pytest.approx(station[1], abs=1e-6)
    assert charging_frame["n_moving"] == 0
    assert charging_frame["n_charging"] == 1
    assert charging_frame["charging"][0]["station_id"] == "st000"
    assert charging_frame["routes"] == []
    assert charging_frame["route_vehicle_ids"] == []

    engine.now = session.end
    engine._drain()
    departure_frame = engine.positions()
    departing_vehicle = departure_frame["vehicles"][0]

    assert departing_vehicle["id"] == "v1"
    assert departing_vehicle["state"] == "departing"
    assert departing_vehicle["route_version"] == 1
    assert vehicle.path[0] == station
    assert departure_frame["n_moving"] == 1
    assert departure_frame["n_charging"] == 0
    assert departure_frame["route_vehicle_ids"] == ["v1"]
    assert len(departure_frame["routes"]) == 1

    engine.now = vehicle.arrive + pd.Timedelta(seconds=1)
    engine._drain()
    assert "v1" not in engine.vehicles


def test_station_port_limit_queues_vehicles_and_starts_next_session():
    now = pd.Timestamp("2025-01-06T01:00:00Z")
    station = [2.380444505974291, 48.85237370261682]
    first = Session(
        "entity-1", "st000", now - pd.Timedelta(hours=1), now, 8.0
    )
    first.vehicle_id = "v1"
    next_session = Session(
        "entity-1", "st000", now - pd.Timedelta(minutes=10),
        now + pd.Timedelta(minutes=50), 8.0
    )
    next_session.vehicle_id = "v2"
    waiting_session = Session(
        "entity-1", "st000", now - pd.Timedelta(minutes=5),
        now + pd.Timedelta(minutes=55), 8.0
    )
    waiting_session.vehicle_id = "v3"

    def vehicle(identifier, state, session):
        result = Vehicle(
            identifier, [station, [station[0] + 0.01, station[1]]],
            now - pd.Timedelta(minutes=1), "st000", "entity-1", session, 25.0
        )
        result.state = state
        return result

    engine = Engine.__new__(Engine)
    engine.now = now
    engine.pending = deque()
    engine.active = [first]
    engine.hour_sessions = []
    engine.station_points = {"st000": 1}
    engine.station_queues = {"st000": deque([next_session, waiting_session])}
    engine.stations_by_id = {"st000": {"id": "st000"}}
    engine.vehicles = {
        "v1": vehicle("v1", "charging", first),
        "v2": vehicle("v2", "queued", next_session),
        "v3": vehicle("v3", "queued", waiting_session),
    }
    engine._routes_dirty = False
    engine.station_xy = {"st000": tuple(station)}
    engine.frame = 0
    engine._spawn_departure = lambda _session: None

    engine._drain()

    assert next_session.connect == now
    assert next_session.end == now + pd.Timedelta(hours=1)
    assert engine.vehicles["v2"].state == "charging"
    assert engine.vehicles["v3"].state == "queued"
    assert engine.station_port_status()["st000"] == {
        "port_count": 1,
        "occupied_ports": 1,
        "available_ports": 0,
        "queued_vehicles": 1,
        "port_count_source": "estimated_default_1_port",
        "port_power_kw": 7.4,
        "port_power_source": "estimated_default_7.4_kw_per_point",
        "capacity_kw": 7.4,
        "available_power_kw": 0.0,
    }
    position_frame = engine.positions()
    assert {vehicle["id"] for vehicle in position_frame["vehicles"]} == {
        "v1", "v2"
    }
    assert position_frame["n_queued"] == 1
