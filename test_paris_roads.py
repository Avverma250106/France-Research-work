import hashlib
import json
import urllib.error

import networkx as nx
import pandas as pd
import pytest

from sim import acquire_paris_geography, roads
from sim.engine import Vehicle
from sim.roads import (
    RoadNetwork,
    build_graph,
    fetch_osm_elements,
    map_station_access,
    prepare_paris_geography,
    save_graph,
    save_station_access,
)


def osm_node(node_id, lon, lat):
    return {"type": "node", "id": node_id, "lon": lon, "lat": lat}


def osm_way(way_id, node_ids, **tags):
    return {
        "type": "way",
        "id": way_id,
        "nodes": node_ids,
        "tags": {"highway": "residential", **tags},
    }


def test_build_graph_preserves_oneway_and_excludes_non_vehicle_access():
    elements = [
        osm_node(1, 2.30, 48.85),
        osm_node(2, 2.31, 48.85),
        osm_node(3, 2.32, 48.85),
        osm_node(4, 2.33, 48.85),
        osm_node(5, 2.34, 48.85),
        osm_way(10, [1, 2], oneway="yes", name="One Way"),
        osm_way(11, [2, 3], name="Two Way"),
        osm_way(12, [3, 4], access="private"),
        osm_way(13, [4, 5], highway="footway"),
    ]

    graph = build_graph(elements)

    assert isinstance(graph, nx.MultiDiGraph)
    assert graph.has_edge(1, 2)
    assert not graph.has_edge(2, 1)
    assert graph.has_edge(2, 3) and graph.has_edge(3, 2)
    assert not graph.has_node(4)
    assert graph[1][2]["10:0:f"]["name"] == "One Way"
    assert graph[1][2]["10:0:f"]["length_m"] > 0
    assert graph[1][2]["10:0:f"]["speed_kph"] > 0
    network = RoadNetwork(graph)
    assert network.route((2.31, 48.85), (2.30, 48.85)) is None
    assert network.route((2.30, 48.85), (2.32, 48.85)) is not None


def test_graph_respects_reverse_oneway_and_access_override_precedence():
    elements = [
        osm_node(1, 2.30, 48.85),
        osm_node(2, 2.31, 48.85),
        osm_node(3, 2.32, 48.85),
        osm_way(20, [1, 2], oneway="-1"),
        osm_way(21, [2, 3], access="private", motor_vehicle="yes"),
    ]

    graph = build_graph(elements)

    assert graph.has_edge(2, 1)
    assert not graph.has_edge(1, 2)
    assert graph.has_edge(2, 3)
    assert graph.has_edge(3, 2)


def test_geojson_combines_contiguous_segments_in_osm_way_order():
    elements = [
        osm_node(1, 2.30, 48.85),
        osm_node(2, 2.31, 48.85),
        osm_node(3, 2.32, 48.85),
        osm_way(20, [1, 2, 3], name="Continuous Road"),
        osm_way(21, [3, 2], oneway="-1", name="Reverse Road"),
    ]
    network = RoadNetwork(build_graph(elements))

    features = network.geojson()["features"]

    assert len(features) == 2
    by_way = {feature["properties"]["way_id"]: feature for feature in features}
    assert by_way[20]["geometry"] == {
        "type": "LineString",
        "coordinates": [[2.3, 48.85], [2.31, 48.85], [2.32, 48.85]],
    }
    assert by_way[21]["geometry"] == {
        "type": "LineString",
        "coordinates": [[2.32, 48.85], [2.31, 48.85]],
    }


def test_fetch_retries_transient_overpass_502(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return json.dumps({
                "elements": [
                    {"type": "way", "id": 10},
                    {"type": "node", "id": 1},
                ]
            }).encode()

    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                request.full_url, 502, "Bad Gateway", {}, None
            )
        return Response()

    monkeypatch.setattr(roads.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(roads.time, "sleep", lambda _seconds: None)

    elements = fetch_osm_elements(
        (48.815, 2.224, 48.816, 2.225),
        endpoints=("https://overpass.test/api",),
        pause_seconds=0,
    )

    assert len(calls) == 17
    assert len(elements) == 2


def test_prepare_rebinds_valid_cached_graph_when_overpass_refresh_fails(
    tmp_path, monkeypatch
):
    graph, stations = _six_station_road_graph()
    registry_path = tmp_path / "stations.json"
    boundary_path = tmp_path / "boundary.json"
    graph_path = tmp_path / "roads.json"
    access_path = tmp_path / "access.json"
    registry_path.write_text(
        json.dumps({"stations": stations}), encoding="utf-8"
    )
    boundary_path.write_text(
        json.dumps({"features": []}), encoding="utf-8"
    )
    save_graph(
        graph,
        graph_path,
        metadata={
            "data_source": "OpenStreetMap",
            "bbox_south_west_north_east": list(roads.PARIS_BBOX),
            "acquired_at_utc": "2026-01-01T00:00:00+00:00",
        },
    )
    monkeypatch.setattr(
        acquire_paris_geography,
        "point_in_boundary",
        lambda *_args: True,
    )
    def fail_refresh(*_args, **_kwargs):
        raise RuntimeError("HTTP 502 from Overpass")

    monkeypatch.setattr(roads, "fetch_osm_elements", fail_refresh)

    result = prepare_paris_geography(
        station_registry_path=registry_path,
        boundary_path=boundary_path,
        graph_path=graph_path,
        access_path=access_path,
    )

    assert result["cache_reused_after_fetch_error"] is True
    assert result["refresh_error"] == "HTTP 502 from Overpass"
    assert result["acquired_at_utc"] == "2026-01-01T00:00:00+00:00"
    loaded = RoadNetwork.load(
        graph_path,
        access_path=access_path,
        station_registry_path=registry_path,
    )
    assert set(loaded.station_access) == {station["id"] for station in stations}


def _six_station_road_graph():
    graph = nx.MultiDiGraph()
    stations = []
    for index in range(6):
        lon = 2.30 + index * 0.003
        lat = 48.85
        node_id = index + 1
        graph.add_node(node_id, lon=lon, lat=lat)
        station = {
            "id": f"belib_site_{index + 1:02d}",
            "source_station_id": f"official_{index + 1}",
            "lon": lon,
            "lat": lat,
        }
        stations.append(station)
        if index:
            previous = index
            length = 220.0
            graph.add_edge(
                previous,
                node_id,
                key=f"{index}:f",
                length_m=length,
                highway="residential",
                name="Test Street",
                maxspeed="30",
                speed_kph=30.0,
                access="yes",
                way_id=index,
                segment_index=0,
                geometry=[
                    [2.30 + (index - 1) * 0.003, lat],
                    [lon, lat],
                ],
            )
            graph.add_edge(
                node_id,
                previous,
                key=f"{index}:r",
                length_m=length,
                highway="residential",
                name="Test Street",
                maxspeed="30",
                speed_kph=30.0,
                access="yes",
                way_id=index,
                segment_index=0,
                geometry=[
                    [lon, lat],
                    [2.30 + (index - 1) * 0.003, lat],
                ],
            )
    return graph, stations


def test_station_access_is_saved_and_cached_graph_routes_in_both_directions(tmp_path):
    graph, stations = _six_station_road_graph()
    access = map_station_access(graph, stations)
    graph_path = tmp_path / "roads.json"
    registry_path = tmp_path / "stations.json"
    access_path = tmp_path / "access.json"
    registry_path.write_text(json.dumps({"stations": stations}), encoding="utf-8")
    save_graph(graph, graph_path, metadata={"data_source": "test fixture"})
    save_station_access(
        access,
        graph_path,
        access_path,
        station_registry_path=registry_path,
    )

    assert len(access) == 6
    assert all(row["connector_distance_m"] == 0 for row in access.values())
    network = RoadNetwork(graph, station_access=access)
    route = network.route(
        (stations[0]["lon"], stations[0]["lat"]),
        (stations[5]["lon"], stations[5]["lat"]),
    )
    reverse = network.route(
        (stations[5]["lon"], stations[5]["lat"]),
        (stations[0]["lon"], stations[0]["lat"]),
    )

    assert route is not None and reverse is not None
    assert route[0] == [stations[0]["lon"], stations[0]["lat"]]
    assert route[-1] == [stations[5]["lon"], stations[5]["lat"]]
    assert reverse[0] == [stations[5]["lon"], stations[5]["lat"]]
    assert reverse[-1] == [stations[0]["lon"], stations[0]["lat"]]
    saved = json.loads(access_path.read_text(encoding="utf-8"))
    assert saved["stations"] == access
    assert saved["graph_sha256"] == hashlib.sha256(graph_path.read_bytes()).hexdigest()
    loaded = RoadNetwork.load(
        graph_path,
        access_path=access_path,
        station_registry_path=registry_path,
    )
    assert loaded is not None
    assert loaded.G.number_of_edges() == graph.number_of_edges()
    assert loaded.station_access == access


def test_station_access_fails_when_site_is_far_from_drivable_roads():
    graph, stations = _six_station_road_graph()
    stations[-1]["lon"] += 0.01

    with pytest.raises(ValueError, match="no drivable road node"):
        map_station_access(graph, stations, tolerance_m=100)


def test_road_route_does_not_invent_a_connector_beyond_access_tolerance():
    graph, _ = _six_station_road_graph()
    network = RoadNetwork(graph)

    assert network.route((2.30, 48.85), (2.40, 48.85)) is None


def test_vehicle_pose_follows_road_turn_and_progress_is_monotonic():
    depart = pd.Timestamp("2026-12-08T12:00:00Z")
    route = [
        [2.30, 48.85],
        [2.31, 48.85],
        [2.31, 48.86],
    ]
    vehicle = Vehicle(
        "v-test", route, depart, "belib_site_01", "paris_bercy", None, 25.0
    )
    first = vehicle.pose(depart + pd.Timedelta(seconds=30))
    second = vehicle.pose(depart + pd.Timedelta(seconds=120))

    assert first[1] < second[1] <= vehicle.route_length_m
    assert first[0][1] == pytest.approx(48.85)
    assert second[0][0] == pytest.approx(2.31)
