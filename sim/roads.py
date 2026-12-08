"""Prepare and route on a locally cached, directed OpenStreetMap road graph."""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx

ARTIFACTS = Path("artifacts")
CACHE = ARTIFACTS / "paris_roads.json"
STATION_REGISTRY = ARTIFACTS / "paris_geography" / "stations.json"
BOUNDARY_CACHE = ARTIFACTS / "paris_geography" / "arrondissements.geojson"
ACCESS_CACHE = ARTIFACTS / "paris_geography" / "station_road_access.json"
OVERPASS_ENDPOINTS = (
    "https://ovp.dresel.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)
PARIS_BBOX = (48.815, 2.224, 48.902, 2.469)
MAX_STATION_ACCESS_METERS = 150.0
ROAD_HIGHWAYS = frozenset({
    "motorway", "motorway_link", "trunk", "trunk_link", "primary",
    "primary_link", "secondary", "secondary_link", "tertiary",
    "tertiary_link", "unclassified", "residential", "living_street",
    "service", "road",
})
DENIED_ACCESS = frozenset({
    "no", "private", "permit", "customers", "delivery", "emergency",
    "agricultural", "forestry", "use_sidepath",
})
DEFAULT_SPEED_KPH = {
    "motorway": 90.0,
    "motorway_link": 50.0,
    "trunk": 80.0,
    "trunk_link": 50.0,
    "primary": 50.0,
    "primary_link": 40.0,
    "secondary": 50.0,
    "secondary_link": 40.0,
    "tertiary": 40.0,
    "tertiary_link": 30.0,
    "unclassified": 30.0,
    "residential": 30.0,
    "living_street": 10.0,
    "service": 15.0,
    "road": 30.0,
}
SCHEMA_VERSION = 2
USER_AGENT = "FranceResearchParisTwin/1.0 (local OSM road graph)"
GRID = 0.01
OVERPASS_RETRIES = 3
RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


def _distance_m(a: Sequence[float], b: Sequence[float]) -> float:
    lat1, lat2 = math.radians(float(a[1])), math.radians(float(b[1]))
    dlat = lat2 - lat1
    dlon = math.radians(float(b[0]) - float(a[0]))
    value = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    )
    return 12_742_000.0 * math.asin(min(1.0, math.sqrt(value)))


def _access_allowed(tags: Mapping[str, Any]) -> bool:
    if str(tags.get("highway", "")).casefold() not in ROAD_HIGHWAYS:
        return False
    for key in ("motorcar", "motor_vehicle", "vehicle", "access"):
        if key in tags:
            value = str(tags[key]).strip().casefold()
            return value not in DENIED_ACCESS
    return True


def _speed_kph(value: Any, highway: str) -> float:
    if value is not None:
        text = str(value).strip().casefold().replace(",", ".")
        try:
            number = float(text.split()[0])
        except (ValueError, IndexError):
            number = 0.0
        if math.isfinite(number) and number > 0:
            if "mph" in text:
                number *= 1.609344
            return number
    return DEFAULT_SPEED_KPH[highway]


def build_graph(elements: Sequence[Mapping[str, Any]]) -> nx.MultiDiGraph:
    """Build a directed graph from OSM way/node elements and their tags."""
    coordinates = {
        int(element["id"]): (float(element["lon"]), float(element["lat"]))
        for element in elements
        if element.get("type") == "node"
        and element.get("id") is not None
        and element.get("lon") is not None
        and element.get("lat") is not None
    }
    graph = nx.MultiDiGraph()
    ways = sorted(
        (
            element for element in elements
            if element.get("type") == "way"
            and isinstance(element.get("tags"), Mapping)
            and _access_allowed(element["tags"])
        ),
        key=lambda element: int(element["id"]),
    )
    for way in ways:
        tags = dict(way["tags"])
        refs = [int(node_id) for node_id in way.get("nodes", ())]
        for node_id in refs:
            point = coordinates.get(node_id)
            if point is not None:
                graph.add_node(node_id, lon=point[0], lat=point[1])
        refs = [node_id for node_id in refs if node_id in coordinates]
        highway = str(tags["highway"]).casefold()
        oneway = str(tags.get("oneway", "")).strip().casefold()
        if oneway in {"yes", "1", "true"} or (
            oneway not in {"no", "0", "false", "-1"}
            and str(tags.get("junction", "")).casefold() == "roundabout"
        ):
            directions = (False,)
        elif oneway == "-1":
            directions = (True,)
        else:
            directions = (False, True)

        for segment_index, (start_id, end_id) in enumerate(zip(refs, refs[1:])):
            if start_id == end_id:
                continue
            start = coordinates[start_id]
            end = coordinates[end_id]
            length_m = _distance_m(start, end)
            if length_m <= 0.01:
                continue
            base = {
                "length_m": length_m,
                "highway": highway,
                "name": str(tags.get("name", "")),
                "maxspeed": str(tags.get("maxspeed", "")),
                "speed_kph": _speed_kph(tags.get("maxspeed"), highway),
                "access": str(
                    tags.get(
                        "motor_vehicle",
                        tags.get("motorcar", tags.get("vehicle", tags.get("access", "yes"))),
                    )
                ),
                "way_id": int(way["id"]),
                "segment_index": segment_index,
            }
            if False in directions:
                graph.add_edge(
                    start_id,
                    end_id,
                    key=f"{way['id']}:{segment_index}:f",
                    **base,
                    geometry=[list(start), list(end)],
                )
            if True in directions:
                graph.add_edge(
                    end_id,
                    start_id,
                    key=f"{way['id']}:{segment_index}:r",
                    **base,
                    geometry=[list(end), list(start)],
                )
    if not graph.number_of_edges():
        raise ValueError("OSM data produced no accessible motor-vehicle roads.")
    return graph


def _tile_bbox(bbox: Sequence[float]) -> list[tuple[float, float, float, float]]:
    south, west, north, east = map(float, bbox)
    latitude_edges = [
        south + (north - south) * index / 4.0 for index in range(5)
    ]
    longitude_edges = [
        west + (east - west) * index / 4.0 for index in range(5)
    ]
    return [
        (
            latitude_edges[row],
            longitude_edges[column],
            latitude_edges[row + 1],
            longitude_edges[column + 1],
        )
        for row in range(4)
        for column in range(4)
    ]


def fetch_osm_elements(
    bbox: Sequence[float] = PARIS_BBOX,
    *,
    endpoints: Sequence[str] = OVERPASS_ENDPOINTS,
    pause_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    """Fetch road ways and referenced nodes during explicit geography setup."""
    collected: dict[tuple[str, int], dict[str, Any]] = {}
    south, west, north, east = map(float, bbox)
    for tile in _tile_bbox((south, west, north, east)):
        s, w, n, e = tile
        query = (
            "[out:json][timeout:180];"
            f'way["highway"]({s:.7f},{w:.7f},{n:.7f},{e:.7f});'
            "(._;>;);out body;"
        )
        body = query.encode("utf-8")
        last_error: Exception | None = None
        for endpoint in endpoints:
            separator = "&" if "?" in endpoint else "?"
            request = urllib.request.Request(
                f"{endpoint}{separator}data={urllib.parse.quote_from_bytes(body)}",
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            )
            for attempt in range(OVERPASS_RETRIES):
                try:
                    with urllib.request.urlopen(request, timeout=240) as response:
                        raw = response.read()
                except urllib.error.HTTPError as exc:
                    last_error = exc
                    if (
                        exc.code not in RETRYABLE_HTTP_STATUSES
                        or attempt + 1 == OVERPASS_RETRIES
                    ):
                        break
                    time.sleep(min(2 ** attempt, 8))
                    continue
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    last_error = exc
                    if attempt + 1 == OVERPASS_RETRIES:
                        break
                    time.sleep(min(2 ** attempt, 8))
                    continue
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    last_error = ValueError(
                        f"Overpass returned non-JSON data: "
                        f"{raw[:160].decode('utf-8', 'replace')!r}"
                    )
                    break
                if payload.get("remark"):
                    last_error = RuntimeError(
                        f"Overpass returned an incomplete result: {payload['remark']}"
                    )
                    break
                elements = payload.get("elements")
                if not isinstance(elements, list):
                    last_error = ValueError(
                        "Overpass response does not contain an elements list."
                    )
                    break
                if not any(element.get("type") == "way" for element in elements):
                    last_error = ValueError(
                        f"Overpass returned no road ways for tile {tile}."
                    )
                    break
                for element in elements:
                    kind = element.get("type")
                    osm_id = element.get("id")
                    if kind in {"node", "way"} and osm_id is not None:
                        collected[(kind, int(osm_id))] = element
                last_error = None
                break
            if last_error is None:
                break
        if last_error is not None:
            raise RuntimeError(
                f"Could not acquire Paris OSM roads for tile {tile}: {last_error}"
            ) from last_error
        print(
            f"Fetched OSM tile {tile}: "
            f"{sum(element.get('type') == 'way' for element in elements)} ways",
            flush=True,
        )
        time.sleep(max(0.0, pause_seconds))
    if not any(kind == "way" for kind, _ in collected):
        raise ValueError("Overpass returned no Paris highway ways.")
    return list(collected.values())


def _node_coordinates(graph: nx.MultiDiGraph, node_id: int) -> list[float]:
    node = graph.nodes[node_id]
    return [float(node["lon"]), float(node["lat"])]


def map_station_access(
    graph: nx.MultiDiGraph,
    stations: Sequence[Mapping[str, Any]],
    *,
    tolerance_m: float = MAX_STATION_ACCESS_METERS,
) -> dict[str, dict[str, Any]]:
    """Snap all six sites to nearby routable nodes with directed reachability."""
    if len(stations) != 6:
        raise ValueError("Station road access requires exactly six MAPPO sites.")
    if len({str(site.get("source_station_id")) for site in stations}) != 6:
        raise ValueError("Road access requires six distinct official station IDs.")
    nodes = list(graph.nodes())
    access: dict[str, dict[str, Any]] = {}
    selected_nodes: list[int] = []
    for station in stations:
        station_id = str(station["id"])
        actual = (float(station["lon"]), float(station["lat"]))
        ranked = sorted(
            (
                (_distance_m(actual, _node_coordinates(graph, node)), node)
                for node in nodes
            ),
            key=lambda item: (item[0], item[1]),
        )
        candidates = [
            (distance, node)
            for distance, node in ranked
            if distance <= tolerance_m
        ]
        if not candidates:
            nearest_distance = ranked[0][0] if ranked else math.inf
            raise ValueError(
                f"Station {station_id} has no drivable road node within "
                f"{tolerance_m:.0f} m (nearest {nearest_distance:.1f} m)."
            )
        chosen = None
        for distance, candidate in candidates:
            if all(
                nx.has_path(graph, candidate, other)
                and nx.has_path(graph, other, candidate)
                for other in selected_nodes
            ):
                chosen = (distance, candidate)
                break
        if chosen is None:
            raise ValueError(
                f"Station {station_id} has nearby roads but no access node "
                "connected in both directions to the previously mapped sites."
            )
        distance, node = chosen
        selected_nodes.append(node)
        access[station_id] = {
            "station_id": station_id,
            "source_station_id": str(station["source_station_id"]),
            "actual_coordinates": [actual[0], actual[1]],
            "access_node_id": int(node),
            "access_coordinates": _node_coordinates(graph, node),
            "connector_distance_m": round(float(distance), 2),
            "maximum_connector_distance_m": float(tolerance_m),
        }
    for source in selected_nodes:
        for target in selected_nodes:
            if not nx.has_path(graph, source, target):
                raise ValueError(
                    f"Directed road route is unavailable between station "
                    f"access nodes {source} and {target}."
                )
    return access


def save_graph(
    graph: nx.MultiDiGraph,
    path: Path = CACHE,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    node_ids = list(graph.nodes())
    node_index = {node: index for index, node in enumerate(node_ids)}
    edges = []
    for source, target, key, data in graph.edges(keys=True, data=True):
        edges.append({
            "u": node_index[source],
            "v": node_index[target],
            "key": str(key),
            "length_m": round(float(data["length_m"]), 3),
            "highway": data["highway"],
            "name": data["name"],
            "maxspeed": data["maxspeed"],
            "speed_kph": float(data["speed_kph"]),
            "access": data["access"],
            "way_id": int(data["way_id"]),
            "segment_index": int(data["segment_index"]),
            "geometry": data["geometry"],
        })
    payload = {
        "schema_version": SCHEMA_VERSION,
        "metadata": dict(metadata or {}),
        "nodes": [
            [int(node), float(graph.nodes[node]["lon"]), float(graph.nodes[node]["lat"])]
            for node in node_ids
        ],
        "edges": edges,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=True),
        encoding="utf-8",
    )
    return path


def _load_graph(path: Path) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported Paris road-cache schema in {path}; run "
            "`python -m sim.roads` to rebuild it."
        )
    nodes = payload.get("nodes")
    edges = payload.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError(f"Invalid Paris road graph cache {path}.")
    graph = nx.MultiDiGraph()
    for node_id, lon, lat in nodes:
        graph.add_node(int(node_id), lon=float(lon), lat=float(lat))
    for edge in edges:
        source = int(nodes[int(edge["u"])][0])
        target = int(nodes[int(edge["v"])][0])
        graph.add_edge(
            source,
            target,
            key=str(edge["key"]),
            length_m=float(edge["length_m"]),
            highway=str(edge["highway"]),
            name=str(edge["name"]),
            maxspeed=str(edge["maxspeed"]),
            speed_kph=float(edge["speed_kph"]),
            access=str(edge["access"]),
            way_id=int(edge["way_id"]),
            segment_index=int(edge["segment_index"]),
            geometry=[
                [float(point[0]), float(point[1])]
                for point in edge["geometry"]
            ],
        )
    return graph, dict(payload.get("metadata") or {})


def save_station_access(
    station_access: Mapping[str, Mapping[str, Any]],
    graph_path: Path,
    output_path: Path = ACCESS_CACHE,
    *,
    station_registry_path: Path = STATION_REGISTRY,
    tolerance_m: float = MAX_STATION_ACCESS_METERS,
) -> Path:
    graph_hash = hashlib.sha256(Path(graph_path).read_bytes()).hexdigest()
    registry_hash = hashlib.sha256(
        Path(station_registry_path).read_bytes()
    ).hexdigest()
    payload = {
        "schema_version": 1,
        "source": "OpenStreetMap motor-vehicle road graph",
        "graph_path": str(Path(graph_path)),
        "graph_sha256": graph_hash,
        "station_registry_sha256": registry_hash,
        "maximum_connector_distance_m": float(tolerance_m),
        "stations": dict(station_access),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def prepare_paris_geography(
    *,
    station_registry_path: Path = STATION_REGISTRY,
    boundary_path: Path = BOUNDARY_CACHE,
    graph_path: Path = CACHE,
    access_path: Path = ACCESS_CACHE,
    bbox: Sequence[float] = PARIS_BBOX,
) -> dict[str, Any]:
    """Build and persist the offline directed road graph and six access links."""
    from .acquire_paris_geography import point_in_boundary

    registry_path = Path(station_registry_path)
    if not registry_path.exists():
        raise FileNotFoundError(
            f"Missing six-site registry {registry_path}. Run: "
            "python -m sim.acquire_paris_geography"
        )
    boundary_file = Path(boundary_path)
    if not boundary_file.exists():
        raise FileNotFoundError(
            f"Missing Paris boundary {boundary_file}. Run: "
            "python -m sim.acquire_paris_geography"
        )
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    stations = registry.get("stations")
    boundary = json.loads(boundary_file.read_text(encoding="utf-8"))
    features = boundary.get("features", [])
    if not isinstance(stations, list) or len(stations) != 6:
        raise ValueError("The Paris station registry must contain exactly six sites.")
    for station in stations:
        if not point_in_boundary(
            float(station["lon"]), float(station["lat"]), features
        ):
            raise ValueError(
                f"Station {station.get('id')} is outside the official Paris boundary."
            )
    try:
        elements = fetch_osm_elements(bbox)
    except RuntimeError as refresh_error:
        cached_path = Path(graph_path)
        if not cached_path.exists():
            raise
        graph, metadata = _load_graph(cached_path)
        if (
            metadata.get("data_source") != "OpenStreetMap"
            or metadata.get("bbox_south_west_north_east")
            != list(map(float, bbox))
        ):
            raise RuntimeError(
                "The OSM refresh failed and the existing road cache does not "
                "cover the requested Paris area."
            ) from refresh_error
        station_access = map_station_access(graph, stations)
        metadata["cache_reused_after_fetch_error"] = True
        metadata["refresh_error"] = str(refresh_error)
        metadata["station_registry_sha256"] = hashlib.sha256(
            registry_path.read_bytes()
        ).hexdigest()
        saved_graph = save_graph(graph, cached_path, metadata=metadata)
        save_station_access(
            station_access,
            saved_graph,
            Path(access_path),
            station_registry_path=registry_path,
        )
        print(
            "Overpass refresh failed; reused the existing OSM graph after "
            "revalidating all six station routes.",
            flush=True,
        )
        return {
            **metadata,
            "graph_path": str(saved_graph),
            "graph_bytes": saved_graph.stat().st_size,
            "station_access": station_access,
        }
    graph = build_graph(elements)
    if graph.number_of_nodes() < 100:
        raise ValueError(
            "Paris OSM cache contains fewer than 100 connected road nodes."
        )
    all_component_count = nx.number_weakly_connected_components(graph)
    station_access = map_station_access(graph, stations)
    station_node = int(next(iter(station_access.values()))["access_node_id"])
    station_component = nx.node_connected_component(
        graph.to_undirected(as_view=True), station_node
    )
    graph = graph.subgraph(station_component).copy()
    metadata = {
        "data_source": "OpenStreetMap",
        "attribution": "© OpenStreetMap contributors",
        "license": "Open Database License (ODbL)",
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "overpass_endpoints": list(OVERPASS_ENDPOINTS),
        "bbox_south_west_north_east": list(map(float, bbox)),
        "processing": {
            "allowed_highway_classes": sorted(ROAD_HIGHWAYS),
            "access_filter": "exclude no/private and non-motorway highway classes",
            "directed_oneway_edges": True,
            "weight": "haversine segment length in meters",
            "station_access_tolerance_m": MAX_STATION_ACCESS_METERS,
        },
        "osm_element_count": len(elements),
        "node_count": graph.number_of_nodes(),
        "directed_edge_count": graph.number_of_edges(),
        "weak_component_count_before_station_filter": all_component_count,
        "cached_weak_component_count": nx.number_weakly_connected_components(graph),
        "station_registry_sha256": hashlib.sha256(
            registry_path.read_bytes()
        ).hexdigest(),
    }
    saved_graph = save_graph(graph, Path(graph_path), metadata=metadata)
    save_station_access(
        station_access,
        saved_graph,
        Path(access_path),
        station_registry_path=registry_path,
    )
    return {
        **metadata,
        "graph_path": str(saved_graph),
        "graph_bytes": saved_graph.stat().st_size,
        "station_access": station_access,
    }


class RoadNetwork:
    def __init__(
        self,
        graph: nx.MultiDiGraph,
        *,
        routing_mode: str = "osm_local_directed",
        station_access: Mapping[str, Mapping[str, Any]] | None = None,
    ):
        if not isinstance(graph, nx.MultiDiGraph) or graph.number_of_edges() == 0:
            raise ValueError("RoadNetwork requires a non-empty directed multigraph.")
        self.G = graph
        self.routing_mode = routing_mode
        self.station_access = {
            str(key): dict(value)
            for key, value in (station_access or {}).items()
        }
        self._nodes = list(graph.nodes())
        self._route_cache: dict[tuple[int, int], tuple[int, ...]] = {}

    @classmethod
    def synthetic(cls, stations: Sequence[Mapping[str, Any]], seed: int = 5):
        """Retain the legacy non-Paris demo routing mode only."""
        if not stations:
            raise ValueError("Synthetic routing requires station coordinates.")
        import numpy as np

        rng = np.random.default_rng(seed)
        station_points = [
            (float(station["lon"]), float(station["lat"]))
            for station in stations
        ]
        min_lon = min(point[0] for point in station_points) - 0.02
        max_lon = max(point[0] for point in station_points) + 0.02
        min_lat = min(point[1] for point in station_points) - 0.015
        max_lat = max(point[1] for point in station_points) + 0.015
        nodes = {}
        columns, rows = 18, 14
        for row in range(rows):
            for column in range(columns):
                lon = min_lon + column * (max_lon - min_lon) / (columns - 1)
                lat = min_lat + row * (max_lat - min_lat) / (rows - 1)
                if 0 < column < columns - 1:
                    lon += float(rng.uniform(-0.0004, 0.0004))
                if 0 < row < rows - 1:
                    lat += float(rng.uniform(-0.0004, 0.0004))
                node_id = row * columns + column
                nodes[(row, column)] = (node_id, lon, lat)
        graph = nx.MultiDiGraph()
        for node_id, lon, lat in nodes.values():
            graph.add_node(node_id, lon=lon, lat=lat)
        way_id = 1
        for row in range(rows):
            for column in range(columns):
                start = nodes[(row, column)]
                neighbors = []
                if column + 1 < columns:
                    neighbors.append(nodes[(row, column + 1)])
                if row + 1 < rows:
                    neighbors.append(nodes[(row + 1, column)])
                for end in neighbors:
                    length = _distance_m((start[1], start[2]), (end[1], end[2]))
                    for source, target, suffix in (
                        (start, end, "f"),
                        (end, start, "r"),
                    ):
                        graph.add_edge(
                            source[0], target[0], key=f"{way_id}:{suffix}",
                            length_m=length, highway="residential", name="",
                            maxspeed="", speed_kph=25.0, access="synthetic",
                            way_id=way_id, segment_index=0,
                            geometry=[[source[1], source[2]], [target[1], target[2]]],
                        )
                    way_id += 1
        return cls(graph, routing_mode="synthetic_network")

    @classmethod
    def load(
        cls,
        path: Path = CACHE,
        *,
        access_path: Path = ACCESS_CACHE,
        station_registry_path: Path = STATION_REGISTRY,
    ) -> RoadNetwork | None:
        path = Path(path)
        if not path.exists():
            return None
        graph, _ = _load_graph(path)
        access_file = Path(access_path)
        if not access_file.exists():
            raise FileNotFoundError(
                f"Missing Paris station-road access map {access_file}. Run: "
                "python -m sim.roads"
            )
        access_payload = json.loads(access_file.read_text(encoding="utf-8"))
        expected_graph_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        expected_registry_hash = hashlib.sha256(
            Path(station_registry_path).read_bytes()
        ).hexdigest()
        if access_payload.get("graph_sha256") != expected_graph_hash:
            raise ValueError(
                "Paris station-road access map does not match the cached graph. "
                "Run: python -m sim.roads"
            )
        if access_payload.get("station_registry_sha256") != expected_registry_hash:
            raise ValueError(
                "Paris station-road access map does not match the site registry. "
                "Run: python -m sim.roads"
            )
        station_access = access_payload.get("stations")
        if not isinstance(station_access, dict) or len(station_access) != 6:
            raise ValueError("Paris road cache must map exactly six station sites.")
        for station_id, mapping in station_access.items():
            node_id = int(mapping["access_node_id"])
            if node_id not in graph:
                raise ValueError(
                    f"Station {station_id} maps to missing road node {node_id}."
                )
        return cls(graph, station_access=station_access)

    def _nearest(self, point: Sequence[float], tolerance_m: float):
        if len(point) != 2 or not all(math.isfinite(float(value)) for value in point):
            raise ValueError(f"Invalid geographic coordinate {point!r}.")
        ranked = (
            (_distance_m(point, _node_coordinates(self.G, node)), node)
            for node in self._nodes
        )
        distance, node = min(ranked, key=lambda item: (item[0], item[1]))
        if distance > tolerance_m:
            return None, distance
        return node, distance

    def origin_points(self, bounds=None) -> list[list[float]]:
        nodes = self._nodes
        if bounds is not None:
            min_lon, min_lat, max_lon, max_lat = map(float, bounds)
            nodes = [
                node for node in nodes
                if min_lon <= self.G.nodes[node]["lon"] <= max_lon
                and min_lat <= self.G.nodes[node]["lat"] <= max_lat
            ]
        if not nodes:
            raise ValueError("No routable road nodes are available in the requested area.")
        return [_node_coordinates(self.G, node) for node in nodes]

    def _node_path(self, source: int, target: int) -> tuple[int, ...] | None:
        key = (source, target)
        if key in self._route_cache:
            return self._route_cache[key]
        try:
            path = tuple(nx.shortest_path(
                self.G, source, target, weight="length_m"
            ))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        if len(self._route_cache) < 20_000:
            self._route_cache[key] = path
        return path

    def route(
        self,
        origin: Sequence[float],
        destination: Sequence[float],
        *,
        max_connector_m: float = MAX_STATION_ACCESS_METERS,
    ) -> list[list[float]] | None:
        """Return road geometry plus short endpoint connectors, or no route."""
        source, source_distance = self._nearest(origin, max_connector_m)
        target, target_distance = self._nearest(destination, max_connector_m)
        if source is None or target is None:
            return None
        nodes = self._node_path(source, target)
        if nodes is None:
            return None
        coords = [_node_coordinates(self.G, node) for node in nodes]
        result = [[float(origin[0]), float(origin[1])]]
        result.extend(coords)
        result.append([float(destination[0]), float(destination[1])])
        compact = [result[0]]
        for point in result[1:]:
            if _distance_m(point, compact[-1]) > 0.01:
                compact.append(point)
        if source_distance > max_connector_m or target_distance > max_connector_m:
            return None
        return compact if len(compact) >= 2 else None

    def geojson(self) -> dict[str, Any]:
        """Export continuous OSM ways for the offline map layer."""
        ways: dict[int, dict[int, tuple[int, list[list[float]], dict[str, Any]]]] = {}
        for _, _, key, data in self.G.edges(keys=True, data=True):
            way_id = int(data["way_id"])
            segment_index = int(data["segment_index"])
            forward = str(key).endswith(":f")
            geometry = [
                [float(point[0]), float(point[1])]
                for point in data["geometry"]
            ]
            if not forward:
                geometry.reverse()
            properties = {
                "way_id": way_id,
                "highway": data["highway"],
                "name": data["name"],
                "maxspeed": data["maxspeed"],
                "access": data["access"],
                "speed_kph": data["speed_kph"],
            }
            segments = ways.setdefault(way_id, {})
            existing = segments.get(segment_index)
            rank = 0 if forward else 1
            if existing is None or rank < existing[0]:
                segments[segment_index] = (rank, geometry, properties)

        features = []
        for way_id, segments in sorted(ways.items()):
            lines = []
            current = []
            previous_index = None
            properties = None
            for segment_index, (_, geometry, properties) in sorted(segments.items()):
                if (
                    current
                    and segment_index == previous_index + 1
                    and current[-1] == geometry[0]
                ):
                    current.extend(geometry[1:])
                else:
                    if len(current) >= 2:
                        lines.append(current)
                    current = geometry.copy()
                previous_index = segment_index
            if len(current) >= 2:
                lines.append(current)
            if not lines:
                continue
            geometry = (
                {"type": "LineString", "coordinates": lines[0]}
                if len(lines) == 1
                else {"type": "MultiLineString", "coordinates": lines}
            )
            features.append({
                "type": "Feature",
                "properties": properties,
                "geometry": geometry,
            })
        return {"type": "FeatureCollection", "features": features}


def main() -> None:
    result = prepare_paris_geography()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
