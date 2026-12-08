"""Simulation engine: vehicles on a fast clock, the model on an hourly clock.

Vehicles follow road routes (or a deterministic street-grid fallback) at a
bounded speed. The model fires only when a simulated hour closes, because that
is the resolution it was trained at. The simulation remains the source of
ground truth for charging energy.
"""

import math
import logging
from bisect import bisect_right
from collections import deque

import numpy as np
import pandas as pd

from marl.config import MAX_STATIONS

from . import stations as st
from . import synth
from .demand_profiles import HistoricalDemandProfile
# KEEP_HOURS is re-exported: the engine owns the ring buffer, so callers
# (and test_sim_forecast) reasonably look for the window length here.
from .features_rt import KEEP_HOURS, FeatureBuffer
from .infrastructure import SyntheticInfrastructure
from .mappo_runtime import MAPPOController
from .roads import RoadNetwork, map_station_access
from .station_provider import DATASET_CONFIG
from .synthetic_warmup import WARMUP_SEED, generate_synthetic_warmup

SIM_HOUR_WALL_SECONDS = 8.0        # 1 simulated hour per 8 wall seconds
METRIC_WINDOW = 72                  # rolling window, in simulated hours
TRIP_SPEED_KPH = (18.0, 32.0)
log = logging.getLogger(__name__)


class MAPPOInferenceError(RuntimeError):
    """A policy inference failure; there is deliberately no fallback policy."""

    def __init__(self, message, *, completed_frame=None):
        super().__init__(message)
        self.completed_frame = completed_frame


class Session:
    __slots__ = (
        "entity_id", "station_id", "connect", "end", "energy_kwh", "departed",
        "vehicle_id", "duration",
    )

    def __init__(self, entity_id, station_id, connect, end, energy_kwh):
        self.departed = False
        self.entity_id = entity_id
        self.station_id = station_id
        self.connect = connect
        self.end = end
        self.duration = end - connect
        self.energy_kwh = energy_kwh
        self.vehicle_id = None

    def start(self, timestamp):
        self.connect = timestamp
        self.end = timestamp + self.duration

    def allocated(self, h0, h1):
        """kWh falling in [h0, h1), proportional to overlap - matches training."""
        total_min = (self.end - self.connect).total_seconds() / 60
        if total_min <= 0:
            return 0.0
        s = max(self.connect, h0)
        e = min(self.end, h1)
        overlap = (e - s).total_seconds() / 60
        if overlap <= 0:
            return 0.0
        return self.energy_kwh * (overlap / total_min)


class Vehicle:
    __slots__ = (
        "id", "path", "depart", "arrive", "station", "entity_id", "session",
        "kind", "state", "speed_kph", "progress_m", "route_length_m",
        "route_version", "_cumulative_m",
    )

    def __init__(
        self, vid, path, depart, station, entity_id, session, speed_kph, kind="in"
    ):
        self.id = vid
        self.station = station
        self.entity_id = entity_id
        self.session = session
        self.kind = kind
        self.state = "departing" if kind == "out" else "approaching"
        self.speed_kph = float(speed_kph)
        if not math.isfinite(self.speed_kph) or not (
            TRIP_SPEED_KPH[0] <= self.speed_kph <= TRIP_SPEED_KPH[1]
        ):
            raise ValueError(
                f"Vehicle speed must be within {TRIP_SPEED_KPH[0]}-"
                f"{TRIP_SPEED_KPH[1]} km/h."
            )
        self.progress_m = 0.0
        self.route_version = 0
        self._set_route(path)
        self.depart = depart
        self.arrive = depart + pd.Timedelta(
            seconds=max(1.0, self.route_length_m / (self.speed_kph / 3.6))
        )

    def _set_route(self, path):
        if len(path) < 2:
            raise ValueError("A vehicle route must contain at least two points.")
        self.path = [[float(point[0]), float(point[1])] for point in path]
        self._cumulative_m = [0.0]
        for start, end in zip(self.path, self.path[1:]):
            self._cumulative_m.append(
                self._cumulative_m[-1] + _distance_m(start, end)
            )
        self.route_length_m = self._cumulative_m[-1]

    def start_charging(self, session_end):
        self.state = "charging"
        self.progress_m = self.route_length_m
        self.arrive = session_end

    def start_departure(self, path, depart, speed_kph):
        self._set_route(path)
        self.progress_m = 0.0
        self.speed_kph = float(speed_kph)
        if not math.isfinite(self.speed_kph) or not (
            TRIP_SPEED_KPH[0] <= self.speed_kph <= TRIP_SPEED_KPH[1]
        ):
            raise ValueError(
                f"Vehicle speed must be within {TRIP_SPEED_KPH[0]}-"
                f"{TRIP_SPEED_KPH[1]} km/h."
            )
        self.depart = depart
        self.arrive = depart + pd.Timedelta(
            seconds=max(1.0, self.route_length_m / (self.speed_kph / 3.6))
        )
        self.kind = "out"
        self.state = "departing"
        self.session = None
        self.route_version += 1

    def pose(self, now):
        if self.state in {"charging", "queued"}:
            return self.path[-1][:], self.progress_m, _bearing_degrees(
                self.path[-2], self.path[-1]
            )

        elapsed = max(0.0, (now - self.depart).total_seconds())
        distance = min(
            self.route_length_m,
            elapsed * self.speed_kph / 3.6,
        )
        self.progress_m = max(self.progress_m, distance)
        remaining = self.route_length_m - self.progress_m
        if self.state == "approaching" and remaining <= max(
            100.0, self.speed_kph / 3.6 * 45.0
        ):
            self.state = "arriving"
        if self.progress_m >= self.route_length_m:
            return self.path[-1][:], self.progress_m, _bearing_degrees(
                self.path[-2], self.path[-1]
            )

        segment = min(
            max(bisect_right(self._cumulative_m, self.progress_m) - 1, 0),
            len(self.path) - 2,
        )
        while (
            segment < len(self.path) - 1
            and self._cumulative_m[segment + 1] <= self._cumulative_m[segment]
        ):
            segment += 1
        if segment >= len(self.path) - 1:
            return self.path[-1][:], self.progress_m, _bearing_degrees(
                self.path[-2], self.path[-1]
            )

        length = self._cumulative_m[segment + 1] - self._cumulative_m[segment]
        local = (self.progress_m - self._cumulative_m[segment]) / length
        start, end = self.path[segment], self.path[segment + 1]
        position = [
            start[0] + (end[0] - start[0]) * local,
            start[1] + (end[1] - start[1]) * local,
        ]
        return position, self.progress_m, _bearing_degrees(start, end)

    def position(self, now):
        return self.pose(now)[0]


def _distance_m(start, end):
    earth_radius_m = 6_371_000.0
    lat1, lat2 = math.radians(start[1]), math.radians(end[1])
    delta_lat = lat2 - lat1
    delta_lon = math.radians(end[0] - start[0])
    haversine = (
        math.sin(delta_lat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2.0) ** 2
    )
    return 2.0 * earth_radius_m * math.asin(min(1.0, math.sqrt(haversine)))


def _bearing_degrees(start, end):
    lat1, lat2 = math.radians(start[1]), math.radians(end[1])
    delta_lon = math.radians(end[0] - start[0])
    y = math.sin(delta_lon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - (
        math.sin(lat1) * math.cos(lat2) * math.cos(delta_lon)
    )
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


class Engine:
    def __init__(
        self,
        model,
        warmup_hourly=None,
        warmup_sessions=None,
        seed=5,
        *,
        station_mode="synthetic",
        dataset="paris",
        station_cache=None,
        refresh_stations=False,
        max_stations=MAX_STATIONS,
        road_network=None,
    ):
        self.rng = np.random.default_rng(seed)
        self.model = model
        self.station_mode = station_mode
        self.dataset = str(dataset).strip().lower()
        self.demand_profile = None
        expanding_state = None
        if station_mode == "osm":
            if max_stations != MAX_STATIONS:
                raise ValueError(
                    f"The existing MAPPO checkpoint requires exactly "
                    f"{MAX_STATIONS} stations."
                )
            self.sites, self.stations, self.geography = st.build_osm(
                self.dataset,
                cache_path=station_cache,
                refresh=refresh_stations,
                max_stations=max_stations,
            )
            dataset_config = DATASET_CONFIG[self.dataset]
            self.timezone = dataset_config["timezone"]
            source_dataset = self.dataset
            region = dataset_config["region"]
            self.demand_profile = HistoricalDemandProfile.load(self.dataset)
            warmup_hourly, warmup_sessions, expanding_state = (
                self.demand_profile.warmup()
            )
            self.geography.update({
                "station_source": "openstreetmap",
                "demand_source": "historical_profile",
                "demand_profile_entity": self.demand_profile.entity_id,
                "controller": "MAPPO",
                "station_mode": "osm",
            })
            coordinates = [(s["lon"], s["lat"]) for s in self.stations]
            self.centre = (
                sum(point[0] for point in coordinates) / len(coordinates),
                sum(point[1] for point in coordinates) / len(coordinates),
            )
        elif station_mode == "synthetic":
            if self.dataset != "paris":
                raise ValueError(
                    "Synthetic geography is available only for the Paris demo."
                )
            self.sites, self.stations, station_metadata = st.build_paris_belib()
            if len(self.stations) != MAX_STATIONS:
                raise ValueError(
                    "The existing MAPPO checkpoint requires exactly "
                    f"{MAX_STATIONS} synthetic demo stations."
                )
            self.timezone = "Europe/Paris"
            source_dataset = "paris"
            region = "France"
            station_coordinates = [
                (float(station["lon"]), float(station["lat"]))
                for station in self.stations
            ]
            self.centre = (
                sum(point[0] for point in station_coordinates) / len(station_coordinates),
                sum(point[1] for point in station_coordinates) / len(station_coordinates),
            )
            self.geography = {
                "dataset": "paris",
                "dataset_label": "Paris, France",
                "provider": "paris_data_belib",
                "attribution": (
                    "City of Paris — Belib' public EV charging station dataset"
                ),
                "cache_used": False,
                "location_note": (
                    "Station locations are official Paris Data Belib sites; "
                    "demand and trips are synthetic."
                ),
                "station_source": "paris_data_belib",
                "demand_source": "synthetic_profile",
                "controller": "MAPPO",
                "station_mode": "synthetic",
                "station_snapshot_date": station_metadata.get("snapshot_date"),
                "station_capacity_note": station_metadata.get(
                    "station_capacity_note"
                ),
            }
        else:
            raise ValueError("station_mode must be 'synthetic' or 'osm'.")
        self.entities = [s["entity_id"] for s in self.sites]
        self.operating_mode = getattr(
            model, "operating_mode", "exploratory_out_of_domain"
        )
        self.model_metadata = (
            model.public_metadata()
            if hasattr(model, "public_metadata")
            else {
                "model_name": "Hurdle-XGBoost",
                "training_data_source": getattr(model, "data_source", "unknown"),
                "operating_mode": self.operating_mode,
                "target_contract_status": "unknown",
                "domain_shift_warning": (
                    "Exploratory out-of-domain inference only; target contract "
                    "has not been verified."
                ),
            }
        )
        if station_mode == "synthetic":
            warmup = generate_synthetic_warmup(
                self.entities, seed=WARMUP_SEED
            )
            warmup_hourly = warmup.hourly
            warmup_sessions = warmup.sessions
            expanding_state = None
            self.geography["warmup"] = warmup.metadata
        self.by_entity = {}
        self.station_xy = {}
        for s in self.stations:
            self.by_entity.setdefault(s["entity_id"], []).append(s)
            self.station_xy[s["id"]] = (s["lon"], s["lat"])
        statistics = (
            model.entity_statistics_provenance(self.entities)
            if hasattr(model, "entity_statistics_provenance")
            else {}
        )
        self.station_identity = {
            str(station["id"]): {
                "station_id": str(station["id"]),
                "entity_id": str(station["entity_id"]),
                "entity_statistics": statistics.get(
                    str(station["entity_id"]),
                    {"source": "unknown"},
                ),
            }
            for station in self.stations
        }
        self.model_metadata["station_identity"] = self.station_identity
        self.model_metadata["warmup"] = self.geography.get("warmup")
        self.mappo = MAPPOController(
            self.stations, model_metadata=self.model_metadata
        )
        if tuple(self.mappo.station_ids) != tuple(s["id"] for s in self.stations):
            raise ValueError("MAPPO agent IDs must exactly match map station IDs.")
        self.allocation_strategy = "mappo"
        self._pending_allocation_action = None
        self._pending_allocation_forecast = None
        self._pending_strategy_metrics = None
        self.completed_status = {
            "available": False,
            "state": "waiting",
            "strategy": self.allocation_strategy,
            "time_step": None,
        }
        self._strategy_history = []

        self.buffer = FeatureBuffer(
            self.entities, source_dataset=source_dataset, region=region
        )
        if expanding_state is None and station_mode != "synthetic":
            expanding_state = model.meta.get("expanding_state")
        if warmup_hourly is not None and len(warmup_hourly):
            self.buffer.warm(warmup_hourly, warmup_sessions,
                             prior=expanding_state)
        self.warmup_sessions = warmup_sessions

        last = self.buffer.last_hour()
        self.now = (last + pd.Timedelta(hours=1)) if last is not None \
            else pd.Timestamp("2025-01-06 00:00", tz="UTC")
        self.hour_start = self.now.floor("h")
        self.initial_mappo_frame = None
        if station_mode == "osm" and last is not None:
            initial_current = self._distribute_profile_demand({
                entity: self.buffer.hourly[entity][-1][1]
                for entity in self.entities
            })
            initial_forecast = self._forecast_next_station_demand()
            self.initial_mappo_frame = self.mappo.advance(
                initial_current, initial_forecast
            )
            self.initial_mappo_frame["forecast_hour"] = self.now.isoformat()

        if road_network is not None:
            self.road = road_network
        elif self.dataset == "paris":
            self.road = RoadNetwork.load()
            if self.road is None:
                raise FileNotFoundError(
                    "The offline Paris road graph is missing. Run "
                    "`python -m sim.roads` during setup before starting the Twin."
                )
        else:
            self.road = RoadNetwork.synthetic(self.stations, seed=seed)
        self.routing_mode = self.road.routing_mode
        self.routed = self.routing_mode.startswith("osm")
        self.routing_failures = 0
        if self.dataset == "paris":
            if station_mode == "synthetic":
                access_by_station = self.road.station_access
            else:
                routable_stations = [
                    {
                        **station,
                        "source_station_id": station.get(
                            "source_station_id",
                            f"{station.get('osm_type', 'osm')}/{station.get('osm_id', station['id'])}",
                        ),
                    }
                    for station in self.stations
                ]
                access_by_station = map_station_access(
                    self.road.G, routable_stations
                )
            if set(access_by_station) != {str(station["id"]) for station in self.stations}:
                raise ValueError(
                    "The cached road access map does not match the six Paris sites. "
                    "Run `python -m sim.roads` to rebuild it."
                )
            for station in self.stations:
                access = access_by_station[str(station["id"])]
                expected_source_station_id = station.get(
                    "source_station_id",
                    f"{station.get('osm_type', 'osm')}/{station.get('osm_id', station['id'])}",
                )
                if (
                    access.get("source_station_id")
                    != expected_source_station_id
                    or access.get("actual_coordinates")
                    != [float(station["lon"]), float(station["lat"])]
                ):
                    raise ValueError(
                        f"Cached road access for {station['id']} is stale. "
                        "Run `python -m sim.roads` to rebuild it."
                    )
        station_lons = [float(station["lon"]) for station in self.stations]
        station_lats = [float(station["lat"]) for station in self.stations]
        self.origins = self.road.origin_points((
            min(station_lons) - 0.025,
            min(station_lats) - 0.02,
            max(station_lons) + 0.025,
            max(station_lats) + 0.02,
        ))
        if not self.origins:
            raise ValueError(
                "No routable vehicle origins are available near the selected sites."
            )
        self.infrastructure = SyntheticInfrastructure(
            self.stations, self.road,
            station_source=self.geography["station_source"],
        )
        self.stations_by_id = {
            str(station["id"]): station for station in self.stations
        }
        self.station_points = {
            str(station["id"]): max(1, int(station.get("n_points") or 1))
            for station in self.stations
        }
        self.station_point_sources = {
            str(station["id"]): (
                "station_metadata"
                if station.get("n_points")
                else "estimated_default_1_port"
            )
            for station in self.stations
        }
        self.station_power_kw = {
            str(station["id"]): (
                sum(
                    float(value)
                    for value in station.get(
                        "power_ratings_kw_by_pdc", {}
                    ).values()
                    if value is not None
                ) / max(
                    1,
                    sum(
                        value is not None
                        for value in station.get(
                            "power_ratings_kw_by_pdc", {}
                        ).values()
                    ),
                )
                if station.get("power_ratings_kw_by_pdc")
                else (
                    float(station["rated_kw"])
                    if station.get("rated_kw") is not None else 7.4
                )
            )
            for station in self.stations
        }
        self.station_power_sources = {
            str(station["id"]): (
                "paris_data_point_nominal_ratings_mean"
                if station.get("power_ratings_kw_by_pdc")
                else "station_metadata"
                if station.get("rated_kw") is not None
                else "estimated_default_7.4_kw_per_port"
            )
            for station in self.stations
        }
        self.station_queues = {
            station_id: deque() for station_id in self.station_points
        }
        self.vehicles = {}
        self.pending = deque()
        self.active = []            # sessions still charging
        self.hour_sessions = []     # sessions that connected in the current hour
        self.vid = 0
        self._routes_dirty = False

        # one entry per site per hour, so the cap is scaled by site count
        self.history = deque(maxlen=METRIC_WINDOW * len(self.entities))
        self.per_site = {e: deque(maxlen=METRIC_WINDOW) for e in self.entities}
        self.last_actual = {
            e: (self.buffer.hourly[e][-1][1] if self.buffer.hourly[e] else 0.0)
            for e in self.entities
        }
        self.sim_hours = 0
        self.frame = 0
        self.last_frame = None
        self._schedule_hour(self.hour_start)

    def set_allocation_strategy(self, strategy):
        strategy_name = str(strategy).strip().lower()
        if strategy_name != "mappo":
            raise ValueError("The only supported allocation strategy is 'mappo'.")
        self.allocation_strategy = strategy_name
        self.mappo.reset()
        self._pending_allocation_action = None
        self._pending_allocation_forecast = None
        self._pending_strategy_metrics = None
        self.completed_status = {
            "available": False,
            "state": "waiting",
            "strategy": self.allocation_strategy,
            "time_step": None,
        }
        self.last_frame = None
        return self.allocation_strategy

    def _allocation_action(
        self, actual_by_station, forecast_by_station, renewable_available=None
    ):
        if self.allocation_strategy == "mappo":
            try:
                available = (
                    self.infrastructure.generation(
                        self.hour_start + pd.Timedelta(hours=1)
                    )["renewable_generation_kwh"]
                    if renewable_available is None else renewable_available
                )
                return self.mappo.plan_action(
                    actual_by_station,
                    forecast_by_station,
                    renewable_available=available,
                )
            except Exception as exc:
                raise MAPPOInferenceError(
                    f"MAPPO inference failed: {exc}"
                ) from exc
        raise ValueError(f"Unsupported allocation strategy: {self.allocation_strategy!r}")

    def _execute_strategy_step(self, actual_by_station, forecast_by_station):
        generation = self.infrastructure.generation(self.hour_start)
        next_generation = self.infrastructure.generation(
            self.hour_start + pd.Timedelta(hours=1)
        )
        if self._pending_allocation_action is None:
            action = self._allocation_action(
                actual_by_station,
                forecast_by_station,
                next_generation["renewable_generation_kwh"],
            )
            self._pending_allocation_action = action
            self._pending_allocation_forecast = dict(forecast_by_station)
            self._pending_strategy_metrics = {
                "strategy": self.allocation_strategy,
                "actual_energy_served": 0.0,
                "actual_unserved": 0.0,
                "renewable_used": 0.0,
                "grid_used": 0.0,
                "renewable_utilization": 0.0,
                "global_reward": 0.0,
            }
            self.completed_status = {
                "available": False,
                "state": "waiting",
                "strategy": self.allocation_strategy,
                "time_step": None,
            }
            return action, self._pending_strategy_metrics

        rewards, _, info = self.mappo.environment.step(
            self._pending_allocation_action,
            self._pending_allocation_forecast,
            lambda: dict(actual_by_station),
            forecast_source="model",
            renewable_available_next=next_generation[
                "renewable_generation_kwh"
            ],
        )
        metrics = {
            "strategy": self.allocation_strategy,
            "time_step": int(info["time_step"]),
            "actual_energy_served": float(info["actual_energy_served"]),
            "actual_unserved": float(info["actual_unserved"]),
            "renewable_used": float(info["renewable_used"]),
            "grid_used": float(info["grid_used"]),
            "renewable_available": float(info["renewable_available"]),
            "renewable_allocated": float(info["renewable_allocated"]),
            "grid_allocated": float(info["grid_allocated"]),
            "allocated_energy": float(info["allocated_energy"]),
            "unused_or_curtailed_energy": float(info["unused_or_curtailed_energy"]),
            "unused_renewable_available": float(info["unused_renewable_available"]),
            "unallocated_renewable": float(info["unallocated_renewable"]),
            "curtailed_allocated_renewable": float(info["curtailed_allocated_renewable"]),
            "curtailed_allocated_grid": float(info["curtailed_allocated_grid"]),
            "grid_capacity_kwh": float(info["total_grid_capacity"]),
            "grid_load_after": float(info["grid_load_after"]),
            "grid_utilization": float(info["grid_utilization"]),
            "station_utilization": dict(info["station_utilization_by_station"]),
            "constraint_violations": info.get("constraint_violations", {}),
            "renewable_utilization": (
                float(info["renewable_used"]) / float(info["renewable_available"])
                if float(info["renewable_available"]) > 0 else 0.0
            ),
            "global_reward": float(sum(rewards.values())),
            "reward_components": info.get("reward_components", {}),
            "allocations": info.get("allocations", {}),
            "station_energy": {
                station_id: {
                    "actual_demand": float(info["actual_demand_next"][station_id]),
                    "energy_served": float(
                        info["actual_energy_served_by_station"][station_id]
                    ),
                    "unserved_energy": float(
                        info["actual_unserved_by_station"][station_id]
                    ),
                    "renewable_used": float(
                        info["renewable_used_by_station"][station_id]
                    ),
                    "grid_used": float(info["grid_used_by_station"][station_id]),
                    "capacity_kw": float(self.mappo.capacities[station_id]),
                    "port_count": self.station_points[station_id],
                }
                for station_id in self.mappo.station_ids
            },
            "generation": generation,
            "forecast": dict(info["forecast_demand"]),
            "actual_demand": dict(actual_by_station),
        }
        metrics["feeder_flows"] = self.infrastructure.hourly_feeder_flows(
            metrics["station_energy"], generation
        )
        if hasattr(self.infrastructure, "validate_hourly_flows"):
            validation = self.infrastructure.validate_hourly_flows(
                metrics["station_energy"],
                generation,
                current_grid_load=float(info["current_grid_load"]),
            )
            metrics["infrastructure_validation"] = {
                "valid": validation["valid"],
                "violations": validation["violations"],
                "topology_valid": validation["topology_valid"],
                "substation_throughput_kwh": validation["substation_throughput_kwh"],
                "substation_throughput_within_grid_rating": validation[
                    "substation_throughput_within_grid_rating"
                ],
            }
        self._pending_strategy_metrics = metrics
        self.completed_status = {
            "available": True,
            "state": "completed",
            "strategy": self.allocation_strategy,
            "time_step": int(info["time_step"]),
        }
        action = self._allocation_action(
            actual_by_station,
            forecast_by_station,
            next_generation["renewable_generation_kwh"],
        )
        self._pending_allocation_action = action
        self._pending_allocation_forecast = dict(forecast_by_station)
        return action, metrics

    # ---------- arrivals ----------

    def _schedule_hour(self, hour):
        local = hour.tz_convert(self.timezone)
        scheduled = []
        for site in self.sites:
            e = site["entity_id"]
            if self.demand_profile is not None:
                lam = self.demand_profile.arrival_rate(
                    local.hour, local.weekday() >= 5
                )
            else:
                lam = synth.arrival_rate(
                    e, local.hour, local.weekday() >= 5,
                    dayofyear=local.dayofyear,
                )
            n = self.rng.poisson(lam)
            for _ in range(n):
                requested_arrival = hour + pd.Timedelta(
                    minutes=float(self.rng.uniform(0, 60))
                )
                station = self.by_entity[e][
                    self.rng.integers(len(self.by_entity[e]))
                ]
                origin, path = self._route_to_station(station)
                speed_kph = float(self.rng.uniform(*TRIP_SPEED_KPH))
                travel_seconds = max(
                    1.0,
                    sum(_distance_m(a, b) for a, b in zip(path, path[1:]))
                    / (speed_kph / 3.6),
                )
                depart = requested_arrival - pd.Timedelta(seconds=travel_seconds)
                arrive = requested_arrival
                if depart < self.now:
                    depart = self.now
                    arrive = depart + pd.Timedelta(seconds=travel_seconds)
                scheduled.append(
                    (depart, arrive, e, station, path, speed_kph)
                )
        self.pending = deque(sorted(
            [*self.pending, *scheduled], key=lambda trip: trip[0]
        ))

    def _distribute_profile_demand(self, profile_demand):
        capacities = self.mappo.capacities
        station_demand = {}
        for entity in self.entities:
            group = [
                station for station in self.stations
                if station["entity_id"] == entity
            ]
            total = max(0.0, float(profile_demand.get(entity, 0.0)))
            capacity_total = sum(capacities[station["id"]] for station in group)
            for station in group:
                station_demand[station["id"]] = (
                    total * capacities[station["id"]] / capacity_total
                    if capacity_total > 0
                    else total / len(group)
                )
        if set(station_demand) != set(self.mappo.station_ids):
            raise ValueError("Demand station IDs do not match the MAPPO agents.")
        return station_demand

    def _forecast_next_station_demand(self):
        next_rows = self.buffer.feature_rows_for_next_hour()
        if next_rows is None or len(next_rows) != len(self.entities):
            raise ValueError(
                "The leakage-safe feature buffer did not produce one next-hour "
                "forecast row per dataset profile."
            )
        prediction, _ = self.model.predict(next_rows)
        if len(prediction) != len(next_rows):
            raise ValueError("The model returned a mismatched next-hour forecast.")
        by_entity = {
            str(entity): float(value)
            for entity, value in zip(next_rows["entity_id"], prediction)
        }
        self._next_forecast_timestamp = pd.Timestamp(
            pd.to_datetime(next_rows["hour"], utc=True).max()
        )
        self.model_metadata["forecast_timestamp"] = (
            self._next_forecast_timestamp.isoformat()
        )
        return self._distribute_profile_demand(by_entity)

    def _outer_point(self):
        return list(self.origins[self.rng.integers(len(self.origins))])

    def _path(self, origin, dest):
        """Return a path on the configured road graph, never a straight-line fallback."""
        route = self.road.route(tuple(origin), tuple(dest))
        if route and len(route) > 1:
            return route
        self.routing_failures += 1
        raise RuntimeError(
            f"No valid directed road route exists from {origin!r} to {dest!r}."
        )

    def _route_to_station(self, station):
        destination = [float(station["lon"]), float(station["lat"])]
        for _ in range(min(64, len(self.origins))):
            origin = self._outer_point()
            route = self.road.route(tuple(origin), tuple(destination))
            if route and len(route) > 1:
                return origin, route
            self.routing_failures += 1
        raise RuntimeError(
            f"Could not find a directed road route to station {station['id']} "
            f"after trying alternate origins ({self.routing_failures} route failures)."
        )

    def _route_from_station(self, station_id):
        origin = self.station_xy[station_id]
        for _ in range(min(64, len(self.origins))):
            destination = self._outer_point()
            route = self.road.route(tuple(origin), tuple(destination))
            if route and len(route) > 1:
                return route
            self.routing_failures += 1
        raise RuntimeError(
            f"Could not find a directed road route away from station {station_id} "
            f"after trying alternate destinations ({self.routing_failures} route failures)."
        )

    def _spawn_departure(self, session):
        """Continue the same vehicle on its outbound trip after charging."""
        xy = self.station_xy.get(session.station_id)
        if xy is None:
            raise RuntimeError(
                f"Station {session.station_id} has no route coordinates."
            )
        vehicle = self.vehicles.get(session.vehicle_id)
        if vehicle is None:
            raise RuntimeError(
                f"Charging session {session.station_id} has no associated vehicle."
            )
        path = self._route_from_station(session.station_id)
        speed_kph = float(self.rng.uniform(*TRIP_SPEED_KPH))
        vehicle.start_departure(path, self.now, speed_kph)
        self._routes_dirty = True

    def _spawn(self, depart, arrive, entity, station, path, speed_kph):

        if self.demand_profile is not None:
            local = arrive.tz_convert(self.timezone)
            dur_h, energy = self.demand_profile.sample_session(
                self.rng, local.hour, local.weekday() >= 5
            )
        else:
            dur_h, energy = synth.sample_session(self.rng, entity)
        session = Session(entity, station["id"], arrive,
                          arrive + pd.Timedelta(hours=dur_h), energy)

        self.vid += 1
        v = Vehicle(
            f"v{self.vid}", path, depart, station["id"], entity, session,
            speed_kph,
        )
        session.vehicle_id = v.id
        self.vehicles[v.id] = v
        self._routes_dirty = True

    # ---------- clock ----------

    def advance(self, wall_dt):
        sim_dt = pd.Timedelta(seconds=wall_dt * 3600.0 / SIM_HOUR_WALL_SECONDS)
        target = self.now + sim_dt
        closed = None
        while self.hour_start + pd.Timedelta(hours=1) <= target:
            self.now = self.hour_start + pd.Timedelta(hours=1)
            self._drain()
            closed = self._close_hour()
        self.now = target
        self._drain()
        return closed

    def _drain(self):
        while self.pending and self.pending[0][0] <= self.now:
            self._spawn(*self.pending.popleft())
        done = [
            vid for vid, vehicle in self.vehicles.items()
            if vehicle.state in {"approaching", "arriving", "departing"}
            and vehicle.arrive <= self.now
        ]
        for vid in done:
            vehicle = self.vehicles[vid]
            if vehicle.state == "departing":
                del self.vehicles[vid]
                self._routes_dirty = True
                continue
            session = vehicle.session
            if session is None:
                raise RuntimeError(
                    f"Arriving vehicle {vehicle.id} has no charging session."
                )
            vehicle.state = "queued"
            vehicle.progress_m = vehicle.route_length_m
            self.station_queues[session.station_id].append(session)
            self._routes_dirty = True
        for s in self.active:                  # finished charging: drive away
            if not s.departed and s.end <= self.now:
                s.departed = True
                self._spawn_departure(s)
        self._start_queued_sessions()

    def _start_queued_sessions(self):
        for station_id, queue in self.station_queues.items():
            occupied = sum(
                session.station_id == station_id and session.connect <= self.now < session.end
                for session in self.active
            )
            available = max(self.station_points[station_id] - occupied, 0)
            for _ in range(available):
                if not queue:
                    break
                session = queue.popleft()
                session.start(self.now)
                self.active.append(session)
                self.hour_sessions.append(session)
                vehicle = self.vehicles.get(session.vehicle_id)
                if vehicle is None:
                    raise RuntimeError(
                        f"Queued session {station_id} has no associated vehicle."
                    )
                vehicle.start_charging(session.end)
                self._routes_dirty = True

    def station_port_status(self):
        status = {}
        for station_id, port_count in self.station_points.items():
            occupied = sum(
                session.station_id == station_id
                and session.connect <= self.now < session.end
                for session in self.active
            )
            available = max(port_count - occupied, 0)
            power_per_port = getattr(self, "station_power_kw", {}).get(
                station_id, 7.4
            )
            status[station_id] = {
                "port_count": port_count,
                "occupied_ports": min(occupied, port_count),
                "available_ports": available,
                "queued_vehicles": len(self.station_queues[station_id]),
                "port_count_source": getattr(
                    self, "station_point_sources", {}
                ).get(station_id, "estimated_default_1_port"),
                "port_power_kw": power_per_port,
                "port_power_source": getattr(
                    self, "station_power_sources", {}
                ).get(station_id, "estimated_default_7.4_kw_per_point"),
                "capacity_kw": (
                    None if self.stations_by_id[station_id].get(
                        "station_source"
                    ) == "paris_data_belib"
                    else power_per_port * port_count
                ),
                "available_power_kw": (
                    None if self.stations_by_id[station_id].get(
                        "station_source"
                    ) == "paris_data_belib"
                    else power_per_port * available
                ),
            }
        return status

    def _close_hour(self):
        h0, h1 = self.hour_start, self.hour_start + pd.Timedelta(hours=1)

        actual, started = {}, {}
        actual_by_station = {station["id"]: 0.0 for station in self.stations}
        for e in self.entities:
            actual[e] = 0.0
            started[e] = []
        for s in self.active:
            if s.end > h0 and s.connect < h1:
                energy = s.allocated(h0, h1)
                actual[s.entity_id] += energy
                actual_by_station[s.station_id] += energy
        for s in self.hour_sessions:
            if h0 <= s.connect < h1:
                started[s.entity_id].append(s.connect)

        for e in self.entities:
            self.buffer.append(e, h0, actual[e], started[e])

        rows = self.buffer.feature_rows()
        preds, probs = {}, {}
        if rows is not None and len(rows):
            p, pr = self.model.predict(rows)
            for i, e in enumerate(rows["entity_id"]):
                preds[e] = float(p[i])
                probs[e] = float(pr[i])

        forecast_by_station = self._forecast_next_station_demand()
        inference_error = None
        try:
            strategy_action, strategy_step = self._execute_strategy_step(
                actual_by_station,
                forecast_by_station,
            )
        except MAPPOInferenceError as exc:
            if (
                not self.completed_status["available"]
                or self._pending_strategy_metrics is None
            ):
                raise
            inference_error = exc
            strategy_action = {}
            strategy_step = self._pending_strategy_metrics
        next_generation = self.infrastructure.generation(h1)
        completed_generation = (
            strategy_step.get("generation")
            if self.completed_status["available"]
            and strategy_step.get("generation") is not None
            else next_generation
        )
        completed_renewable_available = (
            strategy_step.get("renewable_available")
            if self.completed_status["available"]
            and strategy_step.get("renewable_available") is not None
            else self.mappo.environment.renewable_available
        )
        mappo_frame = {
            "station_count": len(self.mappo.station_ids),
            "station_ids": list(self.mappo.station_ids),
            "agent_ids": list(self.mappo.station_ids),
            "forecast_demand": dict(forecast_by_station),
            "current_demand": dict(actual_by_station),
            "capacity_kwh": dict(self.mappo.capacities),
            "capacity_source": dict(self.mappo.capacity_sources),
            "renewable_availability_kwh": completed_renewable_available,
            "next_hour_renewable_availability_kwh": self.mappo.environment.renewable_available,
            "grid_capacity_kwh": self.mappo.environment.grid_capacity,
            "next_hour_plan": strategy_action,
            "planned_renewable_request": {
                station: allocation["renewable"]
                for station, allocation in strategy_action.items()
            },
            "planned_grid_request": {
                station: allocation["grid"]
                for station, allocation in strategy_action.items()
            },
            "renewable_allocation": {
                station: strategy_step.get("allocations", {}).get(station, {}).get("renewable", 0.0)
                for station in self.mappo.station_ids
            },
            "grid_allocation": {
                station: strategy_step.get("allocations", {}).get(station, {}).get("grid", 0.0)
                for station in self.mappo.station_ids
            },
            "renewable_utilization": strategy_step.get("renewable_utilization"),
            "generation": completed_generation,
            "next_hour_generation": next_generation,
            "completed_step": strategy_step,
            "controller": self.allocation_strategy,
            "strategy": self.allocation_strategy,
            "forecast_hour": h1.isoformat(),
            "forecast_timestamp": h1.isoformat(),
            "model_metadata": self.model_metadata,
            "station_identity": self.station_identity,
        }

        site_frames = []
        for site in self.sites:
            e = site["entity_id"]
            a = actual[e]
            pred = preds.get(e, 0.0)
            pers = self.last_actual[e]
            self.per_site[e].append((pred, a, pers))
            self.history.append((pred, a, pers))
            site_frames.append({
                "entity_id": e, "label": site["label"],
                "lon": site["lon"], "lat": site["lat"],
                "kwh_actual": round(a, 3),
                "kwh_pred": round(pred, 3),
                "kwh_persistence": round(pers, 3),
                "p_charge": round(probs.get(e, 0.0), 4),
                "abs_err": round(abs(pred - a), 3),
                "sessions_started": len(started[e]),
                "site_metrics": _metrics(self.per_site[e]),
            })
            self.last_actual[e] = a

        self.active = [s for s in self.active if s.end > h1]
        self.hour_sessions = [s for s in self.hour_sessions if s.connect >= h1]
        self.hour_start = h1
        self.sim_hours += 1
        self._schedule_hour(h1)

        step = len(self.entities)
        recent = list(self.history)[-48 * step:]
        series = []
        for i in range(0, len(recent) - step + 1, step):
            chunk = recent[i:i + step]
            series.append({
                "p": round(sum(c[0] for c in chunk), 2),
                "a": round(sum(c[1] for c in chunk), 2),
                "q": round(sum(c[2] for c in chunk), 2),
            })

        self.last_frame = {
            "type": "hour",
            "series": series,
            "sim_hour": h0.isoformat(),
            "sim_hours_elapsed": self.sim_hours,
            "sites": site_frames,
            "overall": {**_metrics(self.history),
                        "hours": len(self.history) // len(self.entities)},
            "n_active_sessions": len(self.active),
            "station_source": self.geography["station_source"],
            "demand_source": self.geography["demand_source"],
            "routing_mode": self.routing_mode,
            "model_metadata": self.model_metadata,
            "station_identity": self.station_identity,
            "forecast_timestamp": h1.isoformat(),
            "controller": self.allocation_strategy,
            "strategy": self.allocation_strategy,
            "allocation": {
                "strategy": self.allocation_strategy,
                "action": strategy_action,
                "metrics": strategy_step,
            },
            "completed_status": dict(self.completed_status),
            "port_status": self.station_port_status(),
            "mappo": mappo_frame,
        }
        if inference_error is not None:
            inference_error.completed_frame = self.last_frame
            raise inference_error
        return self.last_frame

    # ---------- fast channel ----------

    def positions(self):
        self.frame += 1
        send_routes = self._routes_dirty or (self.frame % 10 == 1)

        moving = []
        for v in self.vehicles.values():
            if v.state == "queued":
                continue
            position, progress_m, bearing = v.pose(self.now)
            lon, lat = position
            moving.append({
                "id": v.id,
                "lon": round(lon, 6),
                "lat": round(lat, 6),
                "e": v.entity_id,
                "k": v.kind,
                "state": v.state,
                "station_id": v.station,
                "destination_station_id": (
                    v.station if v.kind == "in" else None
                ),
                "destination_lon": round(v.path[-1][0], 6),
                "destination_lat": round(v.path[-1][1], 6),
                "speed_kph": round(v.speed_kph, 3),
                "bearing": round(bearing, 3),
                "route_progress": round(progress_m, 3),
                "route_length": round(v.route_length_m, 3),
                "progress_fraction": (
                    round(progress_m / v.route_length_m, 6)
                    if v.route_length_m > 0 else 1.0
                ),
                "route_version": v.route_version,
            })

        charging = []
        for s in self.active:
            xy = self.station_xy.get(s.station_id)
            if xy and s.connect <= self.now < s.end:
                charging.append({"lon": round(xy[0], 6), "lat": round(xy[1], 6),
                                 "e": s.entity_id, "station_id": s.station_id})
        queued = [
            {"station_id": station_id, "count": len(queue)}
            for station_id, queue in self.station_queues.items()
            if queue
        ]
        frame = {"type": "positions", "sim_time": self.now.isoformat(),
                 "vehicles": moving, "charging": charging,
                 "queued": queued,
                 "port_status": self.station_port_status(),
                 "n_moving": sum(
                     v.state not in {"charging", "queued"}
                     for v in self.vehicles.values()
                 ),
                 "n_charging": len(charging),
                 "n_queued": sum(row["count"] for row in queued)}
        if send_routes:
            moving_vehicles = [
                vehicle for vehicle in self.vehicles.values()
                if vehicle.state not in {"charging", "queued"}
            ]
            frame["routes"] = [
                [[round(lon, 6), round(lat, 6)] for lon, lat in vehicle.path]
                for vehicle in moving_vehicles
            ]
            frame["route_vehicle_ids"] = [
                vehicle.id for vehicle in moving_vehicles
            ]
            self._routes_dirty = False
        return frame


def _thin(path, max_pts=120):
    """Reduce a route to at most max_pts points for transmission."""
    n = len(path)
    if n <= max_pts:
        return [[round(x, 6), round(y, 6)] for x, y in path]
    step = n / float(max_pts - 1)
    idx = sorted({int(i * step) for i in range(max_pts - 1)} | {n - 1})
    return [[round(path[i][0], 6), round(path[i][1], 6)] for i in idx]


def _metrics(hist):
    if not hist:
        return {"n": 0, "mae": 0.0, "rmse": 0.0, "wape": 0.0,
                "persistence_mae": 0.0, "persistence_rmse": 0.0}
    p = np.array([h[0] for h in hist])
    a = np.array([h[1] for h in hist])
    q = np.array([h[2] for h in hist])
    denom = np.abs(a).sum()
    return {
        "n": len(hist),
        "mae": round(float(np.abs(p - a).mean()), 4),
        "rmse": round(float(np.sqrt(((p - a) ** 2).mean())), 4),
        "wape": round(float(np.abs(p - a).sum() / denom * 100) if denom > 0 else 0.0, 2),
        "persistence_mae": round(float(np.abs(q - a).mean()), 4),
        "persistence_rmse": round(float(np.sqrt(((q - a) ** 2).mean())), 4),
    }
