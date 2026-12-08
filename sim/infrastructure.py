"""Deterministic synthetic power assets for the offline Paris Twin demo."""

import math

import pandas as pd


SOLAR_RATED_KW = 60.0
WIND_RATED_KW = 40.0
GRID_CAPACITY_KW = 350.0


class SyntheticInfrastructure:
    """A transparent, modeled energy network; its assets are not real locations."""

    def __init__(self, stations, road_network=None, station_source="synthetic"):
        if not stations:
            raise ValueError("Synthetic infrastructure requires station metadata.")
        station_coordinates = [
            (float(station["lon"]), float(station["lat"]))
            for station in stations
        ]
        center_lon = sum(point[0] for point in station_coordinates) / len(station_coordinates)
        center_lat = sum(point[1] for point in station_coordinates) / len(station_coordinates)
        min_lon = min(point[0] for point in station_coordinates)
        max_lon = max(point[0] for point in station_coordinates)
        min_lat = min(point[1] for point in station_coordinates)
        max_lat = max(point[1] for point in station_coordinates)
        span_lon = max(max_lon - min_lon, 0.02)
        span_lat = max(max_lat - min_lat, 0.02)

        self.assets = [
            {
                "id": "solar-demo",
                "label": "Synthetic solar array",
                "asset_type": "solar",
                "lon": center_lon - span_lon * 0.24,
                "lat": center_lat + span_lat * 0.34,
                "rated_kw": SOLAR_RATED_KW,
                "synthetic": True,
            },
            {
                "id": "wind-demo",
                "label": "Synthetic wind cluster",
                "asset_type": "wind",
                "lon": center_lon + span_lon * 0.35,
                "lat": center_lat + span_lat * 0.23,
                "rated_kw": WIND_RATED_KW,
                "synthetic": True,
            },
            {
                "id": "substation-demo",
                "label": "Synthetic grid substation",
                "asset_type": "substation",
                "lon": center_lon,
                "lat": center_lat,
                "rated_kw": GRID_CAPACITY_KW,
                "synthetic": True,
            },
        ]
        self.station_assets = []
        self.station_capacities_kw = {}
        for station in stations:
            station_id = str(station["id"])
            tagged_kw = station.get("rated_kw")
            n_points = station.get("n_points")
            if tagged_kw is not None:
                capacity_kw = float(tagged_kw) * max(1, int(n_points or 1))
                self.station_capacities_kw[station_id] = capacity_kw
            else:
                capacity_kw = None
            self.station_assets.append({
                "id": station_id,
                "label": station.get("label", station_id),
                "asset_type": "charging_station",
                "lon": float(station["lon"]),
                "lat": float(station["lat"]),
                "rated_kw": capacity_kw,
                "synthetic": station_source == "synthetic",
                "station_source": station_source,
            })
        substation = self.assets[-1]
        self.feeders = []
        for asset in self.assets[:2]:
            rated_kw = float(asset["rated_kw"])
            self.feeders.append(self._feeder(
                f"{asset['id']}-to-substation",
                asset["id"],
                substation["id"],
                asset["asset_type"],
                [asset["lon"], asset["lat"]],
                [substation["lon"], substation["lat"]],
                road_network,
                rated_kw=rated_kw,
            ))
        for station in self.station_assets:
            feeder_rated_kw = (
                float(station["rated_kw"])
                if station["rated_kw"] is not None
                else float(GRID_CAPACITY_KW)
            )
            self.feeders.append(self._feeder(
                f"substation-to-{station['id']}",
                substation["id"],
                station["id"],
                "grid",
                [substation["lon"], substation["lat"]],
                [station["lon"], station["lat"]],
                road_network,
                station_id=station["id"],
                rated_kw=feeder_rated_kw,
            ))

    @staticmethod
    def _feeder(
        feeder_id, source_id, target_id, source_kind, start, end, road_network,
        station_id=None, rated_kw=None,
    ):
        route = (
            road_network.route(tuple(start), tuple(end))
            if road_network is not None else None
        )
        capacity_kw = float(rated_kw) if rated_kw is not None else float(GRID_CAPACITY_KW)
        return {
            "id": feeder_id,
            "from": source_id,
            "to": target_id,
            "source_kind": source_kind,
            "station_id": station_id,
            "rated_kw": capacity_kw,
            "capacity_kwh": capacity_kw,
            "coordinates": route or [],
            "route_available": bool(route),
            "synthetic": True,
        }

    def validate_topology(self):
        """Verify all asset IDs and feeder endpoints form a valid connected graph."""
        all_assets = self.assets + self.station_assets
        asset_ids = [asset["id"] for asset in all_assets]
        asset_set = set(asset_ids)
        errors = []
        if len(asset_ids) != len(asset_set):
            errors.append("Duplicate asset IDs in infrastructure graph.")
        feeder_ids = [feeder["id"] for feeder in self.feeders]
        if len(feeder_ids) != len(set(feeder_ids)):
            errors.append("Duplicate feeder IDs in infrastructure graph.")
        connected_stations = set()
        for feeder in self.feeders:
            if feeder["from"] not in asset_set:
                errors.append(f"Feeder {feeder['id']} has unknown source {feeder['from']!r}.")
            if feeder["to"] not in asset_set:
                errors.append(f"Feeder {feeder['id']} has unknown destination {feeder['to']!r}.")
            if feeder["from"] == feeder["to"]:
                errors.append(f"Feeder {feeder['id']} is a self-loop.")
            if not math.isfinite(feeder["rated_kw"]) or feeder["rated_kw"] <= 0:
                errors.append(f"Feeder {feeder['id']} has invalid rated_kw={feeder['rated_kw']!r}.")
            if feeder["station_id"] is not None:
                if feeder["to"] != feeder["station_id"]:
                    errors.append(
                        f"Feeder {feeder['id']} station_id={feeder['station_id']!r} "
                        f"does not match target {feeder['to']!r}."
                    )
                connected_stations.add(feeder["station_id"])
        expected_stations = {asset["id"] for asset in self.station_assets}
        missing_stations = sorted(expected_stations - connected_stations)
        if missing_stations:
            errors.append(f"Stations missing incoming feeders: {missing_stations}.")
        return {
            "valid": not errors,
            "errors": errors,
            "asset_count": len(all_assets),
            "feeder_count": len(self.feeders),
        }

    def static_payload(self):
        return {
            "mode": "synthetic_model",
            "label": "Synthetic infrastructure model — not real Paris assets",
            "assets": [dict(asset) for asset in self.assets + self.station_assets],
            "feeders": [dict(feeder) for feeder in self.feeders],
            "renewable_capacity_kw": SOLAR_RATED_KW + WIND_RATED_KW,
            "grid_capacity_kw": GRID_CAPACITY_KW,
            "topology_validation": self.validate_topology(),
        }

    @staticmethod
    def generation(timestamp):
        """Return deterministic one-hour synthetic generation in kW and kWh."""
        hour = pd.Timestamp(timestamp)
        local = hour.tz_convert("Europe/Paris") if hour.tzinfo else hour.tz_localize(
            "Europe/Paris"
        )
        local_hour = local.hour + local.minute / 60.0
        day = local.dayofyear
        if 6.0 <= local_hour < 20.0:
            daylight_phase = (local_hour - 6.0) / 14.0
            seasonal = 0.55 + 0.45 * math.sin(math.pi * (day - 80) / 365.25)
            solar_fraction = max(0.0, math.sin(math.pi * daylight_phase)) * seasonal
        else:
            solar_fraction = 0.0
        wind_phase = math.radians((local_hour * 31.0 + day * 17.0) % 360.0)
        wind_fraction = 0.25 + 0.35 * (0.5 + 0.5 * math.sin(wind_phase))
        solar_kw = SOLAR_RATED_KW * solar_fraction
        wind_kw = WIND_RATED_KW * wind_fraction
        return {
            "solar_kw": solar_kw,
            "wind_kw": wind_kw,
            "renewable_generation_kw": solar_kw + wind_kw,
            "solar_kwh": solar_kw,
            "wind_kwh": wind_kw,
            "renewable_generation_kwh": solar_kw + wind_kw,
            "timestep_hours": 1.0,
            "renewable_capacity_kw": SOLAR_RATED_KW + WIND_RATED_KW,
            "grid_capacity_kwh": GRID_CAPACITY_KW,
            "synthetic": True,
        }

    def hourly_feeder_flows(self, station_energy, generation):
        """Map measured generation and completed station use to feeder IDs."""
        flows = {}
        for feeder in self.feeders:
            capacity_kwh = float(feeder["capacity_kwh"])
            if feeder["source_kind"] == "solar":
                solar = float(generation["solar_kwh"])
                flows[feeder["id"]] = {
                    "available_generation_kwh": solar,
                    "energy_kwh": solar,
                    "grid_kwh": 0.0,
                    "rated_kw": float(feeder["rated_kw"]),
                    "capacity_kwh": capacity_kwh,
                    "utilization": solar / capacity_kwh if capacity_kwh > 0 else 0.0,
                    "within_capacity": 0.0 <= solar <= capacity_kwh + 1e-9,
                }
            elif feeder["source_kind"] == "wind":
                wind = float(generation["wind_kwh"])
                flows[feeder["id"]] = {
                    "available_generation_kwh": wind,
                    "energy_kwh": wind,
                    "grid_kwh": 0.0,
                    "rated_kw": float(feeder["rated_kw"]),
                    "capacity_kwh": capacity_kwh,
                    "utilization": wind / capacity_kwh if capacity_kwh > 0 else 0.0,
                    "within_capacity": 0.0 <= wind <= capacity_kwh + 1e-9,
                }
            else:
                row = station_energy.get(feeder["station_id"], {})
                renewable = float(row.get("renewable_used", 0.0))
                grid = float(row.get("grid_used", 0.0))
                energy = renewable + grid
                flows[feeder["id"]] = {
                    "energy_kwh": energy,
                    "available_generation_kwh": 0.0,
                    "renewable_kwh": renewable,
                    "grid_kwh": grid,
                    "rated_kw": float(feeder["rated_kw"]),
                    "capacity_kwh": capacity_kwh,
                    "utilization": energy / capacity_kwh if capacity_kwh > 0 else 0.0,
                    "within_capacity": 0.0 <= energy <= capacity_kwh + 1e-9,
                }
        return flows

    def validate_hourly_flows(
        self, station_energy, generation, *, current_grid_load=0.0, tolerance=1e-6
    ):
        """Validate substation, renewable, station, and feeder constraints."""
        topology = self.validate_topology()
        flows = self.hourly_feeder_flows(station_energy, generation)
        violations = list(topology["errors"])

        solar_kwh = float(generation["solar_kwh"])
        wind_kwh = float(generation["wind_kwh"])
        ren_gen = float(generation["renewable_generation_kwh"])
        if solar_kwh < -tolerance or solar_kwh > SOLAR_RATED_KW + tolerance:
            violations.append(f"solar_kwh={solar_kwh:.4f} outside [0, {SOLAR_RATED_KW}].")
        if wind_kwh < -tolerance or wind_kwh > WIND_RATED_KW + tolerance:
            violations.append(f"wind_kwh={wind_kwh:.4f} outside [0, {WIND_RATED_KW}].")

        total_grid_used = sum(
            float(row.get("grid_used", 0.0)) for row in station_energy.values()
        )
        total_renewable_used = sum(
            float(row.get("renewable_used", 0.0)) for row in station_energy.values()
        )
        total_grid_load = float(current_grid_load) + total_grid_used
        if total_grid_load > GRID_CAPACITY_KW + tolerance:
            violations.append(
                f"Grid load {total_grid_load:.4f} kWh exceeds capacity {GRID_CAPACITY_KW:.4f} kWh."
            )
        if total_renewable_used > ren_gen + tolerance:
            violations.append(
                f"Renewable used {total_renewable_used:.4f} kWh exceeds generation {ren_gen:.4f} kWh."
            )
        for feeder_id, flow in flows.items():
            if flow["energy_kwh"] < -tolerance or flow["energy_kwh"] > flow["capacity_kwh"] + tolerance:
                violations.append(
                    f"Feeder {feeder_id} flow {flow['energy_kwh']:.4f} kWh exceeds "
                    f"capacity {flow['capacity_kwh']:.4f} kWh."
                )

        substation_throughput = total_grid_used + total_renewable_used
        return {
            "valid": not violations,
            "violations": violations,
            "topology_valid": topology["valid"],
            "total_grid_used_kwh": total_grid_used,
            "total_renewable_used_kwh": total_renewable_used,
            "grid_load_kwh": total_grid_load,
            "grid_utilization": total_grid_load / GRID_CAPACITY_KW if GRID_CAPACITY_KW > 0 else 0.0,
            "substation_throughput_kwh": substation_throughput,
            "substation_throughput_within_grid_rating": (
                substation_throughput <= GRID_CAPACITY_KW + tolerance
            ),
            "feeder_flows": flows,
        }
