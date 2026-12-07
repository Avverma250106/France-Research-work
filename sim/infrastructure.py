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
        self.station_assets = [
            {
                "id": str(station["id"]),
                "label": station.get("label", str(station["id"])),
                "asset_type": "charging_station",
                "lon": float(station["lon"]),
                "lat": float(station["lat"]),
                "synthetic": station_source == "synthetic",
                "station_source": station_source,
            }
            for station in stations
        ]
        substation = self.assets[-1]
        self.feeders = []
        for asset in self.assets[:2]:
            self.feeders.append(self._feeder(
                f"{asset['id']}-to-substation",
                asset["id"],
                substation["id"],
                asset["asset_type"],
                [asset["lon"], asset["lat"]],
                [substation["lon"], substation["lat"]],
                road_network,
            ))
        for station in self.station_assets:
            self.feeders.append(self._feeder(
                f"substation-to-{station['id']}",
                substation["id"],
                station["id"],
                "grid",
                [substation["lon"], substation["lat"]],
                [station["lon"], station["lat"]],
                road_network,
                station_id=station["id"],
            ))

    @staticmethod
    def _feeder(
        feeder_id, source_id, target_id, source_kind, start, end, road_network,
        station_id=None,
    ):
        route = (
            road_network.route(tuple(start), tuple(end))
            if road_network is not None else None
        )
        return {
            "id": feeder_id,
            "from": source_id,
            "to": target_id,
            "source_kind": source_kind,
            "station_id": station_id,
            "coordinates": route or [start, end],
            "synthetic": True,
        }

    def static_payload(self):
        return {
            "mode": "synthetic_model",
            "label": "Synthetic infrastructure model — not real Paris assets",
            "assets": [dict(asset) for asset in self.assets + self.station_assets],
            "feeders": [dict(feeder) for feeder in self.feeders],
            "renewable_capacity_kw": SOLAR_RATED_KW + WIND_RATED_KW,
            "grid_capacity_kw": GRID_CAPACITY_KW,
        }

    @staticmethod
    def generation(timestamp):
        """Return deterministic one-hour synthetic generation in kWh."""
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
        solar_kwh = SOLAR_RATED_KW * solar_fraction
        wind_kwh = WIND_RATED_KW * wind_fraction
        return {
            "solar_kwh": solar_kwh,
            "wind_kwh": wind_kwh,
            "renewable_generation_kwh": solar_kwh + wind_kwh,
            "renewable_capacity_kw": SOLAR_RATED_KW + WIND_RATED_KW,
            "grid_capacity_kwh": GRID_CAPACITY_KW,
            "synthetic": True,
        }

    def hourly_feeder_flows(self, station_energy, generation):
        """Map measured generation and completed station use to feeder IDs."""
        flows = {}
        for feeder in self.feeders:
            if feeder["source_kind"] == "solar":
                solar = float(generation["solar_kwh"])
                flows[feeder["id"]] = {
                    "available_generation_kwh": solar,
                    "energy_kwh": solar,
                    "grid_kwh": 0.0,
                }
            elif feeder["source_kind"] == "wind":
                wind = float(generation["wind_kwh"])
                flows[feeder["id"]] = {
                    "available_generation_kwh": wind,
                    "energy_kwh": wind,
                    "grid_kwh": 0.0,
                }
            else:
                row = station_energy.get(feeder["station_id"], {})
                renewable = float(row.get("renewable_used", 0.0))
                grid = float(row.get("grid_used", 0.0))
                flows[feeder["id"]] = {
                    "energy_kwh": renewable + grid,
                    "available_generation_kwh": 0.0,
                    "renewable_kwh": renewable,
                    "grid_kwh": grid,
                }
        return flows
