import csv
import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from marl.config import DEMO_STATIONS, GRID_CAPACITY_KWH, MARLConfig, RENEWABLE_AVAILABILITY_KWH
from marl.environment import OBSERVATION_FIELDS, EnergyManagementEnv
from marl.mappo import MAPPO, observations_to_array
from marl.stage6_validation import (
    DEFAULT_CHECKPOINT_PATH,
    SCENARIO_NAMES,
    Stage6RunConfig,
    file_sha256,
    run_stage6_validation,
)
from sim.engine import Engine, MAPPOInferenceError, RoadNetwork, Session, Vehicle
from sim.infrastructure import (
    GRID_CAPACITY_KW,
    SOLAR_RATED_KW,
    WIND_RATED_KW,
    SyntheticInfrastructure,
)
from sim.mappo_runtime import MAPPOController
from sim.model_service import ModelService


EXPECTED_CHECKPOINT_SHA256 = (
    "eed3b3d45d899b013083443b588f3f44fd633eccd27aa502e7b2d4497aea067e"
)
STATIONS = [
    {"id": "st000", "label": "Bercy 01", "lon": 2.380445, "lat": 48.852374, "rated_kw": 22.0, "n_points": 4},
    {"id": "st014", "label": "Republique 01", "lon": 2.360000, "lat": 48.871975, "rated_kw": 22.0, "n_points": 2},
    {"id": "st026", "label": "Montparnasse 01", "lon": 2.312361, "lat": 48.846809, "rated_kw": 50.0, "n_points": 6},
    {"id": "st036", "label": "La Defense 01", "lon": 2.266330, "lat": 48.874574, "rated_kw": 7.4, "n_points": 3},
    {"id": "st052", "label": "Batignolles 01", "lon": 2.295480, "lat": 48.876835, "rated_kw": 3.7, "n_points": 6},
    {"id": "st061", "label": "Ivry 01", "lon": 2.379634, "lat": 48.806414, "rated_kw": 22.0, "n_points": 3},
]


def test_environment_energy_accounting_reconciles_without_double_counting():
    env = EnergyManagementEnv(MARLConfig(
        station_ids=("A", "B"),
        station_capacities={"A": 40.0, "B": 40.0},
        renewable_availability=30.0,
        grid_capacity=50.0,
        normalize_observations=False,
    ))
    forecast = {"A": 25.0, "B": 15.0}
    env.reset({"A": 10.0, "B": 10.0}, forecast, current_grid_load=10.0, forecast_source="model")
    action = {
        "A": {"renewable": 20.0, "grid": 5.0},
        "B": {"renewable": 10.0, "grid": 5.0},
    }
    _, _, info = env.step(action, forecast, lambda: {"A": 12.0, "B": 25.0})

    # Demand = served + unserved per station and total
    for s in ("A", "B"):
        assert info["actual_demand_next"][s] == pytest.approx(
            info["actual_energy_served_by_station"][s] + info["actual_unserved_by_station"][s]
        )
        assert info["actual_energy_served_by_station"][s] == pytest.approx(
            info["renewable_used_by_station"][s] + info["grid_used_by_station"][s]
        )
        assert info["allocations"][s]["allocated_energy"] <= env.station_capacities[s] + 1e-9

    assert info["actual_energy_served"] == pytest.approx(info["renewable_used"] + info["grid_used"])
    assert info["allocated_energy"] == pytest.approx(info["renewable_allocated"] + info["grid_allocated"])
    assert info["allocated_energy"] == pytest.approx(
        info["actual_energy_served"] + info["unused_or_curtailed_energy"]
    )
    assert info["unused_or_curtailed_energy"] == pytest.approx(
        info["curtailed_allocated_renewable"] + info["curtailed_allocated_grid"]
    )
    assert info["renewable_available"] == pytest.approx(
        info["renewable_used"] + info["unused_renewable_available"]
    )
    assert info["unused_renewable_available"] == pytest.approx(
        info["unallocated_renewable"] + info["curtailed_allocated_renewable"]
    )
    assert info["renewable_allocated"] <= info["renewable_available"] + 1e-9
    assert info["grid_allocated"] <= info["remaining_grid_capacity"] + 1e-9
    assert info["grid_load_after"] <= info["total_grid_capacity"] + 1e-9
    for key in (
        "actual_energy_served", "actual_unserved", "renewable_used", "grid_used",
        "unused_or_curtailed_energy", "unused_renewable_available", "unallocated_renewable",
        "curtailed_allocated_renewable", "curtailed_allocated_grid",
    ):
        assert info[key] >= 0.0


def test_infrastructure_topology_feeders_and_grid_capacity_validation():
    infra = SyntheticInfrastructure(STATIONS)
    topo = infra.validate_topology()
    assert topo["valid"] is True
    assert topo["errors"] == []

    generation = infra.generation("2025-07-14T12:00:00Z")
    station_energy = {
        s["id"]: {
            "renewable_used": 4.0,
            "grid_used": 10.0,
            "energy_served": 14.0,
        }
        for s in STATIONS
    }
    validation = infra.validate_hourly_flows(station_energy, generation)
    assert validation["valid"] is True
    assert validation["total_grid_used_kwh"] == pytest.approx(60.0)
    assert validation["total_renewable_used_kwh"] == pytest.approx(24.0)
    assert validation["grid_load_kwh"] <= GRID_CAPACITY_KW + 1e-9
    for flow in validation["feeder_flows"].values():
        assert flow["within_capacity"] is True
        assert 0.0 <= flow["energy_kwh"] <= flow["capacity_kwh"] + 1e-9

    # Disconnected feeder reference must fail validation
    infra.feeders[0]["to"] = "nonexistent-node"
    broken = infra.validate_topology()
    assert broken["valid"] is False
    assert any("unknown destination" in err for err in broken["errors"])

    # Over-capacity grid or feeder flow must fail validation
    infra_clean = SyntheticInfrastructure(STATIONS)
    over_station = {
        s["id"]: {"renewable_used": 0.0, "grid_used": 80.0, "energy_served": 80.0}
        for s in STATIONS
    }
    over_validation = infra_clean.validate_hourly_flows(over_station, generation)
    assert over_validation["valid"] is False
    assert any("Grid load" in err for err in over_validation["violations"])


def test_renewable_generation_day_night_wind_determinism_and_power_reconciliation():
    midnight = SyntheticInfrastructure.generation("2025-07-14T00:00:00+02:00")
    dawn = SyntheticInfrastructure.generation("2025-07-14T06:00:00+02:00")
    noon = SyntheticInfrastructure.generation("2025-07-14T13:00:00+02:00")
    dusk = SyntheticInfrastructure.generation("2025-07-14T20:00:00+02:00")

    assert midnight["solar_kwh"] == 0.0
    assert dawn["solar_kwh"] == pytest.approx(0.0, abs=1e-9)
    assert dusk["solar_kwh"] == 0.0
    assert 0.0 < noon["solar_kwh"] <= SOLAR_RATED_KW

    for hour in range(24):
        ts = f"2025-01-06T{hour:02d}:00:00Z"
        first = SyntheticInfrastructure.generation(ts)
        second = SyntheticInfrastructure.generation(ts)
        assert first == second
        assert 0.0 <= first["solar_kwh"] <= SOLAR_RATED_KW
        assert 0.0 <= first["wind_kwh"] <= WIND_RATED_KW
        assert first["solar_kwh"] == pytest.approx(first["solar_kw"] * first["timestep_hours"])
        assert first["wind_kwh"] == pytest.approx(first["wind_kw"] * first["timestep_hours"])
        assert first["renewable_generation_kwh"] == pytest.approx(
            first["solar_kwh"] + first["wind_kwh"]
        )


def test_ev_charging_port_occupancy_lifecycle_and_hour_boundary():
    if not DEFAULT_CHECKPOINT_PATH.is_file() or not Path("artifacts/clf.ubj").is_file():
        pytest.skip("Local artifacts or MAPPO checkpoint unavailable.")
    engine = Engine(ModelService(), seed=5)

    for _ in range(12 * 80):
        frame = engine.advance(0.1)
        ports = engine.station_port_status()
        pos = engine.positions()
        # Occupied ports never exceed port count and match n_charging
        for station_id, pstat in ports.items():
            assert 0 <= pstat["occupied_ports"] <= pstat["port_count"]
        assert pos["n_charging"] == sum(p["occupied_ports"] for p in ports.values())

        # Each charging session belongs to a single vehicle at that exact station after arrival
        charging_vehicles = set()
        for s in engine.active:
            if not s.departed and s.connect <= engine.now < s.end:
                v = engine.vehicles[s.vehicle_id]
                assert v.id not in charging_vehicles
                charging_vehicles.add(v.id)
                assert v.station == s.station_id
                assert v.state == "charging"
                assert s.connect >= v.depart

        if frame is not None and frame["completed_status"]["available"]:
            mappo = frame["mappo"]
            step_metrics = frame["allocation"]["metrics"]
            assert mappo["renewable_availability_kwh"] == pytest.approx(
                step_metrics["renewable_available"]
            )
            assert step_metrics["renewable_used"] <= mappo["renewable_availability_kwh"] + 1e-9
            assert mappo["generation"] == step_metrics["generation"]


def test_hour_sessions_boundary_keeps_sessions_starting_at_h1_for_next_hour():
    if not DEFAULT_CHECKPOINT_PATH.is_file() or not Path("artifacts/clf.ubj").is_file():
        pytest.skip("Local artifacts or MAPPO checkpoint unavailable.")
    engine = Engine(ModelService(), seed=5)
    h0 = engine.hour_start
    h1 = h0 + pd.Timedelta(hours=1)
    station_id = engine.stations[0]["id"]
    entity_id = engine.stations[0]["entity_id"]
    sess = Session(entity_id, station_id, h1, h1 + pd.Timedelta(hours=1), 10.0)
    sess.vehicle_id = "v_boundary"
    engine.vehicles["v_boundary"] = Vehicle(
        "v_boundary",
        [[2.34, 48.86], list(engine.station_xy[station_id])],
        h0,
        station_id,
        entity_id,
        sess,
        25.0,
    )
    engine.vehicles["v_boundary"].state = "queued"
    engine.station_queues[station_id].append(sess)
    engine.now = h1
    engine._drain()
    assert sess in engine.hour_sessions
    assert sess.connect == h1

    engine._close_hour()
    # Session starting at exact h1 must NOT be wiped; it belongs to [h1, h2)
    assert sess in engine.hour_sessions


def test_mappo_checkpoint_integrity_dimensions_and_no_fallback():
    if not DEFAULT_CHECKPOINT_PATH.is_file():
        pytest.skip("MAPPO checkpoint unavailable.")
    assert file_sha256(DEFAULT_CHECKPOINT_PATH) == EXPECTED_CHECKPOINT_SHA256

    stations = STATIONS
    controller = MAPPOController(stations)
    assert len(controller.station_ids) == 6
    assert controller.agent.num_agents == 6
    assert controller.agent.observation_size == 6 == len(OBSERVATION_FIELDS)
    assert controller.agent.action_size == 2

    current = {s["id"]: 5.0 for s in stations}
    forecast = {s["id"]: 8.0 for s in stations}
    res0 = controller.advance(current, forecast, renewable_available=12.0)
    assert res0["completed_step"] is None
    assert res0["renewable_availability_kwh"] == pytest.approx(12.0)

    res1 = controller.advance(current, forecast, renewable_available_next=25.0)
    assert res1["completed_step"] is not None
    assert res1["renewable_availability_kwh"] == pytest.approx(12.0)
    assert res1["next_hour_renewable_availability_kwh"] == pytest.approx(25.0)

    res2 = controller.advance(current, forecast, renewable_available_next=30.0)
    assert res2["completed_step"] is not None
    assert res2["renewable_availability_kwh"] == pytest.approx(25.0)
    assert res2["next_hour_renewable_availability_kwh"] == pytest.approx(30.0)

    with pytest.raises(ValueError, match="only supported"):
        Engine.__new__(Engine).set_allocation_strategy("proportional")


def test_stage6_validation_reproducibility_no_overwrite_and_reconciliation(tmp_path):
    if not DEFAULT_CHECKPOINT_PATH.is_file() or not Path("artifacts/clf.ubj").is_file():
        pytest.skip("Local artifacts or MAPPO checkpoint unavailable.")

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    cfg_a = Stage6RunConfig(
        experiment_id="test_repro",
        seed=2026,
        horizon=4,
        output_directory=str(dir_a),
    )
    cfg_b = Stage6RunConfig(
        experiment_id="test_repro",
        seed=2026,
        horizon=4,
        output_directory=str(dir_b),
    )
    summary_a = run_stage6_validation(cfg_a)
    summary_b = run_stage6_validation(cfg_b)

    assert set(summary_a["scenario_summaries"]) == set(SCENARIO_NAMES)
    assert summary_a["scenario_summaries"] == summary_b["scenario_summaries"]
    assert (dir_a / "hourly_metrics.csv").read_text(encoding="utf-8") == (
        dir_b / "hourly_metrics.csv"
    ).read_text(encoding="utf-8")
    assert (dir_a / "station_metrics.csv").read_text(encoding="utf-8") == (
        dir_b / "station_metrics.csv"
    ).read_text(encoding="utf-8")

    # Output files must not be silently overwritten
    with pytest.raises(FileExistsError, match="overwrite=False"):
        run_stage6_validation(cfg_a)

    # Reconcile CSV totals with scenario_summaries
    with (dir_a / "hourly_metrics.csv").open("r", encoding="utf-8") as stream:
        hourly_rows = list(csv.DictReader(stream))
    assert len(hourly_rows) == len(SCENARIO_NAMES) * 4
    for name in SCENARIO_NAMES:
        rows = [r for r in hourly_rows if r["scenario_name"] == name]
        s = summary_a["scenario_summaries"][name]
        assert sum(float(r["total_actual_demand_kwh"]) for r in rows) == pytest.approx(
            s["total_demand_kwh"]
        )
        assert sum(float(r["actual_served_energy_kwh"]) for r in rows) == pytest.approx(
            s["actual_energy_served_kwh"]
        )
        assert sum(float(r["unserved_energy_kwh"]) for r in rows) == pytest.approx(
            s["unserved_demand_kwh"]
        )
        assert s["allocation_constraint_violations"] == 0
        assert s["mappo_inference_errors"] == 0
    assert file_sha256(DEFAULT_CHECKPOINT_PATH) == EXPECTED_CHECKPOINT_SHA256
