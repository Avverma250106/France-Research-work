"""Stage 6 controlled simulation validation and research-ready logging.

Runs seven reproducible scenarios against the existing saved six-agent MAPPO
checkpoint (``artifacts/marl/mappo_final.pt``) and exploratory Hurdle-XGBoost
model without retraining or altering checkpoint weights.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from sim.infrastructure import (
    GRID_CAPACITY_KW,
    SOLAR_RATED_KW,
    WIND_RATED_KW,
    SyntheticInfrastructure,
)

from .config import DEMO_STATIONS, GRID_CAPACITY_KWH, MARLConfig, RENEWABLE_AVAILABILITY_KWH
from .environment import OBSERVATION_FIELDS, EnergyManagementEnv
from .hurdle_experiment import HurdleForecastAdapter, generate_session_scenario
from .mappo import (
    MAPPO,
    fractions_to_environment_action,
    observations_to_array,
    seed_everything,
)

DEFAULT_CHECKPOINT_PATH = Path("artifacts/marl/mappo_final.pt")
DEFAULT_MODEL_ARTIFACTS_DIR = Path("artifacts")
DEFAULT_OUTPUT_DIR = Path("artifacts/marl/stage6_validation")
SCENARIO_NAMES = (
    "normal_demand_normal_renewable",
    "high_ev_demand",
    "low_renewable_generation",
    "high_renewable_generation",
    "reduced_grid_availability",
    "simultaneous_demand_spikes",
    "stations_approaching_capacity",
)


@dataclass(frozen=True)
class Stage6RunConfig:
    """Configuration for a reproducible Stage 6 validation run."""

    experiment_id: str = "stage6_validation_v1"
    seed: int = 2026
    horizon: int = 24
    checkpoint_path: str = str(DEFAULT_CHECKPOINT_PATH)
    model_artifact_directory: str = str(DEFAULT_MODEL_ARTIFACTS_DIR)
    output_directory: str = str(DEFAULT_OUTPUT_DIR)
    overwrite: bool = False

    def __post_init__(self):
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        if not self.experiment_id.strip():
            raise ValueError("experiment_id must be non-empty.")


@dataclass(frozen=True)
class ControlledScenario:
    """Deterministic hourly inputs for a single Stage 6 validation scenario."""

    name: str
    description: str
    initial_demand: Mapping[str, float]
    start_hour: pd.Timestamp
    actual_demand_steps: tuple[Mapping[str, float], ...]
    session_starts_steps: tuple[Mapping[str, tuple[pd.Timestamp, ...]], ...]
    renewable_available_steps: tuple[float, ...]
    solar_kwh_steps: tuple[float, ...]
    wind_kwh_steps: tuple[float, ...]
    grid_capacity_steps: tuple[float, ...]
    current_grid_load_steps: tuple[float, ...]

    @property
    def horizon(self) -> int:
        return len(self.actual_demand_steps)


def file_sha256(path: str | Path) -> str:
    """Return the lowercase SHA-256 hex digest of an existing file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _demo_environment_config() -> MARLConfig:
    return MARLConfig(
        station_ids=tuple(DEMO_STATIONS),
        station_capacities={
            station_id: float(spec["capacity"])
            for station_id, spec in DEMO_STATIONS.items()
        },
        renewable_availability=RENEWABLE_AVAILABILITY_KWH,
        grid_capacity=GRID_CAPACITY_KWH,
        normalize_observations=True,
    )


def _load_verified_mappo(checkpoint_path: str | Path, env_config: MARLConfig) -> tuple[MAPPO, dict[str, Any]]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"MAPPO checkpoint not found: {path}")
    agent, checkpoint = MAPPO.load_checkpoint(
        path,
        device="cpu",
        num_agents=len(env_config.station_ids),
    )
    if agent.observation_size != len(OBSERVATION_FIELDS) or agent.action_size != 2:
        raise ValueError(
            "Checkpoint dimensions do not match the 6-dim observation and 2-dim action."
        )
    training = checkpoint.get("training_config", {})
    if tuple(training.get("station_ids", env_config.station_ids)) != env_config.station_ids:
        raise ValueError("Checkpoint station_ids do not match DEMO_STATIONS order.")
    return agent, checkpoint


def _baseline_generation_series(
    start_hour: pd.Timestamp, horizon: int
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    hours = [start_hour + pd.Timedelta(hours=i + 1) for i in range(horizon)]
    gens = [SyntheticInfrastructure.generation(hour) for hour in hours]
    return (
        tuple(float(g["renewable_generation_kwh"]) for g in gens),
        tuple(float(g["solar_kwh"]) for g in gens),
        tuple(float(g["wind_kwh"]) for g in gens),
    )


def build_controlled_scenarios(
    adapter: HurdleForecastAdapter,
    *,
    seed: int,
    horizon: int,
) -> tuple[ControlledScenario, ...]:
    """Construct the seven deterministic Stage 6 validation scenarios."""
    adapter.reset()
    rng = np.random.default_rng(seed)
    base = generate_session_scenario(
        adapter,
        horizon,
        rng,
        renewable_available=RENEWABLE_AVAILABILITY_KWH,
        grid_capacity=GRID_CAPACITY_KWH,
        current_grid_load=0.0,
    )
    station_ids = tuple(DEMO_STATIONS)
    capacities = {s: float(DEMO_STATIONS[s]["capacity"]) for s in station_ids}
    ren_base, solar_base, wind_base = _baseline_generation_series(base.start_hour, horizon)

    # High-renewable summer-daylight profile clipped within physical rated capacities.
    summer_start = pd.Timestamp("2025-07-14T00:00:00Z")
    summer_gens = [
        SyntheticInfrastructure.generation(summer_start + pd.Timedelta(hours=i + 1))
        for i in range(horizon)
    ]
    solar_high = tuple(min(SOLAR_RATED_KW, float(g["solar_kwh"]) * 1.15) for g in summer_gens)
    wind_high = tuple(min(WIND_RATED_KW, float(g["wind_kwh"]) * 1.6 + 8.0) for g in summer_gens)
    ren_high = tuple(s + w for s, w in zip(solar_high, wind_high))

    grid_full = tuple(GRID_CAPACITY_KWH for _ in range(horizon))
    grid_load_zero = tuple(0.0 for _ in range(horizon))

    spike_hours = {8, 9, 10, 17, 18, 19}
    spike_steps = []
    for step_index, step_demand in enumerate(base.actual_demand_steps):
        hour_of_day = (base.start_hour + pd.Timedelta(hours=step_index + 1)).hour
        if hour_of_day in spike_hours:
            spike_steps.append({
                s: min(capacities[s] * 1.1, max(step_demand[s] * 3.0, capacities[s] * 0.78))
                for s in station_ids
            })
        else:
            spike_steps.append(dict(step_demand))

    approaching_steps = []
    for step_index in range(horizon):
        phase = 0.92 + 0.12 * math.sin(2.0 * math.pi * step_index / max(horizon, 1))
        approaching_steps.append({
            s: round(capacities[s] * phase, 4) for s in station_ids
        })

    return (
        ControlledScenario(
            name="normal_demand_normal_renewable",
            description="Baseline synthetic demand with deterministic winter Paris solar/wind generation.",
            initial_demand=dict(base.initial_demand),
            start_hour=base.start_hour,
            actual_demand_steps=base.actual_demand_steps,
            session_starts_steps=base.session_starts_steps,
            renewable_available_steps=ren_base,
            solar_kwh_steps=solar_base,
            wind_kwh_steps=wind_base,
            grid_capacity_steps=grid_full,
            current_grid_load_steps=grid_load_zero,
        ),
        ControlledScenario(
            name="high_ev_demand",
            description="2.5x elevated EV charging demand across all six stations.",
            initial_demand=dict(base.initial_demand),
            start_hour=base.start_hour,
            actual_demand_steps=tuple(
                {s: value * 2.5 for s, value in step.items()}
                for step in base.actual_demand_steps
            ),
            session_starts_steps=base.session_starts_steps,
            renewable_available_steps=ren_base,
            solar_kwh_steps=solar_base,
            wind_kwh_steps=wind_base,
            grid_capacity_steps=grid_full,
            current_grid_load_steps=grid_load_zero,
        ),
        ControlledScenario(
            name="low_renewable_generation",
            description="Low renewable availability (20% of baseline solar/wind profile).",
            initial_demand=dict(base.initial_demand),
            start_hour=base.start_hour,
            actual_demand_steps=base.actual_demand_steps,
            session_starts_steps=base.session_starts_steps,
            renewable_available_steps=tuple(0.20 * v for v in ren_base),
            solar_kwh_steps=tuple(0.20 * v for v in solar_base),
            wind_kwh_steps=tuple(0.20 * v for v in wind_base),
            grid_capacity_steps=grid_full,
            current_grid_load_steps=grid_load_zero,
        ),
        ControlledScenario(
            name="high_renewable_generation",
            description="High renewable availability (summer daylight + elevated wind within 100 kW rating).",
            initial_demand=dict(base.initial_demand),
            start_hour=base.start_hour,
            actual_demand_steps=base.actual_demand_steps,
            session_starts_steps=base.session_starts_steps,
            renewable_available_steps=ren_high,
            solar_kwh_steps=solar_high,
            wind_kwh_steps=wind_high,
            grid_capacity_steps=grid_full,
            current_grid_load_steps=grid_load_zero,
        ),
        ControlledScenario(
            name="reduced_grid_availability",
            description="Grid substation pre-loaded at 220 kWh/h, leaving 130 kWh/h remaining EV budget.",
            initial_demand=dict(base.initial_demand),
            start_hour=base.start_hour,
            actual_demand_steps=base.actual_demand_steps,
            session_starts_steps=base.session_starts_steps,
            renewable_available_steps=ren_base,
            solar_kwh_steps=solar_base,
            wind_kwh_steps=wind_base,
            grid_capacity_steps=grid_full,
            current_grid_load_steps=tuple(220.0 for _ in range(horizon)),
        ),
        ControlledScenario(
            name="simultaneous_demand_spikes",
            description="Simultaneous multi-station peak demand spikes during 08:00-10:00 and 17:00-19:00 UTC.",
            initial_demand=dict(base.initial_demand),
            start_hour=base.start_hour,
            actual_demand_steps=tuple(spike_steps),
            session_starts_steps=base.session_starts_steps,
            renewable_available_steps=ren_base,
            solar_kwh_steps=solar_base,
            wind_kwh_steps=wind_base,
            grid_capacity_steps=grid_full,
            current_grid_load_steps=grid_load_zero,
        ),
        ControlledScenario(
            name="stations_approaching_capacity",
            description="All six stations operating near or slightly above 100% rated hourly charging capacity.",
            initial_demand=dict(base.initial_demand),
            start_hour=base.start_hour,
            actual_demand_steps=tuple(approaching_steps),
            session_starts_steps=base.session_starts_steps,
            renewable_available_steps=ren_base,
            solar_kwh_steps=solar_base,
            wind_kwh_steps=wind_base,
            grid_capacity_steps=grid_full,
            current_grid_load_steps=grid_load_zero,
        ),
    )


def run_policy_responsiveness_probes(
    agent: MAPPO,
    env_config: MARLConfig,
) -> dict[str, Any]:
    """Measure deterministic MAPPO action and allocation changes across controlled states."""
    station_ids = env_config.station_ids
    caps = env_config.station_capacities
    base_current = {s: 30.0 for s in station_ids}
    base_forecast = {s: 40.0 for s in station_ids}

    probes = [
        ("baseline", base_current, base_forecast, 100.0, 350.0, 0.0),
        ("increased_demand", {s: 80.0 for s in station_ids}, {s: 90.0 for s in station_ids}, 100.0, 350.0, 0.0),
        ("low_demand", {s: 5.0 for s in station_ids}, {s: 5.0 for s in station_ids}, 100.0, 350.0, 0.0),
        ("zero_renewable", base_current, base_forecast, 0.0, 350.0, 0.0),
        ("reduced_renewable_20", base_current, base_forecast, 20.0, 350.0, 0.0),
        ("high_renewable_250", base_current, base_forecast, 250.0, 350.0, 0.0),
        ("reduced_grid_capacity_150", base_current, base_forecast, 100.0, 150.0, 0.0),
        ("high_current_grid_load_250", base_current, base_forecast, 100.0, 350.0, 250.0),
    ]
    results = {}
    for label, current, forecast, ren, grid_cap, grid_load in probes:
        env = EnergyManagementEnv(env_config)
        obs, _ = env.reset(
            current,
            forecast,
            renewable_available=ren,
            grid_capacity=grid_cap,
            current_grid_load=grid_load,
            forecast_source="model",
        )
        local = observations_to_array(obs, station_ids, OBSERVATION_FIELDS)
        fractions = np.stack([
            agent.act_local(i, local[i], deterministic=True)
            for i in range(agent.num_agents)
        ])
        action = fractions_to_environment_action(fractions, station_ids, caps)
        _, _, info = env.step(
            action, forecast, lambda f=forecast: dict(f), forecast_source="model"
        )
        results[label] = {
            "inputs": {
                "forecast_total_kwh": sum(forecast.values()),
                "renewable_available_kwh": ren,
                "grid_capacity_kwh": grid_cap,
                "current_grid_load_kwh": grid_load,
                "remaining_grid_capacity_kwh": max(grid_cap - grid_load, 0.0),
            },
            "mean_action_fraction_renewable": float(fractions[:, 0].mean()),
            "mean_action_fraction_grid": float(fractions[:, 1].mean()),
            "action_fractions_by_station": {
                s: {
                    "renewable": float(fractions[i, 0]),
                    "grid": float(fractions[i, 1]),
                }
                for i, s in enumerate(station_ids)
            },
            "requested_renewable_kwh": sum(a["renewable"] for a in action.values()),
            "requested_grid_kwh": sum(a["grid"] for a in action.values()),
            "allocated_renewable_kwh": float(info["renewable_allocated"]),
            "allocated_grid_kwh": float(info["grid_allocated"]),
            "actual_served_kwh": float(info["actual_energy_served"]),
            "actual_unserved_kwh": float(info["actual_unserved"]),
        }

    baseline_fracs = results["baseline"]["action_fractions_by_station"]
    def _max_delta(other_label: str) -> float:
        other = results[other_label]["action_fractions_by_station"]
        return max(
            max(
                abs(other[s]["renewable"] - baseline_fracs[s]["renewable"]),
                abs(other[s]["grid"] - baseline_fracs[s]["grid"]),
            )
            for s in station_ids
        )

    return {
        "probes": results,
        "sensitivity_summary": {
            "max_action_delta_increased_demand": _max_delta("increased_demand"),
            "max_action_delta_low_demand": _max_delta("low_demand"),
            "max_action_delta_zero_renewable": _max_delta("zero_renewable"),
            "max_action_delta_reduced_renewable_20": _max_delta("reduced_renewable_20"),
            "max_action_delta_high_renewable_250": _max_delta("high_renewable_250"),
            "max_action_delta_reduced_grid_capacity_150": _max_delta("reduced_grid_capacity_150"),
            "max_action_delta_high_current_grid_load_250": _max_delta("high_current_grid_load_250"),
            "normalization_invariance_note": (
                "With normalize_observations=True, renewable_available is divided by "
                "max(renewable_available, 1.0) and remaining_grid_capacity is divided by "
                "max(grid_capacity, 1.0). Consequently, raw actor fractions are invariant "
                "to renewable_available >= 1.0 and to grid_capacity >= 1.0 when "
                "current_grid_load == 0, while remaining sensitive to demand changes, "
                "renewable_available < 1.0, and current_grid_load > 0."
            ),
        },
    }


def _check_step_constraints(info: Mapping[str, Any], capacities: Mapping[str, float], tol: float = 1e-6) -> list[str]:
    violations = []
    if info["renewable_allocated"] > info["renewable_available"] + tol:
        violations.append("renewable_allocated_exceeded_available")
    if info["renewable_used"] > info["renewable_available"] + tol:
        violations.append("renewable_used_exceeded_available")
    if info["grid_allocated"] > info["remaining_grid_capacity"] + tol:
        violations.append("grid_allocated_exceeded_remaining")
    if info["grid_load_after"] > info["total_grid_capacity"] + tol:
        violations.append("grid_capacity_exceeded")
    for station_id, cap in capacities.items():
        alloc = info["allocations"][station_id]["allocated_energy"]
        served = info["actual_energy_served_by_station"][station_id]
        actual = info["actual_demand_next"][station_id]
        unserved = info["actual_unserved_by_station"][station_id]
        ren_used = info["renewable_used_by_station"][station_id]
        grid_used = info["grid_used_by_station"][station_id]
        if alloc > cap + tol:
            violations.append(f"station_allocation_exceeded_capacity:{station_id}")
        if served > cap + tol:
            violations.append(f"station_served_exceeded_capacity:{station_id}")
        if abs(actual - (served + unserved)) > tol:
            violations.append(f"demand_balance_mismatch:{station_id}")
        if abs(served - (ren_used + grid_used)) > tol:
            violations.append(f"source_reconciliation_mismatch:{station_id}")
    return violations


def run_stage6_validation(config: Stage6RunConfig) -> dict[str, Any]:
    """Execute all Stage 6 validation scenarios and write experiment logs."""
    seed_everything(config.seed)
    output_dir = Path(config.output_directory)
    target_files = (
        output_dir / "experiment_metadata.json",
        output_dir / "hourly_metrics.csv",
        output_dir / "station_metrics.csv",
        output_dir / "validation_summary.json",
        output_dir / "stage6_validation_report.md",
    )
    if not config.overwrite and any(path.exists() for path in target_files):
        existing = [str(path) for path in target_files if path.exists()]
        raise FileExistsError(
            f"Stage 6 output files already exist and overwrite=False: {existing}"
        )

    env_config = _demo_environment_config()
    agent, checkpoint = _load_verified_mappo(config.checkpoint_path, env_config)
    checkpoint_sha256 = file_sha256(config.checkpoint_path)
    adapter = HurdleForecastAdapter(
        env_config.station_ids,
        artifact_directory=config.model_artifact_directory,
    )
    model_metadata = adapter.public_metadata()
    scenarios = build_controlled_scenarios(
        adapter, seed=config.seed, horizon=config.horizon
    )

    hourly_rows: list[dict[str, Any]] = []
    station_rows: list[dict[str, Any]] = []
    scenario_summaries: dict[str, Any] = {}

    for scenario in scenarios:
        adapter.reset()
        env = EnergyManagementEnv(env_config)
        step_violations = 0
        inference_errors = 0
        scenario_hourly: list[dict[str, Any]] = []

        for step_index in range(scenario.horizon):
            target_hour = scenario.start_hour + pd.Timedelta(hours=step_index + 1)
            forecast = dict(adapter.forecast(adapter.current_demand))
            probs = dict(adapter.last_probabilities or {})
            ren_avail = scenario.renewable_available_steps[step_index]
            grid_cap = scenario.grid_capacity_steps[step_index]
            grid_load = scenario.current_grid_load_steps[step_index]

            if step_index == 0:
                observations, _ = env.reset(
                    scenario.initial_demand,
                    forecast,
                    renewable_available=ren_avail,
                    grid_capacity=grid_cap,
                    current_grid_load=grid_load,
                    forecast_source="model",
                )
            else:
                env.renewable_available = float(ren_avail)
                env.grid_capacity = float(grid_cap)
                env.current_grid_load = float(grid_load)
                observations = env.observe(forecast, forecast_source="model")

            inference_error_msg = ""
            try:
                local = observations_to_array(
                    observations, env.station_ids, OBSERVATION_FIELDS
                )
                fractions = np.stack([
                    agent.act_local(i, local[i], deterministic=True)
                    for i in range(agent.num_agents)
                ])
                action = fractions_to_environment_action(
                    fractions, env.station_ids, env.station_capacities
                )
            except Exception as exc:  # pragma: no cover - surfaced explicitly
                inference_errors += 1
                inference_error_msg = f"{type(exc).__name__}: {exc}"
                raise

            next_ren = (
                scenario.renewable_available_steps[step_index + 1]
                if step_index + 1 < scenario.horizon
                else ren_avail
            )
            next_grid_load = (
                scenario.current_grid_load_steps[step_index + 1]
                if step_index + 1 < scenario.horizon
                else grid_load
            )
            rewards, _, info = env.step(
                action,
                forecast,
                lambda idx=step_index: scenario.actual_demand_steps[idx],
                forecast_source="model",
                renewable_available_next=next_ren,
                current_grid_load_next=next_grid_load,
            )
            adapter.advance(
                info["actual_demand_next"],
                scenario.session_starts_steps[step_index],
                hour=target_hour,
            )

            violations = _check_step_constraints(info, env.station_capacities)
            if violations:
                step_violations += len(violations)

            total_demand = sum(info["actual_demand_next"].values())
            total_forecast = sum(forecast.values())
            station_cap_total = sum(env.station_capacities.values())
            mean_station_util = (
                info["actual_energy_served"] / station_cap_total
                if station_cap_total > 0
                else 0.0
            )
            hourly_row = {
                "experiment_id": config.experiment_id,
                "seed": config.seed,
                "scenario_name": scenario.name,
                "step_index": step_index + 1,
                "simulation_timestamp": target_hour.isoformat(),
                "total_actual_demand_kwh": total_demand,
                "total_forecast_demand_kwh": total_forecast,
                "renewable_generation_solar_kwh": scenario.solar_kwh_steps[step_index],
                "renewable_generation_wind_kwh": scenario.wind_kwh_steps[step_index],
                "renewable_generation_total_kwh": (
                    scenario.solar_kwh_steps[step_index]
                    + scenario.wind_kwh_steps[step_index]
                ),
                "renewable_available_kwh": info["renewable_available"],
                "renewable_requested_kwh": sum(a["renewable"] for a in action.values()),
                "grid_requested_kwh": sum(a["grid"] for a in action.values()),
                "renewable_allocated_kwh": info["renewable_allocated"],
                "grid_allocated_kwh": info["grid_allocated"],
                "allocated_energy_kwh": info["allocated_energy"],
                "actual_served_energy_kwh": info["actual_energy_served"],
                "unserved_energy_kwh": info["actual_unserved"],
                "unused_allocated_energy_kwh": info["unused_or_curtailed_energy"],
                "renewable_used_kwh": info["renewable_used"],
                "grid_used_kwh": info["grid_used"],
                "unused_renewable_available_kwh": info["unused_renewable_available"],
                "grid_capacity_kwh": info["total_grid_capacity"],
                "current_grid_load_kwh": info["current_grid_load"],
                "grid_load_after_allocation_kwh": info["grid_load_after"],
                "realized_grid_load_kwh": info["realized_grid_load"],
                "grid_utilization_ratio": info["grid_utilization"],
                "mean_station_utilization_ratio": mean_station_util,
                "global_reward": info["global_reward"],
                "allocation_constraint_violations": len(violations),
                "violation_details": ";".join(violations),
                "mappo_inference_error": inference_error_msg,
            }
            hourly_rows.append(hourly_row)
            scenario_hourly.append(hourly_row)

            for station_index, station_id in enumerate(env.station_ids):
                alloc = info["allocations"][station_id]
                station_rows.append({
                    "experiment_id": config.experiment_id,
                    "seed": config.seed,
                    "scenario_name": scenario.name,
                    "step_index": step_index + 1,
                    "simulation_timestamp": target_hour.isoformat(),
                    "station_id": station_id,
                    "actual_demand_kwh": info["actual_demand_next"][station_id],
                    "predicted_demand_kwh": forecast[station_id],
                    "charge_probability": probs.get(station_id),
                    "station_capacity_kwh": env.station_capacities[station_id],
                    "renewable_available_kwh": info["renewable_available"],
                    "renewable_request_kwh": action[station_id]["renewable"],
                    "grid_request_kwh": action[station_id]["grid"],
                    "renewable_allocation_kwh": alloc["renewable"],
                    "grid_allocation_kwh": alloc["grid"],
                    "allocated_energy_kwh": alloc["allocated_energy"],
                    "actual_served_energy_kwh": info["actual_energy_served_by_station"][station_id],
                    "unserved_energy_kwh": info["actual_unserved_by_station"][station_id],
                    "unused_allocated_energy_kwh": info["unused_or_curtailed_by_station"][station_id],
                    "renewable_used_kwh": info["renewable_used_by_station"][station_id],
                    "grid_used_kwh": info["grid_used_by_station"][station_id],
                    "station_capacity_utilization_ratio": info["station_utilization_by_station"][station_id],
                    "grid_capacity_kwh": info["total_grid_capacity"],
                    "current_grid_load_kwh": info["current_grid_load"],
                    "grid_utilization_ratio": info["grid_utilization"],
                    "mappo_action_fraction_renewable": float(fractions[station_index, 0]),
                    "mappo_action_fraction_grid": float(fractions[station_index, 1]),
                    "station_capacity_violation_kwh": info["station_capacity_violation"][station_id],
                    "forecast_demand_excess_request_kwh": info["forecast_demand_excess_request"][station_id],
                    "system_renewable_excess_request_kwh": info["renewable_excess_request"],
                    "system_grid_excess_request_kwh": info["grid_excess_request"],
                    "allocation_constraint_violated": bool(violations),
                    "station_reward": float(rewards[station_id]),
                    "mappo_inference_error": inference_error_msg,
                    "forecast_model_name": model_metadata.get("model_name", "Hurdle-XGBoost"),
                    "forecast_operating_mode": model_metadata.get("operating_mode", "unknown"),
                    "forecast_target_contract_status": model_metadata.get("target_contract_status", "unknown"),
                    "checkpoint_path": str(config.checkpoint_path),
                    "checkpoint_sha256": checkpoint_sha256,
                })

        total_actual = sum(r["total_actual_demand_kwh"] for r in scenario_hourly)
        total_forecast = sum(r["total_forecast_demand_kwh"] for r in scenario_hourly)
        total_ren_gen = sum(r["renewable_generation_total_kwh"] for r in scenario_hourly)
        total_ren_avail = sum(r["renewable_available_kwh"] for r in scenario_hourly)
        total_ren_alloc = sum(r["renewable_allocated_kwh"] for r in scenario_hourly)
        total_ren_used = sum(r["renewable_used_kwh"] for r in scenario_hourly)
        total_grid_alloc = sum(r["grid_allocated_kwh"] for r in scenario_hourly)
        total_grid_used = sum(r["grid_used_kwh"] for r in scenario_hourly)
        total_served = sum(r["actual_served_energy_kwh"] for r in scenario_hourly)
        total_unserved = sum(r["unserved_energy_kwh"] for r in scenario_hourly)
        total_unused_ren = sum(r["unused_renewable_available_kwh"] for r in scenario_hourly)
        scenario_summaries[scenario.name] = {
            "description": scenario.description,
            "horizon_hours": scenario.horizon,
            "total_demand_kwh": total_actual,
            "total_forecast_demand_kwh": total_forecast,
            "actual_renewable_generation_kwh": total_ren_gen,
            "renewable_available_to_env_kwh": total_ren_avail,
            "renewable_allocated_kwh": total_ren_alloc,
            "renewable_used_kwh": total_ren_used,
            "grid_allocated_kwh": total_grid_alloc,
            "grid_used_kwh": total_grid_used,
            "actual_energy_served_kwh": total_served,
            "unserved_demand_kwh": total_unserved,
            "unused_renewable_energy_kwh": total_unused_ren,
            "demand_served_pct": 100.0 * total_served / total_actual if total_actual > 0 else 100.0,
            "mean_grid_utilization_ratio": float(np.mean([r["grid_utilization_ratio"] for r in scenario_hourly])),
            "mean_station_utilization_ratio": float(np.mean([r["mean_station_utilization_ratio"] for r in scenario_hourly])),
            "peak_grid_load_kwh": max(r["realized_grid_load_kwh"] for r in scenario_hourly),
            "peak_allocated_grid_load_kwh": max(r["grid_load_after_allocation_kwh"] for r in scenario_hourly),
            "allocation_constraint_violations": step_violations,
            "mappo_inference_errors": inference_errors,
        }

    policy_responsiveness = run_policy_responsiveness_probes(agent, env_config)
    metadata = {
        "experiment_id": config.experiment_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.seed,
        "horizon_hours": config.horizon,
        "checkpoint_path": str(config.checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_num_agents": int(checkpoint["num_agents"]),
        "checkpoint_observation_size": int(checkpoint["observation_size"]),
        "checkpoint_action_size": int(checkpoint["action_size"]),
        "forecast_model_metadata": model_metadata,
        "station_capacities_kwh": env_config.station_capacities,
        "grid_capacity_kwh": env_config.grid_capacity,
        "scenarios": list(SCENARIO_NAMES),
    }
    summary = {
        "experiment_metadata": metadata,
        "scenario_summaries": scenario_summaries,
        "policy_responsiveness": policy_responsiveness,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    _write_csv(output_dir / "hourly_metrics.csv", hourly_rows)
    _write_csv(output_dir / "station_metrics.csv", station_rows)
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_dir / "stage6_validation_report.md").write_text(
        _render_markdown_report(metadata, scenario_summaries, policy_responsiveness),
        encoding="utf-8",
    )
    return summary


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_markdown_report(
    metadata: Mapping[str, Any],
    scenario_summaries: Mapping[str, Mapping[str, Any]],
    policy_responsiveness: Mapping[str, Any],
) -> str:
    lines = [
        "# Stage 6 Controlled Simulation Validation Report",
        "",
        f"- Experiment ID: `{metadata['experiment_id']}`",
        f"- Seed: `{metadata['seed']}` | Horizon: `{metadata['horizon_hours']}` hours",
        f"- Checkpoint: `{metadata['checkpoint_path']}` (`sha256`: `{metadata['checkpoint_sha256']}`)",
        f"- Forecast mode: `{metadata['forecast_model_metadata'].get('operating_mode')}` "
        f"(target contract `{metadata['forecast_model_metadata'].get('target_contract_status')}`)",
        "",
        "## Scenario Results (24-hour totals, kWh)",
        "",
        "| Scenario | Demand | Forecast | Ren Avail | Ren Alloc | Grid Alloc | Served | Unserved | Unused Ren | Peak Grid | Violations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in scenario_summaries.items():
        lines.append(
            f"| {name} | {s['total_demand_kwh']:.2f} | {s['total_forecast_demand_kwh']:.2f} | "
            f"{s['renewable_available_to_env_kwh']:.2f} | {s['renewable_allocated_kwh']:.2f} | "
            f"{s['grid_allocated_kwh']:.2f} | {s['actual_energy_served_kwh']:.2f} | "
            f"{s['unserved_demand_kwh']:.2f} | {s['unused_renewable_energy_kwh']:.2f} | "
            f"{s['peak_grid_load_kwh']:.2f} | {s['allocation_constraint_violations']} |"
        )
    sens = policy_responsiveness["sensitivity_summary"]
    lines.extend([
        "",
        "## MAPPO Policy Responsiveness Probes",
        "",
        f"- Max action delta (increased demand): `{sens['max_action_delta_increased_demand']:.4f}`",
        f"- Max action delta (low demand): `{sens['max_action_delta_low_demand']:.4f}`",
        f"- Max action delta (zero renewable): `{sens['max_action_delta_zero_renewable']:.4f}`",
        f"- Max action delta (renewable = 20 kWh): `{sens['max_action_delta_reduced_renewable_20']:.4f}`",
        f"- Max action delta (renewable = 250 kWh): `{sens['max_action_delta_high_renewable_250']:.4f}`",
        f"- Max action delta (grid capacity = 150 kWh, load = 0): `{sens['max_action_delta_reduced_grid_capacity_150']:.4f}`",
        f"- Max action delta (current grid load = 250 kWh): `{sens['max_action_delta_high_current_grid_load_250']:.4f}`",
        "",
        f"Note: {sens['normalization_invariance_note']}",
        "",
    ])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 6 controlled validation scenarios.")
    parser.add_argument("--experiment-id", default="stage6_validation_v1")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--model-artifacts", default=str(DEFAULT_MODEL_ARTIFACTS_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    config = Stage6RunConfig(
        experiment_id=args.experiment_id,
        seed=args.seed,
        horizon=args.horizon,
        checkpoint_path=args.checkpoint,
        model_artifact_directory=args.model_artifacts,
        output_directory=args.output_dir,
        overwrite=args.overwrite,
    )
    summary = run_stage6_validation(config)
    print(f"Stage 6 validation written to {config.output_directory} ({len(summary['scenario_summaries'])} scenarios).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
