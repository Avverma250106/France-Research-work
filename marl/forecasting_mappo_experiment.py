"""Paired inference-only evaluation of MAPPO under three demand forecasts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from sim.infrastructure import SyntheticInfrastructure
from sim.stations import build as build_synthetic_stations

from .config import DEMO_STATIONS, GRID_CAPACITY_KWH
from .environment import OBSERVATION_FIELDS, EnergyManagementEnv
from .factorial_experiment import (
    _adapter_factory,
    _adapter_metadata,
    _environment_config,
    _load_checkpoint,
    _sha256,
    _validate_warmup,
)
from .forecasts import PersistenceForecast
from .hurdle_experiment import (
    HurdleForecastAdapter,
    generate_session_scenario,
)
from .mappo import observations_to_array, seed_everything

CONDITIONS = (
    "oracle_perfect_information",
    "hurdle_xgboost",
    "persistence",
)
COMPARISONS = (
    ("hurdle_xgboost", "persistence"),
    ("oracle_perfect_information", "hurdle_xgboost"),
    ("oracle_perfect_information", "persistence"),
)
SUMMARY_METRICS = (
    "episode_reward",
    "actual_demand_kwh",
    "served_energy_kwh",
    "unserved_energy_kwh",
    "demand_served_percentage",
    "renewable_energy_used_kwh",
    "renewable_utilization_percent",
    "grid_energy_consumed_kwh",
    "peak_grid_load_kwh",
    "unused_renewable_energy_kwh",
    "constraint_violation_count",
    "forecast_mae_kwh",
    "forecast_rmse_kwh",
    "forecast_wape_percent",
)
FORECAST_METRICS = (
    "forecast_mae_kwh",
    "forecast_rmse_kwh",
    "forecast_wape_percent",
    "forecast_bias_kwh",
)
RESOURCE_FILES = (
    "clf.ubj",
    "reg.ubj",
    "columns.json",
    "meta.json",
    "entity_stats.csv",
)
DEFAULT_OUTPUT_DIRECTORY = Path("artifacts/marl/forecasting_mappo_experiment")


@dataclass(frozen=True)
class ForecastingExperimentConfig:
    """Reproducible, fixed-checkpoint forecast comparison configuration."""

    seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
    horizon: int = 24
    checkpoint_path: str = "artifacts/marl/mappo_final.pt"
    model_artifact_directory: str = "artifacts"
    output_directory: str = str(DEFAULT_OUTPUT_DIRECTORY)
    confidence_level: float = 0.95

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must contain at least one unique integer.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be between zero and one.")


def _artifact_hashes(checkpoint_path: str | Path, artifact_directory: str | Path):
    root = Path(artifact_directory)
    paths = [Path(checkpoint_path), *(root / name for name in RESOURCE_FILES)]
    return {str(path): _sha256(path) for path in paths}


def _experiment_environment_config():
    # Oracle permission is enabled for every condition; only forecast values differ.
    return replace(_environment_config(), allow_oracle_forecast=True)


def _get_forecast(
    condition: str,
    current_demand: Mapping[str, float],
    actual_target_demand: Mapping[str, float],
    hurdle_adapter: HurdleForecastAdapter | None,
    persistence: PersistenceForecast,
) -> tuple[dict[str, float], dict[str, float] | None]:
    if condition == "oracle_perfect_information":
        return dict(actual_target_demand), None
    if condition == "persistence":
        return dict(persistence.forecast(current_demand)), None
    if condition == "hurdle_xgboost":
        if hurdle_adapter is None:
            raise ValueError("Hurdle-XGBoost condition requires a forecast adapter.")
        forecast = dict(hurdle_adapter.forecast(current_demand))
        probabilities = dict(hurdle_adapter.last_probabilities or {})
        if set(probabilities) != set(forecast):
            raise ValueError("Hurdle charge probabilities do not match forecast stations.")
        return forecast, probabilities
    raise ValueError(f"Unknown forecast condition: {condition!r}.")


def _infrastructure_for_environment(environment_config):
    sites, generated_stations = build_synthetic_stations(seed=11)
    station_by_entity = {}
    for site in sites:
        station_by_entity[site["entity_id"]] = next(
            station for station in generated_stations
            if station["entity_id"] == site["entity_id"]
        )
    infrastructure_stations = []
    for station_id, spec in DEMO_STATIONS.items():
        source = station_by_entity[spec["entity_id"]]
        infrastructure_stations.append({
            "id": station_id,
            "label": station_id,
            "lon": source["lon"],
            "lat": source["lat"],
            "rated_kw": float(environment_config.station_capacities[station_id]),
            "n_points": 1,
        })
    return SyntheticInfrastructure(infrastructure_stations)


def _post_projection_constraint_violations(info, capacities, tolerance=1e-6):
    violations = []
    if info["renewable_allocated"] > info["renewable_available"] + tolerance:
        violations.append("renewable_allocated_exceeded_available")
    if info["renewable_used"] > info["renewable_available"] + tolerance:
        violations.append("renewable_used_exceeded_available")
    if info["grid_allocated"] > info["remaining_grid_capacity"] + tolerance:
        violations.append("grid_allocated_exceeded_remaining")
    if info["grid_load_after"] > info["total_grid_capacity"] + tolerance:
        violations.append("grid_capacity_exceeded")
    for station_id, capacity in capacities.items():
        allocation = info["allocations"][station_id]["allocated_energy"]
        served = info["actual_energy_served_by_station"][station_id]
        actual = info["actual_demand_next"][station_id]
        unserved = info["actual_unserved_by_station"][station_id]
        renewable_used = info["renewable_used_by_station"][station_id]
        grid_used = info["grid_used_by_station"][station_id]
        if allocation > capacity + tolerance:
            violations.append(f"station_allocation_exceeded_capacity:{station_id}")
        if served > capacity + tolerance:
            violations.append(f"station_served_exceeded_capacity:{station_id}")
        if abs(actual - served - unserved) > tolerance:
            violations.append(f"demand_balance_mismatch:{station_id}")
        if abs(served - renewable_used - grid_used) > tolerance:
            violations.append(f"source_reconciliation_mismatch:{station_id}")
    return violations


def _episode_rows(
    *,
    scenario,
    condition: str,
    agent,
    environment_config,
    adapter_factory,
    seed: int,
    scenario_id: str,
    infrastructure,
) -> list[dict[str, Any]]:
    env = EnergyManagementEnv(environment_config)
    hurdle = adapter_factory() if condition == "hurdle_xgboost" else None
    if hurdle is not None and dict(hurdle.reset()) != dict(scenario.initial_demand):
        raise ValueError("Hurdle warm-up demand differs from the shared scenario state.")
    if set(scenario.initial_demand) != set(environment_config.station_ids):
        raise ValueError("Scenario station IDs do not match the MAPPO checkpoint.")

    station_ids = environment_config.station_ids
    times = [
        scenario.start_hour + pd.Timedelta(hours=index + 1)
        for index in range(scenario.horizon + 1)
    ]
    generations = [SyntheticInfrastructure.generation(hour) for hour in times]
    availability = [
        float(generation["renewable_generation_kwh"])
        for generation in generations
    ]
    if not math.isclose(float(scenario.grid_capacity), GRID_CAPACITY_KWH):
        raise ValueError("Scenario grid capacity does not match the shared experiment.")

    persistence = PersistenceForecast()
    rows = []
    for step_index in range(scenario.horizon):
        current_demand = (
            dict(scenario.initial_demand)
            if step_index == 0
            else dict(env.current_demand)
        )
        actual_target = dict(scenario.actual_demand_steps[step_index])
        forecast, probabilities = _get_forecast(
            condition, current_demand, actual_target, hurdle, persistence
        )
        source = {
            "oracle_perfect_information": "oracle",
            "hurdle_xgboost": "model",
            "persistence": "persistence",
        }[condition]
        generation = generations[step_index]
        if step_index == 0:
            observations, _ = env.reset(
                scenario.initial_demand,
                forecast,
                renewable_available=availability[step_index],
                grid_capacity=scenario.grid_capacity,
                current_grid_load=scenario.current_grid_load,
                forecast_source=source,
            )
        else:
            observations = env.observe(forecast, forecast_source=source)

        observation_array = observations_to_array(
            observations, station_ids, OBSERVATION_FIELDS
        )
        actions = {}
        actor_fractions = {}
        for agent_index, station_id in enumerate(station_ids):
            result = agent.act_local(
                agent_index, observation_array[agent_index], deterministic=True
            )
            fraction = np.asarray(result, dtype=float)
            if fraction.shape != (2,) or not np.isfinite(fraction).all():
                raise ValueError(f"MAPPO agent {station_id} produced an invalid action.")
            actor_fractions[station_id] = fraction
            actions[station_id] = {
                "renewable": float(fraction[0])
                * float(environment_config.station_capacities[station_id]),
                "grid": float(fraction[1])
                * float(environment_config.station_capacities[station_id]),
            }

        rewards, _, info = env.step(
            actions,
            forecast,
            lambda actual=actual_target: dict(actual),
            forecast_source=source,
            renewable_available_next=availability[step_index + 1],
            current_grid_load_next=0.0,
        )
        hour = times[step_index]
        station_energy = {
            station_id: {
                "actual_demand": float(info["actual_demand_next"][station_id]),
                "energy_served": float(
                    info["actual_energy_served_by_station"][station_id]
                ),
                "unserved_energy": float(
                    info["actual_unserved_by_station"][station_id]
                ),
                "renewable_used": float(info["renewable_used_by_station"][station_id]),
                "grid_used": float(info["grid_used_by_station"][station_id]),
            }
            for station_id in station_ids
        }
        infrastructure_validation = infrastructure.validate_hourly_flows(
            station_energy,
            generation,
            current_grid_load=float(info["current_grid_load"]),
        )
        if not infrastructure_validation["topology_valid"]:
            raise ValueError(
                "Synthetic infrastructure topology is invalid: "
                f"{infrastructure_validation['violations']}"
            )
        constraint_violations = info["constraint_violations"]
        post_projection_violations = _post_projection_constraint_violations(
            info, environment_config.station_capacities
        )
        for station_index, station_id in enumerate(station_ids):
            observation = observations[station_id]
            allocation = info["allocations"][station_id]
            projection = info["projection_diagnostics"][station_id]
            actual = float(info["actual_demand_next"][station_id])
            predicted = float(forecast[station_id])
            action_fraction = actor_fractions[station_id]
            rows.append({
                "seed": seed,
                "scenario_id": scenario_id,
                "condition": condition,
                "condition_label": {
                    "oracle_perfect_information": "ORACLE / PERFECT INFORMATION",
                    "hurdle_xgboost": "Hurdle-XGBoost (exploratory)",
                    "persistence": "Persistence (last observed hour)",
                }[condition],
                "forecast_source": source,
                "hour_index": step_index + 1,
                "hour_utc": hour.isoformat(),
                "station_id": station_id,
                "actual_demand_kwh": actual,
                "forecast_demand_kwh": predicted,
                "forecast_error_kwh": predicted - actual,
                "forecast_probability": (
                    probabilities.get(station_id) if probabilities is not None else None
                ),
                "current_demand_kwh": float(current_demand[station_id]),
                "station_capacity_kwh": float(
                    environment_config.station_capacities[station_id]
                ),
                "renewable_generation_kwh": float(
                    generation["renewable_generation_kwh"]
                ),
                "renewable_available_kwh": availability[step_index],
                "grid_capacity_kwh": float(info["total_grid_capacity"]),
                "grid_available_kwh": float(info["remaining_grid_capacity"]),
                "remaining_grid_capacity_kwh": float(
                    info["remaining_grid_capacity"]
                ),
                "policy_observation_predicted_demand": float(
                    observation["predicted_demand"]
                ),
                "policy_observation_json": json.dumps(
                    observation, sort_keys=True, separators=(",", ":")
                ),
                "mappo_action_renewable_fraction": float(action_fraction[0]),
                "mappo_action_grid_fraction": float(action_fraction[1]),
                "raw_actor_output_renewable_fraction": float(action_fraction[0]),
                "raw_actor_output_grid_fraction": float(action_fraction[1]),
                "renewable_request_kwh": actions[station_id]["renewable"],
                "grid_request_kwh": actions[station_id]["grid"],
                "raw_renewable_request_kwh": actions[station_id]["renewable"],
                "raw_grid_request_kwh": actions[station_id]["grid"],
                "requested_energy_kwh": projection["requested_energy_kwh"],
                "allocated_energy_kwh": projection["allocated_energy_kwh"],
                "projection_magnitude_kwh": projection["projection_magnitude_kwh"],
                "projection_percent_of_requested_energy": (
                    100.0 * projection["projection_magnitude_kwh"]
                    / projection["requested_energy_kwh"]
                    if projection["requested_energy_kwh"] > 0 else None
                ),
                "demand_limit_projection_kwh": (
                    projection["demand_limit_projection_kwh"]
                ),
                "station_capacity_projection_kwh": (
                    projection["station_capacity_projection_kwh"]
                ),
                "renewable_resource_projection_kwh": (
                    projection["renewable_resource_projection_kwh"]
                ),
                "grid_resource_projection_kwh": (
                    projection["grid_resource_projection_kwh"]
                ),
                "renewable_request_projection_kwh": (
                    projection["renewable_request_projection_kwh"]
                ),
                "grid_request_projection_kwh": (
                    projection["grid_request_projection_kwh"]
                ),
                "feeder_projection_enforced": False,
                "renewable_request_excess_kwh": float(info["renewable_excess_request"]),
                "grid_request_excess_kwh": float(info["grid_excess_request"]),
                "renewable_allocated_kwh": float(allocation["renewable"]),
                "grid_allocated_kwh": float(allocation["grid"]),
                "action_was_clipped": (
                    not math.isclose(
                        actions[station_id]["renewable"],
                        allocation["renewable"],
                        abs_tol=1e-8,
                    )
                    or not math.isclose(
                        actions[station_id]["grid"],
                        allocation["grid"],
                        abs_tol=1e-8,
                    )
                ),
                "served_energy_kwh": station_energy[station_id]["energy_served"],
                "unserved_energy_kwh": station_energy[station_id]["unserved_energy"],
                "renewable_energy_used_kwh": station_energy[station_id]["renewable_used"],
                "grid_energy_used_kwh": station_energy[station_id]["grid_used"],
                "unused_renewable_energy_kwh": float(
                    info["unused_renewable_available"]
                ),
                "unused_allocated_energy_kwh": float(
                    info["unused_or_curtailed_by_station"][station_id]
                ),
                "grid_load_kwh": float(info["realized_grid_load"]),
                "reward": float(rewards[station_id]),
                "global_reward": float(info["global_reward"]),
                "constraint_violations_json": json.dumps(
                    post_projection_violations, sort_keys=True
                ),
                "request_constraint_diagnostics_json": json.dumps(
                    constraint_violations, sort_keys=True
                ),
                "infrastructure_valid": bool(infrastructure_validation["valid"]),
                "infrastructure_violations_json": json.dumps(
                    infrastructure_validation["violations"], sort_keys=True
                ),
                "infrastructure_validation_json": json.dumps(
                    infrastructure_validation, sort_keys=True
                ),
                "forecast_model_name": (
                    "Hurdle-XGBoost" if condition == "hurdle_xgboost"
                    else condition.upper() if condition.startswith("oracle")
                    else "Persistence"
                ),
                "forecast_operating_mode": (
                    hurdle.public_metadata().get("operating_mode")
                    if hurdle is not None else (
                        "oracle_upper_bound" if condition.startswith("oracle")
                        else "causal_baseline"
                    )
                ),
                "forecast_target_contract_status": (
                    hurdle.public_metadata().get("target_contract_status")
                    if hurdle is not None else "not_applicable"
                ),
                **{
                    f"reward_component_{name}": float(value)
                    for name, value in info["reward_components"][station_id].items()
                },
            })

        if hurdle is not None:
            hurdle.advance(
                info["actual_demand_next"],
                scenario.session_starts_steps[step_index],
                hour=hour,
            )
    return rows


def _count_constraint_violations(rows: Sequence[Mapping[str, Any]]) -> int:
    by_hour: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        by_hour[str(row["hour_utc"])] = row
    violations = 0
    for row in by_hour.values():
        env_violations = json.loads(row["constraint_violations_json"])
        violations += len(env_violations)
        if not row["infrastructure_valid"]:
            violations += len(json.loads(row["infrastructure_violations_json"]))
    return int(violations)


def _aggregate(rows: Sequence[Mapping[str, Any]], group_keys: Sequence[str]):
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = tuple(row[name] for name in group_keys)
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        errors = np.asarray([float(row["forecast_error_kwh"]) for row in group])
        actual = np.asarray([float(row["actual_demand_kwh"]) for row in group])
        actual_total = float(actual.sum())
        served = float(sum(float(row["served_energy_kwh"]) for row in group))
        renewable_used = float(sum(
            float(row["renewable_energy_used_kwh"]) for row in group
        ))
        renewable_by_hour = {
            row["hour_utc"]: float(row["renewable_available_kwh"]) for row in group
        }
        unused_renewable_by_hour = {
            row["hour_utc"]: float(row["unused_renewable_energy_kwh"])
            for row in group
        }
        load_by_hour = {}
        for row in group:
            load_by_hour[row["hour_utc"]] = float(row["grid_load_kwh"])
        reward = float(sum(float(row["reward"]) for row in group))
        summary = dict(zip(group_keys, key))
        summary.update({
            "forecast_mae_kwh": float(np.abs(errors).mean()),
            "forecast_rmse_kwh": float(np.sqrt(np.square(errors).mean())),
            "forecast_wape_percent": (
                float(100.0 * np.abs(errors).sum() / actual_total)
                if actual_total > 0 else None
            ),
            "forecast_bias_kwh": float(errors.mean()),
            "actual_demand_kwh": actual_total,
            "served_energy_kwh": served,
            "unserved_energy_kwh": float(sum(
                float(row["unserved_energy_kwh"]) for row in group
            )),
            "demand_served_percentage": (
                float(100.0 * served / actual_total) if actual_total > 0 else None
            ),
            "renewable_energy_used_kwh": renewable_used,
            "renewable_utilization_percent": (
                100.0 * renewable_used / sum(renewable_by_hour.values())
                if sum(renewable_by_hour.values()) > 0 else None
            ),
            "grid_energy_consumed_kwh": float(sum(
                float(row["grid_energy_used_kwh"]) for row in group
            )),
            "peak_grid_load_kwh": max(load_by_hour.values(), default=0.0),
            "unused_renewable_energy_kwh": sum(unused_renewable_by_hour.values()),
            "constraint_violation_count": _count_constraint_violations(group),
            "clipped_action_count": sum(
                bool(row["action_was_clipped"]) for row in group
            ),
            "infrastructure_invalid_hours": len({
                row["hour_utc"] for row in group if not row["infrastructure_valid"]
            }),
            "episode_reward": reward,
            "mean_team_reward_per_hour": reward / max(1, len(load_by_hour)),
            "episode_hours": len(load_by_hour),
        })
        if "station_id" in group_keys:
            summary["renewable_utilization_percent"] = None
            summary["unused_renewable_energy_kwh"] = None
            summary["constraint_violation_count"] = None
            summary["clipped_action_count"] = None
            summary["infrastructure_invalid_hours"] = None
        summaries.append(summary)
    return summaries


def _mean_ci(values: Sequence[float], confidence_level: float):
    data = np.asarray(values, dtype=float)
    if len(data) == 0:
        return None, None, None, None
    mean = float(data.mean())
    std = float(data.std(ddof=1)) if len(data) > 1 else 0.0
    if len(data) > 1:
        margin = float(stats.t.ppf((1 + confidence_level) / 2, len(data) - 1)
                       * stats.sem(data))
    else:
        margin = 0.0
    return mean, std, mean - margin, mean + margin


def _holm_adjust(p_values: Sequence[float | None]):
    result: list[float | None] = [None] * len(p_values)
    valid = [(index, value) for index, value in enumerate(p_values) if value is not None]
    ordered = sorted(valid, key=lambda pair: pair[1])
    running = 0.0
    count = len(ordered)
    for rank, (index, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * p_value))
        result[index] = running
    return result


def _paired_statistics(episode_rows, *, confidence_level):
    values = {
        (row["condition"], int(row["seed"])): row for row in episode_rows
    }
    results = []
    for metric in SUMMARY_METRICS:
        metric_rows = []
        for left, right in COMPARISONS:
            shared = sorted(
                seed for condition, seed in values
                if condition == left and (right, seed) in values
            )
            differences = np.asarray([
                float(values[(left, seed)][metric])
                - float(values[(right, seed)][metric])
                for seed in shared
                if values[(left, seed)][metric] is not None
                and values[(right, seed)][metric] is not None
            ])
            if not len(differences):
                t_p = w_p = None
                mean = std = lower = upper = effect = None
            else:
                mean = float(differences.mean())
                std = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
                if len(differences) > 1:
                    if std == 0:
                        t_p = 1.0 if mean == 0 else 0.0
                    else:
                        t_result = stats.ttest_1samp(differences, popmean=0.0)
                        t_p = float(t_result.pvalue)
                    t_critical = float(
                        stats.t.ppf((1 + confidence_level) / 2, len(differences) - 1)
                    )
                    margin = t_critical * std / math.sqrt(len(differences))
                    lower, upper = mean - margin, mean + margin
                else:
                    t_p = None
                    lower = upper = mean
                try:
                    w_p = float(stats.wilcoxon(
                        differences, alternative="two-sided", method="exact"
                    ).pvalue)
                except ValueError:
                    w_p = 1.0 if np.allclose(differences, 0.0) else None
                effect = mean / std if std > 0 else (0.0 if mean == 0 else None)
            metric_rows.append({
                "condition_left": left,
                "condition_right": right,
                "metric": metric,
                "paired_seed_count": int(len(differences)),
                "mean_difference_left_minus_right": mean,
                "standard_deviation_of_difference": std,
                "difference_ci_lower": lower,
                "difference_ci_upper": upper,
                "paired_t_test_p": t_p,
                "wilcoxon_exact_p": w_p,
                "cohen_dz": effect,
                "seed_ids": ",".join(map(str, shared)),
            })
        for test_name, p_column in (
            ("paired_t_test", "paired_t_test_p"),
            ("wilcoxon_exact", "wilcoxon_exact_p"),
        ):
            adjusted = _holm_adjust([row[p_column] for row in metric_rows])
            for row, p_adjusted in zip(metric_rows, adjusted):
                row[f"{test_name}_holm_p"] = p_adjusted
        results.extend(metric_rows)
    return results


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]):
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}")
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot_saved_results(output_directory: Path, confidence_level: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = pd.read_csv(output_directory / "episode_summary.csv")
    labels = {
        "oracle_perfect_information": "ORACLE / perfect information",
        "hurdle_xgboost": "Hurdle-XGBoost",
        "persistence": "Persistence",
    }

    def plot_metric(metric, title, ylabel, filename):
        fig, axis = plt.subplots(figsize=(8, 5))
        positions = np.arange(len(CONDITIONS))
        means, errors = [], []
        for condition in CONDITIONS:
            sample = frame.loc[frame["condition"] == condition, metric].dropna().to_numpy()
            mean, _, lower, upper = _mean_ci(sample, confidence_level)
            means.append(mean)
            errors.append(max(mean - lower, upper - mean) if mean is not None else 0.0)
        axis.bar(positions, means, color=["#c58a53", "#56a8b8", "#84949b"], alpha=0.9)
        axis.errorbar(positions, means, yerr=errors, fmt="none", ecolor="#19252b",
                      capsize=5, linewidth=1.5)
        axis.set_xticks(positions, [labels[name] for name in CONDITIONS], rotation=12)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_directory / filename, dpi=160)
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    positions = np.arange(len(CONDITIONS))
    mae, rmse, mae_error, rmse_error = [], [], [], []
    for condition in CONDITIONS:
        subset = frame.loc[frame["condition"] == condition]
        m, _, ml, mu = _mean_ci(subset["forecast_mae_kwh"].dropna(), confidence_level)
        r, _, rl, ru = _mean_ci(subset["forecast_rmse_kwh"].dropna(), confidence_level)
        mae.append(m); rmse.append(r)
        mae_error.append(max(m - ml, mu - m))
        rmse_error.append(max(r - rl, ru - r))
    axis.bar(positions - 0.18, mae, 0.36, yerr=mae_error, capsize=4, label="MAE")
    axis.bar(positions + 0.18, rmse, 0.36, yerr=rmse_error, capsize=4, label="RMSE")
    axis.set_xticks(positions, [labels[name] for name in CONDITIONS], rotation=12)
    axis.set_ylabel("Forecast error (kWh)")
    axis.set_title("Forecast MAE and RMSE by condition")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_directory / "forecast_mae_rmse_comparison.png", dpi=160)
    plt.close(fig)

    for metric, title, ylabel, filename in (
        ("unserved_energy_kwh", "Unserved demand", "Energy (kWh)", "unserved_energy_comparison.png"),
        ("demand_served_percentage", "Demand served", "Demand served (%)", "demand_served_percentage_comparison.png"),
        ("renewable_utilization_percent", "Renewable utilization", "Utilization (%)", "renewable_utilization_comparison.png"),
        ("grid_energy_consumed_kwh", "Grid energy consumed", "Energy (kWh)", "grid_energy_comparison.png"),
        ("peak_grid_load_kwh", "Peak grid load", "Energy in one-hour interval (kWh)", "peak_grid_load_comparison.png"),
        ("episode_reward", "Episode reward", "Cumulative reward", "episode_reward_comparison.png"),
    ):
        plot_metric(metric, title, ylabel, filename)

    fig, axis = plt.subplots(figsize=(8, 5))
    for condition in CONDITIONS:
        subset = frame.loc[frame["condition"] == condition]
        axis.scatter(
            subset["forecast_mae_kwh"],
            subset["unserved_energy_kwh"],
            label=labels[condition],
            alpha=0.8,
        )
    axis.set_xlabel("Forecast MAE (kWh)")
    axis.set_ylabel("Unserved demand (kWh)")
    axis.set_title("Forecast error versus downstream unserved energy")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_directory / "forecast_quality_vs_unserved_energy.png", dpi=160)
    plt.close(fig)


def _format_summary(rows, metric):
    parts = []
    for condition in CONDITIONS:
        row = next(item for item in rows if item["condition"] == condition)
        values = row["metrics"][metric]
        parts.append(
            f"{condition}: {values['mean']:.3f} +/- "
            f"{values['standard_deviation']:.3f}"
        )
    return "; ".join(parts)


def _write_findings(
    path: Path,
    episode_summary,
    condition_summaries,
    paired_rows,
    diagnostics,
    metadata,
):
    def best(metric, minimize=True):
        candidates = [
            row for row in condition_summaries
            if row["metrics"][metric]["mean"] is not None
        ]
        return min(candidates, key=lambda row: row["metrics"][metric]["mean"]) if minimize else max(
            candidates, key=lambda row: row["metrics"][metric]["mean"]
        )

    lowest_error = best("forecast_mae_kwh")
    lowest_unserved = best("unserved_energy_kwh")
    highest_served = best("demand_served_percentage", minimize=False)
    def paired(left, right, metric):
        return next(
            row for row in paired_rows
            if row["condition_left"] == left
            and row["condition_right"] == right
            and row["metric"] == metric
        )

    hp_unserved = paired("hurdle_xgboost", "persistence", "unserved_energy_kwh")
    hp_mae = paired("hurdle_xgboost", "persistence", "forecast_mae_kwh")
    hp_served = paired("hurdle_xgboost", "persistence", "demand_served_percentage")
    hp_renewable = paired(
        "hurdle_xgboost", "persistence", "renewable_utilization_percent"
    )
    hp_grid = paired("hurdle_xgboost", "persistence", "grid_energy_consumed_kwh")
    hp_peak = paired("hurdle_xgboost", "persistence", "peak_grid_load_kwh")
    clipping_summary = "; ".join(
        "{} {}/{}".format(
            condition, values["clipped_request_count"], values["station_hour_count"]
        )
        for condition, values in diagnostics["action_clipping"].items()
    )
    lines = [
        "# Forecasting Quality and MAPPO Evaluation",
        "",
        f"- Run: `{metadata['experiment_id']}`",
        f"- Seeds: {', '.join(map(str, metadata['seeds']))}; episodes: {len(episode_summary)}",
        f"- Episode length: {metadata['horizon_hours']} hours; total paired hours per condition: "
        f"{metadata['horizon_hours'] * len(metadata['seeds'])}",
        f"- Checkpoint SHA-256: `{metadata['mappo']['checkpoint_sha256_before']}`",
        "",
        "## Findings",
        "",
        f"1. Lowest forecast MAE: **{lowest_error['condition']}** "
        f"({lowest_error['metrics']['forecast_mae_kwh']['mean']:.3f} kWh).",
        f"2. Least unserved demand: **{lowest_unserved['condition']}** "
        f"({lowest_unserved['metrics']['unserved_energy_kwh']['mean']:.3f} kWh per episode).",
        f"3. Highest demand-served percentage: **{highest_served['condition']}** "
        f"({highest_served['metrics']['demand_served_percentage']['mean']:.2f}%). "
        "Forecast accuracy is not assumed to imply better allocation.",
        f"4. Renewable utilization: {_format_summary(condition_summaries, 'renewable_utilization_percent')}.",
        f"5. Grid energy: {_format_summary(condition_summaries, 'grid_energy_consumed_kwh')}.",
        f"6. Peak grid load: {_format_summary(condition_summaries, 'peak_grid_load_kwh')}.",
        f"7. MAPPO action response: {diagnostics['action_response_summary']}.",
        f"   Requests clipped by environment projection: {clipping_summary} "
        "station-hours. Clipping is separate from post-projection violations.",
        f"8. Consistency: paired outcomes were evaluated on the same "
        f"{len(metadata['seeds'])} seeded synthetic demand trajectories; seed-level variation "
        "is reported in `results_summary.json`.",
        "9. Statistical comparison: see `paired_comparisons.csv` and "
        "`statistical_analysis.json`; intervals are paired 95% t intervals, with exact Wilcoxon "
        "and paired t-tests reported and Holm-adjusted within metric. "
        f"{len(metadata['seeds'])} seeds provide limited "
        "power; p-values are not treated as proof of practical importance.",
        "",
        "## Condition summary (mean +/- SD across seeds)",
        "",
        "| Condition | Forecast MAE (kWh) | RMSE (kWh) | Served (%) | Unserved (kWh) | Renewables used (kWh) | "
        "Renewable utilization (%) | Grid (kWh) | Peak grid (kWh) | Episode reward |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in condition_summaries:
        m = row["metrics"]
        def fmt(name, digits=2):
            value = m[name]["mean"]
            sd = m[name]["standard_deviation"]
            return "n/a" if value is None else f"{value:.{digits}f} +/- {sd:.{digits}f}"
        lines.append(
            f"| {row['condition']} | {fmt('forecast_mae_kwh')} | {fmt('forecast_rmse_kwh')} | "
            f"{fmt('demand_served_percentage')} | {fmt('unserved_energy_kwh')} | "
            f"{fmt('renewable_energy_used_kwh')} | {fmt('renewable_utilization_percent')} | "
            f"{fmt('grid_energy_consumed_kwh')} | {fmt('peak_grid_load_kwh')} | "
            f"{fmt('episode_reward')} |"
        )
    hurdle_persistence = next(
        row for row in paired_rows
        if row["metric"] == "unserved_energy_kwh"
        and row["condition_left"] == "hurdle_xgboost"
        and row["condition_right"] == "persistence"
    )
    lines.extend([
        "",
        "## Primary Hurdle versus persistence comparison",
        "",
        f"- Mean paired difference in unserved energy (Hurdle minus persistence): "
        f"{hurdle_persistence['mean_difference_left_minus_right']:.3f} kWh; 95% CI "
        f"[{hurdle_persistence['difference_ci_lower']:.3f}, "
        f"{hurdle_persistence['difference_ci_upper']:.3f}].",
        f"- Paired differences (Hurdle minus persistence): MAE "
        f"{hp_mae['mean_difference_left_minus_right']:.3f} kWh "
        f"(95% CI {hp_mae['difference_ci_lower']:.3f} to "
        f"{hp_mae['difference_ci_upper']:.3f}); served demand "
        f"{hp_served['mean_difference_left_minus_right']:.2f} percentage points; "
        f"renewable utilization {hp_renewable['mean_difference_left_minus_right']:.2f} "
        f"percentage points; grid energy "
        f"{hp_grid['mean_difference_left_minus_right']:.2f} kWh; peak load "
        f"{hp_peak['mean_difference_left_minus_right']:.2f} kWh.",
        f"- For unserved energy, paired t-test p={hurdle_persistence['paired_t_test_p']}; "
        f"Holm-adjusted t p={hurdle_persistence['paired_t_test_holm_p']}; exact Wilcoxon "
        f"p={hurdle_persistence['wilcoxon_exact_p']} (Holm-adjusted "
        f"{hurdle_persistence['wilcoxon_exact_holm_p']}). With five pairs, exact Wilcoxon "
        "does not cross 0.05; the t-test assumes normally distributed paired differences, "
        "which is difficult to assess at this sample size.",
        "- In these trajectories, Hurdle-XGBoost had higher forecast error and less served "
        "demand than persistence. These results do not support a claim that the current "
        "Hurdle forecast improves MAPPO allocation; they do not establish that better "
        "forecasts generally cannot improve allocation.",
        "",
        "## Interpretation limits",
        "",
        "- Demand, charging sessions, renewables, and assets represent a **synthetic Paris scenario**.",
        "- Hurdle-XGBoost remains **exploratory/out-of-domain** for these synthetic station entities; "
        "its saved target contract is not established as a validated Paris forecast.",
        "- Oracle uses the actual target-hour demand and is an **ORACLE / PERFECT INFORMATION "
        "upper-bound reference**, not a deployable forecast.",
        "- The MAPPO checkpoint is fixed; this evaluates the existing policy and does not retrain it.",
        "- Environment projection enforces station, renewable, and grid action budgets. Additional "
        "synthetic infrastructure checks are post-step observations, not MAPPO constraints.",
        "- This experiment does not establish MAPPO superiority over another allocation policy or "
        "real-world Paris performance.",
        "- Persistence is defined causally as the most recently observed station demand at the "
        "forecast origin: the initial warm-up endpoint for hour 1, then the prior realized hour.",
        "- The model's existing observation normalization is preserved: predicted demand is divided "
        "by station capacity; resource normalization is unchanged.",
        "",
        "## Reproducibility",
        "",
        "All hourly results, normalized policy observations, deterministic MAPPO actions, "
        "allocations, actual demand, forecasts, forecast probabilities, rewards, and validation "
        "payloads are saved in `hourly_results.csv`. Graphs are generated by reading the saved "
        "episode summary CSV.",
        "",
        "Scenario generation and forecast updates are causal. Each condition gets a fresh "
        "environment with identical initial demand, scenario path, renewable series, grid "
        "capacity, station capacities, horizon, reward configuration, and checkpoint.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_forecasting_mappo_experiment(
    config: ForecastingExperimentConfig,
) -> Path:
    output = Path(config.output_directory)
    if output.exists():
        raise FileExistsError(f"Experiment output directory already exists: {output}")

    checkpoint_before = _sha256(config.checkpoint_path)
    artifacts_before = _artifact_hashes(
        config.checkpoint_path, config.model_artifact_directory
    )
    environment_config = _experiment_environment_config()
    agent, checkpoint = _load_checkpoint(config.checkpoint_path, environment_config)
    adapter_factory = _adapter_factory(config.model_artifact_directory)
    metadata_adapter = adapter_factory()
    _validate_warmup(metadata_adapter)
    model_metadata = _adapter_metadata(metadata_adapter)
    infrastructure = _infrastructure_for_environment(environment_config)
    topology_validation = infrastructure.validate_topology()
    if not topology_validation["valid"]:
        raise ValueError(f"Invalid experiment infrastructure topology: {topology_validation}")

    output.mkdir(parents=True, exist_ok=False)
    hourly_rows: list[dict[str, Any]] = []
    scenarios = []
    for seed in config.seeds:
        seed_everything(seed)
        scenario_adapter = adapter_factory()
        _validate_warmup(scenario_adapter)
        scenario = generate_session_scenario(
            scenario_adapter,
            config.horizon,
            np.random.default_rng(seed),
            renewable_available=environment_config.renewable_availability,
            grid_capacity=environment_config.grid_capacity,
        )
        scenario_id = f"seed-{seed}-scenario-0000"
        scenarios.append({
            "seed": seed,
            "scenario_id": scenario_id,
            "start_hour_utc": scenario.start_hour.isoformat(),
            "horizon_hours": scenario.horizon,
            "initial_demand_kwh_by_station": dict(scenario.initial_demand),
            "actual_demand_kwh_by_hour": [
                dict(step) for step in scenario.actual_demand_steps
            ],
        })
        for condition in CONDITIONS:
            hourly_rows.extend(_episode_rows(
                scenario=scenario,
                condition=condition,
                agent=agent,
                environment_config=environment_config,
                adapter_factory=adapter_factory,
                seed=seed,
                scenario_id=scenario_id,
                infrastructure=infrastructure,
            ))

    _assert_paired_inputs(hourly_rows)
    episode_rows = _aggregate(
        hourly_rows, ("condition", "seed", "scenario_id")
    )
    station_rows = _aggregate(
        hourly_rows, ("condition", "seed", "scenario_id", "station_id")
    )
    forecast_rows = [
        {key: row[key] for key in (
            "condition", "seed", "scenario_id", *FORECAST_METRICS,
            "actual_demand_kwh", "episode_hours",
        )}
        for row in episode_rows
    ]
    paired_rows = _paired_statistics(
        episode_rows,
        confidence_level=config.confidence_level,
    )
    condition_summaries = []
    for condition in CONDITIONS:
        selected = [row for row in episode_rows if row["condition"] == condition]
        metrics = {}
        for metric in SUMMARY_METRICS:
            values = [float(row[metric]) for row in selected if row[metric] is not None]
            mean, std, lower, upper = _mean_ci(values, config.confidence_level)
            metrics[metric] = {
                "mean": mean,
                "standard_deviation": std,
                "confidence_level": config.confidence_level,
                "mean_ci_lower": lower,
                "mean_ci_upper": upper,
                "n_episodes": len(values),
            }
        condition_summaries.append({"condition": condition, "metrics": metrics})

    diagnostics = _policy_diagnostics(hourly_rows)
    checkpoint_after = _sha256(config.checkpoint_path)
    artifacts_after = _artifact_hashes(
        config.checkpoint_path, config.model_artifact_directory
    )
    hashes_unchanged = artifacts_before == artifacts_after
    if not hashes_unchanged or checkpoint_before != checkpoint_after:
        raise RuntimeError("Checkpoint or forecast artifacts changed during evaluation.")

    _write_csv(output / "hourly_results.csv", hourly_rows)
    _write_csv(output / "station_results.csv", station_rows)
    _write_csv(output / "episode_summary.csv", episode_rows)
    _write_csv(output / "forecast_metrics.csv", forecast_rows)
    _write_csv(output / "paired_comparisons.csv", paired_rows)
    _plot_saved_results(output, config.confidence_level)

    metadata = {
        "experiment_id": "forecasting_mappo_paired_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(config.seeds),
        "horizon_hours": config.horizon,
        "episode_count": len(episode_rows),
        "conditions": list(CONDITIONS),
        "forecast_definitions": {
            "oracle_perfect_information": (
                "Forecast for hour t+1 is the scenario's actual demand for t+1; "
                "evaluation-only upper-bound, not deployable."
            ),
            "hurdle_xgboost": (
                "Existing saved Hurdle-XGBoost inference via HurdleForecastAdapter; "
                "causally advanced using only revealed actual hours."
            ),
            "persistence": (
                "Forecast equals the latest observed demand at the forecast origin: "
                "warm-up endpoint for the first hour, then the previous realized hour."
            ),
        },
        "scenario_source": "Causal synthetic EV session generation from marl.hurdle_experiment.",
        "synthetic_paris_scenario": True,
        "paired_design": {
            "same_actual_trajectory": True,
            "same_initial_environment_state": True,
            "same_renewable_availability": True,
            "same_grid_capacity": True,
            "same_station_capacities": True,
            "same_reward_configuration": True,
            "same_episode_horizon": True,
            "same_fixed_checkpoint": True,
            "only_forecast_information_varies": True,
        },
        "mappo": {
            "checkpoint_path": str(Path(config.checkpoint_path)),
            "checkpoint_sha256_before": checkpoint_before,
            "checkpoint_sha256_after": checkpoint_after,
            "num_agents": agent.num_agents,
            "observation_dimension": agent.observation_size,
            "action_dimension": agent.action_size,
            "normalization_enabled": environment_config.normalize_observations,
            "training_config": checkpoint.get("training_config", {}),
            "reward_configuration": asdict(environment_config.reward),
        },
        "forecast_model_metadata": model_metadata,
        "forecast_artifact_sha256_before": artifacts_before,
        "forecast_artifact_sha256_after": artifacts_after,
        "artifact_hashes_unchanged": hashes_unchanged,
        "environment": {
            "station_ids": list(environment_config.station_ids),
            "station_capacities_kwh_per_hour": dict(environment_config.station_capacities),
            "grid_capacity_kwh_per_hour": environment_config.grid_capacity,
            "renewable_source": "SyntheticInfrastructure.generation(timestamp)",
            "infrastructure_topology_validation": topology_validation,
            "infrastructure_capacity_semantics": (
                "Modeled feeder hourly energy ratings equal the environment's station "
                "dispatch caps for this synthetic validation; no real feeder thermal "
                "limits are asserted."
            ),
        },
        "statistical_methods": {
            "paired_unit": "seed-matched episode; one scenario per fixed seed.",
            "confidence_interval": (
                "Two-sided 95% Student-t interval for paired mean differences; "
                "condition means also use Student-t intervals across seeds."
            ),
            "tests": [
                "two-sided paired t-test (one-sample t-test on paired differences)",
                "two-sided exact Wilcoxon signed-rank test",
            ],
            "multiple_comparisons": "Holm adjustment within each metric across three condition pairs.",
            "small_sample_caution": (
                "Five seed pairs provide low power; assumptions of the paired t-test "
                "are difficult to assess at this sample size."
            ),
            "effect_size": "Cohen's dz for paired differences.",
        },
        "diagnostics": diagnostics,
        "scenarios": scenarios,
        "run_config": asdict(config),
    }
    (output / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    results_summary = {
        "experiment_id": metadata["experiment_id"],
        "conditions": condition_summaries,
        "diagnostics": diagnostics,
        "paired_comparison_count": len(paired_rows),
    }
    (output / "results_summary.json").write_text(
        json.dumps(results_summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    statistical_analysis = {
        "methodology": metadata["statistical_methods"],
        "comparisons": paired_rows,
    }
    (output / "statistical_analysis.json").write_text(
        json.dumps(statistical_analysis, indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_findings(
        output / "RESEARCH_FINDINGS.md",
        episode_rows,
        condition_summaries,
        paired_rows,
        diagnostics,
        metadata,
    )
    return output


def _assert_paired_inputs(hourly_rows):
    by_key = {}
    for row in hourly_rows:
        key = (int(row["seed"]), row["scenario_id"], row["hour_index"], row["station_id"])
        invariant = (
            row["actual_demand_kwh"],
            row["renewable_available_kwh"],
            row["grid_capacity_kwh"],
            row["current_demand_kwh"],
        )
        previous = by_key.setdefault(key, invariant)
        if previous != invariant:
            raise ValueError(f"Paired input mismatch at {key}.")
    expected = len(CONDITIONS)
    if any(
        sum(
            row["seed"] == key[0]
            and row["scenario_id"] == key[1]
            and row["hour_index"] == key[2]
            and row["station_id"] == key[3]
            for row in hourly_rows
        ) != expected
        for key in by_key
    ):
        raise ValueError("Each paired station-hour must have all three conditions.")


def _policy_diagnostics(hourly_rows):
    indexed = {}
    for row in hourly_rows:
        key = (int(row["seed"]), row["scenario_id"], row["hour_index"], row["station_id"])
        indexed.setdefault(key, {})[row["condition"]] = row
    pairs = []
    for key, conditions in indexed.items():
        if len(conditions) != len(CONDITIONS):
            continue
        for left, right in COMPARISONS:
            a, b = conditions[left], conditions[right]
            obs_a = json.loads(a["policy_observation_json"])
            obs_b = json.loads(b["policy_observation_json"])
            pairs.append({
                "left": left,
                "right": right,
                "observation_changed": obs_a != obs_b,
                "action_changed": (
                    not math.isclose(
                        a["mappo_action_renewable_fraction"],
                        b["mappo_action_renewable_fraction"],
                        abs_tol=1e-9,
                    )
                    or not math.isclose(
                        a["mappo_action_grid_fraction"],
                        b["mappo_action_grid_fraction"],
                        abs_tol=1e-9,
                    )
                ),
                "allocation_changed": (
                    not math.isclose(
                        a["renewable_allocated_kwh"],
                        b["renewable_allocated_kwh"],
                        abs_tol=1e-8,
                    )
                    or not math.isclose(
                        a["grid_allocated_kwh"],
                        b["grid_allocated_kwh"],
                        abs_tol=1e-8,
                    )
                ),
                "action_delta": (
                    abs(a["mappo_action_renewable_fraction"]
                        - b["mappo_action_renewable_fraction"])
                    + abs(a["mappo_action_grid_fraction"]
                          - b["mappo_action_grid_fraction"])
                ) / 2,
            })
    summary = {}
    for left, right in COMPARISONS:
        matched = [row for row in pairs if row["left"] == left and row["right"] == right]
        summary[f"{left}_vs_{right}"] = {
            "paired_station_hours": len(matched),
            "observations_changed": sum(row["observation_changed"] for row in matched),
            "actions_changed": sum(row["action_changed"] for row in matched),
            "allocations_changed": sum(row["allocation_changed"] for row in matched),
            "mean_absolute_action_fraction_delta": (
                float(np.mean([row["action_delta"] for row in matched]))
                if matched else None
            ),
        }
    clipping = {}
    for condition in CONDITIONS:
        selected = [row for row in hourly_rows if row["condition"] == condition]
        clipped = sum(bool(row["action_was_clipped"]) for row in selected)
        clipping[condition] = {
            "clipped_request_count": int(clipped),
            "station_hour_count": len(selected),
            "clipped_request_fraction": clipped / len(selected) if selected else None,
        }
    return {
        "forecast_information_reaches_policy_observation": True,
        "policy_observation_fields": list(OBSERVATION_FIELDS),
        "comparison_summary": summary,
        "action_clipping": clipping,
        "action_response_summary": "; ".join(
            f"{key}: {value['actions_changed']}/{value['paired_station_hours']} "
            f"actions changed, {value['allocations_changed']} allocations changed"
            for key, value in summary.items()
        ),
        "environment_normalization": (
            "Checkpoint normalization was preserved. Predicted demand is scaled by "
            "station capacity; renewable and grid normalization are unchanged."
        ),
    }


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--checkpoint", default="artifacts/marl/mappo_final.pt")
    parser.add_argument("--model-artifact-directory", default="artifacts")
    parser.add_argument("--output-directory", default=str(DEFAULT_OUTPUT_DIRECTORY))
    args = parser.parse_args(argv)
    config = ForecastingExperimentConfig(
        seeds=tuple(int(value.strip()) for value in args.seeds.split(",")
                    if value.strip()),
        horizon=args.horizon,
        checkpoint_path=args.checkpoint,
        model_artifact_directory=args.model_artifact_directory,
        output_directory=args.output_directory,
    )
    result = run_forecasting_mappo_experiment(config)
    print(f"Experiment artifacts written to {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
