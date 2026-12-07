"""Inference-only paired 2x2 evaluation of demand forecasts and allocation policies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from sim.features_rt import KEEP_HOURS

from .baseline import proportional_allocation
from .config import DEMO_STATIONS, GRID_CAPACITY_KWH, MARLConfig, RENEWABLE_AVAILABILITY_KWH
from .environment import OBSERVATION_FIELDS, EnergyManagementEnv
from .forecasts import PersistenceForecast
from .hurdle_experiment import (
    HurdleEpisodeScenario,
    HurdleForecastAdapter,
    generate_synthetic_scenarios,
)
from .mappo import (
    MAPPO,
    fractions_to_environment_action,
    observations_to_array,
    seed_everything,
)

LOGGER = logging.getLogger("marl.factorial_experiment")
FORECAST_METHODS = ("persistence", "hurdle_xgboost")
ALLOCATION_POLICIES = ("proportional", "mappo")
CONFIGURATIONS = (
    "persistence_proportional",
    "persistence_mappo",
    "hurdle_xgboost_proportional",
    "hurdle_xgboost_mappo",
)
EPISODE_METRICS = (
    "forecast_mae_kwh",
    "forecast_rmse_kwh",
    "forecast_wape",
    "forecast_bias_kwh",
    "actual_demand_kwh",
    "served_energy_kwh",
    "served_energy_percentage",
    "unserved_energy_kwh",
    "renewable_used_kwh",
    "renewable_utilization",
    "grid_energy_consumed_kwh",
    "peak_grid_load_kwh",
    "unused_energy_kwh",
    "episode_reward",
)


@dataclass(frozen=True)
class FactorialRunConfig:
    seeds: tuple[int, ...] = (42, 43, 44)
    scenarios_per_seed: int = 20
    horizon: int = 48
    checkpoint_path: str = "artifacts/marl/mappo_final.pt"
    model_artifact_directory: str = "artifacts"
    output_directory: str = "artifacts/marl/factorial_2x2"
    bootstrap_resamples: int = 2000
    confidence_level: float = 0.95

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must contain at least one unique integer.")
        if self.scenarios_per_seed <= 0 or self.horizon <= 0:
            raise ValueError("scenarios_per_seed and horizon must be positive.")
        if self.bootstrap_resamples <= 0:
            raise ValueError("bootstrap_resamples must be positive.")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be between zero and one.")


def _environment_config() -> MARLConfig:
    return MARLConfig(
        station_ids=tuple(DEMO_STATIONS),
        station_capacities={
            station_id: details["capacity"]
            for station_id, details in DEMO_STATIONS.items()
        },
        renewable_availability=RENEWABLE_AVAILABILITY_KWH,
        grid_capacity=GRID_CAPACITY_KWH,
        normalize_observations=True,
    )


def _load_checkpoint(path: str | Path, environment_config: MARLConfig):
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"MAPPO checkpoint does not exist: {checkpoint_path}")
    agent, checkpoint = MAPPO.load_checkpoint(
        checkpoint_path,
        device="cpu",
        num_agents=len(environment_config.station_ids),
    )
    if (
        agent.observation_size != len(OBSERVATION_FIELDS)
        or agent.action_size != 2
    ):
        raise ValueError(
            "MAPPO checkpoint dimensions do not match the six-field observation "
            "and two-resource action used by this experiment."
        )
    training = checkpoint.get("training_config", {})
    checkpoint_stations = training.get("station_ids")
    if checkpoint_stations is not None and tuple(checkpoint_stations) != (
        environment_config.station_ids
    ):
        raise ValueError(
            "MAPPO checkpoint station ordering does not match the experiment."
        )
    normalization = checkpoint.get("normalization_config", {})
    if "enabled" in normalization:
        normalized = bool(normalization["enabled"])
    elif "environment_normalization_enabled" in training:
        normalized = bool(training["environment_normalization_enabled"])
    else:
        normalized = bool(training.get("normalization", {}).get("enabled", True))
    if normalized != environment_config.normalize_observations:
        raise ValueError(
            "MAPPO checkpoint observation normalization is incompatible with "
            "the experiment environment."
        )
    return agent, checkpoint


def _validate_warmup(adapter: HurdleForecastAdapter) -> None:
    expected_count = KEEP_HOURS
    expected_hours = pd.date_range(
        end=pd.Timestamp(adapter.current_hour),
        periods=expected_count,
        freq="h",
    )
    for entity_id in adapter.station_to_entity.values():
        history = list(adapter.buffer.hourly[entity_id])
        if len(history) != expected_count:
            raise ValueError(
                f"Station entity {entity_id!r} has {len(history)} warm-up hours; "
                f"exactly {expected_count} are required."
            )
        observed_hours = pd.DatetimeIndex([hour for hour, _ in history])
        if not observed_hours.equals(expected_hours):
            raise ValueError(
                f"Warm-up for {entity_id!r} must contain {expected_count} "
                "consecutive hourly observations."
            )


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _adapter_factory(model_artifact_directory: str | Path):
    return lambda: HurdleForecastAdapter(
        tuple(DEMO_STATIONS),
        artifact_directory=model_artifact_directory,
    )


def _adapter_metadata(adapter) -> dict[str, Any]:
    if hasattr(adapter, "public_metadata"):
        return adapter.public_metadata()
    return {
        "model_name": "unknown",
        "training_data_source": "unknown",
        "operating_mode": "unknown",
        "target_contract_status": "unknown",
        "domain_shift_warning": "Adapter metadata is unavailable.",
        "station_identity": {},
    }


def _select_action(
    policy: str,
    env: EnergyManagementEnv,
    agent: MAPPO,
    observations: Mapping[str, Mapping[str, float]],
    forecast: Mapping[str, float],
) -> dict[str, dict[str, float]]:
    if policy == "proportional":
        return proportional_allocation(
            forecast,
            station_capacities=env.station_capacities,
            renewable_available=env.renewable_available,
            grid_capacity=env.grid_capacity,
            current_grid_load=env.current_grid_load,
        )
    local = observations_to_array(
        observations, env.station_ids, OBSERVATION_FIELDS
    )
    fractions = np.stack([
        agent.act_local(index, local[index], deterministic=True)
        for index in range(agent.num_agents)
    ])
    return fractions_to_environment_action(
        fractions, env.station_ids, env.station_capacities
    )


def _rollout(
    environment_config: MARLConfig,
    agent: MAPPO,
    scenario: HurdleEpisodeScenario,
    *,
    forecast_method: str,
    allocation_policy: str,
    adapter_factory,
    replay_forecasts: Sequence[Mapping[str, float]] | None = None,
    seed: int,
    scenario_id: str,
) -> tuple[list[dict[str, Any]], tuple[Mapping[str, float], ...]]:
    env = EnergyManagementEnv(environment_config)
    adapter = adapter_factory() if forecast_method == "hurdle_xgboost" else None
    hurdle_metadata = _adapter_metadata(adapter) if adapter is not None else {}
    if adapter is not None:
        initial = adapter.reset()
        if dict(initial) != dict(scenario.initial_demand):
            raise ValueError(
                "Scenario initial demand must match the model warm-up endpoint."
            )
    elif set(scenario.initial_demand) != set(environment_config.station_ids):
        raise ValueError("Scenario station IDs do not match the environment.")

    if replay_forecasts is not None and len(replay_forecasts) != scenario.horizon:
        raise ValueError("Cached forecast path length must equal scenario horizon.")
    if len(scenario.session_starts_steps) != scenario.horizon:
        raise ValueError("Session-start path length must equal scenario horizon.")

    forecasts: list[Mapping[str, float]] = []
    records: list[dict[str, Any]] = []
    observations = None
    source_name = "persistence" if forecast_method == "persistence" else "model"
    persistence = PersistenceForecast()

    for step_index in range(scenario.horizon):
        if replay_forecasts is None:
            current = (
                adapter.current_demand
                if adapter is not None
                else (scenario.initial_demand if step_index == 0 else env.current_demand)
            )
            forecast = dict(
                adapter.forecast(current)
                if adapter is not None
                else persistence.forecast(current)
            )
        else:
            forecast = dict(replay_forecasts[step_index])
        forecasts.append(forecast)

        if step_index == 0:
            observations, _ = env.reset(
                scenario.initial_demand,
                forecast,
                renewable_available=scenario.renewable_available,
                grid_capacity=scenario.grid_capacity,
                current_grid_load=scenario.current_grid_load,
                forecast_source=source_name,
            )
        else:
            observations = env.observe(forecast, forecast_source=source_name)

        action = _select_action(
            allocation_policy, env, agent, observations, forecast
        )
        rewards, _, info = env.step(
            action,
            forecast,
            lambda index=step_index: scenario.actual_demand_steps[index],
            forecast_source=source_name,
        )

        hour = scenario.start_hour + pd.Timedelta(hours=step_index + 1)
        actuals = info["actual_demand_next"]
        for station_id in env.station_ids:
            allocation = info["allocations"][station_id]
            actual = actuals[station_id]
            served = info["actual_energy_served_by_station"][station_id]
            renewable_used = min(allocation["renewable"], actual)
            grid_used = min(
                allocation["grid"],
                max(actual - allocation["renewable"], 0.0),
            )
            prediction = forecast[station_id]
            identity = hurdle_metadata.get("station_identity", {}).get(
                station_id, {}
            )
            station_model_metadata = (
                _adapter_metadata(adapter) if adapter is not None else {}
            )
            records.append({
                "seed": seed,
                "scenario_id": scenario_id,
                "forecast_method": forecast_method,
                "allocation_policy": allocation_policy,
                "station_id": station_id,
                "forecast_model_name": (
                    station_model_metadata.get("model_name")
                    if adapter is not None else "Persistence"
                ),
                "training_data_source": (
                    station_model_metadata.get("training_data_source")
                    if adapter is not None else "not_applicable"
                ),
                "operating_mode": (
                    station_model_metadata.get("operating_mode")
                    if adapter is not None else "baseline"
                ),
                "target_contract_status": (
                    station_model_metadata.get("target_contract_status")
                    if adapter is not None else "not_applicable"
                ),
                "domain_shift_warning": (
                    station_model_metadata.get("domain_shift_warning")
                    if adapter is not None else None
                ),
                "forecast_timestamp": hour.isoformat(),
                "forecast_entity_id": identity.get("entity_id"),
                "entity_statistics_source": identity.get(
                    "entity_statistics", {}
                ).get("source"),
                "step": step_index + 1,
                "hour": hour.isoformat(),
                "forecast_demand_kwh": prediction,
                "actual_demand_kwh": actual,
                "forecast_error_kwh": prediction - actual,
                "absolute_forecast_error_kwh": abs(prediction - actual),
                "squared_forecast_error_kwh": (prediction - actual) ** 2,
                "renewable_available_kwh": info["renewable_available"],
                "grid_capacity_kwh": info["total_grid_capacity"],
                "action_renewable_request_kwh": action[station_id]["renewable"],
                "action_grid_request_kwh": action[station_id]["grid"],
                "renewable_allocated_kwh": allocation["renewable"],
                "grid_allocated_kwh": allocation["grid"],
                "renewable_used_kwh": renewable_used,
                "grid_used_kwh": grid_used,
                "grid_energy_allocated_kwh": allocation["grid"],
                "served_energy_kwh": served,
                "unserved_energy_kwh": info["actual_unserved_by_station"][station_id],
                "unused_energy_kwh": info["unused_or_curtailed_by_station"][station_id],
                "reward": rewards[station_id],
                "global_reward": info["global_reward"],
                "peak_grid_load_kwh": info["grid_used"],
            })

        if adapter is not None:
            adapter.advance(
                actuals,
                scenario.session_starts_steps[step_index],
                hour=hour,
            )

    return records, tuple(forecasts)


def _metric_values(records: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    if not records:
        raise ValueError("Cannot calculate metrics from an empty rollout.")
    errors = np.asarray([row["forecast_error_kwh"] for row in records], dtype=float)
    actual = np.asarray([row["actual_demand_kwh"] for row in records], dtype=float)
    total_actual = float(actual.sum())
    renewable_available_by_hour: dict[str, float] = {}
    grid_load_by_hour: dict[str, float] = {}
    for index, row in enumerate(records):
        hour = str(row.get("hour", index))
        renewable_available_by_hour[hour] = float(row["renewable_available_kwh"])
        grid_load_by_hour[hour] = (
            grid_load_by_hour.get(hour, 0.0) + float(row["grid_used_kwh"])
        )
    renewable_available = sum(renewable_available_by_hour.values())
    renewable_used = sum(row["renewable_used_kwh"] for row in records)
    served = sum(row["served_energy_kwh"] for row in records)
    return {
        "forecast_mae_kwh": float(np.abs(errors).mean()),
        "forecast_rmse_kwh": float(np.sqrt(np.square(errors).mean())),
        "forecast_wape": (
            float(100.0 * np.abs(errors).sum() / total_actual)
            if total_actual > 0 else None
        ),
        "forecast_bias_kwh": float(errors.mean()),
        "actual_demand_kwh": total_actual,
        "served_energy_kwh": float(served),
        "served_energy_percentage": (
            float(100.0 * served / total_actual)
            if total_actual > 0 else None
        ),
        "unserved_energy_kwh": float(sum(row["unserved_energy_kwh"] for row in records)),
        "renewable_used_kwh": float(renewable_used),
        "renewable_utilization": (
            float(renewable_used / renewable_available)
            if renewable_available > 0 else None
        ),
        "grid_energy_consumed_kwh": float(sum(row["grid_used_kwh"] for row in records)),
        "peak_grid_load_kwh": float(max(grid_load_by_hour.values())),
        "unused_energy_kwh": float(sum(row["unused_energy_kwh"] for row in records)),
        "episode_reward": float(sum(row["reward"] for row in records)),
    }


def _group_metrics(
    hourly_records: Sequence[Mapping[str, Any]],
    *,
    station_id: str | None = None,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in hourly_records:
        if station_id is not None and row["station_id"] != station_id:
            continue
        key = (
            row["seed"],
            row["scenario_id"],
            row["forecast_method"],
            row["allocation_policy"],
        )
        if station_id is not None:
            key += (row["station_id"],)
        grouped.setdefault(key, []).append(row)
    result = []
    for key, records in grouped.items():
        item = dict(zip(
            ("seed", "scenario_id", "forecast_method", "allocation_policy"),
            key[:4],
        ))
        if station_id is not None:
            item["station_id"] = key[4]
        metrics = _metric_values(records)
        if station_id is not None:
            metrics["renewable_utilization"] = None
        item.update(metrics)
        result.append(item)
    return result


def _configuration_name(row: Mapping[str, Any]) -> str:
    return f"{row['forecast_method']}_{row['allocation_policy']}"


def _summary_rows(
    scenario_metrics: Sequence[Mapping[str, Any]],
    *,
    bootstrap_resamples: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    summaries = []
    tail = (1.0 - confidence_level) / 2.0
    for configuration in CONFIGURATIONS:
        rows = [row for row in scenario_metrics if _configuration_name(row) == configuration]
        for metric in EPISODE_METRICS:
            values = np.asarray(
                [row[metric] for row in rows if row[metric] is not None],
                dtype=float,
            )
            if not len(values):
                mean = std = median = lower = upper = None
            else:
                mean = float(values.mean())
                std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                median = float(np.median(values))
                rng = np.random.default_rng(1_000_003 + CONFIGURATIONS.index(configuration))
                samples = rng.choice(values, size=(bootstrap_resamples, len(values)), replace=True)
                bootstrap_means = samples.mean(axis=1)
                lower, upper = (
                    float(np.quantile(bootstrap_means, tail)),
                    float(np.quantile(bootstrap_means, 1.0 - tail)),
                )
            summaries.append({
                "configuration": configuration,
                "metric": metric,
                "scenario_count": len(values),
                "mean": mean,
                "standard_deviation": std,
                "median": median,
                "confidence_level": confidence_level,
                "mean_ci_lower": lower,
                "mean_ci_upper": upper,
            })
    return summaries


def _paired_comparison_rows(
    scenario_metrics: Sequence[Mapping[str, Any]],
    *,
    bootstrap_resamples: int,
    confidence_level: float,
) -> list[dict[str, Any]]:
    by_configuration: dict[str, dict[tuple[int, str], Mapping[str, Any]]] = {}
    for row in scenario_metrics:
        by_configuration.setdefault(_configuration_name(row), {})[
            (int(row["seed"]), str(row["scenario_id"]))
        ] = row
    result = []
    tail = (1.0 - confidence_level) / 2.0
    for left, right in itertools.combinations(CONFIGURATIONS, 2):
        shared = sorted(
            set(by_configuration.get(left, {}))
            & set(by_configuration.get(right, {}))
        )
        for metric in EPISODE_METRICS:
            differences = np.asarray([
                by_configuration[left][key][metric]
                - by_configuration[right][key][metric]
                for key in shared
                if by_configuration[left][key][metric] is not None
                and by_configuration[right][key][metric] is not None
            ], dtype=float)
            if not len(differences):
                mean = std = median = lower = upper = None
            else:
                mean = float(differences.mean())
                std = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
                median = float(np.median(differences))
                pair_seed = sum(map(ord, left + right + metric))
                rng = np.random.default_rng(pair_seed)
                samples = rng.choice(
                    differences,
                    size=(bootstrap_resamples, len(differences)),
                    replace=True,
                )
                bootstrap_means = samples.mean(axis=1)
                lower, upper = (
                    float(np.quantile(bootstrap_means, tail)),
                    float(np.quantile(bootstrap_means, 1.0 - tail)),
                )
            result.append({
                "configuration_left": left,
                "configuration_right": right,
                "metric": metric,
                "paired_scenario_count": len(differences),
                "mean_difference_left_minus_right": mean,
                "standard_deviation": std,
                "median_difference": median,
                "confidence_level": confidence_level,
                "difference_ci_lower": lower,
                "difference_ci_upper": upper,
            })
    return result


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fieldnames = list(records[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def run_factorial_experiment(config: FactorialRunConfig) -> Path:
    """Run all four paired cells without fitting or modifying any model."""
    environment_config = _environment_config()
    agent, checkpoint = _load_checkpoint(config.checkpoint_path, environment_config)
    factory = _adapter_factory(config.model_artifact_directory)
    probe_adapter = factory()
    _validate_warmup(probe_adapter)

    model_artifacts = probe_adapter.artifact_directory
    required_model_files = (
        "clf.ubj",
        "reg.ubj",
        "columns.json",
        "meta.json",
        "entity_stats.csv",
    )
    identifiers = {
        "checkpoint_path": str(Path(config.checkpoint_path)),
        "checkpoint_sha256": _sha256(config.checkpoint_path),
        "model_artifacts": {
            filename: _sha256(model_artifacts / filename)
            for filename in required_model_files
        },
        "training_forecast_source": checkpoint.get("training_config", {}).get(
            "forecast_source"
        ),
        "forecast_model_metadata": _adapter_metadata(probe_adapter),
        "synthetic_warmup": getattr(probe_adapter, "warmup_metadata", None),
    }

    output_directory = Path(config.output_directory)
    if output_directory.exists():
        raise FileExistsError(
            f"Experiment output directory already exists: {output_directory}"
        )
    hourly_records: list[dict[str, Any]] = []
    warmup_endpoints: dict[int, str] = {}
    scenario_starts: dict[int, str] = {}
    scenario_ends: dict[int, str] = {}
    for seed in config.seeds:
        seed_everything(seed)
        generator_adapter = factory()
        _validate_warmup(generator_adapter)
        scenarios = generate_synthetic_scenarios(
            generator_adapter,
            config.scenarios_per_seed,
            config.horizon,
            np.random.default_rng(seed),
            renewable_available=environment_config.renewable_availability,
            grid_capacity=environment_config.grid_capacity,
        )
        if not scenarios:
            raise ValueError(f"Scenario generator returned no scenarios for seed {seed}.")
        for scenario_index, scenario in enumerate(scenarios):
            scenario_id = f"seed-{seed}-scenario-{scenario_index:04d}"
            warmup_endpoints[seed] = scenario.start_hour.isoformat()
            scenario_starts[seed] = (
                scenario.start_hour + pd.Timedelta(hours=1)
            ).isoformat()
            scenario_ends[seed] = (
                scenario.start_hour + pd.Timedelta(hours=scenario.horizon)
            ).isoformat()
            for forecast_method in FORECAST_METHODS:
                cached_forecasts = None
                for allocation_policy in ALLOCATION_POLICIES:
                    records, forecasts = _rollout(
                        environment_config,
                        agent,
                        scenario,
                        forecast_method=forecast_method,
                        allocation_policy=allocation_policy,
                        adapter_factory=factory,
                        replay_forecasts=cached_forecasts,
                        seed=seed,
                        scenario_id=scenario_id,
                    )
                    hourly_records.extend(records)
                    if cached_forecasts is None:
                        cached_forecasts = forecasts

    scenario_metrics = _group_metrics(hourly_records)
    station_metrics = [
        row
        for station_id in environment_config.station_ids
        for row in _group_metrics(hourly_records, station_id=station_id)
    ]
    summaries = _summary_rows(
        scenario_metrics,
        bootstrap_resamples=config.bootstrap_resamples,
        confidence_level=config.confidence_level,
    )
    paired = _paired_comparison_rows(
        scenario_metrics,
        bootstrap_resamples=config.bootstrap_resamples,
        confidence_level=config.confidence_level,
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    _write_csv(output_directory / "hourly_station_metrics.csv", hourly_records)
    _write_csv(output_directory / "station_metrics.csv", station_metrics)
    _write_csv(output_directory / "scenario_metrics.csv", scenario_metrics)
    _write_csv(output_directory / "summary.csv", summaries)
    _write_csv(output_directory / "paired_comparisons.csv", paired)

    metadata = {
        "experiment": "paired 2x2 EV demand forecasting and energy allocation",
        "configurations": list(CONFIGURATIONS),
        "seeds": list(config.seeds),
        "scenarios_per_seed": config.scenarios_per_seed,
        "horizon_hours": config.horizon,
        "warmup_duration_hours": KEEP_HOURS,
        "warmup_endpoint_by_seed_utc": warmup_endpoints,
        "evaluation_start_by_seed_utc": scenario_starts,
        "evaluation_end_inclusive_by_seed_utc": scenario_ends,
        "number_of_evaluated_hours_per_scenario": config.horizon,
        "station_ids": list(environment_config.station_ids),
        "station_capacities_kwh": dict(environment_config.station_capacities),
        "renewable_availability_kwh_per_hour": environment_config.renewable_availability,
        "grid_capacity_kwh_per_hour": environment_config.grid_capacity,
        "scenario_source": "synthetic sim.synth session arrivals and charging demand",
        "hurdle_operating_mode": getattr(probe_adapter, "operating_mode", "unknown"),
        "hurdle_target_contract_status": _adapter_metadata(probe_adapter).get(
            "target_contract_status", "unknown"
        ),
        "hurdle_domain_shift_warning": _adapter_metadata(probe_adapter).get(
            "domain_shift_warning"
        ),
        "synthetic_warmup": getattr(probe_adapter, "warmup_metadata", None),
        "real_world_validation": False,
        "checkpoint_and_model_identifiers": identifiers,
        "inference_only": True,
        "learning_diagnostics": (
            "The MAPPO checkpoint is fixed. Episode rewards are evaluation outcomes; "
            "training reward convergence and actor/critic losses are unavailable "
            "because no training is performed and the checkpoint has no loss history."
        ),
        "confidence_intervals": (
            "Percentile bootstrap intervals over scenario means and paired scenario "
            "differences; no hypothesis test or significance claim is made."
        ),
        "wape_and_served_percentage_when_total_actual_is_zero": None,
        "run_config": asdict(config),
    }
    (output_directory / "experiment_config.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    learning = {
        "episode_reward": "Reported per evaluated scenario in scenario_metrics.csv.",
        "reward_convergence": None,
        "actor_loss": None,
        "critic_loss": None,
        "reason": (
            "Inference-only evaluation reuses a fixed checkpoint; it does not train "
            "MAPPO or infer convergence/losses from evaluation outcomes."
        ),
    }
    (output_directory / "learning_diagnostics.json").write_text(
        json.dumps(learning, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    LOGGER.info(
        "Completed %d paired scenarios across %d configurations; outputs: %s",
        len(scenario_metrics) // len(CONFIGURATIONS),
        len(CONFIGURATIONS),
        output_directory,
    )
    return output_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/marl/mappo_final.pt")
    parser.add_argument("--model-artifact-directory", default="artifacts")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--output-directory", default="artifacts/marl/factorial_2x2")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_factorial_experiment(FactorialRunConfig(
        seeds=tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip()),
        scenarios_per_seed=args.scenarios,
        horizon=args.horizon,
        checkpoint_path=args.checkpoint,
        model_artifact_directory=args.model_artifact_directory,
        output_directory=args.output_directory,
        bootstrap_resamples=args.bootstrap_resamples,
        confidence_level=args.confidence_level,
    ))


if __name__ == "__main__":
    main()
