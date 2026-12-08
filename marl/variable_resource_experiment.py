"""Fine-tune MAPPO under coherent resource variation and compare held-out policies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import GRID_CAPACITY_KWH, RENEWABLE_AVAILABILITY_KWH, MARLConfig
from .environment import OBSERVATION_FIELDS, EnergyManagementEnv
from .forecasts import PersistenceForecast
from .mappo import MAPPO, MAPPOConfig, observations_to_array, fractions_to_environment_action
from .train_mappo import (
    EpisodeScenario,
    TrainingRunConfig,
    VARIABLE_RESOURCE_PROFILE_CONFIG,
    _evaluate_action_runner,
    build_variable_resource_scenario,
    train,
)


ORIGINAL_CHECKPOINT = Path("artifacts/marl/mappo_final.pt")
STATION_REGISTRY = Path("artifacts/paris_geography/stations.json")
HELDOUT_CANDIDATE_TRACE = Path(
    "artifacts/marl/forecasting_mappo_post_renewable_normalization_seeds_32000_32004/hourly_results.csv"
)
REFERENCE_ACTOR_ORDER = (
    "Bercy",
    "Republique",
    "Montparnasse",
    "La Defense",
    "Batignolles",
    "Ivry",
)
LEGACY_FORECAST_ENTITY_ORDER = (
    "paris_bercy",
    "paris_republique",
    "paris_montparnasse",
    "paris_la_defense",
    "paris_batignolles",
    "paris_ivry",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def load_heldout_candidate_scenarios(
    path: Path,
    station_registry: Sequence[Mapping[str, Any]],
) -> list[tuple[int, EpisodeScenario, tuple[dict[str, float], ...]]]:
    """Reuse immutable candidate forecast traces with held-out resource profiles."""
    registry_by_index = sorted(station_registry, key=lambda station: station["agent_index"])
    if len(registry_by_index) != 6:
        raise ValueError("Held-out candidate evaluation requires exactly six stations.")
    if LEGACY_FORECAST_ENTITY_ORDER != tuple(
        station["legacy_forecast_entity_id"]
        for station in registry_by_index
    ):
        raise ValueError(
            "The real-site registry actor order does not match the saved candidate "
            "forecast trace order."
        )
    station_id_by_reference = {
        reference_id: station["id"]
        for reference_id, station in zip(
            REFERENCE_ACTOR_ORDER, registry_by_index
        )
    }

    grouped: dict[tuple[int, str], list[dict[str, str]]] = defaultdict(list)
    for row in _read_csv(path):
        if row.get("condition") != "synthetic_candidate":
            continue
        if row.get("forecast_target_contract_status") != (
            "verified_for_synthetic_simulation"
        ):
            raise ValueError("Held-out forecast rows lack the verified candidate target.")
        if row.get("forecast_model_name") != (
            "Synthetic-domain Hurdle-XGBoost"
        ):
            raise ValueError("Held-out forecast rows are not from the Stage 10 candidate.")
        grouped[(int(row["seed"]), row["scenario_id"])].append(row)

    scenarios: list[tuple[int, EpisodeScenario, tuple[dict[str, float], ...]]] = []
    for (seed, scenario_id), rows in sorted(grouped.items()):
        by_hour: dict[int, dict[str, dict[str, str]]] = defaultdict(dict)
        for row in rows:
            reference_id = row["station_id"]
            if reference_id not in station_id_by_reference:
                raise ValueError(
                    f"Unexpected station {reference_id!r} in candidate trace."
                )
            station_id = station_id_by_reference[reference_id]
            hour = int(row["hour_index"])
            if station_id in by_hour[hour]:
                raise ValueError(
                    f"Duplicate station-hour row in candidate trace: "
                    f"{scenario_id}/{hour}/{station_id}."
                )
            by_hour[hour][station_id] = row
        hours = sorted(by_hour)
        if len(hours) != 24 or any(
            set(by_hour[hour]) != set(station_id_by_reference.values())
            for hour in hours
        ):
            raise ValueError(
                f"Candidate scenario {scenario_id} must have 24 hours for six agents."
            )

        initial_demand = {
            station_id: float(
                by_hour[hours[0]][station_id]["current_demand_kwh"]
            )
            for station_id in station_id_by_reference.values()
        }
        forecasts = tuple(
            {
                station_id: float(by_hour[hour][station_id]["forecast_demand_kwh"])
                for station_id in station_id_by_reference.values()
            }
            for hour in hours
        )
        actuals = tuple(
            {
                station_id: float(by_hour[hour][station_id]["actual_demand_kwh"])
                for station_id in station_id_by_reference.values()
            }
            for hour in hours
        )
        renewable_profile: list[float] = []
        for hour in hours:
            values = {
                round(float(row["renewable_available_kwh"]), 8)
                for row in by_hour[hour].values()
            }
            if len(values) != 1:
                raise ValueError(
                    f"Candidate scenario {scenario_id} has inconsistent renewable "
                    f"availability across stations at hour {hour}."
                )
            renewable_profile.append(values.pop())

        resource_scenario = build_variable_resource_scenario(
            tuple(station_id_by_reference.values()),
            {station_id: 100.0 for station_id in station_id_by_reference.values()},
            len(hours),
            RENEWABLE_AVAILABILITY_KWH,
            GRID_CAPACITY_KWH,
            np.random.default_rng(seed + 915_241),
        )
        scenario = EpisodeScenario(
            initial_demand=initial_demand,
            actual_demand_steps=actuals,
            renewable_available=renewable_profile[0],
            grid_capacity=resource_scenario.grid_capacity_steps[0],
            renewable_available_steps=tuple(renewable_profile),
            grid_capacity_steps=resource_scenario.grid_capacity_steps,
            resource_profile_name=f"candidate_heldout_{scenario_id}",
        )
        scenarios.append((seed, scenario, forecasts))
    if len({seed for seed, _, _ in scenarios}) < 3:
        raise ValueError(
            "At least three distinct held-out evaluation seeds are required."
        )
    return scenarios


def _evaluate_agent(
    agent: MAPPO,
    environment_config: MARLConfig,
    scenario: EpisodeScenario,
    forecasts: Sequence[Mapping[str, float]],
    variant: str,
    training_seed: int,
    evaluation_seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env = EnergyManagementEnv(environment_config)
    actions: list[dict[str, Any]] = []
    step_number = 0

    def select_action(observations, _):
        nonlocal step_number
        local = observations_to_array(
            observations, env.station_ids, OBSERVATION_FIELDS
        )
        fractions = np.stack(
            [
                agent.act_local(index, local[index], deterministic=True)
                for index in range(agent.num_agents)
            ]
        )
        for index, station_id in enumerate(env.station_ids):
            observation = observations[station_id]
            actions.append(
                {
                    "training_seed": training_seed,
                    "evaluation_seed": evaluation_seed,
                    "policy": variant,
                    "hour_index": step_number,
                    "station_id": station_id,
                    "forecast_demand_kwh": observation["predicted_demand"],
                    "renewable_available_kwh": env.renewable_available,
                    "remaining_grid_capacity_kwh": env.remaining_grid_capacity,
                    "renewable_fraction": float(fractions[index, 0]),
                    "grid_fraction": float(fractions[index, 1]),
                    "renewable_request_kwh": float(
                        fractions[index, 0] * env.station_capacities[station_id]
                    ),
                    "grid_request_kwh": float(
                        fractions[index, 1] * env.station_capacities[station_id]
                    ),
                }
            )
        step_number += 1
        return fractions_to_environment_action(
            fractions, env.station_ids, env.station_capacities
        )

    metrics, _ = _evaluate_action_runner(
        env,
        scenario,
        select_action,
        forecast_source="model",
        forecast_provider=PersistenceForecast(),
        forecast_sequence=forecasts,
    )
    return {
        "training_seed": training_seed,
        "evaluation_seed": evaluation_seed,
        "scenario_id": scenario.resource_profile_name,
        "policy": variant,
        **metrics,
    }, actions


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No records to write to {path}.")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    metrics = (
        "total_reward",
        "served_energy_total",
        "unserved_energy_total",
        "demand_served_percentage",
        "renewable_utilization",
        "grid_energy_used",
        "peak_realized_grid_usage",
        "unused_energy_total",
        "projection_frequency_percent",
        "renewable_request_projection_percent",
        "grid_request_projection_percent",
        "mean_projection_magnitude_kwh_per_station_hour",
        "projection_as_percent_of_request",
        "constraint_violation_count",
    )
    result: dict[str, Any] = {}
    for policy in ("original", "variable_resource"):
        policy_rows = [row for row in rows if row["policy"] == policy]
        result[policy] = {"n_policy_evaluations": len(policy_rows)}
        for metric in metrics:
            values = [float(row[metric]) for row in policy_rows]
            result[policy][metric] = {
                "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
            }
    return result


def run_experiment(
    *,
    checkpoint_path: Path = ORIGINAL_CHECKPOINT,
    registry_path: Path = STATION_REGISTRY,
    heldout_trace_path: Path = HELDOUT_CANDIDATE_TRACE,
    output_root: Path = Path("artifacts/marl/experiments/variable_resources"),
    training_seeds: Sequence[int] = (4101, 4102, 4103),
    episodes: int = 100,
) -> dict[str, Any]:
    if len(set(training_seeds)) < 2:
        raise ValueError("At least two distinct training seeds are required.")
    if episodes <= 0:
        raise ValueError("The training episode count must be positive.")
    for required in (checkpoint_path, registry_path, heldout_trace_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required experiment input is missing: {required}")
    registry_payload = json.loads(registry_path.read_text(encoding="utf-8"))
    stations = registry_payload.get("stations")
    if not isinstance(stations, list):
        raise ValueError("The station registry must contain a stations list.")
    ordered_stations = sorted(stations, key=lambda station: station["agent_index"])
    station_ids = tuple(station["id"] for station in ordered_stations)
    capacities = {
        station["id"]: float(station["rated_kw"])
        for station in ordered_stations
    }
    env_config = MARLConfig(
        station_ids=station_ids,
        station_capacities=capacities,
        renewable_availability=RENEWABLE_AVAILABILITY_KWH,
        grid_capacity=GRID_CAPACITY_KWH,
        normalize_observations=True,
    )
    original_agent, original_checkpoint = MAPPO.load_checkpoint(
        checkpoint_path, device="cpu", num_agents=6
    )
    if original_checkpoint.get("observation_size") != len(OBSERVATION_FIELDS):
        raise ValueError("The original checkpoint observation size is incompatible.")
    if tuple(
        original_checkpoint["training_config"].get("observation_fields", ())
    ) != OBSERVATION_FIELDS:
        raise ValueError("The original checkpoint observation semantics changed.")
    if original_checkpoint.get("action_size") != 2:
        raise ValueError("The original checkpoint action semantics changed.")

    heldout = load_heldout_candidate_scenarios(
        heldout_trace_path, ordered_stations
    )
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    registry_hash = hashlib.sha256(registry_path.read_bytes()).hexdigest()
    output_root.mkdir(parents=True, exist_ok=True)
    original_metrics: list[dict[str, Any]] = []
    tuned_metrics: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    training_checkpoints: dict[str, str] = {}
    for evaluation_seed, scenario, forecasts in heldout:
        old_row, old_actions = _evaluate_agent(
            original_agent,
            env_config,
            scenario,
            forecasts,
            "original",
            0,
            evaluation_seed,
        )
        original_metrics.append(old_row)
        action_rows.extend(old_actions)

    for training_seed in training_seeds:
        seed_output = output_root / f"seed_{training_seed}"
        if seed_output.exists() and any(seed_output.iterdir()):
            raise FileExistsError(
                f"Experiment output already exists; refusing to overwrite: "
                f"{seed_output}"
            )
        mappo_config = MAPPOConfig(**original_checkpoint["mappo_config"])
        run_config = TrainingRunConfig(
            seed=training_seed,
            total_episodes=episodes,
            steps_per_episode=mappo_config.rollout_length,
            evaluation_interval=max(1, episodes // 10),
            evaluation_episodes=2,
            output_directory=str(seed_output),
        )
        _, training_config = train(
            env_config,
            mappo_config,
            run_config,
            PersistenceForecast(),
            output_directory=seed_output,
            scenario_factory=lambda ids, caps, horizon, rng: (
                build_variable_resource_scenario(
                    ids,
                    caps,
                    horizon,
                    RENEWABLE_AVAILABILITY_KWH,
                    GRID_CAPACITY_KWH,
                    rng,
                )
            ),
            initial_checkpoint_path=checkpoint_path,
            experiment_metadata={
                "resource_profile_config": VARIABLE_RESOURCE_PROFILE_CONFIG,
                "station_registry_snapshot_date": registry_payload["metadata"][
                    "snapshot_date"
                ],
                "station_registry_sha256": registry_hash,
                "agent_to_station_mapping": [
                    {
                        "agent_index": station["agent_index"],
                        "station_id": station["id"],
                        "source_station_id": station["source_station_id"],
                        "forecast_entity_id": station[
                            "legacy_forecast_entity_id"
                        ],
                    }
                    for station in ordered_stations
                ],
            },
        )
        tuned_agent, _ = MAPPO.load_checkpoint(
            seed_output / "mappo_final.pt", device="cpu", num_agents=6
        )
        training_checkpoints[str(training_seed)] = hashlib.sha256(
            (seed_output / "mappo_final.pt").read_bytes()
        ).hexdigest()
        if training_config.get("initial_checkpoint_sha256") != checkpoint_hash:
            raise ValueError("Fine-tuning did not record the original checkpoint hash.")
        for evaluation_seed, scenario, forecasts in heldout:
            new_row, new_actions = _evaluate_agent(
                tuned_agent,
                env_config,
                scenario,
                forecasts,
                "variable_resource",
                training_seed,
                evaluation_seed,
            )
            tuned_metrics.append(new_row)
            action_rows.extend(new_actions)

    result_rows = original_metrics + tuned_metrics
    output_root.mkdir(parents=True, exist_ok=True)
    _write_rows(output_root / "policy_evaluation_by_seed.csv", result_rows)
    _write_rows(output_root / "policy_actions_by_station_hour.csv", action_rows)
    action_bins: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in action_rows:
        renewable = float(row["renewable_available_kwh"])
        grid = float(row["remaining_grid_capacity_kwh"])
        renewable_bin = (
            "low" if renewable < 20.0 else "medium" if renewable < 30.0 else "high"
        )
        grid_bin = (
            "low" if grid < 175.0 else "medium" if grid < 262.5 else "high"
        )
        action_bins[(row["policy"], f"renewable_{renewable_bin}")].append(row)
        action_bins[(row["policy"], f"grid_{grid_bin}")].append(row)
    response_rows = []
    for (policy, resource_bin), selected in sorted(action_bins.items()):
        response_rows.append(
            {
                "policy": policy,
                "resource_bin": resource_bin,
                "station_hours": len(selected),
                "mean_renewable_fraction": statistics.mean(
                    float(row["renewable_fraction"]) for row in selected
                ),
                "mean_grid_fraction": statistics.mean(
                    float(row["grid_fraction"]) for row in selected
                ),
                "mean_renewable_request_kwh": statistics.mean(
                    float(row["renewable_request_kwh"]) for row in selected
                ),
                "mean_grid_request_kwh": statistics.mean(
                    float(row["grid_request_kwh"]) for row in selected
                ),
            }
        )
    _write_rows(output_root / "action_response_by_resource_bin.csv", response_rows)

    original_by_seed = {
        row["evaluation_seed"]: row for row in original_metrics
    }
    paired_metrics: dict[str, Any] = {}
    for metric in (
        "total_reward",
        "served_energy_total",
        "unserved_energy_total",
        "demand_served_percentage",
        "renewable_utilization",
        "grid_energy_used",
        "peak_realized_grid_usage",
        "unused_energy_total",
        "projection_frequency_percent",
        "mean_projection_magnitude_kwh_per_station_hour",
    ):
        differences = [
            float(new[metric])
            - float(original_by_seed[new["evaluation_seed"]][metric])
            for new in tuned_metrics
        ]
        paired_metrics[metric] = {
            "mean": statistics.mean(differences),
            "sample_sd": (
                statistics.stdev(differences) if len(differences) > 1 else 0.0
            ),
            "min": min(differences),
            "max": max(differences),
            "n": len(differences),
        }

    summary = {
        "original_checkpoint": str(checkpoint_path),
        "original_checkpoint_sha256": checkpoint_hash,
        "station_registry": str(registry_path),
        "station_registry_sha256": registry_hash,
        "station_registry_snapshot_date": registry_payload["metadata"]["snapshot_date"],
        "forecast_source": "Stage 10 synthetic-domain Hurdle-XGBoost candidate",
        "heldout_forecast_trace": str(heldout_trace_path),
        "training_seeds": list(training_seeds),
        "evaluation_seeds": sorted({seed for seed, _, _ in heldout}),
        "episodes_per_training_seed": episodes,
        "environment_config": {
            "station_ids": list(station_ids),
            "station_capacities_kw": capacities,
            "renewable_reference_kwh": RENEWABLE_AVAILABILITY_KWH,
            "grid_reference_kwh": GRID_CAPACITY_KWH,
            "reward_coefficients": original_checkpoint["training_config"].get(
                "reward_coefficients", "original MARLConfig defaults"
            ),
        },
        "resource_profile_config": VARIABLE_RESOURCE_PROFILE_CONFIG,
        "new_checkpoint_sha256_by_training_seed": training_checkpoints,
        "results": _summary(result_rows),
        "paired_variable_resource_minus_original": paired_metrics,
        "statistical_note": (
            "Descriptive means, sample standard deviations, and ranges only; "
            "three training seeds and five held-out scenario seeds are not used "
            "to claim statistical significance."
        ),
    }
    (output_root / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != checkpoint_hash:
        raise RuntimeError("The protected original checkpoint changed during training.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ORIGINAL_CHECKPOINT)
    parser.add_argument("--station-registry", type=Path, default=STATION_REGISTRY)
    parser.add_argument("--heldout-trace", type=Path, default=HELDOUT_CANDIDATE_TRACE)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/marl/experiments/variable_resources"),
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[4101, 4102, 4103])
    args = parser.parse_args()
    result = run_experiment(
        checkpoint_path=args.checkpoint,
        registry_path=args.station_registry,
        heldout_trace_path=args.heldout_trace,
        output_root=args.output_root,
        training_seeds=args.training_seeds,
        episodes=args.episodes,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
