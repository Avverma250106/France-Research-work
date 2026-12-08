"""Train and evaluate MAPPO against the station-level energy environment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .baseline import proportional_allocation
from .config import (
    DEMO_STATIONS,
    GRID_CAPACITY_KWH,
    RENEWABLE_AVAILABILITY_KWH,
    MARLConfig,
    RewardConfig,
)
from .environment import OBSERVATION_FIELDS, EnergyManagementEnv
from .forecasts import ForecastSource, PersistenceForecast
from .mappo import (
    MAPPO,
    MAPPOConfig,
    RolloutBuffer,
    fractions_to_environment_action,
    observations_to_array,
    seed_everything,
)

LOGGER = logging.getLogger("marl.train_mappo")


@dataclass(frozen=True)
class TrainingRunConfig:
    seed: int = 42
    total_episodes: int = 200
    steps_per_episode: int = 128
    evaluation_interval: int = 10
    evaluation_episodes: int = 5
    output_directory: str = "artifacts/marl"

    def __post_init__(self):
        if self.total_episodes <= 0 or self.steps_per_episode <= 0:
            raise ValueError("Training episodes and steps per episode must be positive.")
        if self.evaluation_interval <= 0 or self.evaluation_episodes <= 0:
            raise ValueError("Evaluation interval and episode count must be positive.")


@dataclass(frozen=True)
class EpisodeScenario:
    """A fixed evaluation/training path; future demand is only read by a callback."""

    initial_demand: Mapping[str, float]
    actual_demand_steps: tuple[Mapping[str, float], ...]
    renewable_available: float
    current_grid_load: float = 0.0
    grid_capacity: float | None = None
    renewable_available_steps: tuple[float, ...] | None = None
    grid_capacity_steps: tuple[float, ...] | None = None
    resource_profile_name: str = "fixed"

    @property
    def horizon(self) -> int:
        return len(self.actual_demand_steps)

    def __post_init__(self):
        if not self.actual_demand_steps:
            raise ValueError("An episode scenario must contain at least one step.")
        for name, profile in (
            ("renewable_available_steps", self.renewable_available_steps),
            ("grid_capacity_steps", self.grid_capacity_steps),
        ):
            if profile is not None and len(profile) != self.horizon:
                raise ValueError(f"{name} must match the episode horizon.")
            if profile is not None and any(
                not np.isfinite(value) or value < 0 for value in profile
            ):
                raise ValueError(f"{name} must contain finite non-negative values.")
        if not np.isfinite(self.renewable_available) or self.renewable_available < 0:
            raise ValueError("renewable_available must be finite and non-negative.")
        if self.grid_capacity is not None and (
            not np.isfinite(self.grid_capacity) or self.grid_capacity < 0
        ):
            raise ValueError("grid_capacity must be finite and non-negative.")


def build_random_scenario(
    station_ids: Sequence[str],
    station_capacities: Mapping[str, float],
    horizon: int,
    renewable_available: float,
    rng: np.random.Generator,
    *,
    initial_demand: Mapping[str, float] | None = None,
) -> EpisodeScenario:
    """Create bounded numerical demand for a reproducible demonstration run."""
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    actuals = []
    previous = {
        station_id: float(
            initial_demand[station_id] if initial_demand is not None
            else rng.uniform(0.1, 0.65) * station_capacities[station_id]
        )
        for station_id in station_ids
    }
    initial = dict(previous)
    for _ in range(horizon):
        current_actual = {}
        for station_id in station_ids:
            capacity = station_capacities[station_id]
            mean = 0.58 * previous[station_id] + 0.42 * capacity * 0.45
            noise = rng.normal(0.0, max(capacity * 0.16, 0.05))
            current_actual[station_id] = float(np.clip(mean + noise, 0.0, capacity * 1.25))
        actuals.append(current_actual)
        previous = current_actual
    return EpisodeScenario(
        initial_demand=initial,
        actual_demand_steps=tuple(actuals),
        renewable_available=renewable_available,
    )


VARIABLE_RESOURCE_PROFILE_CONFIG = {
    "resource_reference_kwh": 100.0,
    "grid_limit_kwh": 350.0,
    "solar_curve": "daylight sine with 8-16 hour day length",
    "wind_curve": "bounded, smooth 24-hour sinusoid",
    "weather_variation": "daily cloud and wind factors",
    "grid_derating_fractions": [0.35, 0.55, 0.75, 1.0],
    "grid_evening_peak_derating": 0.85,
    "demand_pattern": "station-scaled morning/evening peaks plus autoregressive noise",
    "profile_regimes": ["solar_mixed", "wind_mixed", "cloudy_low", "high_renewable"],
}


def build_variable_resource_scenario(
    station_ids: Sequence[str],
    station_capacities: Mapping[str, float],
    horizon: int,
    renewable_reference_kwh: float,
    grid_limit_kwh: float,
    rng: np.random.Generator,
) -> EpisodeScenario:
    """Create reproducible, temporally coherent resource and demand profiles."""
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if renewable_reference_kwh <= 0 or grid_limit_kwh <= 0:
        raise ValueError("Resource references must be positive.")
    if not station_ids or set(station_capacities) != set(station_ids):
        raise ValueError("Each station must have exactly one capacity.")

    regimes = {
        "solar_mixed": (0.72, 0.28, 0.9),
        "wind_mixed": (0.35, 0.65, 0.9),
        "cloudy_low": (0.42, 0.58, 0.48),
        "high_renewable": (0.72, 0.28, 1.0),
    }
    regime_name = str(rng.choice(tuple(regimes)))
    solar_weight, wind_weight, regime_level = regimes[regime_name]
    start_hour = int(rng.integers(0, 24))
    day_count = (horizon + 23) // 24
    cloud_factors = rng.uniform(0.35, 1.0, size=day_count)
    wind_factors = rng.uniform(0.3, 1.0, size=day_count)
    grid_levels = rng.choice(
        VARIABLE_RESOURCE_PROFILE_CONFIG["grid_derating_fractions"],
        size=day_count,
    )
    daylight_hours = int(rng.integers(8, 17))
    solar_peak = float(rng.uniform(10.5, 13.5))
    wind_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    demand_level = float(rng.uniform(0.35, 0.8))

    renewable_profile: list[float] = []
    grid_profile: list[float] = []
    for step_index in range(horizon):
        hour = (start_hour + step_index) % 24
        day_index = min(step_index // 24, day_count - 1)
        daylight_start = solar_peak - daylight_hours / 2.0
        solar_phase = (hour - daylight_start) / daylight_hours
        solar_curve = (
            max(0.0, np.sin(np.pi * solar_phase))
            if 0.0 <= solar_phase <= 1.0
            else 0.0
        )
        wind_curve = 0.55 + 0.25 * np.sin(
            (2.0 * np.pi * hour / 24.0) + wind_phase
        )
        renewable_fraction = regime_level * (
            solar_weight * cloud_factors[day_index] * solar_curve
            + wind_weight * wind_factors[day_index] * max(wind_curve, 0.1)
        )
        renewable_profile.append(
            float(np.clip(renewable_fraction, 0.03, 1.0) * renewable_reference_kwh)
        )

        evening_peak = 0.85 if 17 <= hour <= 21 else 1.0
        grid_profile.append(
            float(grid_levels[day_index] * evening_peak * grid_limit_kwh)
        )

    previous: dict[str, float] = {}
    initial_demand: dict[str, float] = {}
    for station_index, station_id in enumerate(station_ids):
        capacity = float(station_capacities[station_id])
        phase = (station_index * 3.5) % 24
        initial_hour = (start_hour - 1) % 24
        initial_base = demand_level * (
            0.28
            + 0.22 * np.exp(-((initial_hour - 8.0 - phase / 6.0) / 3.0) ** 2)
            + 0.3 * np.exp(-((initial_hour - 18.0 + phase / 8.0) / 4.0) ** 2)
        )
        value = float(
            np.clip(
                capacity * initial_base
                + rng.normal(0.0, capacity * 0.025),
                0.0,
                capacity * 1.25,
            )
        )
        initial_demand[station_id] = value
        previous[station_id] = value

    actuals: list[dict[str, float]] = []
    for step_index in range(horizon):
        hour = (start_hour + step_index + 1) % 24
        current_actuals: dict[str, float] = {}
        for station_index, station_id in enumerate(station_ids):
            capacity = float(station_capacities[station_id])
            phase = (station_index * 3.5) % 24
            morning_peak = np.exp(-((hour - 8.0 - phase / 6.0) / 3.0) ** 2)
            evening_peak = np.exp(-((hour - 18.0 + phase / 8.0) / 4.0) ** 2)
            demand_mean = capacity * demand_level * (
                0.25 + 0.2 * morning_peak + 0.28 * evening_peak
            )
            value = (
                0.68 * previous[station_id]
                + 0.32 * demand_mean
                + rng.normal(0.0, capacity * 0.04)
            )
            current_actuals[station_id] = float(
                np.clip(value, 0.0, capacity * 1.25)
            )
        actuals.append(current_actuals)
        previous = current_actuals

    return EpisodeScenario(
        initial_demand=initial_demand,
        actual_demand_steps=tuple(actuals),
        renewable_available=renewable_profile[0],
        grid_capacity=grid_profile[0],
        renewable_available_steps=tuple(renewable_profile),
        grid_capacity_steps=tuple(grid_profile),
        resource_profile_name=regime_name,
    )


def _scenario_resource_at(
    scenario: EpisodeScenario, env: EnergyManagementEnv, step_index: int
) -> tuple[float, float]:
    renewable = (
        scenario.renewable_available_steps[step_index]
        if scenario.renewable_available_steps is not None
        else scenario.renewable_available
    )
    grid_capacity = (
        scenario.grid_capacity_steps[step_index]
        if scenario.grid_capacity_steps is not None
        else scenario.grid_capacity
        if scenario.grid_capacity is not None
        else env.config.grid_capacity
    )
    return float(renewable), float(grid_capacity)


def _new_environment(config: MARLConfig) -> EnergyManagementEnv:
    return EnergyManagementEnv(config)


def _evaluate_action_runner(
    env: EnergyManagementEnv,
    scenario: EpisodeScenario,
    action_selector: Callable[
        [Mapping[str, Mapping[str, float]], Mapping[str, float]],
        Mapping[str, Mapping[str, float]],
    ],
    *,
    forecast_source: str,
    forecast_provider: ForecastSource,
    forecast_sequence: Sequence[Mapping[str, float]] | None = None,
) -> tuple[dict[str, float], tuple[Mapping[str, float], ...]]:
    recorded_forecasts = (
        [dict(forecast) for forecast in forecast_sequence]
        if forecast_sequence is not None
        else [dict(forecast_provider.forecast(scenario.initial_demand))]
    )
    if forecast_sequence is not None and len(recorded_forecasts) != scenario.horizon:
        raise ValueError("forecast_sequence length must match the scenario horizon.")
    forecast = dict(recorded_forecasts[0])
    initial_renewable, initial_grid_capacity = _scenario_resource_at(
        scenario, env, 0
    )
    observations, _ = env.reset(
        scenario.initial_demand,
        forecast,
        renewable_available=initial_renewable,
        grid_capacity=initial_grid_capacity,
        current_grid_load=scenario.current_grid_load,
        forecast_source=forecast_source,
    )
    rewards_total = 0.0
    agent_reward_sum = 0.0
    unserved = 0.0
    actual_demand = 0.0
    served = 0.0
    renewable_used = 0.0
    renewable_available_total = 0.0
    grid_used = 0.0
    peak_realized_grid_usage = 0.0
    grid_excess = 0.0
    unused = 0.0
    requested_energy = 0.0
    allocated_energy = 0.0
    projection_magnitude = 0.0
    projected_station_hours = 0
    renewable_projected_station_hours = 0
    grid_projected_station_hours = 0
    constraint_violation_count = 0
    projection_causes = {
        "demand_limit_projection_kwh": 0.0,
        "station_capacity_projection_kwh": 0.0,
        "renewable_resource_projection_kwh": 0.0,
        "grid_resource_projection_kwh": 0.0,
    }

    for step_index in range(scenario.horizon):
        action = action_selector(observations, forecast)
        next_resources = (
            _scenario_resource_at(scenario, env, step_index + 1)
            if step_index + 1 < scenario.horizon
            else (None, None)
        )
        rewards, _, info = env.step(
            action,
            forecast,
            lambda index=step_index: scenario.actual_demand_steps[index],
            forecast_source=forecast_source,
            renewable_available_next=next_resources[0],
            grid_capacity_next=next_resources[1],
        )
        step_reward = float(sum(rewards.values()))
        rewards_total += step_reward
        agent_reward_sum += step_reward / len(env.station_ids)
        unserved += info["actual_unserved"]
        actual_demand += sum(info["actual_demand_next"].values())
        served += info["actual_energy_served"]
        renewable_used += info["renewable_used"]
        renewable_available_total += info["renewable_available"]
        grid_used += info["grid_used"]
        peak_realized_grid_usage = max(
            peak_realized_grid_usage, info["grid_used"]
        )
        grid_excess += info["grid_excess_request"]
        unused += info["unused_or_curtailed_energy"]
        for station_id, diagnostic in info["projection_diagnostics"].items():
            station_projection = diagnostic["projection_magnitude_kwh"]
            projection_magnitude += station_projection
            requested_energy += diagnostic["requested_energy_kwh"]
            allocated_energy += diagnostic["allocated_energy_kwh"]
            projected_station_hours += station_projection > 1e-8
            renewable_projected_station_hours += (
                diagnostic["renewable_request_projection_kwh"] > 1e-8
            )
            grid_projected_station_hours += (
                diagnostic["grid_request_projection_kwh"] > 1e-8
            )
            for cause in projection_causes:
                projection_causes[cause] += diagnostic[cause]
            local_limit = min(
                env.station_capacities[station_id],
                info["forecast_demand"][station_id],
            )
            if diagnostic["allocated_energy_kwh"] > local_limit + 1e-8:
                constraint_violation_count += 1
        if info["renewable_allocated"] > info["renewable_available"] + 1e-8:
            constraint_violation_count += 1
        if info["grid_allocated"] > info["remaining_grid_capacity"] + 1e-8:
            constraint_violation_count += 1
        if step_index + 1 < scenario.horizon:
            if forecast_sequence is None:
                forecast = dict(
                    forecast_provider.forecast(info["actual_demand_next"])
                )
                recorded_forecasts.append(forecast)
            else:
                forecast = dict(recorded_forecasts[step_index + 1])
            observations = env.observe(
                forecast, forecast_source=forecast_source
            )

    station_hour_count = scenario.horizon * len(env.station_ids)
    return {
        "total_reward": rewards_total,
        "actual_demand_total": actual_demand,
        "served_energy_total": served,
        "unserved_energy_total": unserved,
        "mean_agent_reward": agent_reward_sum / scenario.horizon,
        "actual_unserved_demand": unserved / scenario.horizon,
        "renewable_utilization": (
            renewable_used / renewable_available_total
            if renewable_available_total > 0
            else 0.0
        ),
        "grid_energy_used": grid_used,
        "peak_realized_grid_usage": peak_realized_grid_usage,
        "grid_excess_requests": grid_excess,
        "unused_energy_total": unused,
        "unused_energy": unused / scenario.horizon,
        "demand_served_percentage": (
            100.0 * served / actual_demand if actual_demand > 0 else 100.0
        ),
        "projection_frequency_percent": (
            100.0 * projected_station_hours / station_hour_count
        ),
        "renewable_request_projection_percent": (
            100.0 * renewable_projected_station_hours / station_hour_count
        ),
        "grid_request_projection_percent": (
            100.0 * grid_projected_station_hours / station_hour_count
        ),
        "mean_requested_energy_kwh_per_station_hour": (
            requested_energy / station_hour_count
        ),
        "mean_allocated_energy_kwh_per_station_hour": (
            allocated_energy / station_hour_count
        ),
        "mean_projection_magnitude_kwh_per_station_hour": (
            projection_magnitude / station_hour_count
        ),
        "projection_as_percent_of_request": (
            100.0 * projection_magnitude / requested_energy
            if requested_energy > 0
            else 0.0
        ),
        "projection_magnitude_total_kwh": projection_magnitude,
        "constraint_violation_count": constraint_violation_count,
        **projection_causes,
    }, tuple(recorded_forecasts)


def evaluate_policy(
    env: EnergyManagementEnv,
    agent: MAPPO,
    scenarios: Sequence[EpisodeScenario],
    forecast_source: ForecastSource,
) -> dict[str, float]:
    """Evaluate without sampling; only each actor's local observation is passed in."""
    episode_metrics = []
    for scenario in scenarios:
        def select_action(observations, _):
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

        metrics, _ = _evaluate_action_runner(
            env,
            scenario,
            select_action,
            forecast_source=forecast_source.source_name,
            forecast_provider=forecast_source,
        )
        episode_metrics.append(metrics)
    return _mean_metrics(episode_metrics)


def evaluate_proportional_baseline(
    env: EnergyManagementEnv,
    scenarios: Sequence[EpisodeScenario],
    forecast_source: ForecastSource,
) -> dict[str, float]:
    episode_metrics = []
    for scenario in scenarios:
        def select_action(_, forecast):
            return proportional_allocation(
                forecast,
                station_capacities=env.station_capacities,
                renewable_available=env.renewable_available,
                grid_capacity=env.grid_capacity,
                current_grid_load=env.current_grid_load,
            )

        metrics, _ = _evaluate_action_runner(
            env,
            scenario,
            select_action,
            forecast_source=forecast_source.source_name,
            forecast_provider=forecast_source,
        )
        episode_metrics.append(metrics)
    return _mean_metrics(episode_metrics)


def compare_policy_to_baseline(
    env: EnergyManagementEnv,
    agent: MAPPO,
    scenarios: Sequence[EpisodeScenario],
    forecast_source: ForecastSource,
) -> dict[str, dict[str, float]]:
    """Run both controllers on the exact same forecast and demand scenarios."""
    policy_metrics = []
    baseline_metrics = []
    for scenario in scenarios:
        baseline_env = _new_environment(env.config)

        def select_policy_action(observations, _):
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

        def select_baseline_action(_, forecast):
            return proportional_allocation(
                forecast,
                station_capacities=baseline_env.station_capacities,
                renewable_available=baseline_env.renewable_available,
                grid_capacity=baseline_env.grid_capacity,
                current_grid_load=baseline_env.current_grid_load,
            )

        metrics, shared_forecasts = _evaluate_action_runner(
            env,
            scenario,
            select_policy_action,
            forecast_source=forecast_source.source_name,
            forecast_provider=forecast_source,
        )
        policy_metrics.append(metrics)
        metrics, _ = _evaluate_action_runner(
            baseline_env,
            scenario,
            select_baseline_action,
            forecast_source=forecast_source.source_name,
            forecast_provider=forecast_source,
            forecast_sequence=shared_forecasts,
        )
        baseline_metrics.append(metrics)
    return {
        "mappo": _mean_metrics(policy_metrics),
        "proportional_baseline": _mean_metrics(baseline_metrics),
    }


def _mean_metrics(metrics: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not metrics:
        raise ValueError("At least one evaluation scenario is required.")
    return {
        key: float(np.mean([episode[key] for episode in metrics]))
        for key in metrics[0]
    }


def _collect_training_episode(
    env: EnergyManagementEnv,
    agent: MAPPO,
    scenario: EpisodeScenario,
    buffer: RolloutBuffer,
    forecast_source: ForecastSource,
) -> dict[str, float | str]:
    forecast = dict(forecast_source.forecast(scenario.initial_demand))
    initial_renewable, initial_grid_capacity = _scenario_resource_at(
        scenario, env, 0
    )
    observations, _ = env.reset(
        scenario.initial_demand,
        forecast,
        renewable_available=initial_renewable,
        grid_capacity=initial_grid_capacity,
        current_grid_load=scenario.current_grid_load,
        forecast_source=forecast_source.source_name,
    )
    episode_reward = 0.0
    rewards_per_agent = []
    diagnostic = {
        "actual_unserved_demand": 0.0,
        "renewable_utilization": 0.0,
        "renewable_available": 0.0,
        "grid_energy_used": 0.0,
        "grid_excess_requests": 0.0,
        "unused_energy": 0.0,
        "renewable_action_fraction": 0.0,
        "grid_action_fraction": 0.0,
        "renewable_observation": 0.0,
        "grid_availability_observation": 0.0,
        "renewable_observation_min": float("inf"),
        "renewable_observation_max": float("-inf"),
        "grid_availability_observation_min": float("inf"),
        "grid_availability_observation_max": float("-inf"),
    }
    for step_index in range(scenario.horizon):
        local = observations_to_array(observations, env.station_ids, OBSERVATION_FIELDS)
        fractions, latent, log_probs, values = agent.act(local)
        diagnostic["renewable_action_fraction"] += float(np.mean(fractions[:, 0]))
        diagnostic["grid_action_fraction"] += float(np.mean(fractions[:, 1]))
        diagnostic["renewable_observation"] += float(np.mean(local[:, 3]))
        diagnostic["grid_availability_observation"] += float(np.mean(local[:, 4]))
        diagnostic["renewable_observation_min"] = min(
            diagnostic["renewable_observation_min"], float(np.min(local[:, 3]))
        )
        diagnostic["renewable_observation_max"] = max(
            diagnostic["renewable_observation_max"], float(np.max(local[:, 3]))
        )
        diagnostic["grid_availability_observation_min"] = min(
            diagnostic["grid_availability_observation_min"],
            float(np.min(local[:, 4])),
        )
        diagnostic["grid_availability_observation_max"] = max(
            diagnostic["grid_availability_observation_max"],
            float(np.max(local[:, 4])),
        )
        action = fractions_to_environment_action(
            fractions, env.station_ids, env.station_capacities
        )
        next_resources = (
            _scenario_resource_at(scenario, env, step_index + 1)
            if step_index + 1 < scenario.horizon
            else (None, None)
        )
        rewards, _, info = env.step(
            action,
            forecast,
            lambda index=step_index: scenario.actual_demand_steps[index],
            forecast_source=forecast_source.source_name,
            renewable_available_next=next_resources[0],
            grid_capacity_next=next_resources[1],
        )
        reward_array = np.asarray(
            [rewards[station_id] for station_id in env.station_ids],
            dtype=np.float32,
        )
        if agent.config.reward_mode == "team":
            reward_array[:] = reward_array.mean()
        done = step_index + 1 == scenario.horizon
        buffer.add(local, latent, log_probs, reward_array, values, done)

        episode_reward += float(sum(rewards.values()))
        rewards_per_agent.extend(rewards.values())
        diagnostic["actual_unserved_demand"] += info["actual_unserved"]
        diagnostic["renewable_available"] += info["renewable_available"]
        diagnostic["grid_energy_used"] += info["grid_used"]
        diagnostic["grid_excess_requests"] += info["grid_excess_request"]
        diagnostic["unused_energy"] += info["unused_or_curtailed_energy"]
        diagnostic["renewable_utilization"] += info["renewable_used"]
        if step_index + 1 < scenario.horizon:
            forecast = dict(forecast_source.forecast(info["actual_demand_next"]))
            observations = env.observe(
                forecast,
                forecast_source=forecast_source.source_name,
            )

    horizon = scenario.horizon
    diagnostic["actual_unserved_demand"] /= horizon
    diagnostic["unused_energy"] /= horizon
    diagnostic["renewable_action_fraction"] /= horizon
    diagnostic["grid_action_fraction"] /= horizon
    diagnostic["renewable_observation"] /= horizon
    diagnostic["grid_availability_observation"] /= horizon
    diagnostic["renewable_utilization"] = (
        diagnostic["renewable_utilization"] / diagnostic["renewable_available"]
        if diagnostic["renewable_available"] > 0
        else 0.0
    )
    return {
        "episode_reward": episode_reward,
        "mean_agent_reward": float(np.mean(rewards_per_agent)),
        "resource_profile_name": scenario.resource_profile_name,
        **diagnostic,
    }


def _initialize_finetuning_agent(
    agent: MAPPO,
    checkpoint_path: str | Path,
    environment_config: MARLConfig,
) -> dict[str, Any]:
    """Load original weights only when station/observation semantics match."""
    loaded_agent, checkpoint = MAPPO.load_checkpoint(
        checkpoint_path,
        device=agent.config.device,
        num_agents=len(environment_config.station_ids),
    )
    training = checkpoint.get("training_config", {})
    if not isinstance(training, Mapping):
        raise ValueError("The initial checkpoint has no valid training metadata.")
    if tuple(training.get("observation_fields", ())) != OBSERVATION_FIELDS:
        raise ValueError(
            "The initial checkpoint observation fields do not match inference order."
        )
    if (
        checkpoint.get("observation_size") != len(OBSERVATION_FIELDS)
        or checkpoint.get("action_size") != 2
        or checkpoint.get("num_agents") != 6
    ):
        raise ValueError(
            "The initial checkpoint must retain six agents, six observations, "
            "and two renewable/grid actions."
        )
    if bool(training.get("environment_normalization_enabled")) != (
        environment_config.normalize_observations
    ):
        raise ValueError(
            "The initial checkpoint and fine-tuning environment disagree on "
            "observation normalization."
        )
    if (
        not environment_config.normalize_observations
        or environment_config.renewable_availability != RENEWABLE_AVAILABILITY_KWH
        or environment_config.grid_capacity != GRID_CAPACITY_KWH
    ):
        raise ValueError(
            "Fine-tuning must preserve the checkpoint's normalized resource "
            "references (100 kWh renewable, 350 kWh grid)."
        )
    if agent.config.hidden_size != loaded_agent.config.hidden_size:
        raise ValueError("The initial checkpoint hidden size is incompatible.")
    if environment_config.reward != RewardConfig():
        raise ValueError(
            "Fine-tuning must preserve the original MAPPO reward coefficients."
        )
    agent.policy.load_state_dict(loaded_agent.policy.state_dict())
    return checkpoint


def train(
    environment_config: MARLConfig,
    mappo_config: MAPPOConfig,
    run_config: TrainingRunConfig,
    forecast_source: ForecastSource,
    *,
    output_directory: str | Path | None = None,
    scenario_factory: Callable[
        [Sequence[str], Mapping[str, float], int, np.random.Generator],
        EpisodeScenario,
    ]
    | None = None,
    initial_checkpoint_path: str | Path | None = None,
    experiment_metadata: Mapping[str, object] | None = None,
) -> tuple[MAPPO, dict[str, object]]:
    if forecast_source.source_name == "oracle":
        raise ValueError("Oracle forecasts are prohibited during MAPPO training.")
    if run_config.steps_per_episode != mappo_config.rollout_length:
        raise ValueError(
            "steps_per_episode must match mappo_config.rollout_length; "
            "each episode is one on-policy rollout."
        )
    seed_everything(run_config.seed)
    rng = np.random.default_rng(run_config.seed)
    env = _new_environment(environment_config)
    agent = MAPPO(
        len(env.station_ids),
        len(OBSERVATION_FIELDS),
        action_size=2,
        config=mappo_config,
    )
    buffer = RolloutBuffer(
        mappo_config.rollout_length,
        len(env.station_ids),
        len(OBSERVATION_FIELDS),
        2,
    )
    destination = Path(output_directory or run_config.output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_metadata: dict[str, Any] | None = None
    initial_checkpoint_hash: str | None = None
    if initial_checkpoint_path is not None:
        initial_path = Path(initial_checkpoint_path).resolve()
        if initial_path.parent == destination.resolve():
            raise ValueError(
                "Fine-tuning output must be separate from the initial checkpoint "
                "directory."
            )
        if any(destination.iterdir()):
            raise FileExistsError(
                f"Fine-tuning output directory is not empty: {destination}"
            )
        checkpoint_metadata = _initialize_finetuning_agent(
            agent, initial_path, environment_config
        )
        initial_checkpoint_hash = hashlib.sha256(initial_path.read_bytes()).hexdigest()

    def make_scenario(rng: np.random.Generator) -> EpisodeScenario:
        if scenario_factory is not None:
            return scenario_factory(
                env.station_ids,
                env.station_capacities,
                run_config.steps_per_episode,
                rng,
            )
        return build_random_scenario(
            env.station_ids,
            env.station_capacities,
            run_config.steps_per_episode,
            environment_config.renewable_availability,
            rng,
        )

    training_configuration: dict[str, object] = {
        **asdict(run_config),
        **asdict(mappo_config),
        "number_of_agents": len(env.station_ids),
        "station_ids": list(env.station_ids),
        "observation_fields": list(OBSERVATION_FIELDS),
        "observation_dimension": len(OBSERVATION_FIELDS),
        "action_dimension": 2,
        "forecast_source": forecast_source.source_name,
        "environment_normalization_enabled": environment_config.normalize_observations,
        "environment_normalization": {
            "method": "environment-observation-scaling",
            "configured": environment_config.normalize_observations,
            "renewable_reference_kwh": environment_config.renewable_availability,
            "grid_reference_kwh": environment_config.grid_capacity,
        },
        "environment_config": asdict(environment_config),
        "initial_checkpoint_path": (
            str(Path(initial_checkpoint_path).resolve())
            if initial_checkpoint_path is not None
            else None
        ),
        "initial_checkpoint_sha256": initial_checkpoint_hash,
        "initial_checkpoint_training_config": (
            checkpoint_metadata.get("training_config")
            if checkpoint_metadata is not None
            else None
        ),
        "experiment_metadata": dict(experiment_metadata or {}),
        "total_training_episodes": run_config.total_episodes,
        "total_training_steps": run_config.total_episodes * run_config.steps_per_episode,
    }
    (destination / "training_config.json").write_text(
        json.dumps(training_configuration, indent=2), encoding="utf-8"
    )

    training_records: list[dict[str, object]] = []
    evaluation_records: list[dict[str, object]] = []
    for episode_index in range(1, run_config.total_episodes + 1):
        scenario = make_scenario(rng)
        diagnostics = _collect_training_episode(
            env, agent, scenario, buffer, forecast_source
        )
        losses = agent.update(buffer)
        training_records.append(
            {
                "episode": episode_index,
                **diagnostics,
                **losses,
            }
        )
        LOGGER.info(
            "episode=%d reward=%.3f mean_agent_reward=%.3f policy_loss=%.5f "
            "value_loss=%.5f entropy=%.5f actual_unserved_kwh=%.3f "
            "renewable_utilization=%.3f grid_used_kwh=%.3f "
            "grid_excess_requests_kwh=%.3f unused_kwh=%.3f",
            episode_index,
            diagnostics["episode_reward"],
            diagnostics["mean_agent_reward"],
            losses["policy_loss"],
            losses["value_loss"],
            losses["entropy"],
            diagnostics["actual_unserved_demand"],
            diagnostics["renewable_utilization"],
            diagnostics["grid_energy_used"],
            diagnostics["grid_excess_requests"],
            diagnostics["unused_energy"],
        )
        if episode_index % run_config.evaluation_interval == 0:
            eval_rng = np.random.default_rng(run_config.seed + episode_index)
            evaluation_scenarios = [
                make_scenario(eval_rng)
                for _ in range(run_config.evaluation_episodes)
            ]
            metrics = compare_policy_to_baseline(
                env, agent, evaluation_scenarios, forecast_source
            )
            evaluation_records.append(
                {
                    "episode": episode_index,
                    **{
                        f"mappo_{key}": value
                        for key, value in metrics["mappo"].items()
                    },
                    **{
                        f"proportional_{key}": value
                        for key, value in metrics["proportional_baseline"].items()
                    },
                }
            )
            LOGGER.info(
                "evaluation episode=%d mappo=%s proportional_baseline=%s",
                episode_index,
                json.dumps(metrics["mappo"], sort_keys=True),
                json.dumps(metrics["proportional_baseline"], sort_keys=True),
            )
            agent.save_checkpoint(
                destination / f"mappo_episode_{episode_index:06d}.pt",
                training_config=training_configuration,
                normalization_config=training_configuration["environment_normalization"],
            )

    agent.save_checkpoint(
        destination / "mappo_final.pt",
        training_config=training_configuration,
        normalization_config=training_configuration["environment_normalization"],
    )
    import torch

    torch.save(
        [actor.state_dict() for actor in agent.policy.actors],
        destination / "actors_final.pt",
    )
    torch.save(agent.policy.critic.state_dict(), destination / "critic_final.pt")
    if training_records:
        fields = list(
            dict.fromkeys(
                key for record in training_records for key in record
            )
        )
        with (destination / "training_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(training_records)
    if evaluation_records:
        fields = list(
            dict.fromkeys(
                key for record in evaluation_records for key in record
            )
        )
        with (destination / "evaluation_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(evaluation_records)
    return agent, training_configuration


def _demo_environment_config() -> MARLConfig:
    return MARLConfig(
        station_ids=tuple(DEMO_STATIONS),
        station_capacities={
            station: entry["capacity"] for station, entry in DEMO_STATIONS.items()
        },
        renewable_availability=100.0,
        grid_capacity=350.0,
        normalize_observations=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--steps-per-episode", type=int, default=128)
    parser.add_argument("--evaluation-interval", type=int, default=10)
    parser.add_argument("--evaluation-episodes", type=int, default=5)
    parser.add_argument("--forecast-source", choices=("persistence",), default="persistence")
    parser.add_argument("--output-directory", default="artifacts/marl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    training_config = TrainingRunConfig(
        seed=args.seed,
        total_episodes=args.episodes,
        steps_per_episode=args.steps_per_episode,
        evaluation_interval=args.evaluation_interval,
        evaluation_episodes=args.evaluation_episodes,
        output_directory=args.output_directory,
    )
    mappo_config = MAPPOConfig(
        rollout_length=args.steps_per_episode,
        device=args.device,
    )
    train(
        _demo_environment_config(),
        mappo_config,
        training_config,
        PersistenceForecast(),
    )


if __name__ == "__main__":
    main()
