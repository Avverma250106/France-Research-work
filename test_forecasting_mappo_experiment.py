import json

import numpy as np
import pandas as pd
import pytest

from marl.config import DEMO_STATIONS, GRID_CAPACITY_KWH, MARLConfig
from marl.environment import EnergyManagementEnv
from marl.forecasting_mappo_experiment import (
    CONDITIONS,
    ForecastingExperimentConfig,
    _aggregate,
    _assert_paired_inputs,
    _get_forecast,
    _policy_diagnostics,
    _experiment_environment_config,
    run_forecasting_mappo_experiment,
)
from marl.forecasts import PersistenceForecast
from marl.hurdle_experiment import HurdleForecastAdapter
from marl.stage6_validation import DEFAULT_CHECKPOINT_PATH, file_sha256
from sim.model_service import ART, ModelService


class StubHurdle:
    last_probabilities = None

    def forecast(self, current_demand):
        self.last_probabilities = {key: 0.75 for key in current_demand}
        return {key: value + 3.0 for key, value in current_demand.items()}


def test_oracle_and_persistence_use_correct_time_alignment():
    current = {"A": 10.0, "B": 4.0}
    actual_future = {"A": 30.0, "B": 12.0}
    oracle, oracle_probability = _get_forecast(
        "oracle_perfect_information", current, actual_future, None,
        PersistenceForecast(),
    )
    persistence, persistence_probability = _get_forecast(
        "persistence", current, actual_future, None, PersistenceForecast()
    )

    assert oracle == actual_future
    assert oracle_probability is None
    assert persistence == current
    assert persistence_probability is None


def test_hurdle_forecast_and_charge_probabilities_are_integrated():
    hurdle = StubHurdle()
    forecast, probabilities = _get_forecast(
        "hurdle_xgboost", {"A": 2.0}, {"A": 9.0}, hurdle,
        PersistenceForecast(),
    )
    assert forecast == {"A": 5.0}
    assert probabilities == {"A": 0.75}


def test_real_hurdle_adapter_inference_metadata_and_probabilities():
    if not (ART / "clf.ubj").is_file() or not DEFAULT_CHECKPOINT_PATH.is_file():
        pytest.skip("Model artifacts or MAPPO checkpoint unavailable.")
    adapter = HurdleForecastAdapter(tuple(DEMO_STATIONS), model=ModelService(ART))
    current = adapter.reset()
    forecast = adapter.forecast(current)
    metadata = adapter.public_metadata()
    assert set(forecast) == set(DEMO_STATIONS)
    assert set(adapter.last_probabilities) == set(DEMO_STATIONS)
    assert all(0.0 <= value <= 1.0 for value in adapter.last_probabilities.values())
    assert metadata["operating_mode"] == "exploratory_out_of_domain"
    assert metadata["target_contract_status"] == "unknown"


def test_scenario_replicas_require_identical_realized_inputs():
    sample = []
    for condition in CONDITIONS:
        for station in ("A", "B"):
            sample.append({
                "seed": 42,
                "scenario_id": "s1",
                "hour_index": 1,
                "station_id": station,
                "condition": condition,
                "actual_demand_kwh": 3.0,
                "renewable_available_kwh": 20.0,
                "grid_capacity_kwh": GRID_CAPACITY_KWH,
                "current_demand_kwh": 2.0,
            })
    _assert_paired_inputs(sample)
    sample[-1]["actual_demand_kwh"] = 4.0
    with pytest.raises(ValueError, match="Paired input mismatch"):
        _assert_paired_inputs(sample)


def test_policy_observation_changes_with_forecast_under_checkpoint_normalization():
    env_config = _experiment_environment_config()
    env = EnergyManagementEnv(env_config)
    initial = {station: 10.0 for station in env_config.station_ids}
    persistence = dict(initial)
    oracle = {station: 40.0 for station in env_config.station_ids}
    observed_persistence, _ = env.reset(
        initial, persistence, renewable_available=50.0,
        grid_capacity=GRID_CAPACITY_KWH, forecast_source="persistence",
    )
    observed_oracle = env.observe(oracle, forecast_source="oracle")
    assert env_config.normalize_observations is True
    assert observed_persistence["Bercy"]["predicted_demand"] == pytest.approx(
        10.0 / env_config.station_capacities["Bercy"]
    )
    assert observed_oracle["Bercy"]["predicted_demand"] == pytest.approx(
        40.0 / env_config.station_capacities["Bercy"]
    )
    assert (
        observed_persistence["Bercy"]["predicted_demand"]
        != observed_oracle["Bercy"]["predicted_demand"]
    )


def test_episode_metric_calculation_reconciles_energy_and_forecast():
    base = {
        "seed": 42,
        "scenario_id": "scenario-1",
        "condition": "persistence",
        "hour_utc": "2025-01-01T01:00:00+00:00",
        "forecast_error_kwh": -2.0,
        "actual_demand_kwh": 4.0,
        "served_energy_kwh": 3.0,
        "unserved_energy_kwh": 1.0,
        "renewable_energy_used_kwh": 1.0,
        "renewable_available_kwh": 2.0,
        "grid_energy_used_kwh": 2.0,
        "grid_load_kwh": 2.0,
        "unused_renewable_energy_kwh": 1.0,
        "reward": -1.0,
        "constraint_violations_json": "[]",
        "infrastructure_valid": True,
        "infrastructure_violations_json": "[]",
        "action_was_clipped": False,
    }
    rows = [
        {**base, "station_id": "A"},
        {**base, "station_id": "B", "actual_demand_kwh": 6.0,
         "served_energy_kwh": 4.0, "unserved_energy_kwh": 2.0,
         "renewable_energy_used_kwh": 1.0, "grid_energy_used_kwh": 3.0,
         "grid_load_kwh": 5.0, "reward": -2.0,
         "forecast_error_kwh": 1.0},
    ]
    result = _aggregate(rows, ("condition", "seed"))[0]
    assert result["forecast_mae_kwh"] == pytest.approx(1.5)
    assert result["forecast_rmse_kwh"] == pytest.approx(np.sqrt(2.5))
    assert result["actual_demand_kwh"] == pytest.approx(10.0)
    assert result["served_energy_kwh"] + result["unserved_energy_kwh"] == pytest.approx(10.0)
    assert result["demand_served_percentage"] == pytest.approx(70.0)
    assert result["renewable_utilization_percent"] == pytest.approx(100.0)
    assert result["grid_energy_consumed_kwh"] == pytest.approx(5.0)
    assert result["peak_grid_load_kwh"] == pytest.approx(5.0)


def test_policy_diagnostics_detect_observation_action_and_allocation_changes():
    rows = []
    for condition, predicted, action, allocation in (
        ("oracle_perfect_information", 0.4, 0.6, 12.0),
        ("hurdle_xgboost", 0.3, 0.5, 10.0),
        ("persistence", 0.2, 0.5, 10.0),
    ):
        rows.append({
            "seed": 42,
            "scenario_id": "s",
            "hour_index": 1,
            "station_id": "A",
            "condition": condition,
            "policy_observation_json": json.dumps({"predicted_demand": predicted}),
            "mappo_action_renewable_fraction": action,
            "mappo_action_grid_fraction": 0.2,
            "renewable_allocated_kwh": allocation,
            "grid_allocated_kwh": 1.0,
            "action_was_clipped": condition == "oracle_perfect_information",
        })
    diagnostic = _policy_diagnostics(rows)
    comparison = diagnostic["comparison_summary"]["hurdle_xgboost_vs_persistence"]
    assert comparison["observations_changed"] == 1
    assert comparison["actions_changed"] == 0
    assert comparison["allocations_changed"] == 0
    assert diagnostic["action_clipping"]["oracle_perfect_information"] == {
        "clipped_request_count": 1,
        "station_hour_count": 1,
        "clipped_request_fraction": 1.0,
    }


def test_real_checkpoint_reproducibility_and_artifact_hash_preservation(tmp_path):
    if not DEFAULT_CHECKPOINT_PATH.is_file():
        pytest.skip("MAPPO checkpoint unavailable.")
    before = file_sha256(DEFAULT_CHECKPOINT_PATH)
    output = tmp_path / "run"
    config = ForecastingExperimentConfig(
        seeds=(42,),
        horizon=2,
        output_directory=str(output),
    )
    run_forecasting_mappo_experiment(config)
    assert (output / "hourly_results.csv").is_file()
    assert (output / "RESEARCH_FINDINGS.md").is_file()
    assert file_sha256(DEFAULT_CHECKPOINT_PATH) == before
    metadata = json.loads((output / "experiment_metadata.json").read_text())
    assert metadata["mappo"]["num_agents"] == 6
    assert metadata["mappo"]["observation_dimension"] == 6
    assert metadata["mappo"]["action_dimension"] == 2
    assert metadata["artifact_hashes_unchanged"] is True
    hourly = pd.read_csv(output / "hourly_results.csv")
    projection_columns = {
        "raw_actor_output_renewable_fraction",
        "raw_actor_output_grid_fraction",
        "raw_renewable_request_kwh",
        "raw_grid_request_kwh",
        "renewable_allocated_kwh",
        "grid_allocated_kwh",
        "actual_demand_kwh",
        "station_capacity_kwh",
        "renewable_available_kwh",
        "remaining_grid_capacity_kwh",
        "served_energy_kwh",
        "unserved_energy_kwh",
        "demand_limit_projection_kwh",
        "station_capacity_projection_kwh",
        "renewable_resource_projection_kwh",
        "grid_resource_projection_kwh",
    }
    assert projection_columns <= set(hourly.columns)
    assert not hourly["feeder_projection_enforced"].any()
    np.testing.assert_allclose(
        hourly["projection_magnitude_kwh"],
        hourly[
            [
                "demand_limit_projection_kwh",
                "station_capacity_projection_kwh",
                "renewable_resource_projection_kwh",
                "grid_resource_projection_kwh",
            ]
        ].sum(axis=1),
    )
    reward_terms = [
        "renewable_reward",
        "actual_unserved_penalty",
        "grid_cost",
        "grid_excess_penalty",
        "unused_energy_penalty",
    ]
    assert all(f"reward_component_{term}" in hourly for term in reward_terms)
    reconstructed_reward = (
        hourly["reward_component_renewable_reward"]
        - hourly["reward_component_actual_unserved_penalty"]
        - hourly["reward_component_grid_cost"]
        - hourly["reward_component_grid_excess_penalty"]
        - hourly["reward_component_unused_energy_penalty"]
    )
    np.testing.assert_allclose(hourly["reward"], reconstructed_reward)
    second_config = ForecastingExperimentConfig(
        seeds=(42,),
        horizon=2,
        output_directory=str(tmp_path / "run-repeat"),
    )
    run_forecasting_mappo_experiment(second_config)
    first_hourly = pd.read_csv(output / "hourly_results.csv")
    repeated_hourly = pd.read_csv(tmp_path / "run-repeat" / "hourly_results.csv")
    pd.testing.assert_frame_equal(first_hourly, repeated_hourly)
    with pytest.raises(FileExistsError):
        run_forecasting_mappo_experiment(config)
