import json

import pandas as pd

from marl.stage10_synthetic_adaptation import (
    CANDIDATE_CONDITION,
    PAIRED_METRICS,
    _paired_comparisons,
    _projection_diagnostics,
    _time_split,
)


def test_synthetic_validation_split_is_strictly_temporal():
    rows = [
        {"hour": pd.Timestamp(f"2024-01-{day:02d}T00:00:00Z"), "entity_id": entity}
        for day in range(1, 11)
        for entity in ("paris_bercy", "paris_ivry")
    ]

    training, validation, cutoff = _time_split(pd.DataFrame(rows), 0.2)

    assert training["hour"].max() < cutoff
    assert validation["hour"].min() == cutoff
    assert set(training["entity_id"]) == set(validation["entity_id"])
    assert len(training) + len(validation) == len(rows)


def test_paired_analysis_handles_constant_seed_differences():
    values = {
        "oracle_perfect_information": 5.0,
        "hurdle_xgboost": 3.0,
        "persistence": 2.0,
        CANDIDATE_CONDITION: 4.0,
    }
    episodes = [
        {
            "condition": condition,
            "seed": seed,
            **{metric: value for metric in PAIRED_METRICS},
        }
        for seed in range(5)
        for condition, value in values.items()
    ]

    comparisons = _paired_comparisons(episodes)
    candidate_vs_persistence = next(
        row for row in comparisons
        if row["metric"] == "episode_reward"
        and row["condition_left"] == CANDIDATE_CONDITION
        and row["condition_right"] == "persistence"
    )

    assert candidate_vs_persistence["mean_difference_left_minus_right"] == 2.0
    assert candidate_vs_persistence["standard_deviation_of_difference"] == 0.0
    assert candidate_vs_persistence["paired_t_test_p"] == 0.0
    assert candidate_vs_persistence["cohen_dz"] is None


def test_projection_diagnostics_separate_request_clipping_from_unserved_energy():
    station_id = "Bercy"
    row = {
        "condition": "hurdle_xgboost",
        "seed": 42,
        "hour_index": 1,
        "station_id": station_id,
        "request_constraint_diagnostics_json": json.dumps({
            "station_capacity": {station_id: 50.0},
            "forecast_demand_excess_request": {station_id: 70.0},
            "renewable_excess_request": 0.0,
            "grid_excess_request": 0.0,
        }),
        "renewable_request_kwh": 80.0,
        "grid_request_kwh": 90.0,
        "renewable_allocated_kwh": 20.0,
        "grid_allocated_kwh": 30.0,
        "forecast_demand_kwh": 100.0,
        "actual_demand_kwh": 120.0,
        "policy_observation_predicted_demand": 100.0 / 120.0,
        "policy_observation_json": json.dumps({
            "predicted_demand": 100.0 / 120.0,
            "renewable_available": 1.0,
            "remaining_grid_capacity": 1.0,
        }),
        "action_was_clipped": True,
        "unserved_energy_kwh": 70.0,
        "unused_allocated_energy_kwh": 0.0,
    }

    diagnostic = _projection_diagnostics(
        [row], phase="test", normalization_enabled=True
    )[0]

    assert diagnostic["request_to_allocation_gap_kwh"] == 120.0
    assert diagnostic["actual_unserved_energy_kwh"] == 70.0
    assert diagnostic["request_excess_above_station_capacity_kwh"] == 50.0
    assert diagnostic["request_excess_above_forecast_demand_kwh"] == 70.0
    assert diagnostic["actual_energy_above_local_forecast_cap_kwh"] == 20.0
