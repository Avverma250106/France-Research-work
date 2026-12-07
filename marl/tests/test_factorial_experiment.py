import csv
import json

import numpy as np
import pandas as pd
import pytest

import marl.factorial_experiment as experiment
from marl.config import DEMO_STATIONS
from marl import hurdle_experiment
from marl.hurdle_experiment import HurdleEpisodeScenario


class FakeAgent:
    def __init__(self, station_count, events=None):
        self.num_agents = station_count
        self.events = events if events is not None else []
        self.observations = []

    def act_local(self, agent_index, observation, *, deterministic=True):
        self.events.append("actor")
        self.observations.append(np.asarray(observation).copy())
        return np.asarray([0.5, 0.5], dtype=np.float32)


class FakeAdapter:
    def __init__(self, initial_demand, events=None):
        self.current_demand = dict(initial_demand)
        self.events = events if events is not None else []

    def reset(self):
        self.current_demand = dict(self.current_demand)
        return dict(self.current_demand)

    def forecast(self, current_demand):
        self.events.append("forecast")
        return {station: demand + 1.0 for station, demand in current_demand.items()}

    def advance(self, actual_demand, session_starts, *, hour):
        self.events.append("advance")
        self.current_demand = dict(actual_demand)


def _scenario(horizon=2):
    station_ids = tuple(DEMO_STATIONS)
    initial = {station: 10.0 for station in station_ids}
    actuals = tuple(
        {station: 20.0 + index for station in station_ids}
        for index in range(horizon)
    )
    starts = tuple({station: () for station in station_ids} for _ in range(horizon))
    return HurdleEpisodeScenario(
        initial_demand=initial,
        start_hour=pd.Timestamp("2025-01-01T00:00:00Z"),
        actual_demand_steps=actuals,
        session_starts_steps=starts,
        renewable_available=100.0,
        grid_capacity=350.0,
    )


def _run(
    scenario,
    policy,
    *,
    forecast_method="persistence",
    adapter_factory=None,
    replay_forecasts=None,
    agent=None,
    seed=42,
):
    environment_config = experiment._environment_config()
    return experiment._rollout(
        environment_config,
        agent or FakeAgent(len(environment_config.station_ids)),
        scenario,
        forecast_method=forecast_method,
        allocation_policy=policy,
        adapter_factory=adapter_factory or (lambda: None),
        replay_forecasts=replay_forecasts,
        seed=seed,
        scenario_id="scenario-0",
    )


def test_paired_policies_use_identical_scenario_forecasts_and_inputs():
    scenario = _scenario()
    first_records, forecasts = _run(scenario, "proportional")
    second_records, replayed = _run(
        scenario,
        "mappo",
        replay_forecasts=forecasts,
    )

    assert replayed == forecasts
    assert [row["actual_demand_kwh"] for row in first_records] == [
        row["actual_demand_kwh"] for row in second_records
    ]
    assert [row["forecast_demand_kwh"] for row in first_records] == [
        row["forecast_demand_kwh"] for row in second_records
    ]
    assert scenario.initial_demand == {station: 10.0 for station in DEMO_STATIONS}


def test_environment_is_reset_with_identical_initial_resources(monkeypatch):
    resets = []
    real_environment = experiment.EnergyManagementEnv

    class TrackingEnvironment(real_environment):
        def reset(self, current_demand, forecast, **kwargs):
            resets.append((dict(current_demand), dict(kwargs)))
            return super().reset(current_demand, forecast, **kwargs)

    monkeypatch.setattr(experiment, "EnergyManagementEnv", TrackingEnvironment)
    scenario = _scenario(horizon=1)
    for forecast_method in experiment.FORECAST_METHODS:
        for policy in experiment.ALLOCATION_POLICIES:
            _run(
                scenario,
                policy,
                forecast_method=forecast_method,
                adapter_factory=lambda: FakeAdapter(scenario.initial_demand),
            )

    assert len(resets) == len(experiment.CONFIGURATIONS)
    assert all(reset[0] == scenario.initial_demand for reset in resets)
    for _, kwargs in resets:
        assert kwargs["renewable_available"] == scenario.renewable_available
        assert kwargs["grid_capacity"] == scenario.grid_capacity
        assert kwargs["current_grid_load"] == scenario.current_grid_load


def test_causal_order_and_actor_does_not_receive_future_actual(monkeypatch):
    events = []
    real_environment = experiment.EnergyManagementEnv

    class OrderedEnvironment(real_environment):
        def step(self, action, forecast, actual_demand_next, **kwargs):
            def reveal():
                events.append("actual")
                return actual_demand_next()

            result = super().step(action, forecast, reveal, **kwargs)
            events.append("reward")
            return result

    monkeypatch.setattr(experiment, "EnergyManagementEnv", OrderedEnvironment)
    scenario = _scenario(horizon=2)
    adapter = FakeAdapter(scenario.initial_demand, events)
    agent = FakeAgent(len(DEMO_STATIONS), events)
    _run(
        scenario,
        "mappo",
        forecast_method="hurdle_xgboost",
        adapter_factory=lambda: adapter,
        agent=agent,
    )

    expected_step_events = [
        "forecast",
        *("actor" for _ in DEMO_STATIONS),
        "actual",
        "reward",
        "advance",
    ]
    assert events[:len(expected_step_events)] == expected_step_events
    assert events[len(expected_step_events):] == expected_step_events
    first_station_observation = agent.observations[0]
    assert first_station_observation[0] == pytest.approx(11.0 / 120.0)
    assert first_station_observation[1] == pytest.approx(10.0 / 120.0)
    assert first_station_observation[1] != (
        scenario.actual_demand_steps[0]["Bercy"] / 120.0
    )


def test_metrics_have_consistent_error_and_energy_definitions():
    records = [
        {
            "forecast_error_kwh": 1.0,
            "actual_demand_kwh": 2.0,
            "hour": "hour-1",
            "renewable_available_kwh": 4.0,
            "renewable_used_kwh": 1.0,
            "served_energy_kwh": 1.0,
            "grid_used_kwh": 0.5,
            "peak_grid_load_kwh": 0.5,
            "unserved_energy_kwh": 1.0,
            "unused_energy_kwh": 0.25,
            "reward": -1.0,
        },
        {
            "forecast_error_kwh": -1.0,
            "actual_demand_kwh": 2.0,
            "hour": "hour-1",
            "renewable_available_kwh": 4.0,
            "renewable_used_kwh": 1.0,
            "served_energy_kwh": 2.0,
            "grid_used_kwh": 1.0,
            "peak_grid_load_kwh": 1.0,
            "unserved_energy_kwh": 0.0,
            "unused_energy_kwh": 0.5,
            "reward": 0.5,
        },
    ]
    metrics = experiment._metric_values(records)

    assert metrics["forecast_mae_kwh"] == pytest.approx(1.0)
    assert metrics["forecast_rmse_kwh"] == pytest.approx(1.0)
    assert metrics["forecast_wape"] == pytest.approx(50.0)
    assert metrics["forecast_bias_kwh"] == pytest.approx(0.0)
    assert metrics["served_energy_percentage"] == pytest.approx(75.0)
    assert metrics["renewable_utilization"] == pytest.approx(0.5)
    assert metrics["grid_energy_consumed_kwh"] == pytest.approx(1.5)
    assert metrics["peak_grid_load_kwh"] == pytest.approx(1.5)
    assert metrics["unserved_energy_kwh"] == pytest.approx(1.0)
    assert metrics["unused_energy_kwh"] == pytest.approx(0.75)
    assert metrics["episode_reward"] == pytest.approx(-0.5)


def test_fixed_seed_evaluation_is_deterministic():
    scenario = _scenario()
    first, _ = _run(scenario, "mappo", seed=17)
    second, _ = _run(scenario, "mappo", seed=17)

    assert first == second


def test_scenario_generation_is_reproducible_for_a_fixed_seed(monkeypatch):
    class ResettableAdapter:
        def reset(self):
            return {}

    def seeded_scenario(adapter, horizon, rng, **kwargs):
        value = float(rng.integers(0, 1000))
        station_ids = tuple(DEMO_STATIONS)
        initial = {station: 10.0 for station in station_ids}
        actuals = tuple(
            {station: value for station in station_ids}
            for _ in range(horizon)
        )
        starts = tuple(
            {station: () for station in station_ids}
            for _ in range(horizon)
        )
        return HurdleEpisodeScenario(
            initial_demand=initial,
            start_hour=pd.Timestamp("2025-01-01T00:00:00Z"),
            actual_demand_steps=actuals,
            session_starts_steps=starts,
            renewable_available=kwargs["renewable_available"],
            grid_capacity=kwargs["grid_capacity"],
        )

    monkeypatch.setattr(
        hurdle_experiment, "generate_session_scenario", seeded_scenario
    )
    arguments = {
        "adapter": ResettableAdapter(),
        "count": 3,
        "horizon": 2,
        "renewable_available": 100.0,
        "grid_capacity": 350.0,
    }
    first = hurdle_experiment.generate_synthetic_scenarios(
        rng=np.random.default_rng(42), **arguments
    )
    second = hurdle_experiment.generate_synthetic_scenarios(
        rng=np.random.default_rng(42), **arguments
    )

    assert [
        scenario.actual_demand_steps for scenario in first
    ] == [
        scenario.actual_demand_steps for scenario in second
    ]


def test_checkpoint_loading_reports_missing_and_incompatible_checkpoints(
    tmp_path, monkeypatch
):
    environment_config = experiment._environment_config()
    with pytest.raises(FileNotFoundError, match="checkpoint does not exist"):
        experiment._load_checkpoint(tmp_path / "missing.pt", environment_config)

    invalid_checkpoint = tmp_path / "invalid.pt"
    invalid_checkpoint.write_bytes(b"not-a-checkpoint")

    class IncompatibleAgent:
        num_agents = len(environment_config.station_ids)
        observation_size = 3
        action_size = 2

    monkeypatch.setattr(
        experiment.MAPPO,
        "load_checkpoint",
        classmethod(lambda cls, *args, **kwargs: (
            IncompatibleAgent(),
            {"training_config": {}},
        )),
    )
    with pytest.raises(ValueError, match="dimensions"):
        experiment._load_checkpoint(invalid_checkpoint, environment_config)


def test_missing_hurdle_artifacts_fail_explicitly(tmp_path):
    factory = experiment._adapter_factory(tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing artifacts"):
        factory()


def test_paired_comparisons_match_identical_scenario_keys():
    rows = []
    for configuration, value in (
        ("persistence_proportional", 5.0),
        ("persistence_mappo", 3.0),
        ("hurdle_xgboost_proportional", 4.0),
        ("hurdle_xgboost_mappo", 1.0),
    ):
        forecast, policy = configuration.rsplit("_", 1)
        for seed in (1, 2):
            rows.append({
                "seed": seed,
                "scenario_id": f"scenario-{seed}",
                "forecast_method": forecast,
                "allocation_policy": policy,
                **{metric: value for metric in experiment.EPISODE_METRICS},
            })

    comparisons = experiment._paired_comparison_rows(
        rows,
        bootstrap_resamples=100,
        confidence_level=0.95,
    )
    comparison = next(
        row for row in comparisons
        if row["configuration_left"] == "persistence_proportional"
        and row["configuration_right"] == "persistence_mappo"
        and row["metric"] == "episode_reward"
    )

    assert comparison["paired_scenario_count"] == 2
    assert comparison["mean_difference_left_minus_right"] == pytest.approx(2.0)
    assert comparison["difference_ci_lower"] == pytest.approx(2.0)
    assert comparison["difference_ci_upper"] == pytest.approx(2.0)


def test_end_to_end_writes_paired_outputs_and_refuses_overwrite(
    tmp_path, monkeypatch
):
    checkpoint_path = tmp_path / "policy.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    model_directory = tmp_path / "model"
    model_directory.mkdir()
    for filename in (
        "clf.ubj",
        "reg.ubj",
        "columns.json",
        "meta.json",
        "entity_stats.csv",
        "warmup_hourly.parquet",
        "warmup_sessions.parquet",
    ):
        (model_directory / filename).write_text(filename, encoding="utf-8")
    def adapter_factory():
        adapter = FakeAdapter(_scenario().initial_demand)
        adapter.artifact_directory = model_directory
        return adapter

    monkeypatch.setattr(
        experiment,
        "_load_checkpoint",
        lambda path, config: (
            FakeAgent(len(config.station_ids)),
            {"training_config": {"forecast_source": "persistence"}},
        ),
    )
    monkeypatch.setattr(experiment, "_adapter_factory", lambda path: adapter_factory)
    monkeypatch.setattr(experiment, "_validate_warmup", lambda adapter: None)
    monkeypatch.setattr(
        experiment, "generate_synthetic_scenarios",
        lambda adapter, count, horizon, rng, **kwargs: [_scenario(horizon)],
    )
    output_directory = tmp_path / "factorial-output"
    config = experiment.FactorialRunConfig(
        seeds=(1, 2),
        scenarios_per_seed=1,
        horizon=2,
        checkpoint_path=str(checkpoint_path),
        model_artifact_directory=str(model_directory),
        output_directory=str(output_directory),
        bootstrap_resamples=20,
    )

    result = experiment.run_factorial_experiment(config)

    assert result == output_directory
    with (result / "hourly_station_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        hourly = list(csv.DictReader(stream))
    with (result / "scenario_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        scenarios = list(csv.DictReader(stream))
    metadata = json.loads((result / "experiment_config.json").read_text())
    assert len(hourly) == 2 * 4 * 2 * len(DEMO_STATIONS)
    assert len(scenarios) == 2 * 4
    assert metadata["inference_only"] is True
    assert metadata["warmup_duration_hours"] == 336
    assert metadata["evaluation_start_by_seed_utc"]["1"] == (
        "2025-01-01T01:00:00+00:00"
    )
    with pytest.raises(FileExistsError, match="already exists"):
        experiment.run_factorial_experiment(config)
