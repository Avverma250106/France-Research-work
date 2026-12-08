import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pipeline as P
from marl.config import DEMO_STATIONS
from marl.environment import OBSERVATION_FIELDS
from sim.engine import Engine
from sim.model_service import CANDIDATE_ART, load_forecast_model
from sim.server import _boot


def test_auto_selection_uses_candidate_only_for_synthetic_paris(monkeypatch):
    monkeypatch.delenv("SIM_FORECAST_MODEL", raising=False)

    candidate = load_forecast_model("paris", "synthetic")
    original = load_forecast_model("boulder", "osm")

    assert candidate.model_selection == "synthetic_candidate"
    assert candidate.art == CANDIDATE_ART
    assert candidate.public_metadata()["candidate_id"] == (
        "stage10_synthetic_domain_hurdle_v1"
    )
    assert original.model_selection == "original"
    assert original.art == Path("artifacts")


def test_candidate_selection_rejects_non_synthetic_modes():
    with pytest.raises(ValueError, match="only for synthetic Paris"):
        load_forecast_model("paris", "osm", selection="synthetic_candidate")


def test_actual_engine_forecast_reaches_correct_six_mappo_observations(
    monkeypatch,
):
    monkeypatch.setenv("SIM_FORECAST_MODEL", "auto")
    monkeypatch.setenv("SIM_STATION_MODE", "synthetic")
    monkeypatch.setenv("SIM_DATASET", "paris")

    model, engine = _boot()
    assert model.model_selection == "synthetic_candidate"
    assert engine.model is model
    assert engine.model_metadata["candidate_id"] == (
        "stage10_synthetic_domain_hurdle_v1"
    )

    calls = []
    model_predict = model.predict

    def record_predict(rows):
        prediction, probability = model_predict(rows)
        calls.append((rows.copy(), prediction.copy(), probability.copy()))
        return prediction, probability

    monkeypatch.setattr(model, "predict", record_predict)
    observed_by_agent = {}
    agent = engine.mappo.agent
    act_local = agent.act_local

    def record_observation(index, observation, *, deterministic=True):
        observed_by_agent[index] = np.asarray(observation).copy()
        return act_local(index, observation, deterministic=deterministic)

    monkeypatch.setattr(agent, "act_local", record_observation)
    first_frame = engine._close_hour()

    assert len(calls) == 2  # completed-hour diagnostic plus causal T+1 forecast
    rows, entity_predictions, probabilities = calls[-1]
    target_hour = pd.Timestamp(first_frame["forecast_timestamp"])
    assert pd.to_datetime(rows["hour"], utc=True).eq(target_hour).all()
    assert rows["kwh_allocated"].eq(0.0).all()
    assert "kwh_allocated" not in model.columns
    assert len(rows) == len(DEMO_STATIONS) == engine.mappo.agent.num_agents
    assert np.isfinite(entity_predictions).all()
    assert np.isfinite(probabilities).all()
    P.validate_forecast_feature_leakage(rows)

    by_entity = dict(zip(rows["entity_id"].astype(str), entity_predictions))
    expected_forecast = engine._distribute_profile_demand(by_entity)
    forecast = first_frame["mappo"]["forecast_demand"]
    assert forecast == pytest.approx(expected_forecast)
    assert engine.mappo.environment._current_forecast == forecast
    assert set(forecast) == set(engine.mappo.station_ids)
    assert set(observed_by_agent) == set(range(6))

    predicted_index = OBSERVATION_FIELDS.index("predicted_demand")
    renewable_index = OBSERVATION_FIELDS.index("renewable_available")
    for index, station_id in enumerate(engine.mappo.station_ids):
        observation = observed_by_agent[index]
        capacity = engine.mappo.capacities[station_id]
        assert observation[predicted_index] == pytest.approx(
            forecast[station_id] / max(capacity, 1.0)
        )
        assert observation[renewable_index] == pytest.approx(
            first_frame["mappo"]["renewable_availability_kwh"] / 100.0
        )

    plan = first_frame["mappo"]["next_hour_plan"]
    assert set(plan) == set(engine.mappo.station_ids)
    assert all(
        set(action) == {"renewable", "grid"}
        and np.isfinite(list(action.values())).all()
        for action in plan.values()
    )

    second_frame = engine._close_hour()
    completed = second_frame["allocation"]["metrics"]
    assert second_frame["completed_status"]["available"] is True
    assert completed["forecast"] == pytest.approx(forecast)
    assert set(completed["actual_demand"]) == set(engine.mappo.station_ids)
    assert np.isfinite(completed["global_reward"])
    assert set(completed["reward_components"]) == set(engine.mappo.station_ids)
    assert completed["infrastructure_validation"]["topology_valid"] is True


def test_candidate_preprocessing_contract_matches_saved_metadata():
    model = load_forecast_model("paris", "synthetic", selection="synthetic_candidate")
    metadata = json.loads((CANDIDATE_ART / "meta.json").read_text(encoding="utf-8"))
    columns = json.loads((CANDIDATE_ART / "columns.json").read_text(encoding="utf-8"))

    assert type(model.clf).__name__ == "XGBClassifier"
    assert type(model.reg).__name__ == "XGBRegressor"
    assert model.columns == columns == metadata["feature_columns"]
    assert len(model.columns) == metadata["n_features"] == 50
    assert metadata["feature_pipeline"] == (
        "existing pipeline.py and session_to_hourly.py"
    )
    assert metadata["original_feature_contract_preserved"] is True
    assert set(metadata["station_entities"]) == {
        station["entity_id"] for station in DEMO_STATIONS.values()
    }
