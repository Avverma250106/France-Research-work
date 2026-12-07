import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import pipeline
from marl.config import DEMO_STATIONS
from marl.hurdle_experiment import HurdleForecastAdapter
from sim.features_rt import FeatureBuffer
from sim.model_service import ModelService
from sim.synthetic_warmup import generate_synthetic_warmup


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
STATION_TO_ENTITY = {
    station_id: spec["entity_id"] for station_id, spec in DEMO_STATIONS.items()
}


def _saved_category_columns():
    return [
        f"{column}_{category}"
        for column, categories in pipeline.SAVED_ARTIFACT_CATEGORICAL_VOCAB.items()
        for category in categories[1:]
    ]


def test_saved_category_vocabulary_encodes_paris_and_france_exactly():
    rows = pd.DataFrame(
        {
            "source_dataset": ["paris"],
            "region": ["France"],
            "entity_id": ["paris_bercy"],
            "hour": [pd.Timestamp("2025-01-06T00:00:00Z")],
            "kwh_allocated": [0.0],
        }
    )
    matrix = pipeline.design_matrix(
        rows,
        columns=_saved_category_columns(),
        categorical_vocab=pipeline.SAVED_ARTIFACT_CATEGORICAL_VOCAB,
    )

    assert matrix.loc[0, "source_dataset_paris"] == 1.0
    assert matrix.loc[0, "region_France"] == 1.0
    assert matrix.filter(like="source_dataset_").sum(axis=1).tolist() == [1.0]
    assert matrix.filter(like="region_").sum(axis=1).tolist() == [1.0]


@pytest.mark.parametrize(
    "column,value",
    [("source_dataset", "synthetic"), ("region", None)],
)
def test_saved_category_encoding_rejects_unknown_or_missing_values(column, value):
    rows = pd.DataFrame(
        {
            "source_dataset": ["paris"],
            "region": ["France"],
            "entity_id": ["paris_bercy"],
            "hour": [pd.Timestamp("2025-01-06T00:00:00Z")],
            "kwh_allocated": [0.0],
        }
    )
    rows.loc[0, column] = value
    with pytest.raises(ValueError):
        pipeline.design_matrix(
            rows,
            columns=_saved_category_columns(),
            categorical_vocab=pipeline.SAVED_ARTIFACT_CATEGORICAL_VOCAB,
        )


def test_each_synthetic_station_is_labelled_with_global_entity_fallback():
    service = ModelService.__new__(ModelService)
    service.entity_stats = pd.DataFrame(
        {
            "entity_id": ["palo_alto"],
            "entity_mean_kwh": [27.5],
            "entity_std_kwh": [31.6],
            "entity_max_kwh": [182.1],
        }
    )
    service.global_mean = 20.686217616371938

    provenance = service.entity_statistics_provenance(STATION_TO_ENTITY.values())

    assert set(provenance) == set(STATION_TO_ENTITY.values())
    for stats in provenance.values():
        assert stats == {
            "source": "global_fallback",
            "entity_mean_kwh": service.global_mean,
            "entity_std_kwh": 0.0,
            "entity_max_kwh": service.global_mean,
        }


def test_synthetic_warmup_is_reproducible_complete_and_pre_evaluation_only():
    first = generate_synthetic_warmup(STATION_TO_ENTITY.values(), seed=928)
    second = generate_synthetic_warmup(STATION_TO_ENTITY.values(), seed=928)
    evaluation_start = pd.Timestamp(first.metadata["evaluation_start"])

    assert first.metadata == second.metadata
    pd.testing.assert_frame_equal(first.hourly, second.hourly)
    pd.testing.assert_frame_equal(first.sessions, second.sessions)
    assert first.metadata["hours_per_station"] == 336
    assert first.metadata["seed"] == 928
    assert not first.metadata["overlaps_evaluation"]
    assert set(first.hourly["entity_id"]) == set(STATION_TO_ENTITY.values())
    for _, station in first.hourly.groupby("entity_id"):
        hours = pd.to_datetime(station["hour"], utc=True).sort_values()
        assert len(hours) == 336
        assert hours.diff().dropna().eq(pd.Timedelta(hours=1)).all()
        assert hours.iloc[-1] == evaluation_start - pd.Timedelta(hours=1)
    if not first.sessions.empty:
        starts = pd.to_datetime(first.sessions["connect_time_utc"], utc=True)
        ends = pd.to_datetime(first.sessions["charge_end_time_utc"], utc=True)
        assert (starts < evaluation_start).all()
        assert (ends <= evaluation_start).all()


class RecordingModel:
    data_source = "real"
    target_contract_status = "unknown"
    meta = {"data_source": "real"}

    def __init__(self):
        self.rows = None

    def predict(self, rows):
        self.rows = rows.copy()
        return np.full(len(rows), 7.0), np.full(len(rows), 0.5)


def test_exploratory_adapter_uses_causal_rows_and_labels_unknown_contract():
    model = RecordingModel()
    adapter = HurdleForecastAdapter(tuple(DEMO_STATIONS), model=model)

    forecast = adapter.forecast(adapter.current_demand)

    assert set(forecast) == set(DEMO_STATIONS)
    assert set(model.rows["entity_id"]) == set(STATION_TO_ENTITY.values())
    assert model.rows["source_dataset"].eq("paris").all()
    assert model.rows["region"].eq("France").all()
    assert model.rows["target"].isna().all()
    assert "sessions_started" not in model.rows
    assert "sessions_started_lag24h" in model.rows
    assert pd.to_datetime(model.rows["hour"], utc=True).eq(
        adapter.current_hour + pd.Timedelta(hours=1)
    ).all()
    metadata = adapter.public_metadata()
    assert metadata["operating_mode"] == "exploratory_out_of_domain"
    assert metadata["target_contract_status"] == "unknown"
    assert metadata["forecast_timestamp"] == (
        adapter.current_hour + pd.Timedelta(hours=1)
    ).isoformat()
    assert metadata["warmup"]["seed"] == 2026


def test_adapter_rejects_unverified_artifacts_in_validated_mode():
    with pytest.raises(ValueError, match="independently verified"):
        HurdleForecastAdapter(
            tuple(DEMO_STATIONS),
            model=RecordingModel(),
            operating_mode="validated_forecast",
        )


def test_real_artifact_and_mappo_checkpoint_hashes_are_unchanged():
    files = [
        ARTIFACTS / name
        for name in (
            "clf.ubj",
            "reg.ubj",
            "columns.json",
            "meta.json",
            "entity_stats.csv",
        )
    ]
    checkpoint = ARTIFACTS / "marl" / "mappo_final.pt"
    if not all(path.is_file() for path in files) or not checkpoint.is_file():
        pytest.skip("Local model artifacts or MAPPO checkpoint are not available.")
    files.append(checkpoint)

    def hashes():
        return {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        }

    before = hashes()
    service = ModelService()
    warmup = generate_synthetic_warmup(STATION_TO_ENTITY.values())
    buffer = FeatureBuffer(
        list(STATION_TO_ENTITY.values()), source_dataset="paris", region="France"
    )
    buffer.warm(warmup.hourly, warmup.sessions)
    rows = buffer.feature_rows_for_next_hour()
    assert rows is not None
    prediction, probability = service.predict(rows)
    assert len(prediction) == len(probability) == 6
    assert np.isfinite(prediction).all()
    assert np.isfinite(probability).all()
    assert len(service.columns) == 50
    assert hashes() == before


def test_root_artifacts_do_not_claim_a_missing_target_contract():
    if not (ARTIFACTS / "clf.ubj").is_file():
        pytest.skip("Local Hurdle model artifacts are not available.")
    service = ModelService()

    assert service.data_source == "real"
    assert service.target_mode == "unknown"
    assert service.target_contract_status == "unknown"
    with pytest.raises(ValueError, match="independently verified"):
        ModelService(operating_mode="validated_forecast")


def test_six_agent_mappo_accepts_exploratory_forecasts_without_checkpoint_changes():
    checkpoint = ARTIFACTS / "marl" / "mappo_final.pt"
    if not checkpoint.is_file():
        pytest.skip("Local MAPPO checkpoint is not available.")
    from sim.mappo_runtime import MAPPOController

    stations = [
        {
            "id": station_id,
            "entity_id": spec["entity_id"],
            "rated_kw": 7.4,
            "n_points": 1,
        }
        for station_id, spec in DEMO_STATIONS.items()
    ]
    metadata = ModelService().public_metadata()
    controller = MAPPOController(stations, model_metadata=metadata)
    current = {station_id: 8.0 for station_id in DEMO_STATIONS}
    forecast = {station_id: 9.0 for station_id in DEMO_STATIONS}

    action = controller.plan_action(current, forecast)
    result = controller.advance(current, forecast)

    assert len(controller.station_ids) == 6
    assert set(action) == set(DEMO_STATIONS)
    assert set(result["station_ids"]) == set(DEMO_STATIONS)
    assert result["model_metadata"]["operating_mode"] == (
        "exploratory_out_of_domain"
    )


def test_synthetic_engine_uses_warmup_and_forecasts_into_six_agent_mappo(monkeypatch):
    checkpoint = ARTIFACTS / "marl" / "mappo_final.pt"
    if not checkpoint.is_file() or not (ARTIFACTS / "clf.ubj").is_file():
        pytest.skip("Local Hurdle artifacts or MAPPO checkpoint are not available.")
    from sim.engine import Engine, RoadNetwork

    monkeypatch.setattr(RoadNetwork, "load", lambda: None)
    engine = Engine(ModelService())
    engine.set_allocation_strategy("mappo")
    current = engine._distribute_profile_demand(engine.last_actual)
    forecast = engine._forecast_next_station_demand()
    action, _ = engine._execute_strategy_step(current, forecast)

    assert engine.geography["warmup"]["source"] == "synthetic"
    assert engine.geography["warmup"]["seed"] == 2026
    assert engine.now == pd.Timestamp("2025-01-06T00:00:00Z")
    assert len(engine.mappo.station_ids) == 6
    assert set(forecast) == set(engine.mappo.station_ids)
    assert set(action) == set(engine.mappo.station_ids)
    assert engine.mappo._pending_forecast == forecast
    assert {
        row["entity_statistics"]["source"]
        for row in engine.station_identity.values()
    } == {"global_fallback"}
    assert {
        row["entity_id"] for row in engine.station_identity.values()
    } == set(STATION_TO_ENTITY.values())
    assert engine.model_metadata["target_contract_status"] == "unknown"


def test_synthetic_engine_keeps_observations_ready_across_hourly_steps(
    monkeypatch,
):
    if not (ARTIFACTS / "marl" / "mappo_final.pt").is_file() or not (
        ARTIFACTS / "clf.ubj"
    ).is_file():
        pytest.skip("Local Hurdle artifacts or MAPPO checkpoint are not available.")
    from sim.engine import Engine, RoadNetwork

    monkeypatch.setattr(RoadNetwork, "load", lambda: None)
    engine = Engine(ModelService())
    assert engine.allocation_strategy == "mappo"

    frames = []
    for _ in range(4):
        frame = engine._close_hour()
        assert frame is not None
        frames.append(frame)
        assert engine.mappo.environment._current_forecast is not None

    assert frames[0]["completed_status"] == {
        "available": False,
        "state": "waiting",
        "strategy": "mappo",
        "time_step": None,
    }
    completed = frames[1]
    assert completed["completed_status"] == {
        "available": True,
        "state": "completed",
        "strategy": "mappo",
        "time_step": 1,
    }
    station_energy = completed["allocation"]["metrics"]["station_energy"]
    assert set(station_energy) == set(engine.mappo.station_ids)
    assert sum(row["actual_demand"] for row in station_energy.values()) == pytest.approx(
        sum(row["energy_served"] + row["unserved_energy"] for row in station_energy.values())
    )
    assert sum(row["energy_served"] for row in station_energy.values()) == pytest.approx(
        completed["allocation"]["metrics"]["actual_energy_served"]
    )
    assert sum(row["unserved_energy"] for row in station_energy.values()) == pytest.approx(
        completed["allocation"]["metrics"]["actual_unserved"]
    )
    assert completed["completed_status"]["time_step"] == (
        completed["allocation"]["metrics"]["time_step"]
    )


def test_websocket_metadata_includes_identity_mode_warning_and_timestamp():
    from sim.server import _public_model_metadata

    engine = SimpleNamespace(
        model_metadata={
            "model_name": "Hurdle-XGBoost",
            "training_data_source": "real",
            "operating_mode": "exploratory_out_of_domain",
            "target_contract_status": "unknown",
            "domain_shift_warning": "Exploratory only.",
        },
        now=pd.Timestamp("2025-01-06T00:00:00Z"),
        station_identity={"Bercy": {"entity_id": "paris_bercy"}},
        geography={"warmup": {"seed": 2026}},
    )

    metadata = _public_model_metadata(engine)

    assert metadata["operating_mode"] == "exploratory_out_of_domain"
    assert metadata["target_contract_status"] == "unknown"
    assert metadata["domain_shift_warning"] == "Exploratory only."
    assert metadata["station_identity"]["Bercy"]["entity_id"] == "paris_bercy"
    assert metadata["forecast_timestamp"] == "2025-01-06T00:00:00+00:00"
