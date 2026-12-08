"""Loads the trained hurdle model and serves predictions.

The column order is read from artifacts/columns.json and applied with
design_matrix(..., columns=...). Re-deriving it at serve time with get_dummies
can silently reorder or drop features.
"""

import json
import os
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

import pipeline as P

ART = Path("artifacts")
CANDIDATE_ART = Path("artifacts/forecast_improvements/stage10_synthetic_adaptation")
CANDIDATE_ID = "stage10_synthetic_domain_hurdle_v1"
FORECAST_MODEL_CHOICES = {"auto", "original", "synthetic_candidate"}
OPERATING_MODES = {"validated_forecast", "exploratory_out_of_domain"}


class ModelService:
    def __init__(self, art=ART, *, operating_mode="exploratory_out_of_domain"):
        if operating_mode not in OPERATING_MODES:
            raise ValueError(
                f"operating_mode must be one of {sorted(OPERATING_MODES)}."
            )
        self.art = Path(art)
        missing = [f for f in ("clf.ubj", "reg.ubj", "columns.json", "meta.json")
                   if not (self.art / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing artifacts {missing} in {self.art}/. Run: python3 train_for_sim.py"
            )
        self.clf = XGBClassifier()
        self.clf.load_model(self.art / "clf.ubj")
        self.reg = XGBRegressor()
        self.reg.load_model(self.art / "reg.ubj")
        self.columns = json.loads((self.art / "columns.json").read_text())
        self.meta = json.loads((self.art / "meta.json").read_text())
        self.entity_stats = pd.read_csv(self.art / "entity_stats.csv")
        self.global_mean = float(self.meta["global_mean"])
        if len(self.columns) != int(self.meta.get("n_features", len(self.columns))):
            raise ValueError("Artifact feature count does not match meta.json.")
        expected_dummies = {
            f"{column}_{category}"
            for column, categories in P.SAVED_ARTIFACT_CATEGORICAL_VOCAB.items()
            for category in categories[1:]
        }
        saved_dummies = {
            name for name in self.columns
            if name.startswith(("source_dataset_", "region_"))
        }
        if saved_dummies != expected_dummies:
            raise ValueError(
                "Saved feature columns do not match the known categorical "
                "training vocabulary."
            )
        self.operating_mode = operating_mode
        self.target_contract_status = str(
            self.meta.get("target_contract_status", "unknown")
        )
        self.model_name = str(self.meta.get("model_name", "Hurdle-XGBoost"))
        self.candidate_id = self.meta.get("candidate_id")
        self.model_selection = (
            "synthetic_candidate" if self.candidate_id == CANDIDATE_ID else "original"
        )
        if self.operating_mode == "validated_forecast" and not (
            self.target_contract_status == "verified"
            and self.meta.get("target_mode") == "forecast"
        ):
            raise ValueError(
                "validated_forecast requires independently verified forecast "
                "target-contract metadata."
            )

    @property
    def data_source(self):
        return self.meta.get("data_source", "unknown")

    @property
    def target_mode(self):
        return self.meta.get("target_mode", "unknown")

    @property
    def domain_shift_warning(self):
        if self.operating_mode != "exploratory_out_of_domain":
            return None
        if self.candidate_id == CANDIDATE_ID:
            return (
                "Simulator-specific candidate trained on sim.synth-generated Paris "
                "station data only; it is not validated on measured Paris data."
            )
        warning = (
            "Exploratory out-of-domain inference only: synthetic Paris station "
            "entities are not represented in the model's training entities."
        )
        if not (
            self.target_contract_status == "verified"
            and self.meta.get("target_mode") == "forecast"
        ):
            warning += (
                " The saved target contract is unknown; do not interpret outputs "
                "as validated T+1 forecasts."
            )
        return warning

    def public_metadata(self):
        return {
            "model_name": self.model_name,
            "training_data_source": self.data_source,
            "operating_mode": self.operating_mode,
            "target_contract_status": self.target_contract_status,
            "domain_shift_warning": self.domain_shift_warning,
            "model_selection": self.model_selection,
            "candidate_id": self.candidate_id,
        }

    def entity_statistics_provenance(self, entity_ids):
        stats = self.entity_stats.set_index("entity_id")
        result = {}
        for entity_id in entity_ids:
            entity_id = str(entity_id)
            if entity_id in stats.index:
                row = stats.loc[entity_id]
                result[entity_id] = {
                    "source": "entity_statistics",
                    "entity_mean_kwh": float(row["entity_mean_kwh"]),
                    "entity_std_kwh": float(row["entity_std_kwh"]),
                    "entity_max_kwh": float(row["entity_max_kwh"]),
                }
            else:
                result[entity_id] = {
                    "source": "global_fallback",
                    "entity_mean_kwh": self.global_mean,
                    "entity_std_kwh": 0.0,
                    "entity_max_kwh": self.global_mean,
                }
        return result

    def predict(self, feature_rows: pd.DataFrame):
        """feature_rows: output of the shared pipeline, one row per entity."""
        df = P.attach_entity_stats(feature_rows, self.entity_stats, self.global_mean)
        X = P.design_matrix(
            df,
            columns=self.columns,
            categorical_vocab=P.SAVED_ARTIFACT_CATEGORICAL_VOCAB,
        )
        if list(X.columns) != list(self.columns):
            raise ValueError("Inference matrix does not match the saved feature schema.")
        pred, prob = P.hurdle_predict(self.clf, self.reg, X)
        return pred, prob


def load_forecast_model(
    dataset: str,
    station_mode: str,
    *,
    selection: str | None = None,
    original_artifact_directory: str | Path = ART,
    candidate_artifact_directory: str | Path = CANDIDATE_ART,
) -> ModelService:
    """Load the selected model without mixing candidate and original artifacts."""
    dataset = str(dataset).strip().lower()
    station_mode = str(station_mode).strip().lower()
    requested = str(
        selection if selection is not None
        else os.environ.get("SIM_FORECAST_MODEL", "auto")
    ).strip().lower()
    if requested not in FORECAST_MODEL_CHOICES:
        raise ValueError(
            "SIM_FORECAST_MODEL must be one of "
            f"{sorted(FORECAST_MODEL_CHOICES)}; received {requested!r}."
        )

    candidate_is_compatible = dataset == "paris" and station_mode == "synthetic"
    selected = requested
    if selected == "auto":
        selected = "synthetic_candidate" if candidate_is_compatible else "original"
    if selected == "synthetic_candidate" and not candidate_is_compatible:
        raise ValueError(
            "The synthetic-domain candidate is supported only for synthetic Paris; "
            "select SIM_FORECAST_MODEL=original for other modes."
        )

    if selected == "original":
        model = ModelService(
            original_artifact_directory,
            operating_mode="exploratory_out_of_domain",
        )
    else:
        model = ModelService(
            candidate_artifact_directory,
            operating_mode="exploratory_out_of_domain",
        )
        metadata = model.meta
        expected_entities = {
            "paris_batignolles",
            "paris_bercy",
            "paris_ivry",
            "paris_la_defense",
            "paris_montparnasse",
            "paris_republique",
        }
        if (
            metadata.get("candidate_id") != CANDIDATE_ID
            or metadata.get("target_contract_status")
            != "verified_for_synthetic_simulation"
            or metadata.get("target_mode") != "next_hour_synthetic_simulation"
            or metadata.get("feature_pipeline")
            != "existing pipeline.py and session_to_hourly.py"
            or metadata.get("original_feature_contract_preserved") is not True
            or list(metadata.get("feature_columns", ())) != model.columns
            or int(metadata.get("n_features", -1)) != len(model.columns)
            or set(metadata.get("station_entities", ())) != expected_entities
        ):
            raise ValueError(
                "Synthetic candidate metadata does not match the verified "
                "Stage 10 feature, target, or station contract."
            )
    model.model_selection = selected
    return model
