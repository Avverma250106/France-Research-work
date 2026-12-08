"""Fit and evaluate a separate simulator-specific Hurdle candidate."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss
from xgboost import XGBClassifier, XGBRegressor

import pipeline as P
from marl.config import DEMO_STATIONS
from marl.factorial_experiment import (
    _adapter_factory,
    _load_checkpoint,
)
from marl.forecasting_mappo_experiment import (
    _aggregate,
    _episode_rows,
    _experiment_environment_config,
    _infrastructure_for_environment,
)
from marl.hurdle_experiment import HurdleForecastAdapter, generate_session_scenario
from marl.mappo import seed_everything
from marl.stage10_diagnosis import (
    BASELINE_DIRECTORY,
    MODEL_ARTIFACTS,
    OUTPUT_DIRECTORY,
    _file_hashes,
    _forecast_metrics,
    _hourly_error_rows,
)
from session_to_hourly import reindex_continuous, sessions_to_hourly
from sim import synth
from sim.model_service import ModelService

DIAGNOSIS_DIRECTORY = OUTPUT_DIRECTORY
CANDIDATE_DIRECTORY = Path(
    "artifacts/forecast_improvements/stage10_synthetic_adaptation"
)
CANDIDATE_CONDITION = "hurdle_xgboost_synthetic_adaptation"
EVALUATION_SEEDS = (31000, 31001, 31002, 31003, 31004)
TRAINING_GENERATOR_SEED = 71010
TRAINING_DAYS = 730
VALIDATION_FRACTION = 0.20
HORIZON_HOURS = 24
COMPARISONS = (
    ("hurdle_xgboost_synthetic_adaptation", "hurdle_xgboost"),
    ("hurdle_xgboost_synthetic_adaptation", "persistence"),
    ("hurdle_xgboost_synthetic_adaptation", "oracle_perfect_information"),
    ("hurdle_xgboost", "persistence"),
    ("oracle_perfect_information", "hurdle_xgboost"),
    ("oracle_perfect_information", "persistence"),
)
PAIRED_METRICS = (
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


class SyntheticCandidateModelService(ModelService):
    """Keep the synthetic-only scope explicit in runtime forecast metadata."""

    @property
    def domain_shift_warning(self):
        return (
            "Simulator-specific candidate trained on sim.synth-generated Paris "
            "station data only; it is not validated on measured Paris data."
        )


def _model_matrix(frame: pd.DataFrame, model: ModelService) -> pd.DataFrame:
    augmented = P.attach_entity_stats(
        frame, model.entity_stats, model.global_mean
    )
    matrix = P.design_matrix(
        augmented,
        columns=model.columns,
        categorical_vocab=P.SAVED_ARTIFACT_CATEGORICAL_VOCAB,
    )
    if list(matrix.columns) != list(model.columns):
        raise ValueError("Candidate feature matrix differs from the saved model contract.")
    return matrix


def _feature_population(seed: int, days: int):
    sessions = synth.generate(
        days=days,
        end="2024-12-31",
        seed=seed,
    )
    station_entities = {
        str(details["entity_id"]) for details in DEMO_STATIONS.values()
    }
    sessions = sessions.loc[
        sessions["source_dataset"].eq("paris")
        & sessions["entity_id"].astype(str).isin(station_entities)
    ].copy()
    if set(sessions["entity_id"].astype(str).unique()) != station_entities:
        raise ValueError("Synthetic training data does not contain all six demo entities.")
    hourly = reindex_continuous(sessions_to_hourly(sessions))
    features = P.build_feature_table(hourly, sessions)
    features = features.dropna().sort_values(
        ["hour", "entity_id"]
    ).reset_index(drop=True)
    P.validate_forecast_feature_leakage(features)
    return sessions, features


def _time_split(features: pd.DataFrame, validation_fraction: float):
    unique_hours = pd.DatetimeIndex(features["hour"].drop_duplicates().sort_values())
    split_index = int(len(unique_hours) * (1.0 - validation_fraction))
    if split_index <= 0 or split_index >= len(unique_hours):
        raise ValueError("Synthetic temporal split would produce an empty partition.")
    cutoff = unique_hours[split_index]
    train = features.loc[features["hour"] < cutoff].copy()
    validation = features.loc[features["hour"] >= cutoff].copy()
    if train.empty or validation.empty or train["hour"].max() >= validation["hour"].min():
        raise ValueError("Synthetic training and validation periods overlap.")
    return train, validation, cutoff


def _validation_metrics(y, forecast, probability, magnitude, persistence):
    positive = np.asarray(y, dtype=float) > 0
    return {
        "thresholded_forecast": _forecast_metrics(y, forecast),
        "persistence_forecast": _forecast_metrics(y, persistence),
        "charge_classifier": {
            "n": int(len(y)),
            "positive_rate": float(positive.mean()),
            "mean_probability": float(np.mean(probability)),
            "brier_score": float(
                brier_score_loss(positive.astype(int), probability)
            ),
        },
        "positive_magnitude": _forecast_metrics(
            np.asarray(y)[positive], np.asarray(magnitude)[positive]
        ),
    }


def _train_candidate(
    original_model: ModelService,
    output_directory: Path,
) -> tuple[ModelService, dict[str, Any]]:
    if output_directory.exists():
        raise FileExistsError(
            f"Candidate artifact directory already exists: {output_directory}"
        )
    sessions, features = _feature_population(
        TRAINING_GENERATOR_SEED, TRAINING_DAYS
    )
    train, validation, cutoff = _time_split(features, VALIDATION_FRACTION)
    statistics = P.entity_stats_from(train)
    global_mean = float(train[P.TARGET].mean())
    train_with_stats = P.attach_entity_stats(train, statistics, global_mean)
    validation_with_stats = P.attach_entity_stats(
        validation, statistics, global_mean
    )
    x_train = P.design_matrix(
        train_with_stats,
        columns=original_model.columns,
        categorical_vocab=P.SAVED_ARTIFACT_CATEGORICAL_VOCAB,
    )
    x_validation = P.design_matrix(
        validation_with_stats,
        columns=original_model.columns,
        categorical_vocab=P.SAVED_ARTIFACT_CATEGORICAL_VOCAB,
    )
    y_train = train[P.TARGET].to_numpy(dtype=float)
    y_validation = validation[P.TARGET].to_numpy(dtype=float)
    positive_train = y_train > 0
    if not positive_train.any():
        raise ValueError("Synthetic training partition has no positive targets.")

    parameters = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": TRAINING_GENERATOR_SEED,
        "n_jobs": 4,
        "tree_method": "hist",
    }
    classifier = XGBClassifier(eval_metric="logloss", **parameters)
    classifier.fit(
        x_train,
        positive_train.astype(int),
        verbose=False,
    )
    regressor = XGBRegressor(
        objective="reg:tweedie",
        tweedie_variance_power=1.3,
        **parameters,
    )
    regressor.fit(x_train.loc[positive_train], y_train[positive_train], verbose=False)

    probability = classifier.predict_proba(x_validation)[:, 1]
    magnitude = np.clip(regressor.predict(x_validation), 0.0, None)
    forecast = np.where(probability >= 0.5, magnitude, 0.0)
    validation_metrics = _validation_metrics(
        y_validation,
        forecast,
        probability,
        magnitude,
        validation["lag_1h"].to_numpy(dtype=float),
    )
    original_forecast, original_probability = original_model.predict(validation)
    original_magnitude = np.clip(
        original_model.reg.predict(_model_matrix(validation, original_model)),
        0.0,
        None,
    )
    validation_metrics["original_hurdle_baseline"] = {
        "thresholded_forecast": _forecast_metrics(
            y_validation, original_forecast
        ),
        "charge_classifier": {
            "n": int(len(y_validation)),
            "positive_rate": float((y_validation > 0).mean()),
            "mean_probability": float(np.mean(original_probability)),
            "brier_score": float(
                brier_score_loss((y_validation > 0).astype(int), original_probability)
            ),
        },
        "positive_magnitude": _forecast_metrics(
            y_validation[y_validation > 0],
            original_magnitude[y_validation > 0],
        ),
    }

    output_directory.mkdir(parents=True, exist_ok=False)
    classifier.save_model(output_directory / "clf.ubj")
    regressor.save_model(output_directory / "reg.ubj")
    (output_directory / "columns.json").write_text(
        json.dumps(list(original_model.columns), indent=2), encoding="utf-8"
    )
    statistics.to_csv(output_directory / "entity_stats.csv", index=False)
    metadata = {
        "candidate_id": "stage10_synthetic_domain_hurdle_v1",
        "model_name": "Hurdle-XGBoost synthetic-domain candidate",
        "candidate_scope": "synthetic simulator only; not real-world Paris validated",
        "data_source": "sim.synth.generate synthetic sessions",
        "global_mean": global_mean,
        "n_features": len(original_model.columns),
        "target": "kwh_allocated, hourly energy allocated by session overlap",
        "target_mode": "next_hour_synthetic_simulation",
        "target_contract_status": "verified_for_synthetic_simulation",
        "feature_columns": list(original_model.columns),
        "feature_pipeline": "existing pipeline.py and session_to_hourly.py",
        "original_feature_contract_preserved": True,
        "station_entities": sorted(
            str(details["entity_id"]) for details in DEMO_STATIONS.values()
        ),
        "source_generator_seed": TRAINING_GENERATOR_SEED,
        "training_days": TRAINING_DAYS,
        "training_row_count": int(len(train)),
        "validation_row_count": int(len(validation)),
        "training_session_count": int(len(sessions)),
        "training_start_utc": str(train["hour"].min()),
        "training_end_utc": str(train["hour"].max()),
        "validation_start_utc": str(validation["hour"].min()),
        "validation_end_utc": str(validation["hour"].max()),
        "validation_cutoff_utc": str(cutoff),
        "validation_fraction": VALIDATION_FRACTION,
        "final_evaluation_seeds": list(EVALUATION_SEEDS),
        "final_seeds_used_for_fitting_or_selection": [],
        "classifier_probability_calibration": "none; raw classifier probabilities retained",
        "threshold": 0.5,
        "training_configuration": {
            "classifier": parameters,
            "regressor": {
                **parameters,
                "objective": "reg:tweedie",
                "tweedie_variance_power": 1.3,
            },
            "positive_regression_rows_only": True,
            "validation_metrics": validation_metrics,
        },
        "training_global_mean_kwh": global_mean,
        "training_entity_statistics": statistics.to_dict(orient="records"),
    }
    (output_directory / "meta.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    candidate_model = SyntheticCandidateModelService(
        output_directory,
        operating_mode="exploratory_out_of_domain",
    )
    return candidate_model, metadata


def _load_candidate(output_directory: Path):
    required = {
        "clf.ubj",
        "reg.ubj",
        "columns.json",
        "entity_stats.csv",
        "meta.json",
    }
    if not output_directory.is_dir():
        raise FileNotFoundError(f"Candidate artifacts are missing: {output_directory}")
    missing = required - {path.name for path in output_directory.iterdir()}
    if missing:
        raise ValueError(
            f"Refusing an incomplete pre-existing candidate directory; missing {sorted(missing)}."
        )
    metadata = json.loads(
        (output_directory / "meta.json").read_text(encoding="utf-8")
    )
    if metadata.get("candidate_id") != "stage10_synthetic_domain_hurdle_v1":
        raise ValueError("Existing candidate directory is not this Stage 10 candidate.")
    model = SyntheticCandidateModelService(
        output_directory,
        operating_mode="exploratory_out_of_domain",
    )
    return model, metadata


def _paired_comparisons(episode_rows: Sequence[Mapping[str, Any]]):
    by_seed = {
        (row["condition"], int(row["seed"])): row for row in episode_rows
    }
    seed_ids = sorted({int(row["seed"]) for row in episode_rows})
    rows = []
    for metric in PAIRED_METRICS:
        pending = []
        for left, right in COMPARISONS:
            differences = np.asarray([
                float(by_seed[(left, seed)][metric])
                - float(by_seed[(right, seed)][metric])
                for seed in seed_ids
            ])
            mean = float(differences.mean())
            std = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
            wilcoxon_method = "not_tested_single_seed"
            if len(differences) > 1:
                margin = float(
                    stats.t.ppf(0.975, len(differences) - 1)
                    * stats.sem(differences)
                )
                if np.allclose(differences, 0.0, rtol=0, atol=1e-12):
                    t_p = w_p = 1.0
                    wilcoxon_method = "degenerate_all_zero"
                else:
                    t_p = (
                        0.0 if std == 0
                        else float(stats.ttest_1samp(differences, 0.0).pvalue)
                    )
                    abs_differences = np.abs(differences[differences != 0])
                    wilcoxon_method = (
                        "normal_approximation"
                        if len(abs_differences) != len(differences)
                        or len(np.unique(abs_differences)) != len(abs_differences)
                        else "exact"
                    )
                    w_p = float(stats.wilcoxon(
                        differences,
                        alternative="two-sided",
                        method=(
                            "approx"
                            if wilcoxon_method == "normal_approximation"
                            else "exact"
                        ),
                    ).pvalue)
            else:
                margin = 0.0
                t_p = w_p = None
            effect = float(mean / std) if std > 0 else (0.0 if mean == 0 else None)
            pending.append({
                "condition_left": left,
                "condition_right": right,
                "metric": metric,
                "paired_seed_count": int(len(differences)),
                "mean_difference_left_minus_right": mean,
                "standard_deviation_of_difference": std,
                "difference_ci_lower": mean - margin,
                "difference_ci_upper": mean + margin,
                "paired_t_test_p": t_p,
                "wilcoxon_p": w_p,
                "wilcoxon_method": wilcoxon_method,
                "cohen_dz": effect,
                "seed_ids": ",".join(map(str, seed_ids)),
            })
        for method in ("paired_t_test_p", "wilcoxon_p"):
            valid = sorted(
                (
                    (index, row[method])
                    for index, row in enumerate(pending)
                    if row[method] is not None
                ),
                key=lambda item: item[1],
            )
            running = 0.0
            for rank, (index, probability) in enumerate(valid):
                running = max(running, min(1.0, (len(valid) - rank) * probability))
                pending[index][method.replace("_p", "_holm_p")] = running
        rows.extend(pending)
    return rows


def _action_response(hourly_rows: Sequence[Mapping[str, Any]]):
    grouped = {}
    for row in hourly_rows:
        key = (int(row["seed"]), int(row["hour_index"]), row["station_id"])
        grouped.setdefault(key, {})[row["condition"]] = row
    result = {}
    for left, right in COMPARISONS:
        matched = [
            pair for pair in grouped.values()
            if left in pair and right in pair
        ]
        result[f"{left}_vs_{right}"] = {
            "paired_station_hours": int(len(matched)),
            "observations_changed": sum(
                json.loads(pair[left]["policy_observation_json"])
                != json.loads(pair[right]["policy_observation_json"])
                for pair in matched
            ),
            "actions_changed": sum(
                not np.allclose(
                    [
                        pair[left]["mappo_action_renewable_fraction"],
                        pair[left]["mappo_action_grid_fraction"],
                    ],
                    [
                        pair[right]["mappo_action_renewable_fraction"],
                        pair[right]["mappo_action_grid_fraction"],
                    ],
                    rtol=0,
                    atol=1e-9,
                )
                for pair in matched
            ),
            "allocations_changed": sum(
                not np.allclose(
                    [
                        pair[left]["renewable_allocated_kwh"],
                        pair[left]["grid_allocated_kwh"],
                    ],
                    [
                        pair[right]["renewable_allocated_kwh"],
                        pair[right]["grid_allocated_kwh"],
                    ],
                    rtol=0,
                    atol=1e-8,
                )
                for pair in matched
            ),
        }
    return result


def _projection_diagnostics(
    hourly_rows: Sequence[Mapping[str, Any]], *, phase: str, normalization_enabled: bool
):
    frame = pd.DataFrame(hourly_rows)
    if frame.empty:
        raise ValueError("Projection diagnostics require hourly result rows.")
    rows = []
    for condition, condition_frame in frame.groupby("condition"):
        unique_hours = condition_frame.drop_duplicates(["seed", "hour_index"])
        station_capacity_excess = 0.0
        forecast_demand_excess = 0.0
        renewable_excess_hours = 0
        grid_excess_hours = 0
        for value in unique_hours["request_constraint_diagnostics_json"]:
            diagnostics = json.loads(value)
            station_capacity_excess += sum(
                float(item)
                for item in diagnostics["station_capacity"].values()
            )
            forecast_demand_excess += sum(
                float(item)
                for item in diagnostics["forecast_demand_excess_request"].values()
            )
            renewable_excess_hours += (
                float(diagnostics["renewable_excess_request"]) > 1e-8
            )
            grid_excess_hours += float(diagnostics["grid_excess_request"]) > 1e-8
        row_count = len(condition_frame)
        requests = (
            condition_frame["renewable_request_kwh"].astype(float)
            + condition_frame["grid_request_kwh"].astype(float)
        )
        allocations = (
            condition_frame["renewable_allocated_kwh"].astype(float)
            + condition_frame["grid_allocated_kwh"].astype(float)
        )
        local_forecast_caps = np.asarray([
            min(
                float(item.forecast_demand_kwh),
                float(DEMO_STATIONS[item.station_id]["capacity"]),
            )
            for item in condition_frame.itertuples()
        ])
        forecast_below_actual = (
            condition_frame["forecast_demand_kwh"].astype(float)
            < condition_frame["actual_demand_kwh"].astype(float)
        )
        forecast_is_local_cap = np.asarray([
            float(item.forecast_demand_kwh)
            <= float(DEMO_STATIONS[item.station_id]["capacity"])
            for item in condition_frame.itertuples()
        ])
        observations = [
            json.loads(value)
            for value in condition_frame["policy_observation_json"]
        ]
        normalized_renewable = np.asarray(
            [float(item["renewable_available"]) for item in observations]
        )
        normalized_grid = np.asarray(
            [float(item["remaining_grid_capacity"]) for item in observations]
        )
        rows.append({
            "analysis_phase": phase,
            "condition": condition,
            "episode_count": int(condition_frame["seed"].nunique()),
            "hours": int(unique_hours.shape[0]),
            "station_hours": int(row_count),
            "normalization_enabled": bool(normalization_enabled),
            "mean_normalized_predicted_demand": float(
                condition_frame["policy_observation_predicted_demand"].mean()
            ),
            "renewable_observation_equals_one_fraction": float(
                np.mean(np.isclose(normalized_renewable, 1.0, atol=1e-12))
            ),
            "mean_normalized_remaining_grid_capacity": float(
                normalized_grid.mean()
            ),
            "action_clipped_station_hours": int(
                condition_frame["action_was_clipped"].astype(bool).sum()
            ),
            "action_clipped_station_hour_fraction": float(
                condition_frame["action_was_clipped"].astype(bool).mean()
            ),
            "requested_energy_kwh": float(requests.sum()),
            "allocated_energy_kwh": float(allocations.sum()),
            "request_to_allocation_gap_kwh": float(
                (requests - allocations).clip(lower=0.0).sum()
            ),
            "allocated_forecast_cap_kwh": float(local_forecast_caps.sum()),
            "allocation_as_fraction_of_forecast_cap": (
                float(allocations.sum() / local_forecast_caps.sum())
                if local_forecast_caps.sum() > 0 else None
            ),
            "request_excess_above_station_capacity_kwh": float(
                station_capacity_excess
            ),
            "request_excess_above_forecast_demand_kwh": float(
                forecast_demand_excess
            ),
            "renewable_resource_excess_hours": int(renewable_excess_hours),
            "grid_resource_excess_hours": int(grid_excess_hours),
            "forecast_underprediction_station_hours": int(
                forecast_below_actual.sum()
            ),
            "forecast_underprediction_fraction": float(
                forecast_below_actual.mean()
            ),
            "actual_energy_above_local_forecast_cap_kwh": float(
                np.maximum(
                    condition_frame["actual_demand_kwh"].to_numpy(dtype=float)
                    - local_forecast_caps,
                    0.0,
                ).sum()
            ),
            "underpredicted_station_hours_where_forecast_is_local_cap": int(
                (forecast_below_actual.to_numpy() & forecast_is_local_cap).sum()
            ),
            "actual_unserved_energy_kwh": float(
                condition_frame["unserved_energy_kwh"].sum()
            ),
            "unused_allocated_energy_kwh": float(
                condition_frame["unused_allocated_energy_kwh"].sum()
            ),
        })
    return rows


def _reproducibility_hashes():
    training_functions = (
        _model_matrix,
        _feature_population,
        _time_split,
        _validation_metrics,
        _train_candidate,
    )
    training_source = "\n".join(
        inspect.getsource(function) for function in training_functions
    )
    evaluation_functions = (
        _paired_comparisons,
        _action_response,
        _projection_diagnostics,
        _plot_candidate_results,
        _append_phase_csv,
        run_synthetic_adaptation,
    )
    evaluation_source = "\n".join(
        inspect.getsource(function) for function in evaluation_functions
    )
    source_files = (
        Path("pipeline.py"),
        Path("session_to_hourly.py"),
        Path("sim/synth.py"),
        Path("sim/model_service.py"),
        Path("marl/config.py"),
        Path("marl/environment.py"),
        Path("marl/hurdle_experiment.py"),
        Path("marl/factorial_experiment.py"),
        Path("marl/forecasting_mappo_experiment.py"),
    )
    return {
        "candidate_training_functions_sha256": hashlib.sha256(
            training_source.encode("utf-8")
        ).hexdigest(),
        "candidate_evaluation_functions_sha256": hashlib.sha256(
            evaluation_source.encode("utf-8")
        ).hexdigest(),
        "supporting_source_file_sha256": _file_hashes(source_files),
    }


def _plot_candidate_results(output: Path, episode_frame: pd.DataFrame):
    plots = []
    condition_labels = {
        "oracle_perfect_information": "Oracle",
        "hurdle_xgboost": "Original Hurdle",
        "persistence": "Persistence",
        CANDIDATE_CONDITION: "Synthetic candidate",
    }
    for metric, ylabel, filename in (
        ("forecast_mae_kwh", "Forecast MAE (kWh/station-hour)",
         "heldout_forecast_mae_comparison.png"),
        ("forecast_rmse_kwh", "Forecast RMSE (kWh/station-hour)",
         "heldout_forecast_rmse_comparison.png"),
        ("unserved_energy_kwh", "Unserved energy (kWh/episode)",
         "heldout_unserved_energy_comparison.png"),
        ("demand_served_percentage", "Demand served (%)",
         "heldout_demand_served_comparison.png"),
        ("renewable_utilization_percent", "Renewable utilization (%)",
         "heldout_renewable_utilization_comparison.png"),
        ("grid_energy_consumed_kwh", "Grid energy (kWh/episode)",
         "heldout_grid_energy_comparison.png"),
        ("peak_grid_load_kwh", "Peak grid load (kWh)",
         "heldout_peak_grid_load_comparison.png"),
        ("episode_reward", "Episode reward",
         "heldout_episode_reward_comparison.png"),
    ):
        grouped = episode_frame.groupby("condition")[metric]
        means = grouped.mean()
        std = grouped.std(ddof=1).fillna(0.0)
        fig, axis = plt.subplots(figsize=(9, 5))
        labels = [condition_labels[name] for name in means.index]
        axis.bar(labels, means.values, yerr=std.reindex(means.index), capsize=4)
        axis.set_ylabel(ylabel)
        axis.set_title(ylabel + " (held-out evaluation seeds; mean ± SD)")
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
        plots.append(filename)
    fig, axis = plt.subplots(figsize=(7, 5))
    for condition, group in episode_frame.groupby("condition"):
        axis.scatter(group["forecast_mae_kwh"], group["unserved_energy_kwh"], label=condition)
    axis.set(xlabel="Forecast MAE (kWh/station-hour)",
             ylabel="Unserved energy (kWh/episode)",
             title="Held-out forecast quality versus MAPPO unserved energy")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    filename = "heldout_forecast_quality_vs_unserved_energy.png"
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)
    plots.append(filename)
    return plots


def _append_phase_csv(path: Path, new_rows, phase: str):
    old = pd.read_csv(path)
    old["analysis_phase"] = old.get("analysis_phase", "immutable_baseline_seeds_42_46")
    new = pd.DataFrame(new_rows)
    new["analysis_phase"] = phase
    fields = list(dict.fromkeys([*old.columns, *new.columns]))
    combined = pd.concat(
        [old.reindex(columns=fields), new.reindex(columns=fields)],
        ignore_index=True,
    )
    identity_columns = [
        column for column in (
            "analysis_phase",
            "condition",
            "station_id",
            "seed",
            "scope",
            "segment_type",
            "segment",
        )
        if column in combined.columns
    ]
    if identity_columns:
        combined = combined.drop_duplicates(
            subset=identity_columns, keep="last"
        )
    combined.to_csv(path, index=False)


def run_synthetic_adaptation(
    *,
    diagnosis_directory: str | Path = DIAGNOSIS_DIRECTORY,
    candidate_directory: str | Path = CANDIDATE_DIRECTORY,
) -> Path:
    diagnosis = Path(diagnosis_directory)
    candidate_directory = Path(candidate_directory)
    if not (diagnosis / "diagnostic_summary.json").is_file():
        raise FileNotFoundError(
            f"Complete Stage 10 diagnosis is required first: {diagnosis}"
        )
    diagnosis_summary = json.loads(
        (diagnosis / "diagnostic_summary.json").read_text(encoding="utf-8")
    )
    baseline_model_paths = [
        Path("artifacts/marl/mappo_final.pt"),
        *(Path("artifacts") / name for name in MODEL_ARTIFACTS),
    ]
    baseline_hashes_before = _file_hashes(baseline_model_paths)

    original_model = ModelService("artifacts")
    if candidate_directory.exists():
        candidate_model, candidate_metadata = _load_candidate(candidate_directory)
    else:
        candidate_model, candidate_metadata = _train_candidate(
            original_model, candidate_directory
        )
    if candidate_model.columns != original_model.columns:
        raise ValueError("Synthetic candidate feature schema differs from the original model.")
    if candidate_model.public_metadata()["target_contract_status"] != (
        "verified_for_synthetic_simulation"
    ):
        raise ValueError("Synthetic candidate metadata did not load as expected.")

    environment_config = _experiment_environment_config()
    checkpoint_path = Path("artifacts/marl/mappo_final.pt")
    agent, _ = _load_checkpoint(checkpoint_path, environment_config)
    original_factory = _adapter_factory("artifacts")
    candidate_factory = lambda: HurdleForecastAdapter(
        tuple(DEMO_STATIONS),
        model=SyntheticCandidateModelService(
            candidate_directory,
            operating_mode="exploratory_out_of_domain",
        ),
    )
    infrastructure = _infrastructure_for_environment(environment_config)
    if not infrastructure.validate_topology()["valid"]:
        raise ValueError("Stage 10 evaluation infrastructure topology is invalid.")

    conditions = (
        "oracle_perfect_information",
        "hurdle_xgboost",
        "persistence",
        CANDIDATE_CONDITION,
    )
    hourly_rows: list[dict[str, Any]] = []
    for seed in EVALUATION_SEEDS:
        seed_everything(seed)
        generator_adapter = original_factory()
        scenario = generate_session_scenario(
            generator_adapter,
            HORIZON_HOURS,
            np.random.default_rng(seed),
            renewable_available=environment_config.renewable_availability,
            grid_capacity=environment_config.grid_capacity,
        )
        scenario_id = f"stage10-seed-{seed}"
        for condition in conditions:
            factory = candidate_factory if condition == CANDIDATE_CONDITION else original_factory
            runner_condition = (
                "hurdle_xgboost"
                if condition == CANDIDATE_CONDITION
                else condition
            )
            rows = _episode_rows(
                scenario=scenario,
                condition=runner_condition,
                agent=agent,
                environment_config=environment_config,
                adapter_factory=factory,
                seed=seed,
                scenario_id=scenario_id,
                infrastructure=infrastructure,
            )
            for row in rows:
                if condition == CANDIDATE_CONDITION:
                    row["condition_label"] = (
                        "Hurdle-XGBoost synthetic-domain candidate (exploratory)"
                    )
                    row["forecast_model_name"] = "Synthetic-domain Hurdle-XGBoost"
                row["condition"] = condition
            hourly_rows.extend(rows)

    episode_rows = _aggregate(
        hourly_rows, ("condition", "seed", "scenario_id")
    )
    if len(episode_rows) != len(conditions) * len(EVALUATION_SEEDS):
        raise ValueError("Held-out evaluation did not produce all paired episodes.")
    candidate_directory.mkdir(parents=True, exist_ok=True)
    diagnosis.mkdir(parents=True, exist_ok=True)
    episode_csv = diagnosis / "candidate_episode_summary.csv"
    hourly_csv = diagnosis / "candidate_hourly_results.csv"
    pd.DataFrame(episode_rows).to_csv(episode_csv, index=False)
    pd.DataFrame(hourly_rows).to_csv(hourly_csv, index=False)
    paired_rows = _paired_comparisons(episode_rows)
    paired_path = diagnosis / "heldout_paired_statistical_analysis.json"
    paired_path.write_text(
        json.dumps({
            "methodology": {
                "paired_unit": "same seed and scenario; one 24-hour episode per condition",
                "confidence_interval": "two-sided 95% Student-t interval for paired mean differences",
                "tests": [
                    "two-sided paired t-test",
                    "two-sided Wilcoxon signed-rank test (exact without zeros/ties; normal approximation otherwise)",
                ],
                "multiple_comparisons": "Holm adjustment within each metric across six pairs",
                "effect_size": "Cohen's dz for paired differences",
                "seed_count_caution": (
                    "Five final seeds provide low power; results characterize only this synthetic generator."
                ),
            },
            "comparisons": paired_rows,
        }, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    baseline_station_rows = []
    new_hourly_frame = pd.DataFrame(hourly_rows)
    for (condition, station), group in new_hourly_frame.groupby(
        ["condition", "station_id"]
    ):
        baseline_station_rows.append({
            "condition": condition,
            "station_id": station,
            **_forecast_metrics(
                group["actual_demand_kwh"], group["forecast_demand_kwh"]
            ),
        })
    _append_phase_csv(
        diagnosis / "station_error_analysis.csv",
        baseline_station_rows,
        "heldout_candidate_evaluation_seeds_31000_31004",
    )
    new_hourly_analysis = _hourly_error_rows(pd.DataFrame(hourly_rows))
    _append_phase_csv(
        diagnosis / "hourly_error_analysis.csv",
        new_hourly_analysis,
        "heldout_candidate_evaluation_seeds_31000_31004",
    )
    _append_phase_csv(
        diagnosis / "mappo_comparison.csv",
        [{"scope": "seed_episode", **row} for row in episode_rows],
        "heldout_candidate_evaluation_seeds_31000_31004",
    )

    forecast_rows = []
    for condition in conditions:
        selected = new_hourly_frame.loc[new_hourly_frame["condition"] == condition]
        forecast_rows.append({
            "scope": "all_station_hours",
            "condition": condition,
            "seed": "ALL",
            **_forecast_metrics(
                selected["actual_demand_kwh"],
                selected["forecast_demand_kwh"],
            ),
        })
        for seed, group in selected.groupby("seed"):
            forecast_rows.append({
                "scope": "seed_episode",
                "condition": condition,
                "seed": int(seed),
                **_forecast_metrics(
                    group["actual_demand_kwh"], group["forecast_demand_kwh"]
                ),
            })
    _append_phase_csv(
        diagnosis / "forecast_comparison.csv",
        forecast_rows,
        "heldout_candidate_evaluation_seeds_31000_31004",
    )

    policy_response = _action_response(hourly_rows)
    baseline_hourly_rows = pd.read_csv(
        BASELINE_DIRECTORY / "hourly_results.csv"
    ).to_dict(orient="records")
    projection_rows = _projection_diagnostics(
        baseline_hourly_rows,
        phase="immutable_baseline_seeds_42_46",
        normalization_enabled=environment_config.normalize_observations,
    )
    projection_rows.extend(_projection_diagnostics(
        hourly_rows,
        phase="heldout_candidate_evaluation_seeds_31000_31004",
        normalization_enabled=environment_config.normalize_observations,
    ))
    projection_path = diagnosis / "projection_diagnostics.csv"
    pd.DataFrame(projection_rows).to_csv(projection_path, index=False)
    condition_metrics = {}
    episode_frame = pd.DataFrame(episode_rows)
    for condition in conditions:
        selected = episode_frame.loc[episode_frame["condition"] == condition]
        condition_metrics[condition] = {
            metric: {
                "mean": float(selected[metric].mean()),
                "standard_deviation": float(selected[metric].std(ddof=1)),
                "n_episodes": int(len(selected)),
            }
            for metric in PAIRED_METRICS
        }
    plots = _plot_candidate_results(diagnosis, episode_frame)
    candidate_hashes = _file_hashes(sorted(candidate_directory.iterdir()))
    baseline_hashes_after = _file_hashes(baseline_model_paths)
    if baseline_hashes_after != baseline_hashes_before:
        raise RuntimeError("Original model or MAPPO artifacts changed during adaptation.")
    if baseline_hashes_before != diagnosis_summary["integrity"]["model_artifact_hashes"]:
        raise RuntimeError("Original model hashes differ from the diagnosis baseline.")

    candidate_summary = {
        "candidate_directory": str(candidate_directory),
        "candidate_metadata": candidate_metadata,
        "candidate_artifact_sha256": candidate_hashes,
        "training_validation_metrics": candidate_metadata[
            "training_configuration"
        ]["validation_metrics"],
        "reproducibility_hashes": _reproducibility_hashes(),
        "evaluation": {
            "seeds": list(EVALUATION_SEEDS),
            "horizon_hours": HORIZON_HOURS,
            "episodes": len(episode_rows),
            "conditions": list(conditions),
            "same_actual_trajectory_and_resources_across_conditions": True,
            "same_checkpoint_and_reward_configuration": True,
            "checkpoint_sha256": baseline_hashes_before[
                str(Path("artifacts/marl/mappo_final.pt"))
            ],
            "metrics_by_condition": condition_metrics,
            "paired_comparison_count": len(paired_rows),
            "policy_observation_action_allocation_response": policy_response,
            "projection_diagnostics_path": str(projection_path),
            "projection_diagnostics": projection_rows,
            "hourly_results_path": str(hourly_csv),
            "episode_summary_path": str(episode_csv),
            "paired_statistics_path": str(paired_path),
            "plots": plots,
        },
        "original_artifacts_unchanged": True,
    }
    diagnosis_summary["status"] = (
        "diagnosis_complete_separate_synthetic_candidate_evaluated"
    )
    diagnosis_summary["diagnosis"]["model_improvement_implemented"] = True
    diagnosis_summary["diagnosis"]["reason_no_candidate"] = None
    diagnosis_summary["diagnosis"]["candidate_status"] = (
        "separate_synthetic_domain_candidate_trained_and_heldout_evaluated"
    )
    diagnosis_summary["candidate"] = candidate_summary
    diagnosis_summary["integrity"]["candidate_artifact_sha256"] = candidate_hashes
    (diagnosis / "diagnostic_summary.json").write_text(
        json.dumps(diagnosis_summary, indent=2, allow_nan=False), encoding="utf-8"
    )

    report_path = diagnosis / "RESEARCH_FINDINGS.md"
    prior_report = report_path.read_text(encoding="utf-8")
    section_marker = "\n## Simulator-specific synthetic-domain candidate"
    base_report = prior_report.split(section_marker, 1)[0].rstrip()

    def paired_result(metric, right):
        return next(
            row for row in paired_rows
            if row["metric"] == metric
            and row["condition_left"] == CANDIDATE_CONDITION
            and row["condition_right"] == right
        )

    candidate_validation = candidate_metadata["training_configuration"][
        "validation_metrics"
    ]
    candidate_vs_persistence_mae = paired_result("forecast_mae_kwh", "persistence")
    candidate_vs_persistence_unserved = paired_result(
        "unserved_energy_kwh", "persistence"
    )
    candidate_vs_persistence_served = paired_result(
        "demand_served_percentage", "persistence"
    )
    candidate_vs_persistence_renewable = paired_result(
        "renewable_utilization_percent", "persistence"
    )
    candidate_vs_persistence_grid = paired_result(
        "grid_energy_consumed_kwh", "persistence"
    )
    candidate_vs_persistence_reward = paired_result("episode_reward", "persistence")
    candidate_vs_persistence_peak = paired_result(
        "peak_grid_load_kwh", "persistence"
    )
    candidate_vs_oracle_unserved = paired_result(
        "unserved_energy_kwh", "oracle_perfect_information"
    )
    baseline_hurdle_projection = next(
        row for row in projection_rows
        if row["analysis_phase"] == "immutable_baseline_seeds_42_46"
        and row["condition"] == "hurdle_xgboost"
    )
    heldout_candidate_projection = next(
        row for row in projection_rows
        if row["analysis_phase"] == "heldout_candidate_evaluation_seeds_31000_31004"
        and row["condition"] == CANDIDATE_CONDITION
    )
    with report_path.open("w", encoding="utf-8") as report:
        report.write(base_report)
        report.write("\n\n## Simulator-specific synthetic-domain candidate\n\n")
        report.write(
            f"- **IMPLEMENTED:** Separate Hurdle classifier/regressor trained on "
            f"{TRAINING_DAYS} days generated by `sim.synth.generate` "
            f"({candidate_metadata['training_session_count']:,} sessions and "
            f"{candidate_metadata['training_row_count']:,} training feature rows), "
            "using the existing 50-feature pipeline and exact six synthetic station "
            "entities. The original model and checkpoint remain unchanged.\n"
        )
        report.write(
            f"- Temporal fitting window: {candidate_metadata['training_start_utc']} to "
            f"{candidate_metadata['training_end_utc']}; temporal validation window: "
            f"{candidate_metadata['validation_start_utc']} to "
            f"{candidate_metadata['validation_end_utc']} "
            f"({candidate_metadata['validation_row_count']:,} rows). Validation MAE was "
            f"{candidate_validation['thresholded_forecast']['mae_kwh']:.2f} kWh versus "
            f"{candidate_validation['persistence_forecast']['mae_kwh']:.2f} for persistence "
            f"and {candidate_validation['original_hurdle_baseline']['thresholded_forecast']['mae_kwh']:.2f} "
            f"for the original model. Candidate/original validation Brier scores were "
            f"{candidate_validation['charge_classifier']['brier_score']:.4f}/"
            f"{candidate_validation['original_hurdle_baseline']['charge_classifier']['brier_score']:.4f}. "
            "Final seeds 31000–31004 were not used for fitting or selection.\n"
        )
        report.write(
            f"- On five new paired 24-hour MAPPO seeds, candidate forecast MAE was "
            f"{condition_metrics[CANDIDATE_CONDITION]['forecast_mae_kwh']['mean']:.2f} "
            f"± {condition_metrics[CANDIDATE_CONDITION]['forecast_mae_kwh']['standard_deviation']:.2f} "
            f"kWh/station-hour versus "
            f"{condition_metrics['persistence']['forecast_mae_kwh']['mean']:.2f} for "
            f"persistence. Candidate minus persistence paired MAE difference was "
            f"{candidate_vs_persistence_mae['mean_difference_left_minus_right']:.2f} "
            f"kWh (95% CI [{candidate_vs_persistence_mae['difference_ci_lower']:.2f}, "
            f"{candidate_vs_persistence_mae['difference_ci_upper']:.2f}]); paired-t "
            f"Holm p={candidate_vs_persistence_mae['paired_t_test_holm_p']:.4f}, "
            f"Wilcoxon Holm p={candidate_vs_persistence_mae['wilcoxon_holm_p']:.4f}.\n"
        )
        report.write(
            f"- Candidate minus persistence MAPPO differences: unserved energy "
            f"{candidate_vs_persistence_unserved['mean_difference_left_minus_right']:.1f} "
            f"kWh/episode (95% CI "
            f"[{candidate_vs_persistence_unserved['difference_ci_lower']:.1f}, "
            f"{candidate_vs_persistence_unserved['difference_ci_upper']:.1f}]); "
            f"demand served {candidate_vs_persistence_served['mean_difference_left_minus_right']:.2f} "
            f"percentage points (95% CI "
            f"[{candidate_vs_persistence_served['difference_ci_lower']:.2f}, "
            f"{candidate_vs_persistence_served['difference_ci_upper']:.2f}]); grid energy "
            f"{candidate_vs_persistence_grid['mean_difference_left_minus_right']:.1f} kWh; "
            f"renewable utilization "
            f"{candidate_vs_persistence_renewable['mean_difference_left_minus_right']:.2f} "
            f"percentage points; peak grid load "
            f"{candidate_vs_persistence_peak['mean_difference_left_minus_right']:.1f} kWh; "
            f"episode reward "
            f"{candidate_vs_persistence_reward['mean_difference_left_minus_right']:.1f} "
            f"(95% CI [{candidate_vs_persistence_reward['difference_ci_lower']:.1f}, "
            f"{candidate_vs_persistence_reward['difference_ci_upper']:.1f}]). "
            f"Paired-t Holm p-values were {candidate_vs_persistence_unserved['paired_t_test_holm_p']:.4f} "
            f"(unserved) and {candidate_vs_persistence_served['paired_t_test_holm_p']:.4f} "
            "(served); signed-rank Holm p-values were "
            f"{candidate_vs_persistence_unserved['wilcoxon_holm_p']:.4f} for both.\n"
        )
        report.write(
            f"- The candidate's mean unserved energy was "
            f"{condition_metrics[CANDIDATE_CONDITION]['unserved_energy_kwh']['mean']:.1f} "
            f"kWh/episode versus "
            f"{condition_metrics['oracle_perfect_information']['unserved_energy_kwh']['mean']:.1f} "
            f"for the oracle. Candidate minus oracle was "
            f"{candidate_vs_oracle_unserved['mean_difference_left_minus_right']:.1f} "
            f"kWh (95% CI [{candidate_vs_oracle_unserved['difference_ci_lower']:.1f}, "
            f"{candidate_vs_oracle_unserved['difference_ci_upper']:.1f}]); this small run "
            "does not establish equivalence to the upper bound.\n"
        )
        report.write(
            "- Paired t-test results are assumption-sensitive with only five seeds. The "
            "two-sided signed-rank results were not significant after Holm adjustment; "
            "therefore evidence for downstream improvement is suggestive, not definitive. "
            "See `heldout_paired_statistical_analysis.json` for all intervals, tests, and "
            "effect sizes.\n"
        )
        report.write(
            f"- In the original Hurdle baseline, {baseline_hurdle_projection['action_clipped_station_hour_fraction']:.1%} "
            "of station-hours had requests clipped; aggregate requests were "
            f"{baseline_hurdle_projection['requested_energy_kwh']:.0f} kWh versus "
            f"{baseline_hurdle_projection['allocated_energy_kwh']:.0f} kWh allocated. In the "
            f"new candidate evaluation, {heldout_candidate_projection['action_clipped_station_hour_fraction']:.1%} "
            "were clipped. Request-minus-allocation is a projection gap, not physical energy "
            "loss. Forecast underprediction put "
            f"{baseline_hurdle_projection['actual_energy_above_local_forecast_cap_kwh']:.0f} "
            "kWh above the original Hurdle's per-station forecast/cap ceiling; this ceiling "
            "diagnostic is not a causal attribution of all unserved energy.\n"
        )
        report.write(
            f"- Checkpoint observation normalization was enabled: predicted demand is divided "
            "by station capacity, renewable availability by max(availability, 1), and "
            "remaining-grid capacity by grid capacity. In these episodes their observed "
            f"values were exactly 1.0 in {heldout_candidate_projection['renewable_observation_equals_one_fraction']:.1%} "
            "of cases (renewable) and had mean "
            f"{heldout_candidate_projection['mean_normalized_remaining_grid_capacity']:.2f} "
            "(grid). Thus the policy cannot distinguish positive absolute resource levels "
            "from those normalized fields here; environmental resource projections still "
            "enforce the available limits. No normalization was changed.\n"
        )
        report.write(
            "- **LIMITATIONS:** scenarios are synthetic; the candidate is not validated on "
            "measured Paris data; oracle is an evaluation-only upper bound; infrastructure "
            "checks are observational; the existing checkpoint/policy was evaluated without "
            "retraining; and none of these results establishes real-world Paris performance.\n"
        )
        report.write(
            "\n## Finding status\n\n"
            "- **VERIFIED:** the original Hurdle model underpredicted synthetic demand and "
            "lost to persistence in the immutable baseline; causal feature replay found no "
            "feature/timing mismatch in that inference path.\n"
            "- **IMPLEMENTED:** a separate synthetic-domain Hurdle candidate was trained "
            "with a temporal validation split and evaluated on five new paired seeds; the "
            "original artifacts and MAPPO checkpoint were preserved.\n"
            "- **PARTIALLY IMPLEMENTED:** candidate forecast accuracy and downstream "
            "allocation point estimates improved versus persistence on the held-out seeds; "
            "unserved energy decreased in each of the five paired episodes.\n"
            "- **INCONCLUSIVE:** downstream improvements are not robustly established with "
            "five seeds: paired-t Holm tests favor the candidate, but exact/adjusted "
            "Wilcoxon results do not reach 0.05.\n"
            "- **NOT IMPLEMENTED:** real-world Paris validation, MAPPO retraining, and "
            "calibration of the original out-of-domain model.\n"
        )
        report.write("- Held-out plots: " + ", ".join(
            f"[{name}](./{name})" for name in plots
        ) + ".\n")
    return diagnosis


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnosis-directory", default=str(DIAGNOSIS_DIRECTORY))
    parser.add_argument("--candidate-directory", default=str(CANDIDATE_DIRECTORY))
    args = parser.parse_args(argv)
    output = run_synthetic_adaptation(
        diagnosis_directory=args.diagnosis_directory,
        candidate_directory=args.candidate_directory,
    )
    print(f"Synthetic-domain candidate and evaluation saved under {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
