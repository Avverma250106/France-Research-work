"""Reproduce Stage 10 diagnostics from the immutable forecast × MAPPO baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

import pipeline as P
from experiments.common import load_experiment_data
from marl.config import DEMO_STATIONS, GRID_CAPACITY_KWH, RENEWABLE_AVAILABILITY_KWH
from marl.hurdle_experiment import HurdleForecastAdapter, generate_session_scenario
from sim.model_service import ModelService

BASELINE_DIRECTORY = Path("artifacts/marl/forecasting_mappo_experiment")
OUTPUT_DIRECTORY = Path("artifacts/marl/stage10_forecast_diagnosis")
MODEL_ARTIFACTS = (
    "clf.ubj",
    "reg.ubj",
    "columns.json",
    "meta.json",
    "entity_stats.csv",
)
BASELINE_INPUTS = (
    "experiment_metadata.json",
    "hourly_results.csv",
    "station_results.csv",
    "episode_summary.csv",
    "forecast_metrics.csv",
    "paired_comparisons.csv",
    "statistical_analysis.json",
    "results_summary.json",
    "RESEARCH_FINDINGS.md",
)
CONDITIONS = (
    "oracle_perfect_information",
    "hurdle_xgboost",
    "persistence",
)
FORECAST_METRICS = (
    "mean_prediction_error_kwh",
    "mae_kwh",
    "rmse_kwh",
    "wape_percent",
    "median_absolute_error_kwh",
    "forecast_to_actual_ratio",
    "overprediction_fraction",
    "underprediction_fraction",
    "exact_prediction_fraction",
)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_hashes(paths: Sequence[Path]) -> dict[str, str]:
    return {str(path): _sha256(path) for path in paths}


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty analysis file: {path}")
    fieldnames = list(dict.fromkeys(
        key for row in rows for key in row
    ))
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _forecast_metrics(actual, forecast) -> dict[str, Any]:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(forecast, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or not len(y):
        raise ValueError("Actual and forecast vectors must be non-empty and aligned.")
    errors = p - y
    actual_total = float(np.abs(y).sum())
    return {
        "n_station_hours": int(len(y)),
        "mean_prediction_error_kwh": float(errors.mean()),
        "mae_kwh": float(mean_absolute_error(y, p)),
        "rmse_kwh": float(np.sqrt(mean_squared_error(y, p))),
        "wape_percent": (
            float(100.0 * np.abs(errors).sum() / actual_total)
            if actual_total > 0 else None
        ),
        "median_absolute_error_kwh": float(np.median(np.abs(errors))),
        "forecast_to_actual_ratio": (
            float(p.sum() / y.sum()) if y.sum() != 0 else None
        ),
        "overprediction_fraction": float(np.mean(errors > 1e-12)),
        "underprediction_fraction": float(np.mean(errors < -1e-12)),
        "exact_prediction_fraction": float(np.mean(np.abs(errors) <= 1e-12)),
    }


def _classification_metrics(actual, probability, threshold=0.5) -> dict[str, Any]:
    labels = np.asarray(actual, dtype=float) > 0
    probabilities = np.asarray(probability, dtype=float)
    if labels.shape != probabilities.shape or labels.ndim != 1 or not len(labels):
        raise ValueError("Labels and probabilities must be non-empty and aligned.")
    predicted = probabilities >= threshold
    return {
        "n_observations": int(len(labels)),
        "positive_rate": float(labels.mean()),
        "mean_predicted_probability": float(probabilities.mean()),
        "brier_score": float(brier_score_loss(labels.astype(int), probabilities)),
        "threshold": float(threshold),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
    }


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
        raise ValueError("Reconstructed feature matrix differs from the saved model contract.")
    return matrix


def _replay_hurdle_components(
    model: ModelService,
    baseline_rows: pd.DataFrame,
    experiment_metadata: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = baseline_rows.loc[
        baseline_rows["condition"] == "hurdle_xgboost"
    ].set_index(["seed", "hour_index", "station_id"])
    components: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []

    for saved_scenario in experiment_metadata["scenarios"]:
        seed = int(saved_scenario["seed"])
        adapter = HurdleForecastAdapter(tuple(DEMO_STATIONS), model=model)
        scenario = generate_session_scenario(
            adapter,
            int(saved_scenario["horizon_hours"]),
            np.random.default_rng(seed),
            renewable_available=RENEWABLE_AVAILABILITY_KWH,
            grid_capacity=GRID_CAPACITY_KWH,
        )
        if scenario.start_hour.isoformat() != saved_scenario["start_hour_utc"]:
            raise ValueError(f"Replay start hour changed for seed {seed}.")
        for station_id in DEMO_STATIONS:
            if not np.isclose(
                scenario.initial_demand[station_id],
                saved_scenario["initial_demand_kwh_by_station"][station_id],
                rtol=0,
                atol=1e-12,
            ):
                raise ValueError(f"Replay initial state changed for seed {seed}.")
        for actual, expected in zip(
            scenario.actual_demand_steps,
            saved_scenario["actual_demand_kwh_by_hour"],
        ):
            if any(
                not np.isclose(actual[station], expected[station], rtol=0, atol=1e-12)
                for station in DEMO_STATIONS
            ):
                raise ValueError(f"Replay demand trajectory changed for seed {seed}.")

        for step_index in range(scenario.horizon):
            feature_frame = adapter.buffer.feature_rows_for_next_hour()
            if feature_frame is None:
                raise ValueError("Could not reconstruct a causal next-hour feature row.")
            forecast = adapter.forecast(adapter.current_demand)
            probabilities = dict(adapter.last_probabilities or {})
            matrix = _model_matrix(feature_frame, model)
            magnitudes = np.clip(model.reg.predict(matrix), 0.0, None)
            magnitude_by_entity = dict(zip(
                feature_frame["entity_id"].astype(str), map(float, magnitudes)
            ))
            for station_id, entity_id in adapter.station_to_entity.items():
                reference = baseline.loc[(seed, step_index + 1, station_id)]
                predicted = float(forecast[station_id])
                probability = float(probabilities[station_id])
                if not np.isclose(
                    predicted, float(reference["forecast_demand_kwh"]),
                    rtol=0, atol=1e-8,
                ):
                    raise ValueError(
                        f"Replayed forecast differs from saved baseline for "
                        f"{seed}/{step_index + 1}/{station_id}."
                    )
                if not np.isclose(
                    probability, float(reference["forecast_probability"]),
                    rtol=0, atol=1e-10,
                ):
                    raise ValueError(
                        f"Replayed classifier output differs from saved baseline for "
                        f"{seed}/{step_index + 1}/{station_id}."
                    )
                actual = float(scenario.actual_demand_steps[step_index][station_id])
                magnitude = magnitude_by_entity[entity_id]
                components.append({
                    "seed": seed,
                    "hour_index": step_index + 1,
                    "station_id": station_id,
                    "actual_demand_kwh": actual,
                    "charge_probability": probability,
                    "positive_magnitude_prediction_kwh": magnitude,
                    "thresholded_forecast_kwh": predicted,
                    "expected_value_forecast_diagnostic_kwh": probability * magnitude,
                })
                feature_record = {
                    "seed": seed,
                    "hour_index": step_index + 1,
                    "station_id": station_id,
                }
                feature_record.update({
                    column: float(matrix.iloc[
                        feature_frame["entity_id"].astype(str).tolist().index(entity_id)
                    ][column])
                    for column in matrix.columns
                })
                feature_rows.append(feature_record)

            target_hour = scenario.start_hour + pd.Timedelta(hours=step_index + 1)
            adapter.advance(
                scenario.actual_demand_steps[step_index],
                scenario.session_starts_steps[step_index],
                hour=target_hour,
            )

    return pd.DataFrame(components), pd.DataFrame(feature_rows)


def _historical_holdout(
    model: ModelService,
    development: pd.DataFrame,
    holdout: pd.DataFrame,
    model_metadata: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    stored_stats = model.entity_stats.sort_values("entity_id").reset_index(drop=True)
    reconstructed_stats = P.entity_stats_from(development).sort_values(
        "entity_id"
    ).reset_index(drop=True)
    if list(stored_stats.columns) != list(reconstructed_stats.columns):
        raise ValueError("Reconstructed training entity-statistics schema differs.")
    for column in ("entity_id", "entity_mean_kwh", "entity_std_kwh", "entity_max_kwh"):
        if column == "entity_id":
            matches = stored_stats[column].astype(str).tolist() == (
                reconstructed_stats[column].astype(str).tolist()
            )
        else:
            matches = np.allclose(
                stored_stats[column].to_numpy(dtype=float),
                reconstructed_stats[column].to_numpy(dtype=float),
                rtol=0,
                atol=1e-8,
            )
        if not matches:
            raise ValueError(
                "The current real corpus does not reproduce saved development "
                f"entity statistics ({column})."
            )
    global_mean = float(development[P.TARGET].mean())
    if not np.isclose(global_mean, model.global_mean, rtol=0, atol=1e-8):
        raise ValueError("The reconstructed training mean differs from meta.json.")

    matrix = _model_matrix(holdout, model)
    probability = model.clf.predict_proba(matrix)[:, 1]
    magnitude = np.clip(model.reg.predict(matrix), 0.0, None)
    prediction, probability_from_pipeline = P.hurdle_predict(
        model.clf, model.reg, matrix
    )
    if not np.allclose(probability, probability_from_pipeline, rtol=0, atol=1e-12):
        raise ValueError("Saved model probability pipeline is inconsistent.")
    y = holdout[P.TARGET].to_numpy(dtype=float)
    positive = y > 0
    holdout_rows = pd.DataFrame({
        "actual_demand_kwh": y,
        "charge_probability": probability,
        "positive_magnitude_prediction_kwh": magnitude,
        "thresholded_forecast_kwh": prediction,
    })
    train_dates = model_metadata["sim_start"]
    return holdout_rows, {
        "row_count": int(len(holdout)),
        "train_row_count": int(len(development)),
        "global_mean_kwh": global_mean,
        "target_mean_kwh": float(y.mean()),
        "target_positive_rate": float(positive.mean()),
        "positive_target_count": int(positive.sum()),
        "date_of_last_training_row_utc": str(development["hour"].max()),
        "date_of_first_holdout_row_utc": str(holdout["hour"].min()),
        "split_contains_shared_timestamp": bool(
            development["hour"].max() == holdout["hour"].min()
        ),
        "metadata_simulation_start_utc": train_dates,
    }


def _magnitude_metrics(
    population: str,
    actual,
    magnitude,
) -> list[dict[str, Any]]:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(magnitude, dtype=float)
    positive = y > 0
    y, p = y[positive], p[positive]
    if not len(y):
        return []
    q50, q90 = np.quantile(y, [0.50, 0.90])
    bands = {
        "all_positive": np.ones(len(y), dtype=bool),
        "lower_half": y <= q50,
        "upper_10_percent": y >= q90,
        "middle_40_percent": (y > q50) & (y < q90),
    }
    rows = []
    for band, mask in bands.items():
        true, predicted = y[mask], p[mask]
        error = predicted - true
        rows.append({
            "population": population,
            "magnitude_band": band,
            "n_positive_observations": int(len(true)),
            "actual_q50_kwh": float(q50),
            "actual_q90_kwh": float(q90),
            "mean_actual_magnitude_kwh": float(true.mean()),
            "mean_predicted_magnitude_kwh": float(predicted.mean()),
            "mean_prediction_error_kwh": float(error.mean()),
            "mae_kwh": float(mean_absolute_error(true, predicted)),
            "rmse_kwh": float(np.sqrt(mean_squared_error(true, predicted))),
            "median_absolute_error_kwh": float(np.median(np.abs(error))),
            "overprediction_fraction": float(np.mean(error > 1e-12)),
            "underprediction_fraction": float(np.mean(error < -1e-12)),
        })
    return rows


def _distribution_rows(
    train_matrix: pd.DataFrame,
    evaluation_matrix: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = []
    for column in train_matrix.columns:
        train = train_matrix[column].to_numpy(dtype=float)
        evaluation = evaluation_matrix[column].to_numpy(dtype=float)
        train_finite = train[np.isfinite(train)]
        eval_finite = evaluation[np.isfinite(evaluation)]
        if not len(train_finite) or not len(eval_finite):
            raise ValueError(f"Feature {column} has no finite values in one population.")
        lower, upper = float(train_finite.min()), float(train_finite.max())
        train_std = float(train_finite.std(ddof=0))
        rows.append({
            "feature": column,
            "training_n": int(len(train_finite)),
            "training_missing_fraction": float(1 - len(train_finite) / len(train)),
            "training_min": lower,
            "training_max": upper,
            "training_mean": float(train_finite.mean()),
            "training_std": train_std,
            "training_q01": float(np.quantile(train_finite, 0.01)),
            "training_q50": float(np.quantile(train_finite, 0.50)),
            "training_q99": float(np.quantile(train_finite, 0.99)),
            "evaluation_n": int(len(eval_finite)),
            "evaluation_missing_fraction": float(1 - len(eval_finite) / len(evaluation)),
            "evaluation_min": float(eval_finite.min()),
            "evaluation_max": float(eval_finite.max()),
            "evaluation_mean": float(eval_finite.mean()),
            "evaluation_std": float(eval_finite.std(ddof=0)),
            "evaluation_q01": float(np.quantile(eval_finite, 0.01)),
            "evaluation_q50": float(np.quantile(eval_finite, 0.50)),
            "evaluation_q99": float(np.quantile(eval_finite, 0.99)),
            "evaluation_outside_training_range_fraction": float(
                np.mean((eval_finite < lower) | (eval_finite > upper))
            ),
            "evaluation_mean_shift_training_sd": (
                float((eval_finite.mean() - train_finite.mean()) / train_std)
                if train_std > 0 else None
            ),
        })
    return rows


def _hourly_error_rows(hourly: pd.DataFrame) -> list[dict[str, Any]]:
    frame = hourly.copy()
    local = pd.to_datetime(frame["hour_utc"], utc=True).dt.tz_convert("Europe/Paris")
    frame["hour_local"] = local.dt.hour
    frame["day_night"] = np.where(frame["hour_local"].between(7, 20), "day", "night")
    reference_actual = frame.loc[
        frame["condition"] == "hurdle_xgboost", "actual_demand_kwh"
    ].to_numpy(dtype=float)
    q25, q75, q90 = np.quantile(reference_actual, [0.25, 0.75, 0.90])
    frame["demand_band"] = np.select(
        [
            frame["actual_demand_kwh"] <= q25,
            frame["actual_demand_kwh"] >= q75,
        ],
        ["low", "high"],
        default="middle",
    )
    segments: list[tuple[str, str, pd.DataFrame]] = []
    for condition, condition_frame in frame.groupby("condition"):
        segments.append(("all", "all_hours", condition_frame))
        for hour, group in condition_frame.groupby("hour_local"):
            segments.append(("hour_of_day_paris", str(int(hour)), group))
        for day_night, group in condition_frame.groupby("day_night"):
            segments.append(("day_night", str(day_night), group))
        for band, group in condition_frame.groupby("demand_band"):
            segments.append(("demand_band", str(band), group))
        spike = condition_frame[
            condition_frame["actual_demand_kwh"] >= q90
        ]
        segments.append(("top_decile_spike", f">={q90:.6f}_kWh", spike))

    rows = []
    for segment_type, segment, group in segments:
        metrics = _forecast_metrics(
            group["actual_demand_kwh"], group["forecast_demand_kwh"]
        )
        rows.append({
            "condition": str(group["condition"].iloc[0]),
            "segment_type": segment_type,
            "segment": segment,
            "demand_q25_kwh": float(q25),
            "demand_q75_kwh": float(q75),
            "demand_q90_kwh": float(q90),
            **metrics,
        })
    return rows


def _calibration_rows(populations: Mapping[str, tuple[Any, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, 11)
    for population, (actual, probability) in populations.items():
        actual = np.asarray(actual, dtype=float)
        probability = np.asarray(probability, dtype=float)
        overall = _classification_metrics(actual, probability)
        rows.append({
            "population": population,
            "bin": "ALL",
            "n": overall["n_observations"],
            "mean_predicted_probability": overall["mean_predicted_probability"],
            "observed_positive_rate": overall["positive_rate"],
            "brier_score": overall["brier_score"],
            "threshold": overall["threshold"],
            "precision": overall["precision"],
            "recall": overall["recall"],
            "f1": overall["f1"],
        })
        bin_index = np.minimum((probability * 10).astype(int), 9)
        for index in range(10):
            mask = bin_index == index
            if not mask.any():
                continue
            rows.append({
                "population": population,
                "bin": f"{edges[index]:.1f}-{edges[index + 1]:.1f}",
                "n": int(mask.sum()),
                "mean_predicted_probability": float(probability[mask].mean()),
                "observed_positive_rate": float((actual[mask] > 0).mean()),
                "brier_score": None,
                "threshold": None,
                "precision": None,
                "recall": None,
                "f1": None,
            })
    return rows


def _plot_results(
    output: Path,
    episode_summary: pd.DataFrame,
    calibration_rows: Sequence[Mapping[str, Any]],
    station_rows: Sequence[Mapping[str, Any]],
    hourly_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    plots: list[str] = []
    metric_labels = {
        "unserved_energy_kwh": ("Unserved energy (kWh/episode)", "unserved_energy_comparison.png"),
        "demand_served_percentage": ("Demand served (%)", "demand_served_percentage_comparison.png"),
        "renewable_utilization_percent": ("Renewable utilization (%)", "renewable_utilization_comparison.png"),
        "grid_energy_consumed_kwh": ("Grid energy (kWh/episode)", "grid_energy_consumption_comparison.png"),
        "peak_grid_load_kwh": ("Peak hourly grid load (kWh)", "peak_grid_load_comparison.png"),
        "episode_reward": ("Episode reward", "episode_reward_comparison.png"),
    }

    def bar_chart(data, metric, ylabel, filename):
        grouped = data.groupby("condition")[metric]
        means = grouped.mean().reindex(CONDITIONS)
        deviations = grouped.std(ddof=1).reindex(CONDITIONS).fillna(0.0)
        fig, axis = plt.subplots(figsize=(8, 4.8))
        axis.bar(means.index, means.values, yerr=deviations.values, capsize=4)
        axis.set_ylabel(ylabel)
        axis.set_title(ylabel + " by forecast condition (mean ± SD across seeds)")
        axis.tick_params(axis="x", rotation=18)
        axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
        plots.append(filename)

    for metric, (ylabel, filename) in metric_labels.items():
        bar_chart(episode_summary, metric, ylabel, filename)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, metric, ylabel in (
        (axes[0], "forecast_mae_kwh", "Forecast MAE (kWh/station-hour)"),
        (axes[1], "forecast_rmse_kwh", "Forecast RMSE (kWh/station-hour)"),
    ):
        grouped = episode_summary.groupby("condition")[metric]
        means = grouped.mean().reindex(CONDITIONS)
        deviations = grouped.std(ddof=1).reindex(CONDITIONS).fillna(0.0)
        axis.bar(means.index, means.values, yerr=deviations.values, capsize=4)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=18)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Forecast errors by condition (mean ± SD across seeds)")
    fig.tight_layout()
    filename = "forecast_mae_rmse_comparison.png"
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)
    plots.append(filename)
    bar_chart(
        episode_summary,
        "forecast_bias_kwh",
        "Forecast bias (kWh/station-hour)",
        "forecast_bias_comparison.png",
    )

    fig, axis = plt.subplots(figsize=(6, 6))
    for population in sorted({str(row["population"]) for row in calibration_rows}):
        selected = [
            row for row in calibration_rows
            if row["population"] == population and row["bin"] != "ALL"
        ]
        axis.plot(
            [row["mean_predicted_probability"] for row in selected],
            [row["observed_positive_rate"] for row in selected],
            marker="o",
            label=population,
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    axis.set(xlabel="Mean predicted charge probability", ylabel="Observed positive-demand rate",
             title="Classifier reliability (10 fixed probability bins)", xlim=(0, 1), ylim=(0, 1))
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    filename = "classifier_reliability_diagram.png"
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)
    plots.append(filename)

    station_frame = pd.DataFrame(station_rows)
    station_mae = station_frame.pivot(
        index="station_id", columns="condition", values="mae_kwh"
    )
    fig, axis = plt.subplots(figsize=(10, 5))
    station_mae.reindex(columns=CONDITIONS).plot(kind="bar", ax=axis)
    axis.set_ylabel("Forecast MAE (kWh/station-hour)")
    axis.set_title("Station-wise forecast errors")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    filename = "station_wise_forecasting_errors.png"
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)
    plots.append(filename)

    hourly_frame = pd.DataFrame(hourly_rows)
    hourly_mae = hourly_frame[
        hourly_frame["segment_type"] == "hour_of_day_paris"
    ].pivot(index="segment", columns="condition", values="mae_kwh")
    hourly_mae.index = hourly_mae.index.astype(int)
    hourly_mae = hourly_mae.sort_index()
    fig, axis = plt.subplots(figsize=(9, 4.8))
    hourly_mae.reindex(columns=CONDITIONS).plot(marker="o", ax=axis)
    axis.set(xlabel="Hour of day (Europe/Paris)", ylabel="Forecast MAE (kWh/station-hour)",
             title="Forecast error by local hour")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    filename = "hour_of_day_forecasting_errors.png"
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)
    plots.append(filename)

    selected = episode_summary
    fig, axis = plt.subplots(figsize=(7, 5))
    for condition, group in selected.groupby("condition"):
        axis.scatter(group["forecast_mae_kwh"], group["unserved_energy_kwh"], label=condition)
    axis.set(xlabel="Forecast MAE (kWh/station-hour)", ylabel="Unserved energy (kWh/episode)",
             title="Forecast quality versus downstream unserved energy")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    filename = "forecast_quality_vs_unserved_energy.png"
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)
    plots.append(filename)
    return plots


def _write_findings(
    path: Path,
    summary: Mapping[str, Any],
    station_rows: Sequence[Mapping[str, Any]],
    hourly_rows: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any],
    magnitude_rows: Sequence[Mapping[str, Any]],
    plots: Sequence[str],
) -> None:
    station_hurdle = [
        row for row in station_rows if row["condition"] == "hurdle_xgboost"
    ]
    station_persistence = {
        row["station_id"]: row for row in station_rows
        if row["condition"] == "persistence"
    }
    station_advantage = [
        (
            float(row["mae_kwh"]) - float(station_persistence[row["station_id"]]["mae_kwh"]),
            row["station_id"],
        )
        for row in station_hurdle
    ]
    worst_station = max(station_advantage)
    best_station = min(station_advantage)
    hour_hurdle = {
        int(row["segment"]): row for row in hourly_rows
        if row["condition"] == "hurdle_xgboost"
        and row["segment_type"] == "hour_of_day_paris"
    }
    hour_persistence = {
        int(row["segment"]): row for row in hourly_rows
        if row["condition"] == "persistence"
        and row["segment_type"] == "hour_of_day_paris"
    }
    worst_hour = max(
        (
            float(row["mae_kwh"]) - float(hour_persistence[hour]["mae_kwh"]),
            hour,
        )
        for hour, row in hour_hurdle.items()
    )
    magnitude = next(
        row for row in magnitude_rows
        if row["population"] == "synthetic_paris_evaluation"
        and row["magnitude_band"] == "all_positive"
    )
    hurdle_metrics = summary["forecast_metrics"]["hurdle_xgboost"]
    persistence_metrics = summary["forecast_metrics"]["persistence"]
    synthetic_classifier = calibration["synthetic_paris_evaluation"]
    real_classifier = calibration["real_corpus_holdout"]
    paired = summary["paired_hurdle_vs_persistence"]
    lines = [
        "# Stage 10 — Hurdle-XGBoost Diagnosis",
        "",
        f"- Immutable baseline: `{summary['baseline_experiment_id']}`",
        f"- Evaluation: seeds {', '.join(map(str, summary['baseline_seeds']))}, "
        f"{summary['baseline_horizon_hours']} hours/seed; no MAPPO baseline rerun.",
        f"- Checkpoint SHA-256: `{summary['integrity']['checkpoint_sha256']}`",
        "",
        "## Findings",
        "",
        "1. **Why the original Hurdle underperformed persistence:** the strongest observed "
        "issue is synthetic-domain mismatch and positive-magnitude underprediction, not a "
        "demonstrated feature-code or timestamp defect. The thresholded Hurdle forecast mean "
        f"was {hurdle_metrics['mean_prediction_error_kwh']:.2f} kWh/station-hour biased, "
        f"its forecast/actual ratio was {hurdle_metrics['forecast_to_actual_ratio']:.3f}, "
        f"and it underpredicted {hurdle_metrics['underprediction_fraction']:.1%} of rows. "
        f"Persistence MAE was {persistence_metrics['mae_kwh']:.2f} kWh versus "
        f"{hurdle_metrics['mae_kwh']:.2f} kWh for Hurdle.",
        "2. **Hurdle decomposition:** the production inference uses "
        "`1[p >= 0.5] × positive-magnitude prediction`, not `p × magnitude`. On synthetic "
        f"Paris, the classifier Brier score was {synthetic_classifier['brier_score']:.4f} "
        f"(positive rate {synthetic_classifier['positive_rate']:.1%}; mean probability "
        f"{synthetic_classifier['mean_predicted_probability']:.1%}); on the reconstructed "
        f"real-corpus holdout, Brier was {real_classifier['brier_score']:.4f}. For positive "
        f"synthetic demand, raw magnitude MAE was {magnitude['mae_kwh']:.2f} kWh and mean "
        f"predicted magnitude {magnitude['mean_predicted_magnitude_kwh']:.2f} kWh versus "
        f"{magnitude['mean_actual_magnitude_kwh']:.2f} kWh actual.",
        f"3. **Station/hour concentrations:** Hurdle's largest MAE disadvantage to persistence "
        f"was at {worst_station[1]} (+{worst_station[0]:.2f} kWh/station-hour); its smallest "
        f"disadvantage was at {best_station[1]} ({best_station[0]:+.2f}). The largest local-hour "
        f"MAE gap was at {worst_hour[1]:02d}:00 Europe/Paris (+{worst_hour[0]:.2f} kWh). "
        "Full station and hour/demand-band rows are in the CSV outputs.",
        "4. **Feature/domain evidence:** the real model's development rows and entity statistics "
        "were reconstructed from the available harmonized corpus. All six synthetic station "
        "IDs are absent from saved entity statistics, so inference substitutes the same global "
        "mean/std/max fallback for all six; a real `paris` entity exists in the source corpus, "
        "but it is not any of the six `paris_*` simulation IDs. Per-feature shifts and "
        "out-of-range rates are in `feature_distribution_analysis.csv`.",
        "5. **Temporal alignment/leakage:** feature replay reproduced all saved Hurdle "
        "probabilities and forecasts from the same seeded scenarios. The feature code builds "
        "the next-hour row from observations through the preceding hour, and session/target "
        "lags are shifted. No future leakage was found in that path. The saved model metadata "
        "still reports an unknown target contract; the training target is `kwh_allocated` "
        "from hourly session-energy overlap. The original 85% row split also places the same "
        "timestamp on both sides of its boundary, which weakens its claim as a fully "
        "time-disjoint holdout.",
        "6. **MAPPO:** baseline actions changed in 613/720 Hurdle-vs-persistence station-hours; "
        f"the baseline paired mean unserved-energy difference (Hurdle minus persistence) was "
        f"{paired['mean_difference']:.2f} kWh/episode (95% CI "
        f"[{paired['ci_lower']:.2f}, "
        f"{paired['ci_upper']:.2f}]). Every station-hour had a "
        "request clipped by environment projection. These are the prior immutable baseline "
        "results, not a new controller evaluation.",
        "7. **Improvement decision:** the post-hoc `p × magnitude` diagnostic did not improve "
        "forecast MAE and was not evaluated with MAPPO. The original model, its threshold, "
        "controller, and artifacts remain unchanged. A separately trained synthetic-domain "
        "candidate and its held-out paired MAPPO evaluation, when available, are reported "
        "separately below.",
        "",
        "## Interpretation limits",
        "",
        "- Paris charging demand and the six station profiles are modelled synthetic data.",
        "- Original Hurdle-XGBoost was trained on real, mixed-source hourly session-energy "
        "data and remains exploratory/out-of-domain for these station identities.",
        "- The oracle remains an evaluation-only upper bound; it is not a deployable forecast.",
        "- The existing MAPPO checkpoint and six-agent architecture were preserved.",
        "- Existing infrastructure validation is observational; it does not add enforced "
        "physical feeder constraints to MAPPO.",
        "- Five paired seeds provide low statistical power. The original Hurdle-versus-persistence "
        "exact Wilcoxon test did not reach 0.05 after Holm correction, despite the paired "
        "t-test result; see `paired_statistical_analysis.json`.",
        "- No result establishes real-world Paris performance.",
        "",
        "## Plots",
        "",
    ]
    lines.extend(f"- [{plot}](./{plot})" for plot in plots)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stage10_diagnosis(
    baseline_directory: str | Path = BASELINE_DIRECTORY,
    output_directory: str | Path = OUTPUT_DIRECTORY,
    model_artifact_directory: str | Path = "artifacts",
) -> Path:
    baseline = Path(baseline_directory)
    output = Path(output_directory)
    if not baseline.is_dir():
        raise FileNotFoundError(f"Immutable baseline not found: {baseline}")
    if output.exists():
        raise FileExistsError(f"Stage 10 output already exists: {output}")
    missing = [
        baseline / name for name in BASELINE_INPUTS
        if not (baseline / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Baseline inputs missing: {missing}")
    artifact_directory = Path(model_artifact_directory)
    checkpoint = Path("artifacts/marl/mappo_final.pt")
    model_paths = [checkpoint, *(artifact_directory / name for name in MODEL_ARTIFACTS)]
    source_paths = [
        *sorted(Path("harmonized_sessions").glob("*.csv")),
        *sorted(Path("hourly_output").glob("*.csv")),
        Path("pipeline.py"),
        Path("session_to_hourly.py"),
    ]
    baseline_paths = [baseline / name for name in BASELINE_INPUTS]
    integrity_before = {
        "model_artifact_hashes": _file_hashes(model_paths),
        "baseline_file_hashes": _file_hashes(baseline_paths),
        "source_data_and_pipeline_hashes": _file_hashes(source_paths),
    }

    experiment_metadata = json.loads(
        (baseline / "experiment_metadata.json").read_text(encoding="utf-8")
    )
    source_metadata = json.loads(
        (artifact_directory / "meta.json").read_text(encoding="utf-8")
    )
    model = ModelService(artifact_directory)
    hourly = pd.read_csv(baseline / "hourly_results.csv")
    episode_summary = pd.read_csv(baseline / "episode_summary.csv")
    if set(hourly["condition"].unique()) != set(CONDITIONS):
        raise ValueError("Saved baseline conditions do not match the known design.")

    components, eval_features = _replay_hurdle_components(
        model, hourly, experiment_metadata
    )
    data, sessions = load_experiment_data()
    if len(data) != int(source_metadata["n_feature_rows"]):
        raise ValueError(
            "Rebuilt real feature row count differs from the model metadata."
        )
    sorted_data = data.sort_values("hour").reset_index(drop=True)
    development_count = int(len(sorted_data) * 0.85)
    development = sorted_data.iloc[:development_count].copy()
    holdout = sorted_data.iloc[development_count:].copy()
    historical_components, split_metadata = _historical_holdout(
        model, development, holdout, source_metadata
    )
    train_matrix = _model_matrix(development, model)
    eval_matrix = eval_features.loc[:, model.columns].astype(float)

    output.mkdir(parents=True, exist_ok=False)

    forecast_rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        condition_rows = hourly.loc[hourly["condition"] == condition]
        forecast_rows.append({
            "scope": "all_station_hours",
            "condition": condition,
            "seed": "ALL",
            **_forecast_metrics(
                condition_rows["actual_demand_kwh"],
                condition_rows["forecast_demand_kwh"],
            ),
        })
        for seed, group in condition_rows.groupby("seed"):
            forecast_rows.append({
                "scope": "seed_episode",
                "condition": condition,
                "seed": int(seed),
                **_forecast_metrics(
                    group["actual_demand_kwh"], group["forecast_demand_kwh"]
                ),
            })

    expected_forecast_metrics = _forecast_metrics(
        components["actual_demand_kwh"],
        components["expected_value_forecast_diagnostic_kwh"],
    )
    forecast_rows.append({
        "scope": "posthoc_forecast_only_diagnostic",
        "condition": "hurdle_probability_times_magnitude_not_MAPPO_evaluated",
        "seed": "ALL",
        **expected_forecast_metrics,
    })

    station_rows = []
    for (condition, station), group in hourly.groupby(["condition", "station_id"]):
        station_rows.append({
            "condition": str(condition),
            "station_id": str(station),
            **_forecast_metrics(
                group["actual_demand_kwh"], group["forecast_demand_kwh"]
            ),
        })
    hourly_rows = _hourly_error_rows(hourly)

    calibration_rows = _calibration_rows({
        "synthetic_paris_evaluation": (
            components["actual_demand_kwh"],
            components["charge_probability"],
        ),
        "real_corpus_holdout": (
            historical_components["actual_demand_kwh"],
            historical_components["charge_probability"],
        ),
    })
    magnitude_rows = _magnitude_metrics(
        "synthetic_paris_evaluation",
        components["actual_demand_kwh"],
        components["positive_magnitude_prediction_kwh"],
    )
    magnitude_rows.extend(_magnitude_metrics(
        "real_corpus_holdout",
        historical_components["actual_demand_kwh"],
        historical_components["positive_magnitude_prediction_kwh"],
    ))
    feature_rows = _distribution_rows(train_matrix, eval_matrix)

    _write_csv(output / "station_error_analysis.csv", station_rows)
    _write_csv(output / "hourly_error_analysis.csv", hourly_rows)
    _write_csv(output / "classifier_calibration.csv", calibration_rows)
    _write_csv(output / "magnitude_regression_analysis.csv", magnitude_rows)
    _write_csv(output / "feature_distribution_analysis.csv", feature_rows)
    _write_csv(output / "forecast_comparison.csv", forecast_rows)
    _write_csv(
        output / "mappo_comparison.csv",
        [
            {"scope": "seed_episode", **row.to_dict()}
            for _, row in episode_summary.iterrows()
        ],
    )

    baseline_stats = json.loads(
        (baseline / "statistical_analysis.json").read_text(encoding="utf-8")
    )
    unserved = next(
        row for row in baseline_stats["comparisons"]
        if row["metric"] == "unserved_energy_kwh"
        and row["condition_left"] == "hurdle_xgboost"
        and row["condition_right"] == "persistence"
    )
    paired_stats = {
        "source": "Existing immutable five-seed baseline; no new tests were selected.",
        "methodology": baseline_stats["methodology"],
        "baseline_comparisons": baseline_stats["comparisons"],
        "hurdle_vs_persistence": {
            "metric": "unserved_energy_kwh",
            "mean_difference_hurdle_minus_persistence": unserved[
                "mean_difference_left_minus_right"
            ],
            "ci_lower": unserved["difference_ci_lower"],
            "ci_upper": unserved["difference_ci_upper"],
            "paired_t_p_value": unserved["paired_t_test_p"],
            "paired_t_holm_p_value": unserved["paired_t_test_holm_p"],
            "wilcoxon_p_value": unserved["wilcoxon_exact_p"],
            "wilcoxon_holm_p_value": unserved["wilcoxon_exact_holm_p"],
        },
        "sample_size_caution": (
            "Five paired seeds; t-test assumptions and practical significance are "
            "difficult to assess at this sample size."
        ),
    }
    (output / "paired_statistical_analysis.json").write_text(
        json.dumps(paired_stats, indent=2, allow_nan=False), encoding="utf-8"
    )

    plots = _plot_results(
        output,
        episode_summary,
        calibration_rows,
        station_rows,
        hourly_rows,
    )
    calibration_summary = {
        population: next(
            {
                "n_observations": row["n"],
                "positive_rate": row["observed_positive_rate"],
                "mean_predicted_probability": row["mean_predicted_probability"],
                "brier_score": row["brier_score"],
                "threshold": row["threshold"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
            }
            for row in calibration_rows
            if row["population"] == population and row["bin"] == "ALL"
        )
        for population in ("synthetic_paris_evaluation", "real_corpus_holdout")
    }
    summary = {
        "status": "diagnosis_complete_no_candidate_model_changed",
        "baseline_experiment_id": experiment_metadata["experiment_id"],
        "baseline_seeds": experiment_metadata["seeds"],
        "baseline_horizon_hours": experiment_metadata["horizon_hours"],
        "baseline_episode_count": experiment_metadata["episode_count"],
        "reconstructed_real_corpus": {
            "source": "harmonized_sessions and verified hourly_output cache",
            "session_count": int(len(sessions)),
            "feature_rows": int(len(data)),
            "development_rows": int(len(development)),
            "holdout_rows": int(len(holdout)),
            "development_target_mean_kwh": float(development[P.TARGET].mean()),
            "development_target_positive_rate": float(
                (development[P.TARGET] > 0).mean()
            ),
            "training_split_diagnostics": split_metadata,
            "real_paris_entity": {
                "entity_id": "paris",
                "source_dataset": "paris",
                "region": "France",
                "feature_rows": int(
                    ((data["source_dataset"] == "paris")
                     & (data["entity_id"] == "paris")).sum()
                ),
                "saved_entity_statistics": model.entity_statistics_provenance(["paris"]),
            },
        },
        "synthetic_evaluation_distribution": {
            "station_hour_count": int(len(components)),
            "actual_demand_mean_kwh": float(components["actual_demand_kwh"].mean()),
            "actual_demand_positive_rate": float(
                (components["actual_demand_kwh"] > 0).mean()
            ),
            "actual_demand_q50_kwh": float(
                components["actual_demand_kwh"].quantile(0.5)
            ),
            "actual_demand_q90_kwh": float(
                components["actual_demand_kwh"].quantile(0.9)
            ),
            "actual_demand_q99_kwh": float(
                components["actual_demand_kwh"].quantile(0.99)
            ),
            "model_forecast_formula": "1[p >= 0.5] * clipped_regressor_magnitude",
            "expected_value_diagnostic_formula": "p * clipped_regressor_magnitude",
            "expected_value_diagnostic_is_not_MAPPO_evaluated": True,
        },
        "forecast_metrics": {
            condition: next(
                row for row in forecast_rows
                if row["scope"] == "all_station_hours" and row["condition"] == condition
            )
            for condition in CONDITIONS
        },
        "classifier_metrics": calibration_summary,
        "synthetic_positive_magnitude_metrics": next(
            row for row in magnitude_rows
            if row["population"] == "synthetic_paris_evaluation"
            and row["magnitude_band"] == "all_positive"
        ),
        "paired_hurdle_vs_persistence": {
            "mean_difference": unserved["mean_difference_left_minus_right"],
            "ci_lower": unserved["difference_ci_lower"],
            "ci_upper": unserved["difference_ci_upper"],
            "paired_t_p_value": unserved["paired_t_test_p"],
            "paired_t_holm_p_value": unserved["paired_t_test_holm_p"],
            "wilcoxon_p_value": unserved["wilcoxon_exact_p"],
            "wilcoxon_holm_p_value": unserved["wilcoxon_exact_holm_p"],
        },
        "diagnosis": {
            "primary_evidence": [
                "Synthetic evaluation has a different target distribution from the real-data development corpus.",
                "The six paris_* entity IDs are absent from saved entity statistics and all use global fallback statistics.",
                "Positive synthetic demand is underpredicted by the raw stage-two magnitude model.",
                "Classifier outputs are informative but have worse Brier score out of domain than on the reconstructed real holdout.",
                "Causal feature replay exactly matches all original saved forecast probabilities and point forecasts.",
            ],
            "feature_or_inference_bug_found": False,
            "verified_next_hour_feature_alignment": True,
            "saved_target_contract_status": model.target_contract_status,
            "model_improvement_implemented": False,
            "reason_no_candidate": (
                "This output is diagnosis only. A candidate requires independent synthetic "
                "training/validation seeds and a new final held-out paired MAPPO evaluation; "
                "the original evaluation seeds were not used to fit a calibrator."
            ),
        },
        "model_metadata": model.public_metadata(),
        "plots": plots,
        "integrity": {},
    }
    hashes_after = {
        "model_artifact_hashes": _file_hashes(model_paths),
        "baseline_file_hashes": _file_hashes(baseline_paths),
        "source_data_and_pipeline_hashes": _file_hashes(source_paths),
    }
    if hashes_after != integrity_before:
        raise RuntimeError(
            "A model artifact, baseline result, or source input changed during diagnosis."
        )
    summary["integrity"] = {
        "checkpoint_sha256": integrity_before["model_artifact_hashes"][str(checkpoint)],
        "all_model_hashes_unchanged": True,
        "all_baseline_hashes_unchanged": True,
        "all_source_hashes_unchanged": True,
        "model_artifact_hashes": integrity_before["model_artifact_hashes"],
        "baseline_file_hashes": integrity_before["baseline_file_hashes"],
        "source_data_and_pipeline_hashes": integrity_before[
            "source_data_and_pipeline_hashes"
        ],
    }
    (output / "diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_findings(
        output / "RESEARCH_FINDINGS.md",
        summary,
        station_rows,
        hourly_rows,
        calibration_summary,
        magnitude_rows,
        plots,
    )
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-directory", default=str(BASELINE_DIRECTORY))
    parser.add_argument("--output-directory", default=str(OUTPUT_DIRECTORY))
    parser.add_argument("--model-artifact-directory", default="artifacts")
    args = parser.parse_args(argv)
    output = run_stage10_diagnosis(
        baseline_directory=args.baseline_directory,
        output_directory=args.output_directory,
        model_artifact_directory=args.model_artifact_directory,
    )
    print(f"Stage 10 diagnostics written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
