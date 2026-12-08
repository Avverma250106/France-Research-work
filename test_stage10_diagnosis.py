import pytest

from marl.stage10_diagnosis import (
    _classification_metrics,
    _distribution_rows,
    _forecast_metrics,
    _magnitude_metrics,
)


def test_forecast_metrics_include_bias_ratio_and_direction():
    metrics = _forecast_metrics([0.0, 5.0, 10.0], [0.0, 2.0, 12.0])

    assert metrics["n_station_hours"] == 3
    assert metrics["mean_prediction_error_kwh"] == pytest.approx(-1.0 / 3.0)
    assert metrics["mae_kwh"] == pytest.approx(5.0 / 3.0)
    assert metrics["rmse_kwh"] == pytest.approx((13.0 / 3.0) ** 0.5)
    assert metrics["wape_percent"] == pytest.approx(100.0 / 3.0)
    assert metrics["median_absolute_error_kwh"] == pytest.approx(2.0)
    assert metrics["forecast_to_actual_ratio"] == pytest.approx(14.0 / 15.0)
    assert metrics["overprediction_fraction"] == pytest.approx(1.0 / 3.0)
    assert metrics["underprediction_fraction"] == pytest.approx(1.0 / 3.0)


def test_classifier_metrics_use_positive_energy_as_the_label():
    metrics = _classification_metrics(
        [0.0, 1.0, 2.0, 0.0],
        [0.1, 0.8, 0.6, 0.4],
    )

    assert metrics["positive_rate"] == pytest.approx(0.5)
    assert metrics["mean_predicted_probability"] == pytest.approx(0.475)
    assert metrics["brier_score"] == pytest.approx(0.0925)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)


def test_positive_magnitude_analysis_excludes_zero_demand_and_reports_bias():
    rows = _magnitude_metrics(
        "synthetic",
        [0.0, 1.0, 2.0, 10.0, 20.0],
        [50.0, 2.0, 1.0, 8.0, 15.0],
    )

    overall = next(row for row in rows if row["magnitude_band"] == "all_positive")
    assert overall["n_positive_observations"] == 4
    assert overall["mean_prediction_error_kwh"] == pytest.approx(-1.75)
    assert overall["underprediction_fraction"] == pytest.approx(0.75)


def test_feature_distribution_reports_evaluation_range_shift():
    import pandas as pd

    rows = _distribution_rows(
        pd.DataFrame({"feature": [0.0, 1.0, 2.0]}),
        pd.DataFrame({"feature": [-1.0, 0.5, 3.0]}),
    )

    assert rows[0]["evaluation_outside_training_range_fraction"] == pytest.approx(
        2.0 / 3.0
    )
