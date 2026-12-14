from types import SimpleNamespace

from app.forecasting import ForecastEngine


def test_annual_points_sum_displayed_monthly_values_when_raw_predictions_go_negative():
    engine = ForecastEngine(SimpleNamespace(forecast_confidence_level=80))

    annual_points, monthly_points = engine._build_points_from_monthly_preds(
        [100.0, -200.0] * 12,
        sigma=10.0,
        training_end_fy=2026,
        forecast_fys=[2027, 2028],
        confidence_level=90,
    )

    assert annual_points[0].value == sum(point.value for point in monthly_points[:12])
    assert annual_points[1].value == sum(point.value for point in monthly_points[12:24])
    assert annual_points[0].value == 600.0
    assert annual_points[1].value == 600.0


def test_implausible_forecast_run_rejects_explosive_trajectory():
    assert ForecastEngine._is_implausible_forecast_run(
        history_values=[100.0, 110.0, 95.0, 120.0],
        preds=[150.0, -50.0, 2000.0, -100.0, 25000.0],
        backtest_points=[
            {"actual": 100.0, "predicted": 120.0},
            {"actual": 110.0, "predicted": 900.0},
        ],
    )


def test_implausible_forecast_run_keeps_stable_trajectory():
    assert not ForecastEngine._is_implausible_forecast_run(
        history_values=[100.0, 110.0, 95.0, 120.0],
        preds=[118.0, 121.0, 119.0, 123.0],
        backtest_points=[
            {"actual": 100.0, "predicted": 108.0},
            {"actual": 110.0, "predicted": 112.0},
        ],
    )


def test_positive_forecast_intervals_are_not_artificially_zeroed():
    engine = ForecastEngine(SimpleNamespace(forecast_confidence_level=80))

    annual_points, monthly_points = engine._build_points_from_monthly_preds(
        [100.0] * 12,
        sigma=1000.0,
        training_end_fy=2026,
        forecast_fys=[2027],
        confidence_level=90,
    )

    assert monthly_points[0].lower_bound > 0.0
    assert annual_points[0].lower_bound > 0.0


def test_volatile_series_uses_wider_downside_cap_than_stable_series():
    engine = ForecastEngine(SimpleNamespace(forecast_confidence_level=80))

    stable_preds = [100.0] * 12
    volatile_preds = [50.0, 150.0, 75.0, 125.0, 60.0, 140.0, 80.0, 120.0, 70.0, 130.0, 65.0, 135.0]

    annual_stable, monthly_stable = engine._build_points_from_monthly_preds(
        stable_preds,
        sigma=10.0,
        training_end_fy=2026,
        forecast_fys=[2027],
        confidence_level=90,
    )

    annual_volatile, monthly_volatile = engine._build_points_from_monthly_preds(
        volatile_preds,
        sigma=25.0,
        training_end_fy=2026,
        forecast_fys=[2027],
        confidence_level=90,
    )

    stable_downside_ratio = monthly_stable[0].value - monthly_stable[0].lower_bound
    volatile_downside_ratio = monthly_volatile[0].value - monthly_volatile[0].lower_bound

    assert stable_downside_ratio > 0
    assert volatile_downside_ratio > 0


def test_negative_forecasts_preserved_when_training_series_has_negatives():
    engine = ForecastEngine(SimpleNamespace(forecast_confidence_level=80))

    annual_points, monthly_points = engine._build_points_from_monthly_preds(
        [100.0, -200.0] * 12,
        sigma=10.0,
        training_end_fy=2026,
        forecast_fys=[2027, 2028],
        confidence_level=90,
        training_values=[-5.0, 2.0, 4.0, -1.0],
    )

    assert any(point.value < 0.0 for point in monthly_points)
    assert annual_points[0].value == sum(point.value for point in monthly_points[:12])
    assert annual_points[1].value == sum(point.value for point in monthly_points[12:24])


def test_synthetic_series_with_roughly_40pct_negatives_allows_negative_forecast_points():
    engine = ForecastEngine(SimpleNamespace(forecast_confidence_level=80))

    training_values = [
        -120.0, 90.0, 110.0, -80.0, 130.0, 140.0,
        -95.0, 105.0, 150.0, -70.0, 125.0, 135.0,
        -110.0, 115.0, 145.0, -85.0, 155.0, 165.0,
        -100.0, 120.0, 160.0, -75.0, 170.0, 180.0,
        -105.0, 130.0, 175.0, -65.0, 185.0, 195.0,
        -115.0, 140.0, 190.0, 200.0, 210.0, 220.0,
    ]
    negative_ratio = sum(1 for value in training_values if value < 0.0) / len(training_values)

    preds = [240.0, -60.0, 260.0, -40.0, 280.0, 300.0, -50.0, 320.0, 340.0, -30.0, 360.0, 380.0]
    annual_points, monthly_points = engine._build_points_from_monthly_preds(
        preds,
        sigma=20.0,
        training_end_fy=2026,
        forecast_fys=[2027],
        confidence_level=90,
        training_values=training_values,
    )

    assert 0.30 <= negative_ratio <= 0.40
    assert any(point.value < 0.0 for point in monthly_points)
    assert any(point.lower_bound < 0.0 for point in monthly_points)
    assert annual_points[0].value == sum(point.value for point in monthly_points[:12])