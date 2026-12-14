from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsforecast.models import AutoARIMA as SF_AutoARIMA
from statsforecast.models import AutoETS as SF_AutoETS
from statsforecast.models import AutoTheta as SF_AutoTheta
try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

from .config import Settings
from .models import ForecastModelType, ForecastPoint, ForecastResult


@dataclass
class TimeSeriesData:

    years: list[int]
    periods: list[str]
    month_numbers: list[int]
    values: list[float]
    exog_columns: list[str]
    exog_values: list[list[float]]


def _to_int(value: Any) -> int | None:

    try:
        return int(value)
    except Exception:
        return None


def _to_float(value: Any) -> float | None:

    if value is None:
        return None
    try:
        numeric = float(value)
    except Exception:
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _z_for_confidence(confidence_level: int) -> float:

    if confidence_level >= 95:
        return 1.96
    if confidence_level >= 90:
        return 1.645
    if confidence_level >= 85:
        return 1.44
    return 1.282


class ForecastEngine:

    _MODEL_COMPLEXITY_ORDER: dict[ForecastModelType, int] = {
        ForecastModelType.EXPONENTIAL_SMOOTHING: 1,
        ForecastModelType.ARIMA: 2,
        ForecastModelType.AUTO_ARIMA: 3,
        ForecastModelType.AUTO_ETS: 3,
        ForecastModelType.AUTO_THETA: 3,
        ForecastModelType.SARIMAX: 4,
        ForecastModelType.XGBOOST: 5,
        ForecastModelType.LINEAR_TREND: 1,
    }

    def __init__(self, settings: Settings) -> None:

        self._settings = settings

    @staticmethod
    def _is_engineered_feature_name(column_name: str) -> bool:
        name = str(column_name or "").strip().lower()
        if name in {"month_sin", "month_cos"}:
            return True
        return name.endswith("_lag1") or name.endswith("_rollmean_3") or name.endswith("_driver_signal_lag1")

    def _resolve_policy(self, policy: dict[str, Any] | None) -> dict[str, Any]:
        raw = dict(policy or {})

        def _int_value(key: str, default: int, minimum: int, maximum: int) -> int:
            try:
                value = int(raw.get(key, default))
            except Exception:
                value = default
            return max(minimum, min(maximum, value))

        def _float_value(key: str, default: float, minimum: float, maximum: float) -> float:
            try:
                value = float(raw.get(key, default))
            except Exception:
                value = default
            return max(minimum, min(maximum, value))

        allowed_models = {
            "ses",
            "arima",
            "sarimax",
            "xgboost",
            "auto_arima",
            "auto_ets",
            "auto_theta",
        }
        model_alias = {
            "exponential_smoothing": "ses",
            "ses": "ses",
            "arima": "arima",
            "sarimax": "sarimax",
            "xgboost": "xgboost",
            "auto_arima": "auto_arima",
            "auto_ets": "auto_ets",
            "auto_theta": "auto_theta",
        }
        models: list[str] = []
        for item in raw.get("model_candidates") or []:
            mapped = model_alias.get(str(item).strip().lower())
            if mapped and mapped in allowed_models and mapped not in models:
                models.append(mapped)
        if not models:
            models = ["ses", "arima", "sarimax", "xgboost", "auto_arima", "auto_ets", "auto_theta"]

        xgb_raw = raw.get("xgboost_params") if isinstance(raw.get("xgboost_params"), dict) else {}
        xgb_params = {
            "n_estimators": max(50, min(1000, int(xgb_raw.get("n_estimators", 300)))) if xgb_raw else 300,
            "learning_rate": max(0.005, min(0.4, float(xgb_raw.get("learning_rate", 0.05)))) if xgb_raw else 0.05,
            "max_depth": max(2, min(12, int(xgb_raw.get("max_depth", 4)))) if xgb_raw else 4,
            "subsample": max(0.5, min(1.0, float(xgb_raw.get("subsample", 0.9)))) if xgb_raw else 0.9,
            "colsample_bytree": max(0.5, min(1.0, float(xgb_raw.get("colsample_bytree", 0.9)))) if xgb_raw else 0.9,
        }

        return {
            "model_candidates": models,
            "seasonal_period": _int_value("seasonal_period", 12, 1, 24),
            "min_train_points": _int_value("min_train_points", 6, 3, 72),
            "sarimax_min_train_points": _int_value("sarimax_min_train_points", 18, 12, 96),
            "xgboost_min_train_points": _int_value("xgboost_min_train_points", 18, 12, 120),
            "sarimax_dynamic_driver_limit": _int_value("sarimax_dynamic_driver_limit", 3, 1, 12),
            "xgboost_max_lag": _int_value("xgboost_max_lag", 12, 3, 24),
            # "confidence_level": _int_value(
            #     "confidence_level",
            #     int(self._settings.forecast_confidence_level),
            #     70,
            #     99,
            # 
            "confidence_level":90 ,
            "rank_tie_mae_pct": _float_value(
                "rank_tie_mae_pct",
                float(self._settings.forecast_rank_tie_mae_pct),
                0.0,
                0.5,
            ),
            "xgboost_params": xgb_params,
        }

    @staticmethod
    def _count_non_zero_points(values: list[float], epsilon: float = 1e-9) -> int:
        return sum(1 for value in values if abs(float(value)) > epsilon)

    def _has_sufficient_revenue_signal(self, values: list[float]) -> tuple[bool, dict[str, float | int]]:
        total_points = len(values)
        if total_points <= 0:
            return False, {"total_points": 0, "non_zero_points": 0, "non_zero_ratio": 0.0}

        non_zero_points = self._count_non_zero_points(values)
        non_zero_ratio = float(non_zero_points) / float(total_points)
        min_points = max(1, int(self._settings.forecast_min_non_zero_points))
        effective_min_points = min(min_points, total_points)
        min_ratio = max(0.0, min(1.0, float(self._settings.forecast_min_non_zero_ratio)))
        enough_points = non_zero_points >= effective_min_points
        enough_ratio = non_zero_ratio >= min_ratio
        return (enough_points and enough_ratio), {
            "total_points": total_points,
            "non_zero_points": non_zero_points,
            "non_zero_ratio": non_zero_ratio,
        }

    @staticmethod
    def _is_implausible_forecast_run(
        history_values: list[float],
        preds: list[float],
        backtest_points: list[dict[str, float | str]],
    ) -> bool:
        hist = [max(0.0, float(value)) for value in history_values if value is not None]
        if not hist or not preds:
            return False
        hist_max = max(hist)
        if hist_max <= 0:
            return False

        positive_preds = [max(0.0, float(value)) for value in preds]
        future_max = max(positive_preds) if positive_preds else 0.0
        if future_max > hist_max * 10.0:
            return True

        negative_ratio = sum(1 for value in preds if float(value) < 0.0) / float(len(preds))
        if negative_ratio >= 0.25 and future_max > hist_max * 5.0:
            return True

        if backtest_points:
            actual = [max(0.0, float(item.get("actual") or 0.0)) for item in backtest_points]
            predicted = [max(0.0, float(item.get("predicted") or 0.0)) for item in backtest_points]
            actual_max = max(actual) if actual else 0.0
            predicted_max = max(predicted) if predicted else 0.0
            if actual_max > 0.0 and predicted_max > actual_max * 5.0:
                return True

        return False

    def _rank_comparison_runs(
        self,
        runs: list[dict[str, Any]],
        tie_band_mae_pct: float | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:

        if not runs:
            return [], {
                "ranking_policy": "mae_rmse",
                "ranking_tie_band_mae_pct": "0.0000",
                "ranking_tie_band_count": "0",
            }

        ordered = sorted(runs, key=lambda item: (float(item.get("mae") or 0.0), float(item.get("rmse") or 0.0)))
        best_mae = float(ordered[0].get("mae") or 0.0)
        tie_pct = max(0.0, float(tie_band_mae_pct if tie_band_mae_pct is not None else self._settings.forecast_rank_tie_mae_pct))
        tie_limit = best_mae * (1.0 + tie_pct)

        contenders: list[dict[str, Any]] = []
        remainder: list[dict[str, Any]] = []
        for run in ordered:
            mae_val = float(run.get("mae") or 0.0)
            if mae_val <= tie_limit:
                contenders.append(run)
            else:
                remainder.append(run)

        if len(contenders) > 1:
            contenders = sorted(
                contenders,
                key=lambda item: (
                    float(item.get("nmae") or float("inf")),
                    float(item.get("rmse") or float("inf")),
                    -float(item.get("r2") or 0.0),
                    int(self._MODEL_COMPLEXITY_ORDER.get(item.get("model_type"), 99)),
                    float(item.get("mae") or float("inf")),
                ),
            )
            ranking_policy = "mae_with_tie_band_then_nmae_rmse_r2_complexity"
        else:
            ranking_policy = "mae_rmse"

        ranked = contenders + remainder
        metadata = {
            "ranking_policy": ranking_policy,
            "ranking_tie_band_mae_pct": f"{tie_pct:.4f}",
            "ranking_tie_band_count": str(len(contenders)),
        }
        return ranked, metadata

    @staticmethod
    def _find_metric_column(rows: list[dict[str, Any]]) -> str | None:

        if not rows:
            return None
        cols = list(rows[0].keys())

        if "TARGET_VALUE" in cols:
            return "TARGET_VALUE"

        excluded_tokens = {"year", "month", "rank", "email"}
        numeric_candidates: list[tuple[float, str]] = []
        for col in cols:
            col_tokens = set(str(col).lower().replace("_", " ").split())
            if col_tokens & excluded_tokens:
                continue
            sample = [_to_float(item.get(col)) for item in rows]
            numeric_values = [value for value in sample if value is not None]
            if not numeric_values:
                continue
            variance = float(np.var(np.array(numeric_values, dtype=float))) if len(numeric_values) > 1 else 0.0
            numeric_candidates.append((variance, col))

        if numeric_candidates:
            numeric_candidates.sort(key=lambda item: item[0], reverse=True)
            return numeric_candidates[0][1]
        return None

    @staticmethod
    def _detect_time_keys(rows: list[dict[str, Any]]) -> tuple[str | None, str | None, str | None]:
        if not rows:
            return None, None, None
        cols = list(rows[0].keys())
        upper_cols = {str(col).upper(): str(col) for col in cols}

        preferred_year = ["FINANCIALYEAR", "FISCALYEAR", "YEAR"]
        preferred_month = ["FY_MONTHNO", "MONTHNO", "MONTH_NUM", "MONTH"]
        preferred_max = ["MAX_FY_MONTHNO", "MAX_MONTHNO", "MAX_MONTH_NUM"]

        year_key = next((upper_cols[name] for name in preferred_year if name in upper_cols), None)
        month_key = next((upper_cols[name] for name in preferred_month if name in upper_cols), None)
        max_key = next((upper_cols[name] for name in preferred_max if name in upper_cols), None)

        if not year_key:
            year_key = next((col for col in cols if "year" in str(col).lower()), None)
        if not month_key:
            month_key = next((col for col in cols if "month" in str(col).lower() and "max" not in str(col).lower()), None)
        if not max_key:
            max_key = next((col for col in cols if "max" in str(col).lower() and "month" in str(col).lower()), None)

        return year_key, month_key, max_key

    @staticmethod
    def find_completed_fy(
        rows: list[dict[str, Any]],
        year_key: str | None = None,
        month_key: str | None = None,
        max_month_key: str | None = None,
    ) -> int | None:

        max_month_by_fy: dict[int, int] = {}
        values_by_fy: dict[int, list[float]] = {}
        det_year_key, det_month_key, det_max_key = ForecastEngine._detect_time_keys(rows)
        year_col = year_key or det_year_key
        month_col = month_key or det_month_key
        max_col = max_month_key or det_max_key
        if not year_col or not (month_col or max_col):
            return None

        metric_col = ForecastEngine._find_metric_column(rows)

        for row in rows:
            fy = _to_int(row.get(year_col))
            if fy is None:
                continue
            month = _to_int(row.get(max_col)) if max_col else None
            if month is None and month_col:
                month = _to_int(row.get(month_col))
            if month is None:
                continue
            prev = max_month_by_fy.get(fy, 0)
            if month > prev:
                max_month_by_fy[fy] = month
            if metric_col:
                value = _to_float(row.get(metric_col))
                if value is not None:
                    values_by_fy.setdefault(fy, []).append(value)

        completed = [fy for fy, max_month in max_month_by_fy.items() if max_month >= 12]
        if not completed:
            return None

        latest_fy = max(completed)
        if metric_col and latest_fy in values_by_fy:
            latest_values = values_by_fy[latest_fy]
            latest_non_zero = sum(1 for v in latest_values if v > 1e-9) if latest_values else 0
            latest_ratio = latest_non_zero / len(latest_values) if latest_values else 0
            if latest_ratio < 0.5 and len(completed) > 1:
                prev_fy = completed[-2]
                if prev_fy in values_by_fy:
                    prev_values = values_by_fy[prev_fy]
                    prev_non_zero = sum(1 for v in prev_values if v > 1e-9) if prev_values else 0
                    prev_ratio = prev_non_zero / len(prev_values) if prev_values else 0
                    if prev_ratio >= 0.5:
                        return prev_fy
        return latest_fy

    @staticmethod
    def validate_training_rows(rows: list[dict[str, Any]]) -> tuple[bool, str | None]:

        if not rows:
            return False, "No rows returned for forecasting input"
        year_key, month_key, max_key = ForecastEngine._detect_time_keys(rows)
        if not year_key:
            return False, "Forecast input must include a year column"
        if not month_key and not max_key:
            return False, "Forecast input must include a month-order column"
        completed = ForecastEngine.find_completed_fy(rows, year_key=year_key, month_key=month_key, max_month_key=max_key)
        if completed is None:
            return False, "No completed financial year found (requires max FY_MONTHNO=12)"
        return True, None

    @staticmethod
    def _slug_feature_name(column_name: str) -> str:
        text = str(column_name or "").strip().lower()
        text = "".join(ch if ch.isalnum() else "_" for ch in text)
        while "__" in text:
            text = text.replace("__", "_")
        return text.strip("_")

    @staticmethod
    def _name_tokens(column_name: str) -> set[str]:
        normalized = str(column_name or "").strip().lower().replace("_", " ")
        normalized = "".join(ch if ch.isalnum() or ch == " " else " " for ch in normalized)
        return {token for token in normalized.split() if token}

    @classmethod
    def _is_non_driver_column_name(cls, column_name: str) -> bool:
        tokens = cls._name_tokens(column_name)
        if not tokens:
            return True
        if "email" in tokens:
            return True
        if {"fy", "month"} <= tokens:
            return True
        if "financialyear" in tokens or ("financial" in tokens and "year" in tokens):
            return True
        if "rank" in tokens:
            return True
        if "quarter" in tokens and "financial" in tokens:
            return True
        if "year" in tokens and "rank" in tokens:
            return True
        return False

    def _discover_driver_columns(self, rows: list[dict[str, Any]], metric_col: str) -> dict[str, str]:
        if not rows:
            return {}

        upper_metric = str(metric_col or "").upper()
        cols = list(rows[0].keys())
        discovered: dict[str, str] = {}
        used_feature_names: set[str] = set()

        for col in cols:
            col_upper = str(col).upper()
            if col_upper == upper_metric:
                continue
            if self._is_non_driver_column_name(col):
                continue
            sample = [_to_float(item.get(col)) for item in rows[:200]]
            if not any(value is not None for value in sample):
                continue

            numeric_sample = [value for value in sample if value is not None]
            if numeric_sample:
                min_val = min(numeric_sample)
                max_val = max(numeric_sample)
                distinct_ratio = len(set(round(value, 6) for value in numeric_sample)) / max(1, len(numeric_sample))
                if (max_val - min_val) <= 15 and distinct_ratio < 0.2:
                    continue

            feature_name = self._slug_feature_name(col)
            if not feature_name:
                continue
            if feature_name in used_feature_names:
                suffix = 2
                while f"{feature_name}_{suffix}" in used_feature_names:
                    suffix += 1
                feature_name = f"{feature_name}_{suffix}"
            discovered[col] = feature_name
            used_feature_names.add(feature_name)

        return discovered

    @staticmethod
    def _safe_abs_corr(x_vals: list[float], y_vals: list[float]) -> float:
        if not x_vals or not y_vals or len(x_vals) != len(y_vals):
            return 0.0
        try:
            x_arr = np.array(x_vals, dtype=float)
            y_arr = np.array(y_vals, dtype=float)
            if len(x_arr) < 3:
                return 0.0
            x_std = float(np.std(x_arr))
            y_std = float(np.std(y_arr))
            if x_std <= 1e-9 or y_std <= 1e-9:
                return 0.0
            corr = float(np.corrcoef(x_arr, y_arr)[0, 1])
            if not math.isfinite(corr):
                return 0.0
            return abs(corr)
        except Exception:
            return 0.0

    def _select_dynamic_driver_features(
        self,
        years: list[int],
        value_by_fy_month: dict[tuple[int, int], float],
        exog_by_fy_month: dict[tuple[int, int], dict[str, float]],
        candidate_feature_names: list[str],
    ) -> list[str]:
        if not years or not candidate_feature_names:
            return []

        target_series = [
            float(value_by_fy_month.get((fy, month), 0.0))
            for fy in years
            for month in range(1, 13)
        ]
        if not target_series:
            return []
        target_std = float(np.std(np.array(target_series, dtype=float)))

        diagnostics: list[tuple[float, float, float, float, str]] = []
        for feature_name in sorted(set(candidate_feature_names)):
            feature_series = [
                float(exog_by_fy_month.get((fy, month), {}).get(feature_name, 0.0))
                for fy in years
                for month in range(1, 13)
            ]
            if not feature_series:
                continue
            non_zero_points = sum(1 for value in feature_series if abs(value) > 1e-9)
            coverage_ratio = float(non_zero_points) / float(len(feature_series))
            if coverage_ratio < 0.05:
                continue
            feature_std = float(np.std(np.array(feature_series, dtype=float)))
            if feature_std <= 1e-9:
                continue
            corr_abs = self._safe_abs_corr(feature_series, target_series)
            distinct_ratio = len({round(value, 6) for value in feature_series}) / max(1, len(feature_series))
            variance_ratio = feature_std / (target_std + 1e-9) if target_std > 1e-9 else 0.0
            variance_score = min(1.0, max(0.0, variance_ratio))
            richness_score = min(1.0, max(0.0, distinct_ratio * 2.0))
            score = (0.50 * corr_abs) + (0.30 * coverage_ratio) + (0.20 * richness_score)
            diagnostics.append((score, corr_abs, coverage_ratio, variance_score, feature_name))

        if not diagnostics:
            return []

        diagnostics.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
        total_points = len(target_series)
        adaptive_cap = max(1, min(10, int(round(math.sqrt(float(max(1, total_points)))))))
        selected = [name for score, _, _, _, name in diagnostics if score >= 0.25][:adaptive_cap]
        if not selected:
            selected = [diagnostics[0][4]]
        return selected

    def extract_training_series(self, rows: list[dict[str, Any]]) -> TimeSeriesData:

        metric_col = self._find_metric_column(rows)
        if not metric_col:
            return TimeSeriesData(years=[], periods=[], month_numbers=[], values=[], exog_columns=[], exog_values=[])

        year_key, month_key, max_key = self._detect_time_keys(rows)
        if not year_key or (not month_key and not max_key):
            return TimeSeriesData(years=[], periods=[], month_numbers=[], values=[], exog_columns=[], exog_values=[])

        dynamic_driver_columns = self._discover_driver_columns(rows, metric_col)
        metric_slug = self._slug_feature_name(metric_col) or "target_value"
        lag1_feature = f"{metric_slug}_lag1"
        rollmean_feature = f"{metric_slug}_rollmean_3"
        driver_signal_feature = f"{metric_slug}_driver_signal_lag1"

        completed_cutoff = self.find_completed_fy(rows, year_key=year_key, month_key=month_key, max_month_key=max_key)
        if completed_cutoff is None:
            return TimeSeriesData(years=[], periods=[], month_numbers=[], values=[], exog_columns=[], exog_values=[])

        value_by_fy_month: dict[tuple[int, int], float] = {}
        exog_by_fy_month: dict[tuple[int, int], dict[str, float]] = {}
        completion_month_by_year: dict[int, int] = {}
        max_fy_monthno_by_year: dict[int, int] = {}
        for row in rows:
            fy = _to_int(row.get(year_key))
            if fy is None or fy > completed_cutoff:
                continue
            if max_key:
                max_monthno = _to_int(row.get(max_key))
                if max_monthno is not None and fy not in max_fy_monthno_by_year:
                    max_fy_monthno_by_year[fy] = max_monthno
            completion_month = _to_int(row.get(max_key)) if max_key else None
            if completion_month is None and month_key:
                completion_month = _to_int(row.get(month_key))
            if completion_month is not None:
                completion_month_by_year[fy] = max(completion_month_by_year.get(fy, 0), completion_month)

        complete_years = []
        for fy in completion_month_by_year:
            if max_key and fy in max_fy_monthno_by_year:
                complete_years.append(fy)
            elif completion_month_by_year[fy] >= 12:
                complete_years.append(fy)

        training_cutoff = completed_cutoff
        if len(complete_years) > 1:
            training_cutoff = max(1, completed_cutoff - 1)

        for row in rows:
            fy = _to_int(row.get(year_key))
            if fy is None or fy > training_cutoff:
                continue
            month = _to_int(row.get(month_key)) if month_key else None
            if month is None:
                continue
            value = _to_float(row.get(metric_col))
            if value is None:
                value = 0.0
            key = (fy, month)
            value_by_fy_month[key] = value_by_fy_month.get(key, 0.0) + value
            feature_bucket = exog_by_fy_month.setdefault(key, {})
            for source_col, feature_name in dynamic_driver_columns.items():
                feature_value = _to_float(row.get(source_col))
                if feature_value is None:
                    continue
                feature_bucket[feature_name] = feature_bucket.get(feature_name, 0.0) + feature_value

        years = [fy for fy in complete_years if fy <= training_cutoff]
        years = sorted(years)
        periods: list[str] = []
        month_numbers: list[int] = []
        values: list[float] = []
        selected_dynamic_features = self._select_dynamic_driver_features(
            years,
            value_by_fy_month,
            exog_by_fy_month,
            list(dynamic_driver_columns.values()),
        )
        active_business_features = [
            feature_name
            for feature_name in selected_dynamic_features
            if any(
                abs(exog_by_fy_month.get((fy, month), {}).get(feature_name, 0.0)) > 1e-9
                for fy in years
                for month in range(1, 13)
            )
        ]
        exog_columns = [
            *active_business_features,
            lag1_feature,
            rollmean_feature,
            driver_signal_feature,
            "month_sin",
            "month_cos",
        ]
        exog_values: list[list[float]] = []
        history_values: list[float] = []
        history_driver_signal: list[float] = []
        for fy in years:
            for month in range(1, 13):
                periods.append(f"FY{fy}-M{month:02d}")
                month_numbers.append(month)
                current_value = float(value_by_fy_month.get((fy, month), 0.0))
                values.append(current_value)
                feature_bucket = exog_by_fy_month.get((fy, month), {})
                current_driver_signal = float(sum(float(feature_bucket.get(name, 0.0)) for name in active_business_features))
                month_angle = (2.0 * math.pi * float(month)) / 12.0
                revenue_lag1 = float(history_values[-1]) if history_values else 0.0
                if history_values:
                    window = history_values[-3:]
                    revenue_rollmean_3 = float(sum(window) / len(window))
                else:
                    revenue_rollmean_3 = 0.0
                driver_signal_lag1 = float(history_driver_signal[-1]) if history_driver_signal else 0.0
                exog_values.append(
                    [
                        *[float(feature_bucket.get(feature_name, 0.0)) for feature_name in active_business_features],
                        revenue_lag1,
                        revenue_rollmean_3,
                        driver_signal_lag1,
                        float(math.sin(month_angle)),
                        float(math.cos(month_angle)),
                    ]
                )
                history_values.append(current_value)
                history_driver_signal.append(current_driver_signal)
        return TimeSeriesData(
            years=years,
            periods=periods,
            month_numbers=month_numbers,
            values=values,
            exog_columns=exog_columns,
            exog_values=exog_values,
        )

    @staticmethod
    def _build_future_exog(
        exog_columns: list[str],
        exog_values: list[list[float]],
        month_numbers: list[int],
        horizon: int,
    ) -> list[list[float]]:
        if not exog_columns or not exog_values or not month_numbers or horizon <= 0:
            return []
        exog_arr = np.array(exog_values, dtype=float)
        future_rows: list[list[float]] = []
        last_month = int(month_numbers[-1])
        for step in range(horizon):
            month_no = ((last_month + step) % 12) + 1
            row: list[float] = []
            for col_idx, feature_name in enumerate(exog_columns):
                if feature_name == "month_sin":
                    row.append(float(math.sin((2.0 * math.pi * float(month_no)) / 12.0)))
                    continue
                if feature_name == "month_cos":
                    row.append(float(math.cos((2.0 * math.pi * float(month_no)) / 12.0)))
                    continue
                same_month_indices = [idx for idx, hist_month in enumerate(month_numbers) if hist_month == month_no]
                if same_month_indices:
                    row.append(float(exog_arr[same_month_indices[-1], col_idx]))
                else:
                    row.append(float(exog_arr[-1, col_idx]))
            future_rows.append(row)
        return future_rows

    def _backtest(self, values: list[float]) -> tuple[float, float]:

        if len(values) < 3:
            return 0.0, 0.0
        holdout = min(2, len(values) - 1)
        train = values[:-holdout]
        test = values[-holdout:]
        if len(train) < 2:
            return 0.0, 0.0
        x = np.arange(len(train), dtype=float)
        slope, intercept = np.polyfit(x, np.array(train, dtype=float), 1)
        preds = [float(intercept + slope * (len(train) + i)) for i in range(holdout)]
        errors = [preds[i] - test[i] for i in range(holdout)]
        mse = sum(err * err for err in errors) / holdout
        mae = sum(abs(err) for err in errors) / holdout
        return math.sqrt(mse), mae

    def _forecast_with_linear(self, values: list[float], horizon: int) -> tuple[list[float], float]:

        if not values:
            return [0.0 for _ in range(horizon)], 0.0
        if len(values) < 2:
            return [float(values[-1]) for _ in range(horizon)], 0.0
        x = np.arange(len(values), dtype=float)
        y = np.array(values, dtype=float)
        try:
            slope, intercept = np.polyfit(x, y, 1)
            preds = [float(intercept + slope * (len(values) + i)) for i in range(horizon)]
            fitted = [float(intercept + slope * i) for i in range(len(values))]
            residuals = [values[i] - fitted[i] for i in range(len(values))]
            sigma = float(np.std(residuals)) if residuals else 0.0
            return preds, sigma
        except Exception:
            return [float(values[-1]) for _ in range(horizon)], 0.0

    def _forecast_with_ets(
        self,
        values: list[float],
        horizon: int,
        seasonal_period: int,
    ) -> tuple[list[float], float] | None:

        if len(values) < 3:
            return None
        try:
            arr = np.array(values, dtype=float)
            if seasonal_period > 1 and len(values) >= max(2 * seasonal_period, seasonal_period + 6):
                model = ExponentialSmoothing(arr, trend="add", seasonal="add", seasonal_periods=seasonal_period)
            else:
                model = ExponentialSmoothing(arr, trend="add", seasonal=None)
            fit = model.fit(optimized=True)
            preds = [float(v) for v in fit.forecast(horizon)]
            residuals = [float(v) for v in fit.resid]
            sigma = float(np.std(residuals)) if residuals else 0.0
            return preds, sigma
        except Exception:
            return None

    def _forecast_with_arima(
        self,
        values: list[float],
        horizon: int,
        seasonal_period: int,
    ) -> tuple[list[float], float] | None:

        if len(values) < 4:
            return None
        try:
            arr = np.array(values, dtype=float)
            if seasonal_period > 1 and len(values) >= max(2 * seasonal_period, seasonal_period + 6):
                model = SARIMAX(arr, order=(1, 1, 1), seasonal_order=(1, 1, 0, seasonal_period))
            else:
                model = ARIMA(arr, order=(1, 1, 1))
            fit = model.fit(disp=False)
            preds = [float(v) for v in fit.forecast(horizon)]
            residuals = [float(v) for v in fit.resid] if hasattr(fit, "resid") else []
            sigma = float(np.std(residuals)) if residuals else 0.0
            return preds, sigma
        except Exception:
            return None

    def _forecast_with_sarimax(
        self,
        values: list[float],
        exog_values: list[list[float]],
        horizon: int,
        future_exog: list[list[float]],
        seasonal_period: int,
        has_business_drivers: bool = False,
    ) -> tuple[list[float], float] | None:
        if len(values) < 18 or len(exog_values) != len(values):
            return None
        if horizon < 1 or len(future_exog) != horizon:
            return None
        try:
            arr = np.array(values, dtype=float)
            exog_arr = np.array(exog_values, dtype=float)
            future_arr = np.array(future_exog, dtype=float)
            if exog_arr.ndim != 2 or future_arr.ndim != 2:
                return None
            if exog_arr.shape[1] != future_arr.shape[1]:
                return None
            q_low = np.nanpercentile(exog_arr, 1.0, axis=0)
            q_high = np.nanpercentile(exog_arr, 99.0, axis=0)
            q_high = np.where(q_high < q_low, q_low, q_high)
            exog_arr = np.clip(exog_arr, q_low, q_high)
            future_arr = np.clip(future_arr, q_low, q_high)
            means = np.nanmean(exog_arr, axis=0)
            stds = np.nanstd(exog_arr, axis=0)
            stds = np.where(stds < 1e-9, 1.0, stds)
            exog_arr = (exog_arr - means) / stds
            future_arr = (future_arr - means) / stds
            if has_business_drivers and seasonal_period > 1 and len(values) >= max(2 * seasonal_period, seasonal_period + 6):
                seasonal_order = (1, 1, 0, seasonal_period)
            else:
                seasonal_order = (0, 0, 0, 0)
            model = SARIMAX(
                arr,
                exog=exog_arr,
                order=(1, 1, 1),
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fit = model.fit(disp=False)
            preds = [float(v) for v in fit.forecast(steps=horizon, exog=future_arr)]
            residuals = [float(v) for v in fit.resid] if hasattr(fit, "resid") else []
            sigma = float(np.std(residuals)) if residuals else 0.0
            return preds, sigma
        except Exception:
            return None

    def _forecast_with_xgboost(
        self,
        values: list[float],
        exog_values: list[list[float]],
        horizon: int,
        future_exog: list[list[float]],
        max_lag: int,
        xgb_params: dict[str, Any],
    ) -> tuple[list[float], float] | None:
        if XGBRegressor is None:
            return None
        if len(values) < 18:
            return None
        if len(exog_values) != len(values):
            return None
        if horizon < 1 or len(future_exog) != horizon:
            return None

        max_lag = max(3, min(24, int(max_lag)))
        if len(values) <= max_lag + 2:
            return None
        try:
            arr = np.array(values, dtype=float)
            exog_arr = np.array(exog_values, dtype=float)
            future_arr = np.array(future_exog, dtype=float)
            if exog_arr.ndim != 2 or future_arr.ndim != 2:
                return None
            if exog_arr.shape[1] != future_arr.shape[1]:
                return None

            train_x: list[list[float]] = []
            train_y: list[float] = []
            for idx in range(max_lag, len(arr)):
                row = [
                    float(arr[idx - 1]),
                    float(arr[idx - 2]),
                    float(arr[idx - 3]),
                    float(arr[idx - 12]),
                    *[float(v) for v in exog_arr[idx].tolist()],
                ]
                train_x.append(row)
                train_y.append(float(arr[idx]))

            if len(train_x) < 12:
                return None

            model = XGBRegressor(
                objective="reg:squarederror",
                n_estimators=max(50, min(1000, int(xgb_params.get("n_estimators", 300)))),
                learning_rate=max(0.005, min(0.4, float(xgb_params.get("learning_rate", 0.05)))),
                max_depth=max(2, min(12, int(xgb_params.get("max_depth", 4)))),
                subsample=max(0.5, min(1.0, float(xgb_params.get("subsample", 0.9)))),
                colsample_bytree=max(0.5, min(1.0, float(xgb_params.get("colsample_bytree", 0.9)))),
                random_state=42,
                n_jobs=1,
            )
            x_mat = np.array(train_x, dtype=float)
            y_vec = np.array(train_y, dtype=float)
            model.fit(x_mat, y_vec)

            train_pred = model.predict(x_mat)
            residuals = [float(y_vec[i] - train_pred[i]) for i in range(len(y_vec))]
            sigma = float(np.std(residuals)) if residuals else 0.0

            history = [float(v) for v in arr.tolist()]
            preds: list[float] = []
            for step in range(horizon):
                exog_step = [float(v) for v in future_arr[step].tolist()]
                row = [
                    float(history[-1]),
                    float(history[-2]),
                    float(history[-3]),
                    float(history[-12]),
                    *exog_step,
                ]
                pred = float(model.predict(np.array([row], dtype=float))[0])
                preds.append(pred)
                history.append(pred)

            return preds, sigma
        except Exception:
            return None

    def _forecast_with_auto_arima(
        self,
        values: list[float],
        horizon: int,
        seasonal_period: int,
    ) -> tuple[list[float], float] | None:

        if len(values) < 4:
            return None
        try:
            season_length = seasonal_period if seasonal_period > 1 and len(values) >= (seasonal_period + 1) else 1
            model = SF_AutoARIMA(season_length=season_length, nmodels=10)
            model.fit(y=np.array(values, dtype=float))
            result = model.predict(h=horizon)
            preds = [float(v) for v in result["mean"]]
            sigma = float(np.std(values)) if len(values) > 1 else 0.0
            return preds, sigma
        except Exception:
            return None

    def _forecast_with_auto_ets(
        self,
        values: list[float],
        horizon: int,
        seasonal_period: int,
    ) -> tuple[list[float], float] | None:

        if len(values) < 4:
            return None
        try:
            season_length = seasonal_period if seasonal_period > 1 and len(values) >= (seasonal_period + 1) else 1
            model = SF_AutoETS(season_length=season_length, model="ZZZ")
            model.fit(y=np.array(values, dtype=float))
            result = model.predict(h=horizon)
            preds = [float(v) for v in result["mean"]]
            sigma = float(np.std(values)) if len(values) > 1 else 0.0
            return preds, sigma
        except Exception:
            return None

    def _forecast_with_auto_theta(
        self,
        values: list[float],
        horizon: int,
        seasonal_period: int,
    ) -> tuple[list[float], float] | None:

        if len(values) < 4:
            return None
        try:
            season_length = seasonal_period if seasonal_period > 1 and len(values) >= (seasonal_period + 1) else 1
            model = SF_AutoTheta(season_length=season_length)
            model.fit(y=np.array(values, dtype=float))
            result = model.predict(h=horizon)
            preds = [float(v) for v in result["mean"]]
            sigma = float(np.std(values)) if len(values) > 1 else 0.0
            return preds, sigma
        except Exception:
            return None

    @staticmethod
    def _error_metrics(actual: list[float], predicted: list[float]) -> tuple[float, float]:

        if not actual or not predicted or len(actual) != len(predicted):
            return 0.0, 0.0
        errors = [predicted[i] - actual[i] for i in range(len(actual))]
        mse = sum(err * err for err in errors) / len(errors)
        mae = sum(abs(err) for err in errors) / len(errors)
        return math.sqrt(mse), mae

    @staticmethod
    def _extended_error_metrics(actual: list[float], predicted: list[float]) -> dict[str, float]:

        if not actual or not predicted or len(actual) != len(predicted):
            return {
                "rmse": 0.0,
                "mae": 0.0,
                "mape": 0.0,
                "smape": 0.0,
                "nmae": 0.0,
                "r2": 0.0,
            }

        errors = [predicted[i] - actual[i] for i in range(len(actual))]
        abs_errors = [abs(err) for err in errors]
        mse = sum(err * err for err in errors) / len(errors)
        mae = sum(abs_errors) / len(abs_errors)

        non_zero_actual_pairs = [
            (abs(actual[i]), abs_errors[i]) for i in range(len(actual)) if abs(actual[i]) > 1e-9
        ]
        if non_zero_actual_pairs:
            mape = sum(err / act for act, err in non_zero_actual_pairs) / len(non_zero_actual_pairs)
        else:
            mape = 0.0

        smape_terms: list[float] = []
        for i in range(len(actual)):
            denom = abs(actual[i]) + abs(predicted[i])
            if denom > 1e-9:
                smape_terms.append((2.0 * abs_errors[i]) / denom)
        smape = sum(smape_terms) / len(smape_terms) if smape_terms else 0.0

        mean_abs_actual = sum(abs(v) for v in actual) / len(actual) if actual else 0.0
        nmae = (mae / mean_abs_actual) if mean_abs_actual > 1e-9 else 0.0

        mean_actual = sum(actual) / len(actual) if actual else 0.0
        ss_res = sum((actual[i] - predicted[i]) ** 2 for i in range(len(actual)))
        ss_tot = sum((actual[i] - mean_actual) ** 2 for i in range(len(actual)))
        r2 = (1.0 - (ss_res / ss_tot)) if ss_tot > 1e-9 else 0.0

        return {
            "rmse": math.sqrt(mse),
            "mae": mae,
            "mape": mape,
            "smape": smape,
            "nmae": nmae,
            "r2": r2,
        }

    @staticmethod
    def _rolling_windows(length: int, min_train: int) -> list[int]:

        if length <= min_train + 1:
            return []
        base_holdout = min(12, max(1, length // 4))
        candidates = sorted(
            {
                base_holdout,
                max(3, base_holdout // 2),
                min(12, max(4, length // 6)),
            },
            reverse=True,
        )
        return [w for w in candidates if w >= 1 and (length - w) >= min_train]

    @staticmethod
    def _seasonal_naive_forecast(values: list[float], horizon: int, season_length: int) -> list[float]:

        if horizon <= 0:
            return []
        if not values:
            return [0.0 for _ in range(horizon)]
        if len(values) < season_length:
            last_val = float(values[-1])
            return [last_val for _ in range(horizon)]
        tail = [float(v) for v in values[-season_length:]]
        return [tail[idx % season_length] for idx in range(horizon)]

    def _seasonal_naive_backtest(
        self,
        values: list[float],
        periods: list[str],
        season_length: int,
        min_train_points: int,
    ) -> tuple[dict[str, float], list[dict[str, float | str]], list[float]]:

        if len(values) < 18:
            return self._extended_error_metrics([], []), [], []
        windows = self._rolling_windows(len(values), min_train=max(4, min_train_points))
        if not windows:
            return self._extended_error_metrics([], []), [], []

        all_actual: list[float] = []
        all_pred: list[float] = []
        representative_points: list[dict[str, float | str]] = []

        for fold_idx, window in enumerate(windows):
            train_vals = values[:-window]
            test_vals = values[-window:]
            preds = self._seasonal_naive_forecast(train_vals, window, season_length=season_length)
            if len(preds) != len(test_vals):
                continue
            all_actual.extend(float(v) for v in test_vals)
            all_pred.extend(float(v) for v in preds)

            if fold_idx == 0:
                backtest_periods = periods[-window:] if len(periods) >= window else []
                representative_points = [
                    {
                        "period": backtest_periods[idx] if idx < len(backtest_periods) else f"T{idx + 1}",
                        "actual": float(test_vals[idx]),
                        "predicted": float(preds[idx]),
                    }
                    for idx in range(len(test_vals))
                ]

        metrics = self._extended_error_metrics(all_actual, all_pred)
        residuals = [all_pred[idx] - all_actual[idx] for idx in range(len(all_actual))] if all_actual else []
        return metrics, representative_points, residuals

    @staticmethod
    def _calibrated_sigma(
        base_sigma: float,
        residuals: list[float],
        model_type: ForecastModelType,
    ) -> float:

        sigma = float(base_sigma) if base_sigma and math.isfinite(base_sigma) else 0.0
        if residuals:
            arr = np.array([float(v) for v in residuals], dtype=float)
            abs_arr = np.abs(arr)
            std_est = float(np.std(arr))
            mad = float(np.median(np.abs(arr - np.median(arr))))
            mad_sigma = 1.4826 * mad
            q84 = float(np.percentile(abs_arr, 84)) if len(abs_arr) > 0 else 0.0
            sigma = max(sigma, std_est, mad_sigma, q84)
        if model_type == ForecastModelType.XGBOOST:
            sigma *= 1.2
        return max(0.0, sigma)

    def _fit_score_and_forecast(
        self,
        values: list[float],
        periods: list[str],
        month_numbers: list[int],
        exog_columns: list[str],
        exog_values: list[list[float]],
        horizon: int,
        method: str,
        policy: dict[str, Any],
        holdout_periods: list[str] | None = None,
        holdout_values: list[float] | None = None,
    ) -> dict[str, Any] | None:

        if len(values) < 4:
            return None

        min_train = int(policy.get("min_train_points", 6))
        if method == "sarimax":
            min_train = int(policy.get("sarimax_min_train_points", min_train))
        elif method == "xgboost":
            min_train = int(policy.get("xgboost_min_train_points", min_train))
        windows = self._rolling_windows(len(values), min_train=min_train)
        if not windows:
            return None

        def _subset_exog(columns: list[str], matrix: list[list[float]], selected: list[str]) -> list[list[float]]:
            if not matrix or not selected:
                return []
            index_map = {name: idx for idx, name in enumerate(columns)}
            selected_idx = [index_map[name] for name in selected if name in index_map]
            if not selected_idx:
                return []
            return [[float(row[idx]) for idx in selected_idx] for row in matrix]

        def _build_exog_feature_sets() -> list[list[str]]:
            if method not in {"sarimax", "xgboost"} or not exog_columns:
                return []

            dynamic_columns = [col for col in exog_columns if not self._is_engineered_feature_name(col)]
            engineered_columns = [col for col in exog_columns if self._is_engineered_feature_name(col)]
            ordered_dynamic = dynamic_columns[:]
            if not ordered_dynamic:
                return [engineered_columns[:]] if engineered_columns else [exog_columns[:]]

            max_dynamic = max(1, min(len(ordered_dynamic), int(policy.get("sarimax_dynamic_driver_limit", 3))))
            adaptive_dynamic = max(max_dynamic, min(len(ordered_dynamic), int(math.ceil(math.sqrt(len(ordered_dynamic))))))
            candidate_sizes = sorted(
                {
                    1,
                    min(2, len(ordered_dynamic)),
                    min(3, len(ordered_dynamic)),
                    min(adaptive_dynamic, len(ordered_dynamic)),
                    len(ordered_dynamic),
                }
            )

            feature_sets: list[list[str]] = []
            seen: set[tuple[str, ...]] = set()
            for size in candidate_sizes:
                selected_dynamic = ordered_dynamic[:size]
                selected = [*selected_dynamic, *engineered_columns]
                ordered_selected = [col for col in exog_columns if col in selected]
                key = tuple(ordered_selected)
                if not key or key in seen:
                    continue
                feature_sets.append(ordered_selected)
                seen.add(key)
            return feature_sets if feature_sets else [exog_columns[:]]

        exog_feature_sets = _build_exog_feature_sets()

        seasonal_period = max(1, min(24, int(policy.get("seasonal_period", 12))))
        xgboost_max_lag = max(3, min(24, int(policy.get("xgboost_max_lag", 12))))
        xgboost_params = dict(policy.get("xgboost_params") or {})

        def _fit_backtest_fold(window: int, selected_exog_columns: list[str] | None = None) -> tuple[list[float], float, list[str] | None] | None:
            fold_train = values[:-window]
            fold_test = values[-window:]
            fold_train_exog = exog_values[:-window] if exog_values else []
            fold_test_exog = exog_values[-window:] if exog_values else []

            if method == "ses":
                fit = self._forecast_with_ets(fold_train, window, seasonal_period)
                if not fit:
                    return None
                preds, sigma = fit
                return preds, sigma, None
            if method == "arima":
                fit = self._forecast_with_arima(fold_train, window, seasonal_period)
                if not fit:
                    return None
                preds, sigma = fit
                return preds, sigma, None
            if method == "sarimax":
                if not fold_train_exog or not fold_test_exog:
                    return None
                sarimax_columns = selected_exog_columns or exog_columns
                sel_train = _subset_exog(exog_columns, fold_train_exog, sarimax_columns)
                sel_test = _subset_exog(exog_columns, fold_test_exog, sarimax_columns)
                has_drivers = bool(set(sarimax_columns) - {"month_sin", "month_cos"})
                fit = self._forecast_with_sarimax(
                    fold_train,
                    sel_train,
                    window,
                    sel_test,
                    seasonal_period,
                    has_drivers,
                )
                if not fit:
                    return None
                preds, sigma = fit
                return preds, sigma, sarimax_columns
            if method == "xgboost":
                if not fold_train_exog or not fold_test_exog:
                    return None
                xgb_columns = selected_exog_columns or exog_columns
                sel_train = _subset_exog(exog_columns, fold_train_exog, xgb_columns)
                sel_test = _subset_exog(exog_columns, fold_test_exog, xgb_columns)
                fit = self._forecast_with_xgboost(
                    fold_train,
                    sel_train,
                    window,
                    sel_test,
                    xgboost_max_lag,
                    xgboost_params,
                )
                if not fit:
                    return None
                preds, sigma = fit
                return preds, sigma, xgb_columns
            if method == "auto_arima":
                fit = self._forecast_with_auto_arima(fold_train, window, seasonal_period)
                if not fit:
                    return None
                preds, sigma = fit
                return preds, sigma, None
            if method == "auto_ets":
                fit = self._forecast_with_auto_ets(fold_train, window, seasonal_period)
                if not fit:
                    return None
                preds, sigma = fit
                return preds, sigma, None
            if method == "auto_theta":
                fit = self._forecast_with_auto_theta(fold_train, window, seasonal_period)
                if not fit:
                    return None
                preds, sigma = fit
                return preds, sigma, None
            return None

        model_type_map = {
            "ses": ForecastModelType.EXPONENTIAL_SMOOTHING,
            "arima": ForecastModelType.ARIMA,
            "sarimax": ForecastModelType.SARIMAX,
            "xgboost": ForecastModelType.XGBOOST,
            "auto_arima": ForecastModelType.AUTO_ARIMA,
            "auto_ets": ForecastModelType.AUTO_ETS,
            "auto_theta": ForecastModelType.AUTO_THETA,
        }
        model_type = model_type_map.get(method)
        if not model_type:
            return None

        all_actual: list[float] = []
        all_pred: list[float] = []
        residuals: list[float] = []
        representative_points: list[dict[str, float | str]] = []
        sigma_candidates: list[float] = []

        candidate_sets = exog_feature_sets if exog_feature_sets else [[]]
        best_exog_columns: list[str] = []
        best_candidate_metrics: dict[str, float] | None = None
        best_candidate_payload: dict[str, Any] | None = None

        for candidate_columns in candidate_sets:
            candidate_actual: list[float] = []
            candidate_pred: list[float] = []
            candidate_residuals: list[float] = []
            candidate_sigma_candidates: list[float] = []
            candidate_representative_points: list[dict[str, float | str]] = []

            for fold_idx, window in enumerate(windows):
                fold_fit = _fit_backtest_fold(window, candidate_columns if candidate_columns else None)
                if not fold_fit:
                    continue
                fold_preds, fold_sigma, used_columns = fold_fit
                fold_test = values[-window:]
                if len(fold_preds) != len(fold_test):
                    continue
                candidate_actual.extend(float(v) for v in fold_test)
                candidate_pred.extend(float(v) for v in fold_preds)
                candidate_residuals.extend(float(fold_preds[idx]) - float(fold_test[idx]) for idx in range(len(fold_test)))
                candidate_sigma_candidates.append(float(fold_sigma))

                if fold_idx == 0:
                    backtest_periods = periods[-window:] if len(periods) >= window else []
                    candidate_representative_points = [
                        {
                            "period": backtest_periods[idx] if idx < len(backtest_periods) else f"T{idx + 1}",
                            "actual": float(fold_test[idx]),
                            "predicted": float(fold_preds[idx]),
                        }
                        for idx in range(len(fold_test))
                    ]
                    if used_columns:
                        candidate_columns = used_columns

            if not candidate_actual or not candidate_pred:
                continue

            candidate_metrics = self._extended_error_metrics(candidate_actual, candidate_pred)
            if best_candidate_metrics is None or (
                float(candidate_metrics["mae"]) < float(best_candidate_metrics["mae"]) or (
                    math.isclose(float(candidate_metrics["mae"]), float(best_candidate_metrics["mae"]), rel_tol=1e-9, abs_tol=1e-9)
                    and float(candidate_metrics["rmse"]) < float(best_candidate_metrics["rmse"])
                )
            ):
                best_candidate_metrics = candidate_metrics
                best_exog_columns = candidate_columns[:]
                best_candidate_payload = {
                    "all_actual": candidate_actual,
                    "all_pred": candidate_pred,
                    "residuals": candidate_residuals,
                    "sigma_candidates": candidate_sigma_candidates,
                    "representative_points": candidate_representative_points,
                }

        if best_candidate_payload:
            all_actual = [float(v) for v in best_candidate_payload["all_actual"]]
            all_pred = [float(v) for v in best_candidate_payload["all_pred"]]
            residuals = [float(v) for v in best_candidate_payload["residuals"]]
            sigma_candidates = [float(v) for v in best_candidate_payload["sigma_candidates"]]
            representative_points = list(best_candidate_payload["representative_points"])

        if not all_actual or not all_pred:
            return None

        metrics = self._extended_error_metrics(all_actual, all_pred)

        if method == "ses":
            final_fit = self._forecast_with_ets(values, horizon, seasonal_period)
        elif method == "arima":
            final_fit = self._forecast_with_arima(values, horizon, seasonal_period)
        elif method == "sarimax":
            if not exog_values:
                return None
            sarimax_columns = best_exog_columns or exog_columns
            sel_full = _subset_exog(exog_columns, exog_values, sarimax_columns)
            sel_future = self._build_future_exog(sarimax_columns, sel_full, month_numbers, horizon)
            has_drivers = bool(set(sarimax_columns) - {"month_sin", "month_cos"})
            final_fit = self._forecast_with_sarimax(values, sel_full, horizon, sel_future, seasonal_period, has_drivers)
        elif method == "xgboost":
            if not exog_values:
                return None
            xgb_columns = best_exog_columns or exog_columns
            sel_full = _subset_exog(exog_columns, exog_values, xgb_columns)
            final_fit = self._forecast_with_xgboost(
                values,
                sel_full,
                horizon,
                self._build_future_exog(xgb_columns, sel_full, month_numbers, horizon),
                xgboost_max_lag,
                xgboost_params,
            )
        elif method == "auto_arima":
            final_fit = self._forecast_with_auto_arima(values, horizon, seasonal_period)
        elif method == "auto_ets":
            final_fit = self._forecast_with_auto_ets(values, horizon, seasonal_period)
        elif method == "auto_theta":
            final_fit = self._forecast_with_auto_theta(values, horizon, seasonal_period)
        else:
            final_fit = None

        if not final_fit:
            return None

        preds, model_sigma = final_fit

        if self._is_implausible_forecast_run(values, preds, representative_points):
            return None

        if holdout_periods and holdout_values and len(holdout_periods) == len(holdout_values):
            holdout_h = len(holdout_values)
            holdout_fit: tuple[list[float], float] | None = None
            if method == "ses":
                holdout_fit = self._forecast_with_ets(values, holdout_h, seasonal_period)
            elif method == "arima":
                holdout_fit = self._forecast_with_arima(values, holdout_h, seasonal_period)
            elif method == "sarimax":
                if exog_values:
                    sarimax_columns = best_exog_columns or exog_columns
                    sel_full = _subset_exog(exog_columns, exog_values, sarimax_columns)
                    sel_future = self._build_future_exog(
                        sarimax_columns,
                        sel_full,
                        month_numbers,
                        holdout_h,
                    )
                    has_drivers = bool(set(sarimax_columns) - {"month_sin", "month_cos"})
                    holdout_fit = self._forecast_with_sarimax(
                        values,
                        sel_full,
                        holdout_h,
                        sel_future,
                        seasonal_period,
                        has_drivers,
                    )
            elif method == "xgboost":
                if exog_values:
                    xgb_columns = best_exog_columns or exog_columns
                    sel_full = _subset_exog(exog_columns, exog_values, xgb_columns)
                    holdout_fit = self._forecast_with_xgboost(
                        values,
                        sel_full,
                        holdout_h,
                        self._build_future_exog(xgb_columns, sel_full, month_numbers, holdout_h),
                        xgboost_max_lag,
                        xgboost_params,
                    )
            elif method == "auto_arima":
                holdout_fit = self._forecast_with_auto_arima(values, holdout_h, seasonal_period)
            elif method == "auto_ets":
                holdout_fit = self._forecast_with_auto_ets(values, holdout_h, seasonal_period)
            elif method == "auto_theta":
                holdout_fit = self._forecast_with_auto_theta(values, holdout_h, seasonal_period)

            if holdout_fit:
                holdout_preds, _ = holdout_fit
                if len(holdout_preds) == holdout_h:
                    representative_points = [
                        {
                            "period": str(holdout_periods[idx]),
                            "actual": float(holdout_values[idx]),
                            "predicted": float(holdout_preds[idx]),
                        }
                        for idx in range(holdout_h)
                    ]

        sigma_from_folds = float(max(sigma_candidates)) if sigma_candidates else 0.0
        sigma = self._calibrated_sigma(max(model_sigma, sigma_from_folds), residuals, model_type)

        rmse = float(metrics["rmse"])
        mae = float(metrics["mae"])
        return {
            "model_type": model_type,
            "preds": preds,
            "sigma": sigma,
            "rmse": rmse,
            "mae": mae,
            "mape": float(metrics["mape"]),
            "smape": float(metrics["smape"]),
            "nmae": float(metrics["nmae"]),
            "r2": float(metrics["r2"]),
            "exog_columns": best_exog_columns if model_type in {ForecastModelType.SARIMAX, ForecastModelType.XGBOOST} else [],
            "feature_set_columns": best_exog_columns if best_exog_columns else [],
            "feature_set_count": len(candidate_sets) if exog_feature_sets else 0,
            "backtest_points": representative_points,
            "rolling_windows": len(windows),
            "rolling_residual_sigma": float(np.std(np.array(residuals, dtype=float))) if residuals else 0.0,
        }

    def _build_points_from_monthly_preds(
        self,
        preds: list[float],
        sigma: float,
        training_end_fy: int,
        forecast_fys: list[int],
        confidence_level: int,
        training_values: list[float] | None = None,
    ) -> tuple[list[ForecastPoint], list[ForecastPoint]]:

        z = _z_for_confidence(confidence_level)
        safe_sigma = sigma
        if safe_sigma <= 0:
            safe_sigma = 0.1 * max(1.0, abs(float(np.mean(preds)))) if preds else 0.1

        pred_array = np.array([float(p) for p in preds], dtype=float)
        pred_mean = float(np.mean(pred_array)) if len(pred_array) > 0 else 1.0
        pred_std = float(np.std(pred_array)) if len(pred_array) > 0 else 0.0
        cv = pred_std / abs(pred_mean) if pred_mean != 0 else 0.0
        
        if cv < 0.15:
            downside_cap = 0.40
        elif cv < 0.30:
            downside_cap = 0.60
        elif cv < 0.50:
            downside_cap = 0.75
        else:
            downside_cap = 0.85

        enforce_non_negative = True
        if training_values:
            enforce_non_negative = not any(float(v) < 0.0 for v in training_values if v is not None)

        monthly_points: list[ForecastPoint] = []
        for m_idx, monthly_value in enumerate(preds):
            fy_offset = m_idx // 12
            month_no = (m_idx % 12) + 1
            fy = training_end_fy + 1 + fy_offset
            band = z * safe_sigma * math.sqrt(m_idx + 1)
            raw_value = float(monthly_value)
            value = max(0.0, raw_value) if enforce_non_negative else raw_value
            downside_band = min(band, value * downside_cap) if value > 0 else band
            lower_raw = value - downside_band
            lower = float(max(0.0, lower_raw) if enforce_non_negative else lower_raw)
            upper = float(max(lower, value + band))
            monthly_points.append(
                ForecastPoint(
                    period=f"FY{fy}-M{month_no:02d}",
                    value=value,
                    lower_bound=lower,
                    upper_bound=upper,
                )
            )

        annual_points: list[ForecastPoint] = []
        for idx, fy in enumerate(forecast_fys):
            start = idx * 12
            end = start + 12
            fy_months = monthly_points[start:end]
            value = float(sum(point.value for point in fy_months))
            band = z * safe_sigma * math.sqrt((idx + 1) * 12)
            downside_band = min(band, value * downside_cap) if value > 0 else band
            lower_raw = value - downside_band
            lower = float(max(0.0, lower_raw) if enforce_non_negative else lower_raw)
            upper = float(max(lower, value + band))
            annual_points.append(
                ForecastPoint(
                    period=f"FY{fy}",
                    value=value,
                    lower_bound=lower,
                    upper_bound=upper,
                )
            )

        return annual_points, monthly_points

    def run(
        self,
        rows: list[dict[str, Any]],
        horizon_years: int,
        policy: dict[str, Any] | None = None,
    ) -> ForecastResult:

        resolved_policy = self._resolve_policy(policy)
        confidence_level = int(resolved_policy.get("confidence_level", self._settings.forecast_confidence_level))

        valid, validation_error = self.validate_training_rows(rows)
        if not valid:
            return ForecastResult(
                forecast_points=[],
                monthly_forecast_points=[],
                model_type=ForecastModelType.LINEAR_TREND,
                training_end_fy=0,
                forecast_fys=[],
            confidence_level=confidence_level,
                model_metadata={"status": "invalid_training_input"},
                training_data_points=0,
                rmse_backtest=0.0,
                mae_backtest=0.0,
                notes=validation_error or "Invalid forecasting input.",
            )

        series = self.extract_training_series(rows)
        if not series.years or not series.values:
            return ForecastResult(
                forecast_points=[],
                monthly_forecast_points=[],
                model_type=ForecastModelType.LINEAR_TREND,
                training_end_fy=0,
                forecast_fys=[],
                confidence_level=confidence_level,
                model_metadata={"status": "no_training_data"},
                training_data_points=0,
                rmse_backtest=0.0,
                mae_backtest=0.0,
                notes="Could not build a completed-year training series from SQL results.",
            )

        metric_col = self._find_metric_column(rows)
        year_key, month_key, max_key = self._detect_time_keys(rows)
        training_years = set(series.years)
        original_training_values: list[float] = []
        if metric_col and year_key and training_years:
            for row in rows:
                fy = _to_int(row.get(year_key))
                if fy is None or fy not in training_years:
                    continue
                raw_value = _to_float(row.get(metric_col))
                if raw_value is not None:
                    original_training_values.append(raw_value)

        signal_input = original_training_values if original_training_values else series.values
        signal_ok, signal_meta = self._has_sufficient_revenue_signal(signal_input)
        has_max_month_key = any(row.get(max_key) is not None for row in rows) if max_key else False
        if not signal_ok and not has_max_month_key:
            total_points = int(signal_meta.get("total_points") or 0)
            non_zero_points = int(signal_meta.get("non_zero_points") or 0)
            non_zero_ratio = float(signal_meta.get("non_zero_ratio") or 0.0)
            return ForecastResult(
                forecast_points=[],
                monthly_forecast_points=[],
                model_type=ForecastModelType.LINEAR_TREND,
                training_end_fy=max(series.years) if series.years else 0,
                forecast_fys=[],
                confidence_level=confidence_level,
                model_metadata={
                    "status": "insufficient_signal",
                    "quality_status": "caution",
                    "total_points": str(total_points),
                    "non_zero_points": str(non_zero_points),
                    "non_zero_ratio": f"{non_zero_ratio:.6f}",
                    "min_non_zero_points": str(max(1, int(self._settings.forecast_min_non_zero_points))),
                    "min_non_zero_ratio": f"{max(0.0, min(1.0, float(self._settings.forecast_min_non_zero_ratio))):.6f}",
                },
                training_data_points=total_points,
                rmse_backtest=0.0,
                mae_backtest=0.0,
                notes=(
                    "Insufficient revenue signal for a reliable forecast: "
                    f"{non_zero_points} non-zero month(s) out of {total_points}. "
                    "Try a broader slice (for example remove one hierarchy filter) or switch to a metric with stronger activity."
                ),
            )

        training_end_fy = self.find_completed_fy(rows, year_key=year_key, month_key=month_key, max_month_key=max_key)
        if training_end_fy is None:
            training_end_fy = max(series.years) if series.years else 0

        holdout_periods: list[str] = []
        holdout_values: list[float] = []
        if metric_col and year_key and month_key and training_end_fy > 0:
            holdout_month_totals: dict[int, float] = {}
            for row in rows:
                fy = _to_int(row.get(year_key))
                if fy is None or fy != training_end_fy:
                    continue
                month = _to_int(row.get(month_key))
                if month is None or month < 1 or month > 12:
                    continue
                value = _to_float(row.get(metric_col))
                holdout_month_totals[month] = holdout_month_totals.get(month, 0.0) + (float(value) if value is not None else 0.0)
            if holdout_month_totals:
                holdout_periods = [f"FY{training_end_fy}-M{month:02d}" for month in range(1, 13)]
                holdout_values = [float(holdout_month_totals.get(month, 0.0)) for month in range(1, 13)]

        horizon = max(1, int(horizon_years or self._settings.forecast_horizon_years))
        forecast_fys = [training_end_fy + i for i in range(1, horizon + 1)]
        horizon_months = horizon * 12

        baseline_metrics, baseline_backtest_points, baseline_residuals = self._seasonal_naive_backtest(
            series.values,
            series.periods,
            season_length=max(1, int(resolved_policy.get("seasonal_period", 12))),
            min_train_points=max(4, int(resolved_policy.get("min_train_points", 6))),
        )
        baseline_mae = float(baseline_metrics.get("mae") or 0.0)
        baseline_rmse = float(baseline_metrics.get("rmse") or 0.0)
        baseline_mape = float(baseline_metrics.get("mape") or 0.0)

        comparison_runs: list[dict[str, Any]] = []
        for method in (resolved_policy.get("model_candidates") or []):
            run = self._fit_score_and_forecast(
                series.values,
                series.periods,
                series.month_numbers,
                series.exog_columns,
                series.exog_values,
                horizon_months,
                str(method),
                resolved_policy,
                holdout_periods=holdout_periods,
                holdout_values=holdout_values,
            )
            if run:
                comparison_runs.append(run)

        comparison_forecast_points: dict[str, list[ForecastPoint]] = {}
        comparison_monthly_points: dict[str, list[ForecastPoint]] = {}
        comparison_backtest: dict[str, list[dict[str, float | str]]] = {}
        comparison_metrics: dict[str, dict[str, float | int | str]] = {}
        comparison_metrics_list: list[dict[str, float | int | str]] = []

        for run in comparison_runs:
            model_key = run["model_type"].value
            annual_pts, monthly_pts = self._build_points_from_monthly_preds(
                run["preds"],
                float(run["sigma"]),
                training_end_fy,
                forecast_fys,
                confidence_level,
                training_values=series.values,
            )
            comparison_forecast_points[model_key] = annual_pts
            comparison_monthly_points[model_key] = monthly_pts
            comparison_backtest[model_key] = run.get("backtest_points") or []

        ranked_runs, ranking_meta = self._rank_comparison_runs(
            comparison_runs,
            tie_band_mae_pct=float(resolved_policy.get("rank_tie_mae_pct", self._settings.forecast_rank_tie_mae_pct)),
        )
        for idx, run in enumerate(ranked_runs, start=1):
            model_key = run["model_type"].value
            metric_row = {
                "model": model_key,
                "rank": idx,
                "mae": float(run.get("mae") or 0.0),
                "rmse": float(run.get("rmse") or 0.0),
                "mape": float(run.get("mape") or 0.0),
                "smape": float(run.get("smape") or 0.0),
                "nmae": float(run.get("nmae") or 0.0),
                "r2": float(run.get("r2") or 0.0),
            }
            comparison_metrics[model_key] = metric_row
            comparison_metrics_list.append(metric_row)

        if ranked_runs:
            selected = ranked_runs[0]
            model_type = selected["model_type"]
            preds = selected["preds"]
            sigma = float(selected["sigma"])
            rmse = float(selected["rmse"])
            mae = float(selected["mae"])
        else:
            model_type = ForecastModelType.LINEAR_TREND
            try:
                preds, sigma = self._forecast_with_linear(series.values, horizon_months)
            except Exception:
                preds = [float(series.values[-1]) for _ in range(horizon_months)]
                sigma = 0.0
            try:
                rmse, mae = self._backtest(series.values)
            except Exception:
                rmse, mae = 0.0, 0.0

        weak_uplift_vs_baseline = False
        if baseline_mae > 1e-9:
            weak_uplift_vs_baseline = float(mae) > (0.95 * baseline_mae)

        quality_status = "business_ready"
        if weak_uplift_vs_baseline:
            quality_status = "caution"
        if float(mae) <= 0.0:
            quality_status = "caution"

        points, monthly_points = self._build_points_from_monthly_preds(
            preds,
            sigma,
            training_end_fy,
            forecast_fys,
            confidence_level,
            training_values=series.values,
        )

        selected_sarimax_columns = next(
            (
                run.get("exog_columns") or []
                for run in ranked_runs
                if run.get("model_type") == ForecastModelType.SARIMAX
            ),
            [],
        )

        selected_metrics = next(
            (
                metric
                for metric in comparison_metrics_list
                if str(metric.get("model")) == model_type.value
            ),
            {},
        )
        selected_rank = int(selected_metrics.get("rank") or 1) if selected_metrics else 1
        selected_feature_set_columns = next(
            (
                run.get("feature_set_columns") or []
                for run in ranked_runs
                if run.get("model_type") == model_type
            ),
            [],
        )
        selected_dynamic_columns = [
            column_name
            for column_name in (series.exog_columns or [])
            if not self._is_engineered_feature_name(column_name)
        ]

        return ForecastResult(
            forecast_points=points,
            monthly_forecast_points=monthly_points,
            comparison_forecast_points=comparison_forecast_points,
            comparison_monthly_points=comparison_monthly_points,
            comparison_backtest=comparison_backtest,
            comparison_metrics=comparison_metrics,
            comparison_metrics_list=comparison_metrics_list,
            model_type=model_type,
            training_end_fy=training_end_fy,
            forecast_fys=forecast_fys,
            confidence_level=confidence_level,
            model_metadata={
                "source": "completed_financial_years_only",
                "training_granularity": "monthly",
                "horizon_years": str(horizon),
                "comparison_models": ",".join(r["model_type"].value for r in ranked_runs),
                "ses_mae": f"{next((r['mae'] for r in ranked_runs if r['model_type'] == ForecastModelType.EXPONENTIAL_SMOOTHING), 0.0):.6f}",
                "arima_mae": f"{next((r['mae'] for r in ranked_runs if r['model_type'] == ForecastModelType.ARIMA), 0.0):.6f}",
                "sarimax_mae": f"{next((r['mae'] for r in ranked_runs if r['model_type'] == ForecastModelType.SARIMAX), 0.0):.6f}",
                "xgboost_mae": f"{next((r['mae'] for r in ranked_runs if r['model_type'] == ForecastModelType.XGBOOST), 0.0):.6f}",
                "auto_arima_mae": f"{next((r['mae'] for r in ranked_runs if r['model_type'] == ForecastModelType.AUTO_ARIMA), 0.0):.6f}",
                "auto_ets_mae": f"{next((r['mae'] for r in ranked_runs if r['model_type'] == ForecastModelType.AUTO_ETS), 0.0):.6f}",
                "auto_theta_mae": f"{next((r['mae'] for r in ranked_runs if r['model_type'] == ForecastModelType.AUTO_THETA), 0.0):.6f}",
                "baseline_model": "seasonal_naive",
                "baseline_mae": f"{baseline_mae:.6f}",
                "baseline_rmse": f"{baseline_rmse:.6f}",
                "baseline_mape": f"{baseline_mape:.6f}",
                "selected_vs_baseline_uplift_pct": (
                    f"{(100.0 * (baseline_mae - float(mae)) / baseline_mae):.2f}" if baseline_mae > 1e-9 else "0.00"
                ),
                "quality_status": quality_status,
                "weak_uplift_vs_baseline": "true" if weak_uplift_vs_baseline else "false",
                "auto_driver_selection": "statistical_scoring_runtime",
                "auto_driver_count": str(len(selected_dynamic_columns)),
                "auto_driver_columns": ",".join(selected_dynamic_columns),
                "selected_feature_set_columns": ",".join(selected_feature_set_columns),
                "sarimax_exog_columns": ",".join(selected_sarimax_columns),
                "selected_model": model_type.value,
                "selected_rank": str(selected_rank),
                "policy_models": ",".join(str(item) for item in (resolved_policy.get("model_candidates") or [])),
                "policy_seasonal_period": str(resolved_policy.get("seasonal_period", 12)),
                "policy_min_train_points": str(resolved_policy.get("min_train_points", 6)),
                "policy_sarimax_dynamic_driver_limit": str(resolved_policy.get("sarimax_dynamic_driver_limit", 3)),
                "selected_mae": f"{float(selected_metrics.get('mae') or mae):.6f}",
                "selected_rmse": f"{float(selected_metrics.get('rmse') or rmse):.6f}",
                "selected_mape": f"{float(selected_metrics.get('mape') or 0.0):.6f}",
                "selected_smape": f"{float(selected_metrics.get('smape') or 0.0):.6f}",
                "selected_nmae": f"{float(selected_metrics.get('nmae') or 0.0):.6f}",
                "selected_r2": f"{float(selected_metrics.get('r2') or 0.0):.6f}",
                **ranking_meta,
            },
            training_data_points=len(series.values),
            rmse_backtest=float(rmse),
            mae_backtest=float(mae),
            notes=(
                "Training used completed financial years only (max FY_MONTHNO=12), at monthly granularity; "
                "SES, ARIMA, SARIMAX, XGBoost, AutoARIMA, AutoETS, and AutoTheta were compared using rolling backtests. "
                "A seasonal-naive baseline was also evaluated to validate uplift."
                + (
                    " Selected model shows only marginal improvement over baseline, so interpret with caution."
                    if weak_uplift_vs_baseline
                    else ""
                )
            ),
        )

    def run_grouped(
        self,
        rows: list[dict[str, Any]],
        group_column: str,
        horizon_years: int,
        target_fys: list[int] | None = None,
        max_groups: int = 25,
        policy: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:

        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            value = row.get(group_column)
            if value is None or str(value).strip() == "":
                continue
            key = str(value)
            grouped.setdefault(key, []).append(row)

        breakdown_rows: list[dict[str, Any]] = []
        scored: list[tuple[str, float, ForecastResult]] = []
        for key, items in grouped.items():
            result = self.run(items, horizon_years, policy=policy)
            first_val = result.forecast_points[0].value if result.forecast_points else 0.0
            scored.append((key, first_val, result))

        scored.sort(key=lambda item: item[1], reverse=True)
        for key, _, result in scored[:max_groups]:
            points = result.forecast_points
            if target_fys:
                points = [
                    ForecastPoint(
                        period=f"FY{target_fys[idx]}",
                        value=point.value,
                        lower_bound=point.lower_bound,
                        upper_bound=point.upper_bound,
                    )
                    for idx, point in enumerate(result.forecast_points)
                    if idx < len(target_fys)
                ]
            for point in points:
                breakdown_rows.append(
                    {
                        "dimension": group_column,
                        "value": key,
                        "period": point.period,
                        "forecast": point.value,
                        "lower": point.lower_bound,
                        "upper": point.upper_bound,
                    }
                )
        return breakdown_rows


        latest_fy = max(completed)
        if metric_col and latest_fy in values_by_fy:
            latest_values = values_by_fy[latest_fy]
            latest_non_zero = sum(1 for v in latest_values if v > 1e-9) if latest_values else 0
            latest_ratio = latest_non_zero / len(latest_values) if latest_values else 0

            if latest_ratio < 0.2 and len(completed) > 1:
                prev_fy = completed[-2]
                if prev_fy in values_by_fy:
                    prev_values = values_by_fy[prev_fy]
                    prev_non_zero = sum(1 for v in prev_values if v > 1e-9) if prev_values else 0
                    prev_ratio = prev_non_zero / len(prev_values) if prev_values else 0
                    if prev_ratio >= 0.5:
                        return prev_fy

        return latest_fy
