"""Workload model — Prophet per employee, XGBoost fallback."""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

import config
from api_client import get_client
from data_preprocessing import add_engineered_features

logger = logging.getLogger(__name__)

PROPHET_DIR = config.MODEL_DIR / "workload_prophet"
PROPHET_DIR.mkdir(exist_ok=True)
FALLBACK_PATH = config.MODEL_DIR / "workload_fallback.pkl"

try:
    from prophet import Prophet

    HAS_PROPHET = True
except Exception:
    HAS_PROPHET = False


def _status(hours: float) -> str:
    if hours > config.WORKLOAD_OVERLOADED_HOURS:
        return "Overloaded"
    if hours < config.WORKLOAD_UNDERLOADED_HOURS:
        return "Underloaded"
    return "Normal"


def _intensity(hours: float) -> float:
    return float(
        np.clip((hours / config.WORKLOAD_STANDARD_HOURS) * 100, 0, 150)
    )


# ─── Training ────────────────────────────────────────────────────────────

def train(df: pd.DataFrame | None = None) -> Dict[str, Any]:
    if df is None:
        df = get_client().get_training_data()
    if df.empty:
        raise RuntimeError("No training data for workload model")

    df = add_engineered_features(df)

    # fix #9 — silence Prophet's chatty cmdstanpy logger
    if HAS_PROPHET:
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)

    prophet_count = 0
    fallback_rows: List[pd.DataFrame] = []

    for emp_id in df["employee_id"].dropna().astype(int).unique():
        emp = df[df["employee_id"] == emp_id].sort_values("time_stamp")

        if HAS_PROPHET and len(emp) >= config.MIN_HISTORY_DAYS:
            p_df = pd.DataFrame(
                {"ds": emp["time_stamp"], "y": emp["daily_hours_worked"]}
            ).dropna()
            if len(p_df) >= config.MIN_HISTORY_DAYS:
                model = Prophet(
                    yearly_seasonality=False,
                    weekly_seasonality=True,
                    daily_seasonality=False,
                )
                model.fit(p_df)
                joblib.dump(model, PROPHET_DIR / f"emp_{emp_id}.pkl")
                prophet_count += 1
                continue

        fallback_rows.append(emp)

    fallback_mae: float | None = None
    if fallback_rows:
        fb = pd.concat(fallback_rows, ignore_index=True)
        cols = [
            "previous_week_workload",
            "tasks_assigned_daily",
            "overtime_hours_per_day",
            "years_at_company",
            "is_senior",
        ]
        feature_cols = [c for c in cols if c in fb.columns]
        X = fb[feature_cols].fillna(0)
        y = pd.to_numeric(fb["daily_hours_worked"], errors="coerce").fillna(8)

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
        )
        fb_model = XGBRegressor(
            n_estimators=120,
            max_depth=4,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
        fb_model.fit(X_tr, y_tr)
        fallback_mae = float(mean_absolute_error(y_te, fb_model.predict(X_te)))
        joblib.dump(
            {"model": fb_model, "feature_cols": feature_cols, "mae": fallback_mae},
            FALLBACK_PATH,
        )
        logger.info("Workload fallback saved (MAE %.3f)", fallback_mae)

    summary: Dict[str, Any] = {
        "prophet_models": prophet_count,
        "fallback_rows": len(fallback_rows),
    }
    if fallback_mae is not None:
        summary["fallback_mae"] = fallback_mae
    return summary


# ─── Inference ───────────────────────────────────────────────────────────

def predict_all(df: pd.DataFrame | None = None) -> List[Dict[str, Any]]:
    api = get_client()
    if df is None:
        df = api.get_training_data()
    if df.empty:
        return []

    df = add_engineered_features(df)

    fallback = joblib.load(FALLBACK_PATH) if FALLBACK_PATH.exists() else None
    results: List[Dict[str, Any]] = []

    for emp_id in df["employee_id"].dropna().astype(int).unique():
        try:
            prophet_path = PROPHET_DIR / f"emp_{emp_id}.pkl"
            emp = df[df["employee_id"] == emp_id].sort_values("time_stamp")

            if HAS_PROPHET and prophet_path.exists():
                m = joblib.load(prophet_path)
                future = m.make_future_dataframe(periods=7)
                forecast = m.predict(future)
                weekly_hours = float(
                    np.clip(forecast.tail(7)["yhat"], 0, None).sum()
                )
            elif fallback is not None:
                latest = emp.iloc[[-1]]
                X = latest[fallback["feature_cols"]].fillna(0)
                daily = float(fallback["model"].predict(X)[0])
                weekly_hours = daily * 5
            else:
                continue

            status = _status(weekly_hours)
            intensity = _intensity(weekly_hours)

            api.save_prediction(
                employee_id=emp_id,
                prediction_type="workload",
                score=intensity,
                model_version=config.WORKLOAD_MODEL_VERSION,
                predicted_workload_hours=weekly_hours,
                future_workload_status=status,
            )
            results.append(
                {
                    "employee_id": emp_id,
                    "weekly_hours": weekly_hours,
                    "status": status,
                    "intensity": intensity,
                }
            )
        except Exception:
            logger.exception(
                "Workload prediction failed for employee %s", emp_id
            )

    logger.info("Workload predictions saved: %d", len(results))
    return results