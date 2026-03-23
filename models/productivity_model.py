"""Productivity model — regression + trend."""
from __future__ import annotations
import requests   
import logging
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBRegressor

import config
from api_client import get_client
from data_preprocessing import (
    add_engineered_features,
    compute_productivity_target,
    get_productivity_features,
)

logger = logging.getLogger(__name__)
MODEL_PATH = config.MODEL_DIR / "productivity_model.pkl"


# ─── Training ────────────────────────────────────────────────────────────

def train(df: pd.DataFrame | None = None) -> Dict[str, float]:
    """
    Train the model.  Accepts an optional pre-fetched DataFrame
    so the pipeline can share a single API call (fix #11).
    """
    if df is None:
        df = get_client().get_training_data()
    if df.empty:
        raise RuntimeError("No training data returned from /api/v1/ml/features")

    df = add_engineered_features(df)
    feature_cols, X = get_productivity_features(df)
    y = compute_productivity_target(df)

    mask = y.notna()
    X, y = X.loc[mask], y.loc[mask]
    if len(X) < 20:
        raise RuntimeError(f"Insufficient samples for productivity model: {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    model = XGBRegressor(
        n_estimators=220,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.8,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    metrics: Dict[str, float] = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
    }
    cv = cross_val_score(model, X, y, cv=5, scoring="r2")
    metrics["cv_r2_mean"] = float(cv.mean())
    metrics["cv_r2_std"] = float(cv.std())

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "version": config.PRODUCTIVITY_MODEL_VERSION,
        "metrics": metrics,
    }
    joblib.dump(artifact, MODEL_PATH)
    logger.info("Productivity model saved — R² %.3f", metrics["r2"])
    return metrics


# ─── Trend (fix #4) ─────────────────────────────────────────────────────

def _trend(history: pd.DataFrame) -> str:
    """
    Compare last-7-day vs previous-7-day average of the
    *engineered* productivity_ratio column (guaranteed to exist
    after add_engineered_features).
    """
    if len(history) < 7 or "productivity_ratio" not in history.columns:
        return "Stable"

    recent_avg = history.tail(7)["productivity_ratio"].mean()
    if len(history) >= 14:
        prev_avg = history.iloc[-14:-7]["productivity_ratio"].mean()
    else:
        prev_avg = recent_avg

    if prev_avg <= 0:
        return "Stable"

    delta_pct = ((recent_avg - prev_avg) / prev_avg) * 100
    if delta_pct > config.PRODUCTIVITY_TREND_CHANGE_PCT:
        return "Increasing"
    if delta_pct < -config.PRODUCTIVITY_TREND_CHANGE_PCT:
        return "Decreasing"
    return "Stable"


# ─── Inference ───────────────────────────────────────────────────────────

def predict_all(df: pd.DataFrame | None = None) -> List[Dict[str, Any]]:
    artifact = joblib.load(MODEL_PATH)
    model: XGBRegressor = artifact["model"]
    feature_cols: List[str] = artifact["feature_cols"]

    api = get_client()
    if df is None:
        df = api.get_training_data()
    if df.empty or "employee_id" not in df.columns:
        logger.warning("No feature rows available for productivity prediction")
        return []

    df = add_engineered_features(df)
    results: List[Dict[str, Any]] = []
    failed_ids: List[int] = []

    for emp_id in df["employee_id"].dropna().astype(int).unique():
        try:
            emp = df[df["employee_id"] == emp_id].sort_values("time_stamp")
            if emp.empty:
                continue

            latest = emp.iloc[[-1]].copy()
            _, X = get_productivity_features(latest)

            for col in feature_cols:
                if col not in X.columns:
                    X[col] = 0
            X = X[feature_cols].fillna(0)

            score = float(np.clip(model.predict(X)[0], 0, 100))
            trend = _trend(emp)
            snapshot = {col: float(X[col].iloc[0]) for col in feature_cols}

            api.save_prediction(
                employee_id=emp_id,
                prediction_type="productivity",
                score=score,
                model_version=config.PRODUCTIVITY_MODEL_VERSION,
                features_snapshot=snapshot,
                future_productivity_trend=trend,
            )
            results.append(
                {"employee_id": emp_id, "score": score, "trend": trend}
            )

        except requests.exceptions.HTTPError as exc:
            # Log once, don't retry — likely FK constraint
            failed_ids.append(int(emp_id))
            logger.warning(
                "Skipping employee %d — API rejected prediction (HTTP %s)",
                emp_id,
                exc.response.status_code if exc.response else "?",
            )
        except Exception:
            failed_ids.append(int(emp_id))
            logger.exception(
                "Productivity prediction failed for employee %s", emp_id
            )

    if failed_ids:
        logger.warning(
            "Failed employee IDs (%d): %s — likely don't exist in DB",
            len(failed_ids),
            failed_ids[:10],  # show first 10
        )

    logger.info("Productivity predictions saved: %d / %d attempted",
                len(results), len(results) + len(failed_ids))
    return results