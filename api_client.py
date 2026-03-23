"""HTTP API client for employee-api ML endpoints."""
from __future__ import annotations

import logging
import time
from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)


class MLAPIClient:
    """Client with retry + back-off for the workforce REST API."""

    NO_RETRY_CODES = {400, 401, 403, 404, 409, 422}

    def __init__(
        self,
        base_url: str = config.API_BASE_URL,
        api_key: str = config.ML_API_KEY,
        max_retries: int = 3,
        backoff_factor: float = 1.5,
    ):
        if not api_key:
            raise ValueError(
                "ML_API_KEY is missing. Set it in .env before running."
            )
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.session = requests.Session()
        self.session.headers.update(
            {"X-API-Key": api_key, "Content-Type": "application/json"}
        )

    def _request(
        self, method: str, path: str, **kwargs
    ) -> requests.Response:
        url = f"{self.base_url}{path}"
        kwargs.setdefault("timeout", 60)
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.request(method, url, **kwargs)
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                status = 0
                body = ""
                if getattr(exc, "response", None) is not None:
                    status = exc.response.status_code
                    try:
                        body = exc.response.text[:500]
                    except Exception:
                        pass

                # Don't retry client errors
                if status in self.NO_RETRY_CODES:
                    raise

                # For 500 on predictions: let the caller handle it
                # (could be unique constraint or FK violation)
                if status == 500 and "/predictions" in path:
                    raise

                if attempt == self.max_retries:
                    raise

                wait = self.backoff_factor ** attempt
                logger.warning(
                    "Retry %d/%d for %s %s: %s — waiting %.1fs",
                    attempt, self.max_retries, method, path, exc, wait,
                )
                time.sleep(wait)

        raise last_exc  # type: ignore[misc]

    # ── data fetching ────────────────────────────────────────────────

    def get_training_data(
        self, limit: int = config.TRAINING_DATA_LIMIT
    ) -> pd.DataFrame:
        resp = self._request("GET", "/api/v1/ml/features", params={"limit": limit})
        data = resp.json()
        df = pd.DataFrame(data)
        if "time_stamp" in df.columns:
            df["time_stamp"] = pd.to_datetime(df["time_stamp"], errors="coerce")
        if not df.empty and "employee_id" in df.columns:
            logger.info(
                "Fetched %d rows for %d employees",
                len(df), df["employee_id"].nunique(),
            )
        else:
            logger.info("Fetched %d rows", len(df))
        return df

    # ── save predictions ─────────────────────────────────────────────

    def save_prediction(
        self,
        employee_id: int,
        prediction_type: str,
        score: Optional[float] = None,
        risk_level: Optional[str] = None,
        model_version: str = "v1.0.0",
        features_snapshot: Optional[Dict[str, Any]] = None,
        predicted_workload_hours: Optional[float] = None,
        future_productivity_trend: Optional[str] = None,
        future_workload_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "employee_id": int(employee_id),
            "prediction_date": date.today().isoformat(),
            "prediction_type": prediction_type,
            "model_version": model_version,
        }
        if score is not None:
            payload["score"] = round(float(score), 4)
        if risk_level:
            payload["risk_level"] = risk_level.lower()
        if features_snapshot:
            clean = {}
            for k, v in features_snapshot.items():
                if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                    clean[k] = 0.0
                else:
                    clean[k] = v
            payload["features_snapshot"] = clean
        if predicted_workload_hours is not None:
            payload["predicted_workload_hours"] = round(
                float(predicted_workload_hours), 4
            )
        if future_productivity_trend:
            payload["future_productivity_trend"] = future_productivity_trend
        if future_workload_status:
            payload["future_workload_status"] = future_workload_status

        try:
            resp = self._request("POST", "/api/v1/ml/predictions", json=payload)
            return resp.json()

        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response else 0

            # 500 on predictions = unique constraint (already exists today)
            # 409 = explicit conflict
            if status in (500, 409):
                logger.info(
                    "Already exists: employee %d / %s / %s — skipping",
                    employee_id, prediction_type, date.today().isoformat(),
                )
                return {"status": "already_exists", "employee_id": employee_id}

            raise

    def save_predictions_batch(
        self, predictions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        resp = self._request(
            "POST", "/api/v1/ml/predictions/batch", json=predictions
        )
        return resp.json()


# ─── Lazy singleton ─────────────────────────────────────────────────

_client: Optional[MLAPIClient] = None


def get_client() -> MLAPIClient:
    global _client
    if _client is None:
        _client = MLAPIClient()
    return _client