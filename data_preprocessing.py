"""Shared feature engineering for all ML models."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

import config

_ENGINEERED_FLAG = "__features_engineered__"


# ─── helpers ─────────────────────────────────────────────────────────────

def _series(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype="float64")


def safe_divide(
    a: pd.Series, b: pd.Series, fill: float = 0.0
) -> pd.Series:
    b_safe = b.replace(0, np.nan)
    return (a / b_safe).replace([np.inf, -np.inf], np.nan).fillna(fill)


# ─── main engineering function ───────────────────────────────────────────

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Idempotent: returns immediately if already processed (fix #3).
    """
    if _ENGINEERED_FLAG in df.columns:
        return df

    df = df.copy()

    daily_hours = _series(df, "daily_hours_worked")
    productivity_time = _series(df, "productivity_time")
    total_active = _series(df, "total_active_sec")
    total_idle = _series(df, "total_idle_sec")
    tasks_done = _series(df, "tasks_completed_per_day")
    tasks_assigned = _series(df, "tasks_assigned_daily")
    social = _series(df, "social_media_time")
    entertainment = _series(df, "entertainment_time")
    overtime = _series(df, "overtime_hours_per_day")

    df["productivity_ratio"] = safe_divide(productivity_time, daily_hours)
    df["active_ratio"] = safe_divide(total_active, total_active + total_idle)
    df["hours_per_task"] = safe_divide(daily_hours, tasks_done)
    df["task_completion_rate"] = safe_divide(tasks_done, tasks_assigned)
    df["distraction_time"] = social + entertainment
    df["distraction_ratio"] = safe_divide(df["distraction_time"], daily_hours)
    df["overtime_ratio"] = safe_divide(overtime, daily_hours)

    if "assigned_hours" in df.columns and "available_hours" in df.columns:
        df["workload_gap"] = (
            _series(df, "assigned_hours") - _series(df, "available_hours")
        )

    senior_levels = {"Senior", "Lead", "Manager", "Director", "VP"}
    if "job_level" in df.columns:
        df["is_senior"] = (
            df["job_level"].astype(str).isin(senior_levels).astype(int)
        )
    else:
        df["is_senior"] = 0

    if "department" in df.columns:
        dept_dummies = pd.get_dummies(
            df["department"].fillna("Unknown"), prefix="dept"
        )
        df = pd.concat([df, dept_dummies], axis=1)

    # mark as done so subsequent calls are no-ops
    df[_ENGINEERED_FLAG] = 1
    return df


# ─── feature selectors ──────────────────────────────────────────────────
# These do NOT call add_engineered_features internally any more (fix #3).
# The caller is responsible for calling add_engineered_features first.

def get_productivity_features(
    df: pd.DataFrame,
) -> Tuple[List[str], pd.DataFrame]:
    feature_cols = [
        "daily_hours_worked",
        "productivity_time",
        "tasks_completed_per_day",
        "overtime_hours_per_day",
        "total_active_sec",
        "total_idle_sec",
        "social_media_time",
        "entertainment_time",
        "productivity_ratio",
        "active_ratio",
        "hours_per_task",
        "distraction_ratio",
        "years_at_company",
        "is_senior",
        "age",
    ]
    available = [c for c in feature_cols if c in df.columns]
    return available, df[available].fillna(0)


def get_burnout_features(
    df: pd.DataFrame,
) -> Tuple[List[str], pd.DataFrame]:
    base_cols = [
        "daily_hours_worked",
        "overtime_hours_per_day",
        "overtime_ratio",
        "total_idle_sec",
        "total_active_sec",
        "active_ratio",
        "productivity_time",
        "productivity_ratio",
        "social_media_time",
        "entertainment_time",
        "distraction_ratio",
        "tasks_completed_per_day",
        "tasks_assigned_daily",
        "task_completion_rate",
        "hours_per_task",
        "previous_week_workload",
        "years_at_company",
        "age",
        "absence",
        "is_senior",
    ]
    dept_cols = [c for c in df.columns if c.startswith("dept_")]
    all_cols = [c for c in (base_cols + dept_cols) if c in df.columns]
    return all_cols, df[all_cols].fillna(0)


# ─── target builders ────────────────────────────────────────────────────

def compute_productivity_target(df: pd.DataFrame) -> pd.Series:
    if (
        "productivity_score" in df.columns
        and df["productivity_score"].notna().any()
    ):
        return (
            pd.to_numeric(df["productivity_score"], errors="coerce")
            .fillna(0)
            .clip(0, 100)
        )
    # fallback — needs engineered column
    df = add_engineered_features(df)
    return (df["productivity_ratio"] * 100).clip(0, 100)


def compute_burnout_target(df: pd.DataFrame) -> pd.Series:
    df = add_engineered_features(df)  # idempotent now

    hours_score = (_series(df, "daily_hours_worked").clip(0, 14) - 6) / 8
    overtime_score = _series(df, "overtime_hours_per_day").clip(0, 6) / 6
    prod_score = 1 - _series(df, "productivity_ratio").clip(0, 1)
    distraction_score = _series(df, "distraction_ratio").clip(0, 1)
    absence_score = _series(df, "absence").clip(0, 1)

    composite = (
        0.30 * hours_score
        + 0.25 * overtime_score
        + 0.20 * prod_score
        + 0.15 * distraction_score
        + 0.10 * absence_score
    ).fillna(0)

    labels = pd.Series("low", index=df.index)
    labels[composite >= config.BURNOUT_MEDIUM_THRESHOLD] = "medium"
    labels[composite >= config.BURNOUT_HIGH_THRESHOLD] = "high"
    return labels.map({"low": 0, "medium": 1, "high": 2}).astype(int)