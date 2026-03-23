"""
Generate realistic synthetic employee data matching REAL database employee IDs.

Usage:
    python discover_employees.py                    # first, find real IDs
    python generate_synthetic_data.py               # then, generate data
    python generate_synthetic_data.py --employees-from-db   # auto-discover
"""
from __future__ import annotations

import argparse
import logging
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

VALID_IDS_FILE = Path(__file__).parent / "valid_employee_ids.txt"

# ─── Realistic value ranges ─────────────────────────────────────────────

DEPARTMENTS = [
    "Engineering", "Marketing", "Sales", "HR",
    "Finance", "Operations", "Product", "Design",
]
JOB_LEVELS = ["Junior", "Mid", "Senior", "Lead", "Manager"]

ARCHETYPES = {
    "high_performer": {
        "daily_hours": (7.5, 9.0),
        "productivity_ratio": (0.70, 0.90),
        "overtime": (0.0, 1.0),
        "tasks_completed": (8, 15),
        "social_media_pct": (0.02, 0.08),
        "entertainment_pct": (0.01, 0.05),
        "absence_prob": 0.03,
        "weight": 0.30,
    },
    "steady_worker": {
        "daily_hours": (7.0, 8.5),
        "productivity_ratio": (0.50, 0.70),
        "overtime": (0.0, 0.5),
        "tasks_completed": (5, 10),
        "social_media_pct": (0.05, 0.15),
        "entertainment_pct": (0.03, 0.10),
        "absence_prob": 0.05,
        "weight": 0.40,
    },
    "at_risk": {
        "daily_hours": (9.0, 12.0),
        "productivity_ratio": (0.30, 0.55),
        "overtime": (1.5, 4.0),
        "tasks_completed": (3, 7),
        "social_media_pct": (0.10, 0.25),
        "entertainment_pct": (0.08, 0.20),
        "absence_prob": 0.12,
        "weight": 0.20,
    },
    "burnout_risk": {
        "daily_hours": (10.0, 14.0),
        "productivity_ratio": (0.20, 0.40),
        "overtime": (3.0, 6.0),
        "tasks_completed": (2, 5),
        "social_media_pct": (0.15, 0.30),
        "entertainment_pct": (0.10, 0.25),
        "absence_prob": 0.20,
        "weight": 0.10,
    },
}


def _pick_archetype() -> dict:
    names = list(ARCHETYPES.keys())
    weights = [ARCHETYPES[n]["weight"] for n in names]
    return ARCHETYPES[random.choices(names, weights=weights, k=1)[0]]


def load_valid_employee_ids() -> List[int]:
    """Load IDs from the file created by discover_employees.py."""
    if not VALID_IDS_FILE.exists():
        logger.warning(
            "%s not found. Run: python discover_employees.py first.\n"
            "Falling back to IDs [1..6].",
            VALID_IDS_FILE,
        )
        return [1, 2, 3, 4, 5, 6]

    ids = []
    for line in VALID_IDS_FILE.read_text().strip().splitlines():
        line = line.strip()
        if line.isdigit():
            ids.append(int(line))

    if not ids:
        logger.warning("valid_employee_ids.txt is empty, using [1..6]")
        return [1, 2, 3, 4, 5, 6]

    logger.info("Loaded %d valid employee IDs: %s", len(ids), ids)
    return ids


def generate_employee_profile(emp_id: int) -> Dict[str, Any]:
    return {
        "employee_id": emp_id,
        "age": random.randint(22, 58),
        "department": random.choice(DEPARTMENTS),
        "job_level": random.choice(JOB_LEVELS),
        "years_at_company": round(random.uniform(0.5, 20.0), 1),
    }


def generate_daily_row(
    profile: Dict[str, Any],
    day: date,
    arch: dict,
) -> Dict[str, Any]:
    is_weekend = day.weekday() >= 5
    is_holiday = random.random() < 0.02
    is_absent = random.random() < arch["absence_prob"]

    if is_weekend or is_holiday or is_absent:
        return {
            **profile,
            "time_stamp": day.isoformat(),
            "daily_hours_worked": 0.0,
            "productivity_time": 0.0,
            "overtime_hours_per_day": 0.0,
            "tasks_completed_per_day": 0,
            "tasks_assigned_daily": random.randint(0, 3),
            "total_active_sec": 0,
            "total_idle_sec": 0,
            "social_media_time": 0.0,
            "entertainment_time": 0.0,
            "productivity_score": 0.0,
            "previous_week_workload": round(random.uniform(30, 50), 1),
            "assigned_hours": round(random.uniform(35, 45), 1),
            "available_hours": round(random.uniform(35, 45), 1),
            "absence": 1 if is_absent else 0,
            "holiday": 1 if is_holiday else 0,
        }

    hours = round(random.uniform(*arch["daily_hours"]), 2)
    prod_ratio = random.uniform(*arch["productivity_ratio"])
    productivity_time = round(hours * prod_ratio, 2)
    overtime = round(random.uniform(*arch["overtime"]), 2)

    total_sec = int(hours * 3600)
    active_ratio = max(0.3, min(0.95, prod_ratio + random.uniform(-0.05, 0.10)))
    active_sec = int(total_sec * active_ratio)
    idle_sec = total_sec - active_sec

    social_time = round(hours * random.uniform(*arch["social_media_pct"]), 2)
    ent_time = round(hours * random.uniform(*arch["entertainment_pct"]), 2)

    tasks_completed = random.randint(*arch["tasks_completed"])
    tasks_assigned = tasks_completed + random.randint(0, 4)

    prod_score = round(prod_ratio * 100 + random.gauss(0, 3), 2)
    prod_score = max(0, min(100, prod_score))

    return {
        **profile,
        "time_stamp": day.isoformat(),
        "daily_hours_worked": hours,
        "productivity_time": productivity_time,
        "overtime_hours_per_day": overtime,
        "tasks_completed_per_day": tasks_completed,
        "tasks_assigned_daily": tasks_assigned,
        "total_active_sec": active_sec,
        "total_idle_sec": idle_sec,
        "social_media_time": social_time,
        "entertainment_time": ent_time,
        "productivity_score": prod_score,
        "previous_week_workload": round(random.uniform(30, 55), 1),
        "assigned_hours": round(random.uniform(35, 50), 1),
        "available_hours": round(random.uniform(35, 45), 1),
        "absence": 0,
        "holiday": 0,
    }


def generate_dataset(
    employee_ids: List[int],
    n_days: int = 90,
    start_date: date | None = None,
) -> pd.DataFrame:
    """Generate data only for the given employee IDs."""
    if start_date is None:
        start_date = date.today() - timedelta(days=n_days)

    rows: List[Dict[str, Any]] = []

    for emp_id in employee_ids:
        profile = generate_employee_profile(emp_id)
        arch = _pick_archetype()
        trend_direction = random.choice([-1, 0, 0, 1])

        for day_offset in range(n_days):
            day = start_date + timedelta(days=day_offset)

            if trend_direction != 0:
                shift = trend_direction * day_offset * 0.001
                arch_copy = dict(arch)
                lo, hi = arch["productivity_ratio"]
                arch_copy["productivity_ratio"] = (
                    max(0.1, lo + shift),
                    min(0.95, hi + shift),
                )
            else:
                arch_copy = arch

            rows.append(generate_daily_row(profile, day, arch_copy))

    df = pd.DataFrame(rows)
    df["time_stamp"] = pd.to_datetime(df["time_stamp"])

    logger.info(
        "Generated %d rows for %d employees over %d days",
        len(df), len(employee_ids), n_days,
    )
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--output", default="synthetic_training_data.csv")
    args = parser.parse_args()

    np.random.seed(config.RANDOM_STATE)
    random.seed(config.RANDOM_STATE)

    # Use real employee IDs from the database
    employee_ids = load_valid_employee_ids()

    df = generate_dataset(employee_ids=employee_ids, n_days=args.days)
    df.to_csv(args.output, index=False)

    print(f"\n📊 Dataset Summary:")
    print(f"   Employee IDs: {employee_ids}")
    print(f"   Rows: {len(df)}")
    print(f"   Date range: {df['time_stamp'].min().date()} → {df['time_stamp'].max().date()}")
    print(f"   Avg daily hours: {df[df['daily_hours_worked'] > 0]['daily_hours_worked'].mean():.1f}")
    print(f"   Avg productivity: {df[df['productivity_score'] > 0]['productivity_score'].mean():.1f}")
    print(f"   Saved to: {args.output}")


if __name__ == "__main__":
    main()