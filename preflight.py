# preflight.py
"""Connectivity preflight for remote ML API endpoints."""
from __future__ import annotations
import sys
from api_client import get_client


def main() -> int:
    try:
        df = get_client().get_training_data(limit=200)
    except Exception as exc:
        print(f"[FAIL] ML API read check failed: {exc}")
        return 1

    if df.empty:
        print("[WARN] Endpoint reachable but returned 0 rows.")
        return 0

    employees = (
        df["employee_id"].nunique() if "employee_id" in df.columns else "N/A"
    )
    print("[OK] ML API read check passed")
    print(f"  Rows:      {len(df)}")
    print(f"  Employees: {employees}")
    print(f"  Columns:   {', '.join(map(str, df.columns[:20]))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())