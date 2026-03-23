"""Diagnose upstream ML data availability on remote employee-api."""

from __future__ import annotations

from typing import Dict, List

import requests

import config


def _get(path: str) -> requests.Response:
    url = f"{config.API_BASE_URL.rstrip('/')}{path}"
    headers = {"X-API-Key": config.ML_API_KEY}
    return requests.get(url, headers=headers, timeout=20)


def _safe_json(resp: requests.Response):
    try:
        return resp.json()
    except Exception:
        return None


def main() -> int:
    print("=== ML Data Diagnosis ===")
    print(f"API_BASE_URL: {config.API_BASE_URL}")

    checks: List[Dict[str, str]] = []

    # Global training view
    f = _get("/api/v1/ml/features?limit=20")
    f_json = _safe_json(f)
    checks.append(
        {
            "name": "ml/features",
            "status": str(f.status_code),
            "rows": str(len(f_json) if isinstance(f_json, list) else "n/a"),
        }
    )

    # Check a small ID range for existing predictions/features
    pred_ids = []
    feature_ids = []
    for emp_id in range(1, 21):
        rp = _get(f"/api/v1/ml/predictions/{emp_id}?days=3")
        jp = _safe_json(rp)
        if rp.status_code == 200 and isinstance(jp, list) and len(jp) > 0:
            pred_ids.append(emp_id)

        rf = _get(f"/api/v1/ml/features/{emp_id}?days=30")
        jf = _safe_json(rf)
        if rf.status_code == 200 and isinstance(jf, list) and len(jf) > 0:
            feature_ids.append(emp_id)

    print(f"features rows (global): {checks[0]['rows']}")
    print(f"employees with recent predictions (1-20): {pred_ids or 'none'}")
    print(f"employees with feature rows (1-20): {feature_ids or 'none'}")

    if checks[0]["status"] != "200":
        print("Result: endpoint/auth failure. Verify API URL and ML_API_KEY role.")
        return 1

    if checks[0]["rows"] == "0":
        print("Result: endpoint reachable but training view is empty.")
        print("Action: populate/refresh source tables behind ml_feature_view in employee-api DB.")
        return 2

    print("Result: training data looks available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
