"""
Discover which employee IDs actually exist in the remote database.
Probes the predictions endpoint since /employees requires admin role.

Usage:  python discover_employees.py
"""
from __future__ import annotations

import logging
import requests
import config

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

BASE = config.API_BASE_URL.rstrip("/")
HEADERS = {"X-API-Key": config.ML_API_KEY, "Content-Type": "application/json"}


def discover(max_id: int = 200) -> list[int]:
    """
    Try to POST a harmless prediction for each employee ID.
    IDs that return 200 exist; IDs that return 500 (FK violation) don't.
    """
    valid_ids: list[int] = []
    tested = 0

    logger.info("Probing employee IDs 1–%d ...", max_id)

    for emp_id in range(1, max_id + 1):
        payload = {
            "employee_id": emp_id,
            "prediction_date": "1999-01-01",       # obvious test date
            "prediction_type": "productivity",
            "score": 0.0,
            "model_version": "id-probe",
        }
        try:
            resp = requests.post(
                f"{BASE}/api/v1/ml/predictions",
                headers=HEADERS,
                json=payload,
                timeout=10,
            )
            if resp.status_code == 200:
                valid_ids.append(emp_id)
                logger.info("  ✅ employee_id=%d EXISTS", emp_id)
            elif resp.status_code == 500:
                # FK violation — employee doesn't exist
                pass
            else:
                logger.info(
                    "  ❓ employee_id=%d → status %d", emp_id, resp.status_code
                )
        except requests.RequestException as exc:
            logger.warning("  ⚠️  employee_id=%d → %s", emp_id, exc)

        tested += 1

        # Stop probing after 20 consecutive misses
        if valid_ids and (emp_id - valid_ids[-1]) > 20:
            logger.info("  … 20 consecutive misses, stopping probe")
            break

    logger.info("\n" + "=" * 50)
    logger.info("RESULT: Found %d valid employee IDs", len(valid_ids))
    logger.info("IDs: %s", valid_ids)
    logger.info("=" * 50)

    # Save to a file for the synthetic generator to use
    with open("valid_employee_ids.txt", "w") as f:
        for eid in valid_ids:
            f.write(f"{eid}\n")
    logger.info("Saved to valid_employee_ids.txt")

    return valid_ids


if __name__ == "__main__":
    discover()