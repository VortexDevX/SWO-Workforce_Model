"""
Deep diagnostic for the ML features API.
Run:  python diagnose_api.py
"""
from __future__ import annotations

import json
import sys

import requests
import config


def header():
    return {
        "X-API-Key": config.ML_API_KEY,
        "Content-Type": "application/json",
    }


def probe(label: str, method: str, url: str, **kwargs):
    """Fire one request and print everything useful."""
    print(f"\n{'─'*60}")
    print(f"🔍 {label}")
    print(f"   {method} {url}")
    try:
        resp = requests.request(method, url, headers=header(), timeout=15, **kwargs)
    except requests.ConnectionError as e:
        print(f"   ❌ CONNECTION FAILED: {e}")
        return None
    except requests.Timeout:
        print(f"   ❌ TIMEOUT after 15s")
        return None

    print(f"   Status: {resp.status_code}")
    print(f"   Content-Type: {resp.headers.get('Content-Type', 'missing')}")
    print(f"   Content-Length: {len(resp.content)} bytes")

    # Show first 1000 chars of response body
    body = resp.text[:1000]
    print(f"   Body (first 1000 chars):")
    for line in body.splitlines()[:20]:
        print(f"      {line}")

    # Try to parse JSON
    try:
        data = resp.json()
        if isinstance(data, list):
            print(f"   ✅ JSON array with {len(data)} items")
            if data:
                print(f"   First item keys: {list(data[0].keys()) if isinstance(data[0], dict) else type(data[0])}")
        elif isinstance(data, dict):
            print(f"   ✅ JSON object with keys: {list(data.keys())}")
            # Check for paginated / wrapped responses
            for key in ("data", "results", "rows", "items", "records", "features"):
                if key in data:
                    inner = data[key]
                    print(f"   📦 Found nested '{key}' → type={type(inner).__name__}, len={len(inner) if hasattr(inner, '__len__') else 'n/a'}")
        else:
            print(f"   JSON type: {type(data)}")
        return data
    except (json.JSONDecodeError, ValueError):
        print(f"   ⚠️  Response is NOT valid JSON")
        return None


def main() -> int:
    base = config.API_BASE_URL.rstrip("/")
    key = config.ML_API_KEY

    print("=" * 60)
    print("  WORKFORCE ML — API DIAGNOSTIC")
    print("=" * 60)
    print(f"  API_BASE_URL : {base}")
    print(f"  ML_API_KEY   : {key[:8]}...{key[-4:]}" if len(key) > 12 else f"  ML_API_KEY   : {key or '(EMPTY)'}")
    print(f"  Key length   : {len(key)} chars")

    if not key:
        print("\n❌ ML_API_KEY is empty. Set it in .env first.")
        return 1

    # ── Test 1: Basic connectivity ──────────────────────────────────────
    probe("Health / root endpoint", "GET", f"{base}/")

    # ── Test 2: The ML features endpoint (what pipeline.py calls) ───────
    data = probe(
        "ML Features — default (no params)",
        "GET",
        f"{base}/api/v1/ml/features",
    )

    # ── Test 3: With explicit limit ─────────────────────────────────────
    probe(
        "ML Features — limit=5",
        "GET",
        f"{base}/api/v1/ml/features",
        params={"limit": 5},
    )

    # ── Test 4: Check if there's a different path pattern ───────────────
    for alt_path in [
        "/api/v1/ml/features/",       # trailing slash
        "/api/ml/features",           # no v1
        "/ml/features",              # shorter
        "/api/v1/features",          # no /ml/
        "/api/v1/ml/feature-view",   # alternate naming
    ]:
        probe(f"Alternate path: {alt_path}", "GET", f"{base}{alt_path}")

    # ── Test 5: Try fetching a specific employee ────────────────────────
    for emp_id in [1, 2, 100]:
        probe(
            f"Employee features (id={emp_id})",
            "GET",
            f"{base}/api/v1/ml/features/{emp_id}",
            params={"days": 90},
        )

    # ── Test 6: Check if predictions endpoint accepts writes ────────────
    test_payload = {
        "employee_id": 1,
        "prediction_date": "2025-01-01",
        "prediction_type": "productivity",
        "score": 75.0,
        "model_version": "diagnostic-test",
    }
    probe(
        "POST prediction (dry-run test)",
        "POST",
        f"{base}/api/v1/ml/predictions",
        json=test_payload,
    )

    # ── Test 7: List other API endpoints that might reveal the schema ───
    for path in [
        "/api/v1/employees",
        "/api/v1/employees?limit=2",
        "/api/v1/attendance?limit=2",
        "/api/v1/tasks?limit=2",
        "/api/v1/productivity?limit=2",
        "/docs",
        "/swagger",
        "/openapi.json",
    ]:
        probe(f"Explore: {path}", "GET", f"{base}{path}")

    # ── Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  DIAGNOSIS SUMMARY")
    print("=" * 60)

    if data is None:
        print("  ❌ /api/v1/ml/features returned no parseable data.")
        print("  → Check if the API server is running")
        print("  → Check if your API key has the 'ml' role/scope")
    elif isinstance(data, list) and len(data) == 0:
        print("  ⚠️  /api/v1/ml/features returned an EMPTY array []")
        print("")
        print("  This means the endpoint works and auth is fine,")
        print("  but the underlying database view has no rows.")
        print("")
        print("  LIKELY CAUSES:")
        print("  1. The ml_feature_view / materialized view hasn't been populated")
        print("  2. Source tables (attendance, tasks, productivity) are empty")
        print("  3. The view requires a JOIN across tables and one table has 0 rows")
        print("")
        print("  NEXT STEPS:")
        print("  a) Ask the backend team to check: SELECT COUNT(*) FROM ml_feature_view;")
        print("  b) Seed the database with sample employee + activity data")
        print("  c) Use the synthetic data generator below to test the ML pipeline now")
    elif isinstance(data, dict) and not any(k in data for k in ("data", "results", "rows")):
        print("  ⚠️  Response is a JSON object, not an array.")
        print("  The api_client expects a JSON array. Check if the API")
        print("  wraps results in an envelope like {\"data\": [...]}.")
    else:
        print(f"  ✅ Got data — {len(data) if isinstance(data, list) else 'object'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())