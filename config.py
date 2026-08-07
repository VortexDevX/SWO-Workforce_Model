"""Central configuration for the workforce ML module."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ─── API ────────────────────────────────────────────────────────────────
API_BASE_URL: str = os.getenv(
    "API_BASE_URL", "https://emp-manan.mvlab.cloud"
)
ML_API_KEY: str = os.getenv("ML_API_KEY", "")

# ─── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
MODEL_DIR = PROJECT_ROOT / "saved_models"
LOG_DIR = PROJECT_ROOT / "logs"
MODEL_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# ─── Model versions ────────────────────────────────────────────────────
PRODUCTIVITY_MODEL_VERSION = "v1.0.0"
WORKLOAD_MODEL_VERSION = "v1.0.0"
BURNOUT_MODEL_VERSION = "v1.0.0"

# ─── Thresholds ─────────────────────────────────────────────────────────
WORKLOAD_OVERLOADED_HOURS = 50
WORKLOAD_UNDERLOADED_HOURS = 30
WORKLOAD_STANDARD_HOURS = 40

BURNOUT_HIGH_THRESHOLD = 0.70
BURNOUT_MEDIUM_THRESHOLD = 0.40

PRODUCTIVITY_TREND_CHANGE_PCT = 5.0

# ─── Scheduler ──────────────────────────────────────────────────────────
SCHEDULE_TIME: str = os.getenv("SCHEDULE_TIME", "02:00")

# ─── Training ──────────────────────────────────────────────────────────
TRAINING_DATA_LIMIT = int(os.getenv("TRAINING_DATA_LIMIT", "10000"))
TEST_SIZE = 0.20
RANDOM_STATE = 42
MIN_HISTORY_DAYS = int(os.getenv("MIN_HISTORY_DAYS", "30"))
ALLOW_SYNTHETIC_DATA = os.getenv("ALLOW_SYNTHETIC_DATA", "false").lower() == "true"
