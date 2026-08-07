"""Train / predict orchestrator for all workforce ML models."""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import config
from api_client import get_client
from models import burnout_model, productivity_model, workload_model

log_file = config.LOG_DIR / f"pipeline_{datetime.now(timezone.utc):%Y%m%d_%H%M}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_file),
    ],
)
logger = logging.getLogger("pipeline")

# ─── Synthetic data fallback ────────────────────────────────────────────

SYNTHETIC_CSV = Path(__file__).parent / "synthetic_training_data.csv"


def _fetch_data() -> pd.DataFrame:
    """
    Fetch training data from the API.
    Synthetic fallback is available only when explicitly enabled for demos/tests.
    """
    try:
        df = get_client().get_training_data()
    except Exception as exc:
        logger.warning("API call failed: %s", exc)
        df = pd.DataFrame()

    if df.empty and config.ALLOW_SYNTHETIC_DATA and SYNTHETIC_CSV.exists():
        logger.warning(
            "API returned 0 rows — loading synthetic data from %s", SYNTHETIC_CSV
        )
        df = pd.read_csv(SYNTHETIC_CSV)
        if "time_stamp" in df.columns:
            df["time_stamp"] = pd.to_datetime(df["time_stamp"], errors="coerce")
        logger.info(
            "Loaded %d synthetic rows for %d employees",
            len(df),
            df["employee_id"].nunique() if "employee_id" in df.columns else 0,
        )
    elif df.empty:
        logger.error(
            "API returned no data. Training/prediction will stop. "
            "Set ALLOW_SYNTHETIC_DATA=true only for an intentional demo run."
        )

    return df


# ─── Pipeline commands ──────────────────────────────────────────────────


def train_all() -> None:
    t0 = time.time()

    logger.info("Fetching training data (shared across all models)")
    df = _fetch_data()

    if df.empty:
        logger.error("No data available — cannot train. Aborting.")
        return

    results = {}
    for name, fn in (
        ("productivity", productivity_model.train),
        ("workload", workload_model.train),
        ("burnout", burnout_model.train),
    ):
        logger.info("Training: %s", name)
        try:
            results[name] = fn(df=df)
        except RuntimeError as exc:
            logger.warning("Skipping %s training: %s", name, exc)
        except Exception:
            logger.exception("%s training failed", name)

    p = results.get("productivity", {})
    w = results.get("workload", {})
    b = results.get("burnout", {})
    logger.info(
        "Training finished in %.1fs | trained=%s | prod r²=%.3f | "
        "workload prophet=%s | burnout f1=%.3f",
        time.time() - t0,
        ",".join(results.keys()) if results else "none",
        p.get("r2", 0),
        w.get("prophet_models", 0),
        b.get("f1_macro", 0),
    )


def predict_all() -> None:
    t0 = time.time()

    logger.info("Fetching feature data for predictions (shared)")
    df = _fetch_data()

    if df.empty:
        logger.error("No data available — cannot predict. Aborting.")
        return

    counts = {}
    for name, fn in (
        ("productivity", productivity_model.predict_all),
        ("workload", workload_model.predict_all),
        ("burnout", burnout_model.predict_all),
    ):
        logger.info("Predicting: %s", name)
        try:
            predictions = fn(df=df)
            counts[name] = len(predictions)
        except FileNotFoundError:
            logger.warning(
                "Skipping %s: model artifact missing (train first)",
                name,
            )
            counts[name] = 0
        except Exception:
            # Catch EVERYTHING so one model failure doesn't kill the others
            logger.exception("%s prediction failed — continuing to next model", name)
            counts[name] = 0

    logger.info(
        "Prediction finished in %.1fs | prod=%d workload=%d burnout=%d",
        time.time() - t0,
        counts.get("productivity", 0),
        counts.get("workload", 0),
        counts.get("burnout", 0),
    )


def full() -> None:
    train_all()
    predict_all()


if __name__ == "__main__":
    commands = {"train": train_all, "predict": predict_all, "full": full}
    cmd = sys.argv[1] if len(sys.argv) > 1 else "full"
    if cmd not in commands:
        print("Usage: python pipeline.py [train|predict|full]")
        sys.exit(1)
    commands[cmd]()
