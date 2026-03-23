"""Daily prediction scheduler with graceful shutdown."""
from __future__ import annotations

import logging
import signal
import sys
import time

import schedule

import config
from pipeline import predict_all, train_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("scheduler")

_shutdown = False


def _handle_signal(signum, _frame):
    global _shutdown
    logger.info("Received signal %s — shutting down after current tick", signum)
    _shutdown = True


# fix #7 — honour SIGTERM / SIGINT so docker stop exits cleanly
signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)


def daily_prediction_job() -> None:
    logger.info("Starting scheduled prediction run")
    try:
        predict_all()
    except Exception:
        logger.exception("Scheduled prediction run failed")


def weekly_retrain_job() -> None:
    logger.info("Starting scheduled weekly retrain")
    try:
        train_all()
    except Exception:
        logger.exception("Scheduled retrain failed")


schedule.every().day.at(config.SCHEDULE_TIME).do(daily_prediction_job)
schedule.every().sunday.at("01:00").do(weekly_retrain_job)

logger.info(
    "Scheduler active — daily predict at %s, weekly retrain Sun 01:00",
    config.SCHEDULE_TIME,
)

while not _shutdown:
    schedule.run_pending()
    time.sleep(30)

logger.info("Scheduler stopped.")
sys.exit(0)