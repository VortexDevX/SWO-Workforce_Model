"""Burnout model — classification (low / medium / high).

Dynamically handles 1, 2, or 3 classes in training data by
switching between binary and multiclass XGBoost objectives.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBClassifier

import config
from api_client import get_client
from data_preprocessing import (
    add_engineered_features,
    compute_burnout_target,
    get_burnout_features,
)

logger = logging.getLogger(__name__)

MODEL_PATH = config.MODEL_DIR / "burnout_model.pkl"
LABEL_MAP = {0: "low", 1: "medium", 2: "high"}


# ═══════════════════════════════════════════════════════════════════════
#  TRAINING
# ═══════════════════════════════════════════════════════════════════════

def train(df: pd.DataFrame | None = None) -> Dict[str, Any]:
    if df is None:
        df = get_client().get_training_data()
    if df.empty:
        raise RuntimeError("No training data for burnout model")

    df = add_engineered_features(df)
    feature_cols, X = get_burnout_features(df)
    y = compute_burnout_target(df)

    # ── Analyse class distribution ───────────────────────────────────
    class_counts = y.value_counts().sort_index()
    n_classes = len(class_counts)
    classes_present = sorted(class_counts.index.tolist())

    logger.info(
        "Burnout classes: %d present %s  distribution:\n%s",
        n_classes,
        [LABEL_MAP.get(c, c) for c in classes_present],
        class_counts.to_string(),
    )

    # ── Single class → constant model ────────────────────────────────
    if n_classes < 2:
        only_class = int(classes_present[0])
        logger.warning(
            "Only 1 burnout class (%s). Saving constant model.",
            LABEL_MAP.get(only_class, "?"),
        )
        artifact = {
            "model": None,
            "feature_cols": feature_cols,
            "constant_class": only_class,
            "n_classes_trained": 1,
            "classes_present": classes_present,
            "metrics": {"accuracy": 1.0, "f1_macro": 1.0, "note": "constant"},
            "version": config.BURNOUT_MODEL_VERSION,
        }
        joblib.dump(artifact, MODEL_PATH)
        return artifact["metrics"]

    # ── Remap labels to 0..n-1 for XGBoost ──────────────────────────
    #
    # XGBoost requires labels in {0, 1, ..., num_class-1} with no gaps.
    # Our data might have classes {0, 1} (missing 2) which confuses
    # the auto-detection.  We remap and store the mapping.
    #
    # Example: classes_present=[0,1] → remap {0:0, 1:1}, num_class=2
    #          classes_present=[0,2] → remap {0:0, 2:1}, num_class=2
    #          classes_present=[0,1,2] → remap {0:0, 1:1, 2:2}, num_class=3

    label_to_xgb = {orig: idx for idx, orig in enumerate(classes_present)}
    xgb_to_label = {idx: orig for orig, idx in label_to_xgb.items()}

    y_mapped = y.map(label_to_xgb)

    logger.info(
        "Label mapping: %s",
        {LABEL_MAP.get(k, k): v for k, v in label_to_xgb.items()},
    )

    # ── Split ────────────────────────────────────────────────────────
    min_class_size = int(class_counts.min())
    can_stratify = min_class_size >= 2

    test_size = max(config.TEST_SIZE, 2 / len(X))
    test_size = min(test_size, 0.4)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_mapped,
        test_size=test_size,
        random_state=config.RANDOM_STATE,
        stratify=y_mapped if can_stratify else None,
    )

    # ── Sample weights ───────────────────────────────────────────────
    train_counts = y_train.value_counts()
    total = len(y_train)
    weights = {c: total / (len(train_counts) * n) for c, n in train_counts.items()}
    sample_weight = y_train.map(weights).values

    # ── Choose objective based on number of classes ──────────────────
    if n_classes == 2:
        logger.info("Using binary classification (2 classes)")
        model = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        logger.info("Using multiclass classification (%d classes)", n_classes)
        model = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )

    model.fit(X_train, y_train, sample_weight=sample_weight)

    # ── Evaluate ─────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    y_pred = np.asarray(y_pred).flatten().astype(int)
    y_test_arr = np.asarray(y_test).flatten().astype(int)

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test_arr, y_pred)),
        "f1_macro": float(
            f1_score(y_test_arr, y_pred, average="macro", zero_division=0)
        ),
        "n_classes_trained": n_classes,
        "classes_present": classes_present,
    }

    # Cross-val
    n_cv = min(5, min_class_size) if can_stratify else 2
    if n_cv >= 2 and len(X) >= n_cv * 2:
        try:
            cv = cross_val_score(model, X, y_mapped, cv=n_cv, scoring="f1_macro")
            metrics["cv_f1_mean"] = float(cv.mean())
            metrics["cv_f1_std"] = float(cv.std())
        except Exception as exc:
            logger.warning("Cross-validation failed: %s", exc)

    try:
        report = classification_report(
            y_test_arr,
            y_pred,
            labels=list(range(n_classes)),
            target_names=[LABEL_MAP.get(xgb_to_label.get(i, i), str(i)) for i in range(n_classes)],
            output_dict=True,
            zero_division=0,
        )
    except Exception:
        report = {}

    logger.info(
        "Burnout metrics: accuracy=%.3f  f1_macro=%.3f  classes=%d",
        metrics["accuracy"],
        metrics["f1_macro"],
        n_classes,
    )

    # ── Persist ──────────────────────────────────────────────────────
    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "metrics": metrics,
        "classification_report": report,
        "n_classes_trained": n_classes,
        "classes_present": classes_present,  # original labels [0,1] or [0,1,2]
        "label_to_xgb": label_to_xgb,       # {0:0, 1:1}
        "xgb_to_label": xgb_to_label,       # {0:0, 1:1}
        "version": config.BURNOUT_MODEL_VERSION,
    }
    joblib.dump(artifact, MODEL_PATH)
    logger.info("Burnout model saved at %s", MODEL_PATH)

    return metrics


# ═══════════════════════════════════════════════════════════════════════
#  INFERENCE
# ═══════════════════════════════════════════════════════════════════════

def predict_all(df: pd.DataFrame | None = None) -> List[Dict[str, Any]]:
    """Classify burnout risk for every employee."""
    artifact = joblib.load(MODEL_PATH)
    model = artifact.get("model")
    feature_cols: List[str] = artifact["feature_cols"]
    constant_class: int | None = artifact.get("constant_class")
    classes_present: list = artifact.get("classes_present", [0, 1, 2])
    xgb_to_label: dict = artifact.get("xgb_to_label", {0: 0, 1: 1, 2: 2})
    n_classes_trained: int = artifact.get("n_classes_trained", 3)

    api = get_client()
    if df is None:
        df = api.get_training_data()
    if df.empty or "employee_id" not in df.columns:
        logger.warning("No feature rows for burnout prediction")
        return []

    df = add_engineered_features(df)
    results: List[Dict[str, Any]] = []
    failed_ids: List[int] = []

    for emp_id in df["employee_id"].dropna().astype(int).unique():
        try:
            emp = df[df["employee_id"] == emp_id].sort_values("time_stamp")
            if emp.empty:
                continue

            latest = emp.iloc[[-1]].copy()
            _, X = get_burnout_features(latest)

            for col in feature_cols:
                if col not in X.columns:
                    X[col] = 0
            X = X[feature_cols].fillna(0)

            # ── Constant model (single class) ────────────────────────
            if model is None and constant_class is not None:
                risk_level = LABEL_MAP.get(constant_class, "low")
                score = {0: 5.0, 1: 50.0, 2: 100.0}.get(constant_class, 5.0)
                proba_3 = [0.0, 0.0, 0.0]
                proba_3[constant_class] = 1.0

            # ── Trained model ────────────────────────────────────────
            else:
                raw_proba = model.predict_proba(X)[0]

                # Map XGBoost indices back to original 3-class space
                # raw_proba has shape (n_classes_trained,)
                # We need to spread into [p_low, p_medium, p_high]
                proba_3 = [0.0, 0.0, 0.0]

                for xgb_idx in range(len(raw_proba)):
                    original_label = xgb_to_label.get(xgb_idx, xgb_idx)
                    if 0 <= original_label <= 2:
                        proba_3[original_label] = float(raw_proba[xgb_idx])

                # Determine risk level from 3-class probabilities
                pred_idx = int(np.argmax(proba_3))
                risk_level = LABEL_MAP[pred_idx]
                score = float(proba_3[2] * 100)  # P(high) × 100

            snapshot = {col: float(X[col].iloc[0]) for col in feature_cols}

            api.save_prediction(
                employee_id=emp_id,
                prediction_type="burnout",
                score=round(score, 2),
                risk_level=risk_level,
                model_version=config.BURNOUT_MODEL_VERSION,
                features_snapshot=snapshot,
            )
            results.append(
                {
                    "employee_id": emp_id,
                    "risk_level": risk_level,
                    "score": score,
                    "proba_low": proba_3[0],
                    "proba_medium": proba_3[1],
                    "proba_high": proba_3[2],
                }
            )

        except requests.exceptions.HTTPError as exc:
            failed_ids.append(int(emp_id))
            status = exc.response.status_code if exc.response else "?"
            logger.warning(
                "Skipping employee %d — API rejected (HTTP %s)",
                emp_id,
                status,
            )
        except Exception:
            failed_ids.append(int(emp_id))
            logger.exception(
                "Burnout prediction failed for employee %s", emp_id
            )

    if failed_ids:
        logger.warning(
            "Failed IDs (%d): %s", len(failed_ids), failed_ids[:10]
        )

    logger.info(
        "Burnout predictions saved: %d / %d attempted",
        len(results),
        len(results) + len(failed_ids),
    )
    return results