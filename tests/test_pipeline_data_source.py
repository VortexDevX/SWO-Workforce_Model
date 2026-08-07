import sys
from pathlib import Path
from unittest.mock import Mock

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pipeline  # noqa: E402


def test_empty_api_does_not_silently_use_synthetic_data(monkeypatch, tmp_path):
    client = Mock()
    client.get_training_data.return_value = pd.DataFrame()
    monkeypatch.setattr(pipeline, "get_client", lambda: client)
    monkeypatch.setattr(pipeline.config, "ALLOW_SYNTHETIC_DATA", False)
    monkeypatch.setattr(pipeline, "SYNTHETIC_CSV", tmp_path / "synthetic.csv")

    assert pipeline._fetch_data().empty


def test_synthetic_data_requires_explicit_opt_in(monkeypatch, tmp_path):
    csv = tmp_path / "synthetic.csv"
    csv.write_text("employee_id,time_stamp\n1,2026-01-01\n", encoding="utf-8")
    client = Mock()
    client.get_training_data.return_value = pd.DataFrame()
    monkeypatch.setattr(pipeline, "get_client", lambda: client)
    monkeypatch.setattr(pipeline.config, "ALLOW_SYNTHETIC_DATA", True)
    monkeypatch.setattr(pipeline, "SYNTHETIC_CSV", csv)

    assert len(pipeline._fetch_data()) == 1
