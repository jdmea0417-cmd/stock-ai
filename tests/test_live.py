import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import live  # noqa: E402


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "MODELS", tmp_path)
    return lambda *names: [(tmp_path / n).touch() for n in names]


def test_retrain_once_a_month(models):
    models("2026-12-24.pt")
    assert not live.retrain_due(date(2026, 12, 31))
    assert live.retrain_due(date(2027, 1, 4))
    models("rejected-2027-01-04.pt")
    assert not live.retrain_due(date(2027, 1, 5))


def test_rejected_or_partial_models_are_never_used(models):
    models("2026-12-24.pt", "2027-01-04.pt", "rejected-2027-02-01.pt", "2027-02-01.tmp")
    assert [p.stem for p in live.model_files()] == ["2026-12-24", "2027-01-04"]
