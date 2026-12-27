import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from auto import skip_reason  # noqa: E402


@pytest.mark.parametrize("now,done,runs", [
    ("2026-12-28 08:50", "", True), ("2026-12-28 11:00", "2026-12-24", True),
    ("2026-12-28 08:49", "", False), ("2026-12-28 15:16", "", False),
    ("2026-12-28 11:00", "2026-12-28", False), ("2026-12-26 10:00", "", False),
])
def test_runs_once_on_weekdays_in_market_hours(now, done, runs):
    assert (skip_reason(datetime.fromisoformat(now), done) is None) == runs
