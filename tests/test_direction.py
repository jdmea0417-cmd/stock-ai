import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import direction as d  # noqa: E402


def fake(n, vix=None):
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=200)
    index = pd.DataFrame({"close": 100 * np.exp(rng.normal(0, .01, 200).cumsum())}, index=days)
    wide = {k: pd.DataFrame(rng.normal(0, 1, (200, 4)), index=days) for k in ("foreign", "institution", "individual")}
    closes = pd.DataFrame(np.exp(rng.normal(0, .02, (200, 4)).cumsum(axis=0)), index=days)
    args = [index, pd.Series(rng.uniform(10, 30, 200) if vix is None else vix, days), pd.Series(rng.uniform(1100, 1200, 200), days),
            pd.DataFrame(True, index=days, columns=range(4)), closes, wide, closes * 5]
    return d.market_features(*[{k: v[:n] for k, v in a.items()} if isinstance(a, dict) else a[:n] for a in args])


def test_market_features_do_not_use_the_future():
    full = fake(200)
    for n in (90, 150, 199):
        pd.testing.assert_series_equal(full.iloc[n - 1], fake(n).iloc[-1])


def test_vix_and_fx_are_lagged_one_day():
    x = fake(200, vix=np.arange(200.0))
    assert x["vix"].iloc[1:].tolist() == list(np.arange(199.0))


def test_timing_costs_and_returns():
    days = pd.bdate_range("2024-01-01", periods=3)
    r = d.timing(pd.Series(1.0, days), pd.Series([0.1, 0.0, 0.0], days))
    assert (1 + r["연수익률"]) ** (3 / 252) == pytest.approx(1.1 - d.COST)
