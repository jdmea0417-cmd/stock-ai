"""백테스트의 돈 계산을 손으로 확인할 수 있는 작은 예로 시험한다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import backtest as bt  # noqa: E402


def make_panel(open_, close, tradable=None, gone=None):
    open_, close = np.array(open_, float), np.array(close, float)
    dates = pd.bdate_range("2024-01-01", periods=len(open_))
    full = np.ones(open_.shape, bool)
    return bt.Panel(dates, [str(i) for i in range(open_.shape[1])], open_, close,
                    full if tradable is None else np.array(tradable, bool),
                    ~full if gone is None else np.array(gone, bool), full)


@pytest.fixture(autouse=True)
def one_stock(monkeypatch):
    monkeypatch.setattr(bt, "N_HOLD", 1)


@pytest.mark.parametrize("rule", ["naive", "buffer"])
def test_buys_next_open_without_cost(rule):
    p = make_panel([[10, 10], [10, 10], [20, 10]], [[10, 10], [15, 10], [30, 10]])
    run = bt.simulate(p, np.array([[1.0, 0.0]] * 3), rule, 0, free=True)
    assert run["equity"].tolist() == pytest.approx([1.0, 1.5, 3.0])  # 첫날 신호, 둘째 날 시가 10 에 매수


def test_costs_of_a_full_switch():
    """0번을 샀다가 1번으로 갈아탄다. 가격이 그대로이므로 줄어든 돈이 곧 비용이다."""
    p = make_panel(np.full((4, 2), 10.0), np.full((4, 2), 10.0))
    score = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    run = bt.simulate(p, score, "buffer", 0, every=1)
    one_way = bt.FEE + bt.SLIPPAGE
    after_buy = 1 / (1 + one_way)
    after_switch = after_buy * (1 - one_way - 0.0018) / (1 + one_way)
    assert run["equity"].tolist() == pytest.approx([1.0, after_buy, after_switch, after_switch])


def test_halted_stock_cannot_be_sold():
    p = make_panel(np.full((4, 2), 10.0), np.full((4, 2), 10.0),
                   tradable=[[1, 1], [1, 1], [0, 1], [1, 1]])
    score = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    run = bt.simulate(p, score, "buffer", 0, every=1)
    assert run["sold"].iloc[2] == 0 and run["sold"].iloc[3] > 0.9


def test_delisted_stock_is_closed_at_last_price():
    p = make_panel([[10, 10], [10, 10], [5, 10], [5, 10]], [[10, 10], [5, 10], [5, 10], [5, 10]],
                   tradable=[[1, 1], [1, 1], [0, 1], [0, 1]], gone=[[0, 0], [0, 0], [1, 0], [1, 0]])
    run = bt.simulate(p, np.array([[1.0, 0.0]] * 4), "buffer", 0, every=100, free=True)
    assert run["equity"].iloc[-1] == pytest.approx(0.5) and run["sold"].iloc[2] == pytest.approx(1.0)


def test_buffer_keeps_a_holding_that_stays_in_the_top_half():
    p = make_panel(np.full((4, 4), 10.0), np.full((4, 4), 10.0))
    score = np.array([[4, 3, 2, 1], [3, 4, 2, 1], [1, 4, 3, 2], [1, 4, 3, 2]], float)
    run = bt.simulate(p, score, "buffer", 0, every=1)
    assert run["sold"].iloc[2] == 0      # 2위로 밀렸지만 상위 50% 안
    assert run["sold"].iloc[3] > 0.9     # 꼴찌로 밀려 매도


def test_tax_rate_by_date():
    days = pd.DatetimeIndex(["2019-06-02", "2019-06-03", "2021-01-04", "2024-12-30"])
    assert bt.tax_rate(days).tolist() == [0.0030, 0.0025, 0.0023, 0.0018]
