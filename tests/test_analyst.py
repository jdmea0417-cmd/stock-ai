import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import analyst  # noqa: E402

HEAD = "구분 당기실적 전기실적 전기대비증감율(%) 전년동기실적 전년동기대비증감율(%) "
OLD = "단위 : 억원, % " + HEAD + "(2024년 3분기) (2024년 2분기) (2023년 3분기) 매출액 당해실적 38,785 45,922 -15.5 45,388 -14.5 누계실적 1 1 - 1 1 영업이익 당해실적 △102 3,367 적자전환 3,197 적자전환 누계실적"
NEW = "단위 : 백만원, % " + HEAD + "('25.4Q) 매출액 당해실적 100 90 11 - 80 25 - 누계실적 1 영업이익 당해실적 10 9 11 - -8 - 흑자전환 누계실적"
DAYS = pd.bdate_range("2020-01-01", periods=300)


def test_parse_both_layouts():
    a = analyst.parse(OLD)
    assert (a["sales"], a["op"], a["op_prev"], a["op_yoy"]) == (38785e8, -102e8, 3367e8, 3197e8)
    b = analyst.parse(NEW)
    assert (b["sales_yoy"], b["op"], b["op_yoy"]) == (80e6, 10e6, -8e6)


@pytest.mark.parametrize("text,want", [
    ("('26 3Q )", True), ("2021년 2분기", True), ("('16.04~06 ) ('16.01~03)", True), ("(16.8.1~8.31)", False), ("(2021.01.01 ~ 2021.03.31)", True), ("('25.10.01 ~ '25.12.31) (4/4분기)", True),
    ("(2022년) (2021년 ) (-)", False), ("(2026.11월) (2026.10월)", False), ("(-) (-) (-)", False), ("(2021.01.01 ~ 2021.12.31)", False),
])
def test_only_quarters(text, want):
    assert analyst.is_quarter(text) == want


def opinions():
    return pd.DataFrame({"date": pd.to_datetime([DAYS[10], DAYS[50], DAYS[60]]), "broker": ["가", "가", "나"], "opinion": "BUY",
                         "target": [120.0, 132.0, 150.0], "prev_close": [100.0, 100.0, 100.0]})


def test_target_price_revision_starts_the_next_day():
    close = pd.Series(100.0, DAYS)
    x = analyst.make_opinions(opinions(), close)
    assert x["tp_rev_20"].iloc[:51].isna().all()
    assert x["tp_rev_20"].iloc[51] == pytest.approx(np.log(1.1))
    assert x["tp_rev_20"].iloc[70] == pytest.approx(np.log(1.1)) and np.isnan(x["tp_rev_20"].iloc[71])
    assert np.isnan(x["tp_upside"].iloc[10]) and x["tp_upside"].iloc[11] == pytest.approx(0.2)
    assert x["tp_upside"].iloc[61] == pytest.approx(0.41)


def test_split_is_not_a_revision():
    close = pd.Series(100.0, DAYS)  # 수정주가는 그대로, 30일에 2:1 분할
    op = opinions().iloc[:2].assign(target=[240.0, 120.0], prev_close=[200.0, 100.0])
    assert analyst.make_opinions(op, close)["tp_rev_20"].iloc[51] == pytest.approx(0.0)


def test_nothing_from_the_future():
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(rng.normal(0, 0.02, 300).cumsum()), DAYS)
    market = pd.Series(100 * np.exp(rng.normal(0, 0.01, 300).cumsum()), DAYS)
    n = 80
    op = pd.DataFrame({"date": DAYS[np.sort(rng.integers(5, 295, n))], "broker": rng.choice(list("가나다라"), n), "opinion": "BUY"})
    op["prev_close"] = close.shift().reindex(op["date"]).to_numpy()
    op["target"] = op["prev_close"] * rng.uniform(1, 1.6, n)
    filed = DAYS[[30, 45, 95, 160, 225]]
    er = pd.DataFrame({"rcept_no": [str(i) for i in range(5)], "date": filed, "first": [filed[0], filed[0], *filed[2:]],
                       **{k: rng.uniform(50, 100, 5) for k in ("sales", "sales_prev", "sales_yoy", "op", "op_prev", "op_yoy")}})

    def make(end):
        c = close.iloc[:end]
        last = c.index[-1]
        return pd.concat([analyst.make_opinions(op[op["date"] < last], c),
                          analyst.make_earnings(er[er["date"] < last], c, c * 1e3, market.iloc[:end])], axis=1)
    full = pd.concat([analyst.make_opinions(op, close), analyst.make_earnings(er, close, close * 1e3, market)], axis=1)
    assert full.notna().any().all()
    for end in range(20, 300, 7):
        pd.testing.assert_series_equal(make(end).iloc[-1], full.iloc[end - 1])
