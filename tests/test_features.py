"""미래 정보가 입력값에 새지 않는지, 예측 대상이 정의대로인지 확인한다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DATA, HOLDOUT_START, HORIZON, MARKET, dataset_path  # noqa: E402
from features import (FEATURES, FUND_FEATURES, make_features, make_fundamentals,  # noqa: E402
                      make_target, membership)  # noqa: E402
from features import build as build_dataset  # noqa: E402
from fundamentals import PATH, build  # noqa: E402
from collect_dart import RAW  # noqa: E402
from load import load_flows, load_prices  # noqa: E402

MARKET_CLOSE = pd.read_parquet(MARKET / "KS200.parquet")["close"]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """저장된 데이터셋의 경로. 용량을 줄이려고 지운 상태면 임시 폴더에 새로 만들어 검사한다."""
    made = {}

    def get(horizon):
        if dataset_path(horizon).exists():
            return dataset_path(horizon)
        if horizon not in made:
            made[horizon] = tmp_path_factory.mktemp("dataset") / f"h{horizon}.parquet"
            build_dataset(None, HOLDOUT_START, horizon).to_parquet(made[horizon])
        return made[horizon]

    return get


@pytest.mark.parametrize("ticker", ["005930", "000030", "042660", "207940", "373220"])
def test_features_do_not_use_the_future(ticker):
    """t일까지만 잘라서 계산해도 t일의 값이 똑같아야 한다."""
    p, f = load_prices(ticker), load_flows(ticker)
    full = make_features(p, f, MARKET_CLOSE)
    for i in np.linspace(130, len(p) - 1, 12).astype(int):
        day = p.index[i]
        cut = make_features(p[:day], f[:day], MARKET_CLOSE[:day])
        pd.testing.assert_series_equal(full.loc[day], cut.loc[day], rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("horizon", [5, 20])
def test_target_matches_manual_calculation(horizon):
    p = load_prices("005930")
    y = make_target(p, horizon)
    i = p.index.get_loc(pd.Timestamp("2023-03-02"))
    assert y.iloc[i] == pytest.approx(p["open"].iloc[i + 1 + horizon] / p["open"].iloc[i + 1] - 1)


def test_target_handles_halts_and_delisting():
    days = pd.bdate_range("2024-01-01", periods=10)
    p = pd.DataFrame({"open": [10.0] * 10, "close": [10.0] * 10, "volume": 1}, index=days)
    p.loc[days[3], ["open", "volume"]] = 0      # 3일째 거래정지
    p.loc[days[-1], "close"] = 5.0              # 상장폐지 전 마지막 종가
    y = make_target(p)
    assert np.isnan(y.iloc[2])                  # 다음 날 살 수 없음
    assert y.iloc[7] == pytest.approx(-0.5)     # 파는 날이 없으므로 마지막 종가로 처분
    assert np.isnan(y.iloc[9])


@pytest.mark.parametrize("horizon", [5, 20])
def test_dataset_is_clean_and_excludes_holdout(horizon, dataset):
    df = pd.read_parquet(dataset(horizon))
    assert not df.duplicated(["date", "ticker"]).any()
    assert np.isfinite(df["target"]).all() and (df["target"] > -1).all()
    calendar = MARKET_CLOSE.index
    exit_day = calendar[calendar.get_loc(df["date"].max()) + 1 + horizon]
    assert exit_day < pd.Timestamp(HOLDOUT_START)
    assert not set(FEATURES + FUND_FEATURES) - set(df.columns)


def test_membership_uses_past_snapshot():
    u = pd.read_csv(DATA / "universe_kospi200.csv", dtype={"ticker": str}, parse_dates=["date"])
    m = membership(MARKET_CLOSE.index)
    day = pd.Timestamp("2020-06-15")
    snap = u.loc[u["date"] <= day, "date"].max()
    assert set(m.columns[m.loc[day]]) == set(u.loc[u["date"] == snap, "ticker"])


def test_fundamentals_do_not_use_later_filings():
    """어느 날까지 접수된 공시만으로 표를 다시 만들어도 그날의 값이 같아야 한다."""
    raw = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("*.parquet"))], ignore_index=True)
    tickers = ["005930", "000660", "042660", "000100", "035420"]
    raw = raw[raw["stock_code"].isin(tickers)]
    full = build(raw)
    filed = pd.to_datetime(raw["rcept_no"].str[:8])
    checked = 0
    for day in pd.to_datetime(["2018-04-02", "2020-08-18", "2022-05-17", "2023-08-16", "2024-11-15"]):
        cut = build(raw[filed < day])
        for t in tickers:
            f = load_flows(t)
            dates = f.index[f.index <= day]
            a = make_fundamentals(f, dates, full[full["ticker"] == t]).iloc[-1]
            b = make_fundamentals(f, dates, cut[cut["ticker"] == t]).iloc[-1]
            pd.testing.assert_series_equal(a, b)
            checked += int(a.notna().sum())
    assert checked > 150


def test_filing_is_used_from_the_next_trading_day():
    """삼성전자 2023년 반기보고서(접수 2023-08-14)는 다음 거래일인 08-16 부터 반영된다."""
    fund, f = pd.read_parquet(PATH), load_flows("005930")
    x = make_fundamentals(f, f.index, fund[fund["ticker"] == "005930"])
    cap = f["market_cap"]
    op = (x["op_yield"] * cap).round(-6)
    assert op["2023-08-14"] == op["2023-08-11"] != op["2023-08-16"]
    assert x.loc["2023-08-16", "bp"] * cap["2023-08-16"] == pytest.approx(358_975_626e6)
    # 영업이익 최근 1년 = 2023 반기 누적 + 2022 연간 - 2022 반기 누적 (단위: 조원, 공시된 값)
    assert op["2023-08-16"] / 1e12 == pytest.approx(1.3087 + 43.3766 - 28.2185, abs=0.01)


@pytest.mark.parametrize("ticker", ["005930", "042660"])
def test_deep_channels_do_not_use_the_future(ticker):
    from deep import make_channels
    p, f = load_prices(ticker), load_flows(ticker)
    full = make_channels(p, f, MARKET_CLOSE)
    for i in np.linspace(130, len(p) - 1, 8).astype(int):
        day = p.index[i]
        cut = make_channels(p[:day], f[:day], MARKET_CLOSE[:day])
        pd.testing.assert_series_equal(full.loc[day], cut.loc[day], atol=1e-5)


def test_deep_windows_end_on_the_signal_day_and_splits_do_not_overlap(dataset):
    import torch
    from deep import WINDOW, Data, make_channels, split
    data = Data(5, "cpu", dataset(5))
    for row in (0, 123_456, len(data.df) - 1):
        r = data.df.iloc[row]
        p = load_prices(r["ticker"])
        want = make_channels(p, load_flows(r["ticker"]), MARKET_CLOSE)[:r["date"]].to_numpy()[-WINDOW:]
        seq, _ = data.batch(torch.tensor([row]))
        np.testing.assert_allclose(seq[0].numpy(), want, atol=1e-6)
    calendar = MARKET_CLOSE.index
    for year in (2019, 2024):
        parts = [data.df["date"].iloc[ix.numpy()] for ix in split(data, year, 7)]
        for before, after in zip(parts, parts[1:]):  # 앞 구간의 매도일이 뒤 구간 시작 전이어야 한다
            sold = calendar[calendar.get_loc(before.max()) + 6]
            assert sold <= after.min()
