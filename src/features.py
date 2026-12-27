"""입력값과 예측 대상을 만들어 data/dataset_h{보유일}.parquet 에 저장한다.

모든 입력값은 t일 장 마감 후에 알 수 있는 정보만 쓴다. 투자자별 매매도 t일 저녁에 확정되므로
매수는 t+1일 시가로 가정한다.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from config import DATA, HOLDOUT_START, HORIZON, MARKET, dataset_path, horizon_arg
from fundamentals import PATH as FUND_PATH
from load import is_traded, load_flows, load_prices

PRICE_FEATURES = [
    "ret_1", "ret_5", "ret_20", "ret_60", "mom_120_20", "vol_20", "vol_60",
    "range_20", "from_high_60", "beta_60", "turnover_5", "turnover_20",
    "turnover_ratio", "log_mcap",
]
FLOW_FEATURES = [f"{who}_{n}" for who in ("foreign", "institution", "individual") for n in (1, 5, 20)]
FEATURES = PRICE_FEATURES + FLOW_FEATURES
FUND_FEATURES = [
    "ep", "op_yield", "bp", "sp", "roe", "op_assets", "debt_ratio", "op_growth", "op_surprise",
    "asset_growth",
]
MAX_REPORT_AGE = 300  # 분기 말부터 이 날수가 지난 재무 정보는 쓰지 않는다
MIN_HISTORY = 120


def make_features(prices: pd.DataFrame, flows: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """한 종목의 입력값. market 은 KOSPI 200 종가."""
    p = prices[["open", "high", "low", "close"]].where(is_traded(prices))
    close = prices["close"]                       # 거래정지일에도 직전 종가가 들어 있다
    ret = close.pct_change()
    mret = market.pct_change().reindex(prices.index)
    # 거래정지일은 투자자 데이터에 행이 없다. 거래가 없었으므로 0 으로 둔다.
    f = flows.reindex(prices.index)
    cap = f["market_cap"].ffill()
    value = f["trading_value"].fillna(0)
    turnover = value / cap

    x = pd.DataFrame(index=prices.index)
    for n in (1, 5, 20, 60):
        x[f"ret_{n}"] = close.pct_change(n)
    x["mom_120_20"] = close.shift(20) / close.shift(120) - 1
    x["vol_20"] = ret.rolling(20).std()
    x["vol_60"] = ret.rolling(60).std()
    x["range_20"] = ((p["high"] - p["low"]) / p["close"]).rolling(20, min_periods=10).mean()
    x["from_high_60"] = close / close.rolling(60).max() - 1
    x["beta_60"] = ret.rolling(60).cov(mret) / mret.rolling(60).var()
    x["turnover_5"] = turnover.rolling(5).mean()
    x["turnover_20"] = turnover.rolling(20).mean()
    x["turnover_ratio"] = x["turnover_5"] / turnover.rolling(60).mean()
    x["log_mcap"] = np.log(cap)
    for who in ("foreign", "institution", "individual"):
        net = f[f"net_{who}"].fillna(0)
        for n in (1, 5, 20):
            total = value.rolling(n).sum()
            x[f"{who}_{n}"] = net.rolling(n).sum() / total.where(total > 0)
    return x.replace([np.inf, -np.inf], np.nan)


def make_fundamentals(flows: pd.DataFrame, dates: pd.DatetimeIndex, reports: pd.DataFrame) -> pd.DataFrame:
    """날짜별 재무 입력값. 공시 다음 거래일부터 쓴다. reports 는 한 종목의 fundamentals 표."""
    left = pd.DataFrame({"date": dates})
    r = pd.merge_asof(left, reports.sort_values("available"), left_on="date", right_on="available",
                      allow_exact_matches=False).set_index("date")
    old = (r.index - r["end"]).dt.days > MAX_REPORT_AGE
    r.loc[old, r.columns.drop("ticker")] = np.nan
    cap = flows["market_cap"].reindex(dates).ffill()
    equity = r["equity"].where(r["equity"] > 0)
    x = pd.DataFrame({
        "ep": r["net_ttm"] / cap, "op_yield": r["op_ttm"] / cap, "bp": r["equity"] / cap,
        "sp": r["sales_ttm"] / cap, "roe": r["net_ttm"] / equity, "op_assets": r["op_ttm"] / r["assets"],
        "debt_ratio": r["debt"] / r["assets"],
        "op_growth": (r["op_ttm"] - r["op_ttm_prev"]) / r["assets"],
        "op_surprise": r["op_change"] / cap, "asset_growth": r["assets"] / r["assets_prev"] - 1,
    }, index=dates)
    return x.astype(float).replace([np.inf, -np.inf], np.nan)


def make_target(prices: pd.DataFrame, horizon: int = HORIZON) -> pd.Series:
    """t+1일 시가에 사서 t+1+horizon일 시가에 파는 수익률.

    t+1일에 거래가 정지되면 살 수 없으므로 비운다. 파는 날 거래정지이거나 이미 상장폐지됐으면
    마지막 종가로 판 것으로 본다. 이런 종목을 빼면 나쁜 결과가 사라져 성과가 부풀려진다.
    """
    traded = is_traded(prices)
    opens = prices["open"].where(traded).to_numpy(float)
    exits = np.where(traded, prices["open"], prices["close"]).astype(float)
    n = len(prices)
    entry_at = np.arange(n) + 1
    exit_at = entry_at + horizon
    out = np.full(n, np.nan)
    ok = entry_at < n
    entry = opens[entry_at[ok]]
    last_close = float(prices["close"].iloc[-1])
    exit_price = np.array([exits[i] if i < n else last_close for i in exit_at[ok]])
    out[ok] = exit_price / entry - 1
    return pd.Series(out, index=prices.index)


def membership(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """날짜 x 종목. 가장 최근 월초 구성에 들어 있으면 True."""
    u = pd.read_csv(DATA / "universe_kospi200.csv", dtype={"ticker": str}, parse_dates=["date"])
    table = pd.crosstab(u["date"], u["ticker"]).astype(bool)
    return table.reindex(calendar, method="ffill").fillna(False).astype(bool)


def build_ticker(ticker: str, member: pd.Series, reports: pd.DataFrame, market: pd.Series, start, last_ok, horizon: int) -> pd.DataFrame:
    prices = load_prices(ticker)
    flows = load_flows(ticker)
    x = make_features(prices, flows, market)
    x = x.join(make_fundamentals(flows, prices.index, reports))
    x["target"] = make_target(prices, horizon)
    keep = member.reindex(x.index) & is_traded(prices)
    keep &= (np.arange(1, len(x) + 1) > MIN_HISTORY) & x["target"].notna() & (x.index <= last_ok)
    if start:
        keep &= x.index >= pd.Timestamp(start)
    x = x[keep]
    x.insert(0, "ticker", ticker)
    return x


def build(start: str | None, end: str | None, horizon: int = HORIZON) -> pd.DataFrame:
    """[start, end) 구간의 표본. 예측 대상이 end 를 넘어가는 날짜는 뺀다."""
    market = pd.read_parquet(MARKET / "KS200.parquet")["close"]
    calendar = market.index
    member = membership(calendar)
    if end:
        inside = calendar[calendar < pd.Timestamp(end)]
        last_ok = inside[-(horizon + 2)]
    else:
        last_ok = calendar[-(horizon + 2)]
    fund = pd.read_parquet(FUND_PATH)
    reports = [fund[fund["ticker"] == t] for t in member.columns]
    work = partial(build_ticker, market=market, start=start, last_ok=last_ok, horizon=horizon)
    with ProcessPoolExecutor(max_workers=6) as pool:
        frames = list(pool.map(work, member.columns, (member[t] for t in member.columns), reports, chunksize=8))
    df = pd.concat(frames).reset_index().rename(columns={"index": "date"})
    return df.sort_values(["date", "ticker"], ignore_index=True)


def main() -> None:
    horizon = horizon_arg()
    df = build(None, HOLDOUT_START, horizon)
    df.to_parquet(dataset_path(horizon))
    per_day = df.groupby("date").size()
    print(f"{len(df):,}행, {df['date'].min().date()} ~ {df['date'].max().date()}, "
          f"하루 {per_day.min()}~{per_day.max()}개 종목")
    print(df[FEATURES + FUND_FEATURES + ["target"]].describe().T[["count", "mean", "std", "min", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()
