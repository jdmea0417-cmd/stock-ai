"""수집한 데이터의 품질 검사. 결과는 data/quality_report.csv 에 저장한다."""
import pandas as pd

from config import DATA, FLOWS, MARKET, PRICES
from load import is_traded, load_flows, load_prices


def check_prices(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:
    # 거래정지일은 시가·고가·저가가 0 이거나 거래량이 0 이다.
    halted = ~is_traded(df)
    live = df[~halted]
    expected = calendar[(calendar >= df.index[0]) & (calendar <= df.index[-1])]
    body_max, body_min = live[["open", "close"]].max(axis=1), live[["open", "close"]].min(axis=1)
    return {
        "first": df.index[0].date(), "last": df.index[-1].date(), "rows": len(df),
        "missing_days": len(expected.difference(df.index)),
        "extra_days": len(df.index.difference(calendar)),
        "duplicates": int(df.index.duplicated().sum()),
        "halted_days": int(halted.sum()),
        # 수정주가 반올림으로 생기는 작은 어긋남(최대 0.3% 정도)은 허용한다.
        "bad_ohlc": int(((live["high"] < body_max * 0.995) | (live["low"] > body_min * 1.005)).sum()),
        # 가격제한폭이 ±30% 이므로 넘으면 수정주가 오류이거나 특수한 거래일이다.
        "over_limit": int((df["close"].pct_change().abs() > 0.305).sum()),
    }


def check_flows(df: pd.DataFrame, prices: pd.DataFrame) -> dict:
    net = df.filter(like="net_")
    # 산 금액과 판 금액은 같으므로 투자자 순매수 합계는 0 에 가까워야 한다.
    gap = net.sum(axis=1).abs() / df["trading_value"].where(df["trading_value"] > 0)
    # 수정주가와 KRX 시가총액은 출처가 다르다. 주식 수가 그대로인데 수익률이 다르면 의심한다.
    # 주식배당·유상증자 등 권리락일에는 정상적으로 다르며, 비율이 다음 날 되돌아오면 오류다.
    both = prices[prices["volume"] > 0].join(df, how="inner")
    ratio = both["close"] * both["shares"] / both["market_cap"]
    step = ratio.pct_change()
    glitch = (step.abs() > 0.01) & ((ratio.shift(-1) / ratio.shift(1) - 1).abs() < 0.003)
    traded = prices.index[prices["volume"] > 0]
    return {
        "flow_rows": len(df),
        "flow_unbalanced": int((gap > 0.01).sum()),
        "price_glitch": int(glitch.sum()),
        "flow_missing_days": len(traded.difference(df.index)),
    }


def main() -> None:
    calendar = pd.read_parquet(MARKET / "KS200.parquet").index
    universe = DATA / "universe_kospi200.csv"
    if universe.exists():
        tickers = sorted(pd.read_csv(universe, dtype={"ticker": str})["ticker"].unique())
    else:
        tickers = sorted(p.stem for p in PRICES.glob("*.parquet"))
    rows = []
    for ticker in tickers:
        path = PRICES / f"{ticker}.parquet"
        if not path.exists():
            rows.append({"ticker": ticker, "rows": 0})
            continue
        try:
            prices = load_prices(ticker)
        except FileNotFoundError:  # KRX 로그인 없이 주가만 받은 경우
            prices = pd.read_parquet(path)
        row = {"ticker": ticker, **check_prices(prices, calendar)}
        flow = FLOWS / path.name
        if flow.exists():
            row |= check_flows(load_flows(ticker), prices)
        else:
            row["flow_rows"] = 0
        rows.append(row)
    report = pd.DataFrame(rows).set_index("ticker")
    report.to_csv(DATA / "quality_report.csv", encoding="utf-8-sig")
    print(f"{len(report)}개 종목, {int(report['rows'].sum()):,}행, 거래일 {len(calendar)}일")
    print(f"  주가 없음 {int((report['rows'] == 0).sum())}개, 투자자 데이터 없음 {int((report['flow_rows'] == 0).sum())}개")
    for col in report.columns.drop(["first", "last", "rows", "flow_rows"], errors="ignore"):
        bad = report[report[col] > 0]
        print(f"  {col:16} {len(bad):4}개 종목, 합계 {int(report[col].sum())}")


if __name__ == "__main__":
    main()
