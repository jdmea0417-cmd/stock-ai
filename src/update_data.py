"""매일 아침 새로 생긴 거래일만 받는다. 어제까지의 데이터를 갱신한다.

투자자별 매매와 정규장 시세는 하루치를 시장 전체로 한 번에 받는다(하루에 약 6초).
수정주가는 분할 때 과거 값까지 바뀌므로 종목마다 전체를 다시 받는다.
"""
import json
import sys
import time

import pandas as pd

import collect
from config import AFTER_MARKET_START, FLOWS, KRX_OHLC, MARKET, PRICES
from krx_client import connect, fetch_flows, fetch_regular_ohlc

INVESTORS = {"net_institution": ["기관합계"], "net_corporation": ["기타법인"], "net_individual": ["개인"],
             "net_foreign": ["외국인", "기타외국인"]}
MAX_APPEND_DAYS = 10  # 이보다 오래 비었으면 그 종목은 전체를 다시 받는다


def fetch_day(stock, day: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """하루치 (투자자 매매·시가총액, 정규장 시세). 인덱스는 종목코드."""
    d = day.strftime("%Y%m%d")
    cap = stock.get_market_cap(d, market="KOSPI")
    ohlc = stock.get_market_ohlcv(d, market="KOSPI")
    if len(cap) < 700 or len(ohlc) < 700:
        raise RuntimeError(f"{day.date()} KRX 시세가 비정상입니다 ({len(cap)}, {len(ohlc)}개)")
    flows = pd.DataFrame(index=cap.index)
    for column, names in INVESTORS.items():
        total = 0
        for name in names:
            net = stock.get_market_net_purchases_of_equities_by_ticker(d, d, "KOSPI", name)
            if len(net) < 300:
                raise RuntimeError(f"{day.date()} {name} 매매가 비정상입니다 ({len(net)}개)")
            total = total + net["순매수거래대금"].reindex(cap.index).fillna(0)
            time.sleep(0.5)
        flows[column] = total.astype("int64")
    flows[["market_cap", "trading_value", "shares"]] = cap[["시가총액", "거래대금", "상장주식수"]]
    ohlc = ohlc.rename(columns={"시가": "open", "고가": "high", "저가": "low", "종가": "close"})
    return flows[cap["거래량"] > 0], ohlc[["open", "high", "low", "close"]]


def append(path, day_frames: dict, ticker: str, days) -> None:
    old = pd.read_parquet(path)
    rows = {d: day_frames[d].loc[ticker] for d in days if ticker in day_frames[d].index and d not in old.index}
    if rows:
        new = pd.DataFrame(rows).T[old.columns].astype(old.dtypes.to_dict())
        new.index.name = old.index.name
        pd.concat([old, new]).sort_index().to_parquet(path)


def main() -> int:
    stock = connect()
    failed = collect.collect_group("시장지표", MARKET, ["KS200"], lambda n: collect.fetch_price(n), 0)
    if failed:
        return 1
    calendar = pd.read_parquet(MARKET / "KS200.parquet").index
    last = calendar[-1]
    collect.historical_universe(stock)
    universe = pd.read_csv(collect.DATA / "universe_kospi200.csv", dtype={"ticker": str}, parse_dates=["date"])
    # 지수에서 막 빠진 종목도 석 달은 더 받는다. 안 그러면 학습할 때 빠지기 직전의 수익률이 틀린다.
    recent = universe["date"] >= universe["date"].max() - pd.Timedelta(days=92)
    members = sorted(universe.loc[recent, "ticker"].unique())
    print(f"직전 거래일 {last.date()}, 받을 종목 {len(members)}개")

    manifest = collect.load_manifest()
    jobs = {FLOWS: lambda t: fetch_flows(stock, t, collect.START, collect.END),
            KRX_OHLC: lambda t: fetch_regular_ohlc(stock, t, AFTER_MARKET_START, collect.END)}
    todo, frames = {}, {}
    for folder, full in jobs.items():
        for t in members:
            path, key = folder / f"{t}.parquet", f"{folder.name}/{t}"
            done = manifest.get(key)
            days = calendar[calendar > pd.Timestamp(done)] if done else calendar
            if not path.exists() or len(days) > MAX_APPEND_DAYS:
                print(f"  {key}: 전체 다시 받기")
                df = full(t)
                if df.empty:
                    raise RuntimeError(f"{key}: 빈 응답")
                df.to_parquet(path)
                manifest[key] = last.date().isoformat()
            elif len(days):
                todo[folder, t] = days
    for day in sorted({d for days in todo.values() for d in days}):
        frames[day] = fetch_day(stock, day)
        print(f"  {day.date()} 하루치 받음")
    for (folder, t), days in todo.items():
        part = 0 if folder == FLOWS else 1
        append(folder / f"{t}.parquet", {d: f[part] for d, f in frames.items()}, t, days)
        manifest[f"{folder.name}/{t}"] = last.date().isoformat()
    collect.MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    failed = collect.collect_group("주가", PRICES, members, collect.fetch_price, 0.1)
    print("데이터 갱신 완료" if not failed else f"주가 실패: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
