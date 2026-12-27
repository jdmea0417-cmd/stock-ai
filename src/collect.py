"""데이터 수집.

    python src/collect.py             # 주가·지수 (로그인 불필요)
    python src/collect.py --krx       # KOSPI 200 과거 구성과 투자자별 매매까지 (KRX 로그인 필요)
    python src/collect.py --limit 10  # 10개 종목만 시험

중간에 멈춰도 다시 실행하면 이어서 받는다. 날짜가 바뀐 뒤 이어받을 때는 처음 실행의
종료일을 --end 2026-12-21 처럼 지정한다. 지정하지 않으면 새 종료일로 전부 다시 받는다.
"""
import argparse
import json
import sys
import time

import FinanceDataReader as fdr
import pandas as pd

from config import (AFTER_MARKET_START, DATA, END, FLOWS, KRX_OHLC, MARKET, MARKET_SERIES,
                    PRICES, START)
from krx_client import (KrxLoginError, connect, fetch_flows, fetch_members,
                        fetch_regular_ohlc)

MANIFEST = DATA / "manifest.json"  # {"prices/005930": "받은 종료일"}
MAX_CONSECUTIVE_FAILURES = 5       # 차단·세션 만료 시 계속 두드리지 않도록


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}


def collect_group(name, folder, items, fetch, delay):
    """items 를 하나씩 받아 저장한다. 실패한 항목 목록을 돌려준다."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    failed, streak = [], 0
    for i, item in enumerate(items, 1):
        key = f"{folder.name}/{item}"
        path = folder / f"{item}.parquet"
        if manifest.get(key) == END and path.exists():
            continue
        try:
            df = fetch(item)
            error = "빈 응답" if df.empty else None
        except Exception as exc:  # 한 종목의 실패가 전체를 멈추지 않게 한다
            error = f"{type(exc).__name__}: {exc}"
        if error:
            failed.append(item)
            streak += 1
            print(f"  실패 {name} {item}: {error[:150]}")
            if streak >= MAX_CONSECUTIVE_FAILURES:
                print(f"  {streak}번 연속 실패해 {name} 수집을 중단합니다.")
                break
        else:
            streak = 0
            # 수정주가는 분할 때 과거 값까지 바뀌므로 이어 붙이지 않고 전체를 다시 저장한다.
            df.to_parquet(path)
            manifest[key] = END
            MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        if i % 25 == 0 or i == len(items):
            print(f"  {name} {i}/{len(items)}")
        time.sleep(delay)
    return failed


def fetch_price(code: str) -> pd.DataFrame:
    df = fdr.DataReader(code, START, END)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    df.index.name = "date"
    return df


def current_universe() -> list[str]:
    """임시 목록: 현재 KOSPI 시가총액 상위 200개 보통주.

    지금 살아남은 종목만 들어가므로 생존 편향이 있다. 최종 검증에는 쓰지 않는다.
    """
    df = fdr.StockListing("KOSPI")
    common = df["Code"].str.endswith("0") & ~df["Name"].str.contains("리츠|스팩")
    top = df[common].nlargest(200, "Marcap")[["Code", "Name", "Marcap"]]
    top.to_csv(DATA / "universe_provisional.csv", index=False, encoding="utf-8-sig")
    return top["Code"].tolist()


def historical_universe(stock) -> list[str]:
    """매월 첫 거래일의 KOSPI 200 구성. 상장폐지되거나 편출된 종목도 포함된다."""
    path = DATA / "universe_kospi200.csv"
    days = pd.read_parquet(MARKET / "KS200.parquet").index.to_series()
    first_days = days.groupby(days.dt.to_period("M")).min()
    done = pd.read_csv(path, dtype={"ticker": str}, parse_dates=["date"]) if path.exists() else None
    frames = [done] if done is not None else []
    seen = set(done["date"]) if done is not None else set()
    for day in first_days:
        if day in seen:
            continue
        members = fetch_members(stock, day)
        if not 190 <= len(members) <= 210:
            raise RuntimeError(f"{day.date()} KOSPI 200 구성 종목이 {len(members)}개입니다.")
        frames.append(pd.DataFrame({"date": day, "ticker": members}))
        pd.concat(frames).to_csv(path, index=False)
        time.sleep(1)
    return sorted(pd.concat(frames)["ticker"].unique())


def main() -> int:
    global END
    parser = argparse.ArgumentParser()
    parser.add_argument("--krx", action="store_true", help="KRX 로그인 데이터까지 수집")
    parser.add_argument("--limit", type=int, help="앞에서 N개 종목만")
    parser.add_argument("--end", default=END, help="종료일 YYYY-MM-DD (기본: 어제)")
    args = parser.parse_args()
    END = args.end
    DATA.mkdir(exist_ok=True)
    print(f"기간 {START} ~ {END}")

    stock = None
    if args.krx:
        try:
            stock = connect()
        except KrxLoginError as exc:
            print(exc)
            return 1

    failed = {"market": collect_group(
        "시장지표", MARKET, list(MARKET_SERIES), lambda n: fetch_price(MARKET_SERIES[n]), 0.3)}
    tickers = historical_universe(stock) if stock else current_universe()
    print(f"대상 {len(tickers)}개 종목" + ("" if stock else " (임시 목록: 현재 시가총액 상위)"))
    tickers = tickers[: args.limit]
    failed["prices"] = collect_group("주가", PRICES, tickers, fetch_price, 0.3)
    if stock:
        recent = [t for t in tickers if (PRICES / f"{t}.parquet").exists() and
                  pd.read_parquet(PRICES / f"{t}.parquet").index[-1] >= pd.Timestamp(AFTER_MARKET_START)]
        failed["krx_ohlc"] = collect_group(
            "정규장 시세", KRX_OHLC, recent,
            lambda t: fetch_regular_ohlc(stock, t, AFTER_MARKET_START, END), 0.5)
        failed["flows"] = collect_group(
            "투자자", FLOWS, tickers, lambda t: fetch_flows(stock, t, START, END), 1.0)

    failed = {k: v for k, v in failed.items() if v}
    print("완료" if not failed else f"실패 항목: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
