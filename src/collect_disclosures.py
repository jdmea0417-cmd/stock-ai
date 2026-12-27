"""전자공시(DART)에서 종목별 공시 목록을 받는다. 제목과 접수일만 있고 본문은 받지 않는다.

    python src/collect_disclosures.py

종목별로 저장하므로 멈춰도 이어서 받는다.
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from collect_dart import call, corp_codes
from config import DATA, END

RAW = DATA / "disclosures"
KINDS = {"A": "정기", "B": "주요사항", "D": "지분", "I": "거래소"}
KEEP = ["stock_code", "report_nm", "rcept_no", "rcept_dt", "flr_nm", "kind"]


def fetch(corp: str, kind: str) -> list[dict]:
    rows, page = [], 1
    while True:
        body = call("list.json", corp_code=corp, bgn_de="20160101", end_de=END.replace("-", ""),
                    pblntf_ty=kind, page_no=page, page_count=100).json()
        if body["status"] == "013":  # 조회된 데이터 없음
            return rows
        if body["status"] != "000":
            raise RuntimeError(f"DART 오류 {body['status']}: {body['message']}")
        rows += [{**r, "kind": kind} for r in body["list"]]
        if page >= body["total_page"]:
            return rows
        page += 1


def collect(item: tuple[str, str]) -> int:
    ticker, corp = item
    path = RAW / f"{ticker}.parquet"
    if path.exists():
        return 0
    rows = [r for kind in KINDS for r in fetch(corp, kind)]
    df = pd.DataFrame(rows, columns=KEEP).assign(stock_code=ticker)
    df.to_parquet(path)
    return len(df)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    universe = pd.read_csv(DATA / "universe_kospi200.csv", dtype={"ticker": str})
    codes = corp_codes(sorted(universe["ticker"].unique()))
    total = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, n in enumerate(pool.map(collect, codes.items()), 1):
            total += n
            if i % 40 == 0 or i == len(codes):
                print(f"{i}/{len(codes)}개 회사, 새로 받은 공시 {total:,}건", flush=True)


if __name__ == "__main__":
    main()
