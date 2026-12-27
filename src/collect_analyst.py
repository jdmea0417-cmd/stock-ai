"""증권사 목표주가(한국투자증권 모의투자 서버)와 영업(잠정)실적 공시 본문(DART)을 받는다. 조회만 한다.

    python src/collect_analyst.py --opinions
    python src/collect_analyst.py --earnings
이미 받은 것은 건너뛴다. 다시 받으려면 data/opinions 또는 data/earnings 를 지운다.
"""
import argparse
import io
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd
import requests

from config import DATA, ENV_FILE
from kis import HOST, KisMock

OPINIONS, EARNINGS = DATA / "opinions", DATA / "earnings"
FIRST, LAST = "20150101", "20261224"
COLUMNS = {"stck_bsop_date": "date", "mbcr_name": "broker", "invt_opnn": "opinion", "hts_goal_prc": "target",
           "stck_prdy_clpr": "prev_close"}


def stay_clear() -> None:
    """아침 모의투자와 같은 서버를 쓰므로 그 시간에는 멈춘다."""
    now = datetime.now()
    if now.weekday() < 5 and "08:40" <= f"{now:%H:%M}" <= "09:40":
        sys.exit("모의투자 실행 시간이라 멈춥니다. 나중에 다시 실행하면 이어서 받습니다.")


def opinions() -> None:
    OPINIONS.mkdir(exist_ok=True)
    broker, session = KisMock(), requests.Session()

    def ask(ticker: str, end: str) -> list[dict]:
        params = {"FID_COND_MRKT_DIV_CODE": "J", "FID_COND_SCR_DIV_CODE": "16633", "FID_INPUT_ISCD": ticker,
                  "FID_INPUT_DATE_1": FIRST, "FID_INPUT_DATE_2": end}
        problem = ""
        for attempt in range(6):
            time.sleep(0.35 + attempt)
            try:
                body = session.get(f"{HOST}/uapi/domestic-stock/v1/quotations/invest-opinion", params=params, timeout=15,
                                   headers={**broker.headers, "tr_id": "FHKST663300C0"}).json()
            except (requests.RequestException, ValueError) as exc:
                problem = type(exc).__name__
                continue
            if body.get("rt_cd") == "0":
                return body["output"]
            problem = body.get("msg_cd", "")
        raise RuntimeError(f"{ticker} {end}: {problem}")

    tickers = sorted(p.stem for p in (DATA / "prices").glob("*.parquet"))
    for n, ticker in enumerate(tickers, 1):
        path = OPINIONS / f"{ticker}.parquet"
        if path.exists():
            continue
        stay_clear()
        rows, end = [], LAST
        while True:  # 한 번에 최근 100건까지만 온다. 가장 오래된 날짜부터 다시 물어 이어 받는다
            page = ask(ticker, end)
            rows += page
            if len(page) < 100:
                break
            oldest = min(r["stck_bsop_date"] for r in page)
            end = oldest if oldest < end else f"{pd.Timestamp(end) - pd.Timedelta(days=1):%Y%m%d}"
            if end < FIRST:
                break
        df = pd.DataFrame(rows, columns=list(COLUMNS)).rename(columns=COLUMNS).drop_duplicates()
        df["date"] = pd.to_datetime(df["date"])
        df[["target", "prev_close"]] = df[["target", "prev_close"]].apply(pd.to_numeric)
        df.sort_values(["date", "broker"], ignore_index=True).to_parquet(path)
        if n % 20 == 0 or n == len(tickers):
            print(f"[{datetime.now():%H:%M}] 목표주가 {n}/{len(tickers)}", flush=True)


def earnings() -> None:
    EARNINGS.mkdir(exist_ok=True)
    key = next(line.split("=", 1)[1].strip() for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
               if line.startswith("DART_API_KEY"))
    listed = pd.concat([pd.read_parquet(p).assign(ticker=p.stem) for p in sorted((DATA / "disclosures").glob("*.parquet"))])
    name = listed["report_nm"].str.replace(r"\s+", "", regex=True)
    listed = listed[name.str.contains("영업(잠정)실적", regex=False) & ~name.str.contains("자회사의")]
    listed = listed.drop_duplicates("rcept_no")

    def text(no: str) -> str:
        for attempt in range(4):
            try:
                r = requests.get("https://opendart.fss.or.kr/api/document.xml", timeout=30,
                                 params={"crtfc_key": key, "rcept_no": no})
                raw = r.content
                if raw[:2] != b"PK":
                    status = re.search(rb"<status>(\d+)</status>", raw)
                    if status and status[1] == b"014":  # 원문 파일 없음
                        return ""
                    raise ValueError(status[1].decode() if status else "응답 이상")
                z = zipfile.ZipFile(io.BytesIO(raw))
                raw = z.read(z.namelist()[0])
                try:
                    doc = raw.decode("utf-8")
                except UnicodeDecodeError:
                    doc = raw.decode("cp949", "replace")
                doc = re.sub(r"<style.*?</style>", " ", doc, flags=re.S | re.I)
                return re.sub(r"\s+", " ", re.sub(r"<[^>]+>|&nbsp;", " ", doc)).strip()
            except (requests.RequestException, ValueError, zipfile.BadZipFile) as exc:
                problem = str(exc).replace(key, "***")[:80]
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"{no}: {problem}")

    for year, group in listed.groupby(listed["rcept_dt"].astype(str).str[:4]):
        path = EARNINGS / f"{year}.parquet"
        if path.exists():
            continue
        with ThreadPoolExecutor(4) as pool:
            out = group[["ticker", "rcept_dt", "rcept_no", "report_nm"]].assign(text=list(pool.map(text, group["rcept_no"])))
        out.to_parquet(path, index=False)
        print(f"[{datetime.now():%H:%M}] 실적 공시 {year}: {len(out)}건 (본문 없음 {(out['text'] == '').sum()})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--opinions", action="store_true")
    parser.add_argument("--earnings", action="store_true")
    args = parser.parse_args()
    if args.opinions:
        opinions()
    if args.earnings:
        earnings()
