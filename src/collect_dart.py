"""전자공시(DART)에서 분기별 주요 재무 항목을 받는다.

    python src/collect_dart.py

연도·보고서별로 저장하므로 멈춰도 이어서 받는다. 최근 2년은 정정 공시가 있을 수 있어 늘 다시 받는다.
"""
import io
import os
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import date

import pandas as pd
import requests

from config import DATA, ENV_FILE

API = "https://opendart.fss.or.kr/api/"
RAW = DATA / "dart_raw"
REPORTS = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}  # 1분기, 반기, 3분기, 사업보고서
FIRST_YEAR = 2015
BATCH = 100
KEEP = ["rcept_no", "bsns_year", "reprt_code", "stock_code", "fs_div", "sj_div", "account_nm",
        "thstrm_dt", "thstrm_amount", "thstrm_add_amount", "frmtrm_amount", "frmtrm_q_amount",
        "frmtrm_add_amount"]


def api_key() -> str:
    if os.getenv("DART_API_KEY"):
        return os.environ["DART_API_KEY"]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.strip().partition("=")
            if name.strip() == "DART_API_KEY" and value.strip():
                return value.strip()
    sys.exit("DART_API_KEY 가 없습니다. .env 에 적어 주세요.")


def call(endpoint: str, **params) -> requests.Response:
    for attempt in range(3):
        try:
            r = requests.get(API + endpoint, params={"crtfc_key": api_key(), **params}, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            # 예외 메시지의 주소에 인증키가 들어 있으므로 종류만 보여 준다.
            error = type(exc).__name__
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"DART 요청 실패: {endpoint} ({error})")


def corp_codes(tickers: list[str]) -> dict:
    """종목코드 → DART 고유번호. 상장폐지된 회사도 들어 있다."""
    z = zipfile.ZipFile(io.BytesIO(call("corpCode.xml").content))
    root = ET.fromstring(z.read(z.namelist()[0]))
    found = {(x.findtext("stock_code") or "").strip(): x.findtext("corp_code").strip()
             for x in root.iter("list")}
    return {t: found[t] for t in tickers if t in found}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    universe = pd.read_csv(DATA / "universe_kospi200.csv", dtype={"ticker": str})
    codes = list(corp_codes(sorted(universe["ticker"].unique())).values())
    today = date.today()
    for year in range(FIRST_YEAR, today.year + 1):
        for report, quarter in REPORTS.items():
            path = RAW / f"{year}Q{quarter}.parquet"
            if path.exists() and year < today.year - 1:
                continue
            rows = []
            for i in range(0, len(codes), BATCH):
                body = call("fnlttMultiAcnt.json", corp_code=",".join(codes[i:i + BATCH]),
                            bsns_year=str(year), reprt_code=report).json()
                if body["status"] == "000":
                    rows += body["list"]
                elif body["status"] != "013":  # 013: 조회된 데이터 없음
                    raise RuntimeError(f"DART 오류 {body['status']}: {body['message']}")
                time.sleep(0.2)
            if rows:
                df = pd.DataFrame(rows).reindex(columns=KEEP)
                df.to_parquet(path)
                print(f"{year} {quarter}분기: {df['stock_code'].nunique()}개 회사, {len(df):,}행", flush=True)


if __name__ == "__main__":
    main()
