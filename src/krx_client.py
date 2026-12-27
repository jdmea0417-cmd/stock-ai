"""KRX 로그인이 필요한 데이터.

pykrx 는 import 되는 순간 환경 변수로 로그인을 시도하고, 요청이 실패해도 예외 대신
빈 DataFrame 을 돌려준다. 그래서 계정을 먼저 읽고 로그인 여부를 직접 확인한다.
"""
import contextlib
import getpass
import io
import os
import sys

import pandas as pd

from config import ENV_FILE, KOSPI200


class KrxLoginError(RuntimeError):
    pass


def _load_credentials() -> None:
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key in ("KRX_ID", "KRX_PW") and value.strip():
                os.environ.setdefault(key, value.strip())
    if os.getenv("KRX_ID") and not os.getenv("KRX_PW") and sys.stdin.isatty():
        # .env 에 비밀번호를 저장하고 싶지 않으면 KRX_ID 만 적고 여기서 입력한다.
        os.environ["KRX_PW"] = getpass.getpass("KRX 비밀번호: ")


def connect():
    """로그인된 pykrx stock 모듈을 돌려준다. 실패하면 KrxLoginError."""
    _load_credentials()
    if not (os.getenv("KRX_ID") and os.getenv("KRX_PW")):
        raise KrxLoginError("KRX 계정이 없습니다. .env.example 을 .env 로 복사해 채워 주세요.")
    with contextlib.redirect_stdout(io.StringIO()):  # pykrx 가 로그인 ID 를 출력하므로 숨긴다
        from pykrx import stock
        from pykrx.website.comm import webio
    if webio._session is None:
        raise KrxLoginError(
            "KRX 로그인에 실패했습니다. 웹사이트에서 로그인이 되는지 먼저 확인해 주세요."
        )
    return stock


def fetch_members(stock, day: pd.Timestamp) -> list[str]:
    """해당 날짜의 KOSPI 200 구성 종목."""
    return list(stock.get_index_portfolio_deposit_file(KOSPI200, day.strftime("%Y%m%d")))


def fetch_regular_ohlc(stock, ticker: str, start: str, end: str) -> pd.DataFrame:
    """정규장 시가·고가·저가·종가 (수정 전 가격)."""
    df = stock.get_market_ohlcv(
        start.replace("-", ""), end.replace("-", ""), ticker, adjusted=False)
    if df.empty:
        return df
    df = df.rename(columns={"시가": "open", "고가": "high", "저가": "low", "종가": "close"})
    df.index.name = "date"
    return df[["open", "high", "low", "close"]]


def fetch_flows(stock, ticker: str, start: str, end: str) -> pd.DataFrame:
    """투자자별 순매수 대금(원)과 시가총액, 거래대금, 상장주식수."""
    s, e = start.replace("-", ""), end.replace("-", "")
    net = stock.get_market_trading_value_by_date(s, e, ticker)
    cap = stock.get_market_cap(s, e, ticker)
    if net.empty or cap.empty:
        return pd.DataFrame()
    net = net.rename(columns={
        "기관합계": "net_institution", "기타법인": "net_corporation",
        "개인": "net_individual", "외국인합계": "net_foreign",
    })[["net_institution", "net_corporation", "net_individual", "net_foreign"]]
    cap = cap.rename(columns={
        "시가총액": "market_cap", "거래대금": "trading_value", "상장주식수": "shares",
    })[["market_cap", "trading_value", "shares"]]
    out = net.join(cap, how="inner")
    out.index.name = "date"
    return out
