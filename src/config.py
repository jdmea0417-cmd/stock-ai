"""경로와 수집 기간 설정."""
import argparse
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PRICES = DATA / "prices"   # 종목별 일봉
FLOWS = DATA / "flows"     # 종목별 투자자 순매수, 시가총액, 거래대금
KRX_OHLC = DATA / "krx_ohlc" # 애프터마켓 도입 후의 KRX 정규장 시세 (수정 전 가격)
MARKET = DATA / "market"   # 지수, 환율, 변동성
PAPER = DATA / "paper"      # 모의투자: 모델, 오늘의 순위, 주문 기록
ENV_FILE = ROOT / ".env"

START = "2016-01-01"
# 장중에 실행하면 오늘 봉이 미완성이므로 어제까지만 받는다.
END = (date.today() - timedelta(days=1)).isoformat()

# 이날부터 네이버 종가에 애프터마켓(16~20시) 거래가 섞인다. load.py 참고.
AFTER_MARKET_START = "2026-09-14"

KOSPI200 = "1028"          # KRX 지수 코드
MARKET_SERIES = {"KS200": "KS200", "KS11": "KS11", "USDKRW": "USD/KRW", "VIX": "VIX"}

# 예측 설정
HORIZON = 5                       # 기본 보유 거래일 수 (--horizon 으로 바꿀 수 있음)
HOLDOUT_START = "2025-01-01"      # 최종 확인 구간. 모델을 확정하기 전에는 읽지 않는다.
TEST_YEARS = range(2019, 2025)


def dataset_path(horizon: int) -> Path:
    return DATA / f"dataset_h{horizon}.parquet"


def results_dir(horizon: int) -> Path:
    path = DATA / "results" / f"h{horizon}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def horizon_arg() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=HORIZON, help="보유 거래일 수")
    return parser.parse_args().horizon
