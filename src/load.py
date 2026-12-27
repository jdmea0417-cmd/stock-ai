"""수집한 데이터를 읽는 함수. 분석 코드는 parquet 을 직접 읽지 말고 이 함수를 쓴다."""
import pandas as pd

from config import AFTER_MARKET_START, FLOWS, KRX_OHLC, PRICES, results_dir


def load_prices(ticker: str) -> pd.DataFrame:
    """정규장(15:30 마감) 기준 수정주가 일봉.

    KRX 애프터마켓이 열린 2026-09-14 부터 네이버의 고가·저가·종가에는 저녁 거래가 섞인다.
    그 구간은 KRX 정규장 값으로 바꾸고, 수정 비율은 저녁 거래의 영향을 받지 않는 시가로 구한다.
    """
    df = pd.read_parquet(PRICES / f"{ticker}.parquet")
    if df.index[-1] < pd.Timestamp(AFTER_MARKET_START):
        return df
    path = KRX_OHLC / f"{ticker}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{ticker}: 정규장 종가가 없습니다. collect.py --krx 를 실행하세요.")
    krx = pd.read_parquet(path)
    krx = krx[krx["open"] > 0]  # 거래정지일은 0
    days = df.index.intersection(krx.index)
    ratio = df.loc[days, "open"] / krx.loc[days, "open"]
    ratio = ratio.where((ratio - 1).abs() > 0.001, 1.0)
    cols = ["high", "low", "close"]
    df[cols] = df[cols].astype(float)
    df.loc[days, cols] = krx.loc[days, cols].mul(ratio, axis=0)
    df["change"] = df["close"].pct_change()
    return df


def is_traded(prices: pd.DataFrame) -> pd.Series:
    """정규장에서 거래된 날. 장외 체결만 있으면 거래량은 있어도 시가가 0 이다."""
    return (prices["volume"] > 0) & (prices["open"] > 0)


def load_flows(ticker: str) -> pd.DataFrame:
    """투자자별 순매수 대금, 시가총액, 거래대금. 거래정지일은 행이 없다."""
    return pd.read_parquet(FLOWS / f"{ticker}.parquet")


def load_predictions(horizon: int) -> pd.DataFrame:
    """train.py 의 예측에 deep.py 의 예측이 있으면 붙인다."""
    folder = results_dir(horizon)
    pred = pd.read_parquet(folder / "predictions.parquet")
    for path in sorted(folder.glob("predictions_*.parquet")):
        pred = pred.merge(pd.read_parquet(path), on=["date", "ticker"], how="left", validate="1:1")
    return pred
