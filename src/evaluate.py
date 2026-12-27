"""예측 평가 지표."""
import numpy as np
import pandas as pd


def daily_rank_ic(df: pd.DataFrame, score: str) -> pd.Series:
    """날짜별 예측 순위와 실제 수익률 순위의 상관계수."""
    ranks = df.groupby("date")[[score, "target"]].rank()
    ranks["date"] = df["date"]
    g = ranks.groupby("date")
    a, b = ranks[score] - g[score].transform("mean"), ranks["target"] - g["target"].transform("mean")
    d = df["date"]
    return (a * b).groupby(d).sum() / np.sqrt((a**2).groupby(d).sum() * (b**2).groupby(d).sum())


def newey_west_t(x: pd.Series, lags: int) -> float:
    """평균이 0 인지에 대한 t값. 보유 기간이 겹쳐 생기는 자기상관을 보정한다."""
    e = (x - x.mean()).to_numpy()
    n = len(e)
    var = e @ e / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(var / n))


def top_group(df: pd.DataFrame, score: str, horizon: int, fraction: float = 0.2) -> tuple[float, float]:
    """상위 20% 종목의 보유 기간 평균 초과수익률(비용 전)과 보유 기간마다의 교체율."""
    pct = df.groupby("date")[score].rank(pct=True, method="first")
    top = df[pct > 1 - fraction]
    excess = top.groupby("date")["target"].mean() - df.groupby("date")["target"].mean()
    held = top.groupby("date")["ticker"].agg(set)
    turnover = [1 - len(a & b) / len(b) for a, b in zip(held.iloc[:-horizon], held.iloc[horizon:])]
    return float(excess.mean()), float(np.mean(turnover))


def summarize(df: pd.DataFrame, scores: list[str], horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, yearly = {}, {}
    for s in scores:
        ic = daily_rank_ic(df, s)
        by_year = ic.groupby(ic.index.year).mean()
        excess, turnover = top_group(df, s, horizon)
        rows[s] = {"ic": ic.mean(), "t": newey_west_t(ic, horizon), "years_positive": int((by_year > 0).sum()),
                   "top20_excess": excess, "turnover": turnover}
        yearly[s] = by_year
    return pd.DataFrame(rows).T, pd.DataFrame(yearly).T
