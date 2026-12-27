"""5거래일 뒤 오를지 내릴지 맞히는 모델. 설계와 합격 기준은 README 의 5번 시험에 고정했다."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA, FLOWS, HORIZON, MARKET, PRICES
from evaluate import newey_west_t
from features import FEATURES, membership
from train import LGB_PARAMS, LGB_ROUNDS, rank_by_day

PURGE = HORIZON + 2
COST = 0.00065  # 지수 ETF 편도: 수수료 0.015% + 슬리피지 0.05% (ETF 는 매도세가 없다)
PERIODS = {"2019~2024": range(2019, 2025), "2025~2026": range(2025, 2027)}


def market_features(index: pd.DataFrame, vix: pd.Series, usd: pd.Series, member: pd.DataFrame,
                    closes: pd.DataFrame, flows: dict, value: pd.DataFrame) -> pd.DataFrame:
    close = index["close"]
    ret = close.pct_change()
    x = pd.DataFrame({f"mkt_ret_{n}": close.pct_change(n) for n in (1, 5, 20, 60)})
    x["mkt_vol_20"] = ret.rolling(20).std()
    x["mkt_from_high"] = close / close.rolling(60).max() - 1
    # 미국 장과 환율의 같은 날짜 값은 한국 장 마감 때 아직 확정되지 않으므로 전날 값을 쓴다.
    vix, usd = (s[~s.index.duplicated()].reindex(close.index.union(s.index)).ffill().shift().reindex(close.index)
                for s in (vix, usd))
    x["vix"], x["vix_chg_5"] = vix, vix / vix.shift(5) - 1
    x["usd_5"], x["usd_20"] = usd.pct_change(5), usd.pct_change(20)
    total = value.where(member).sum(axis=1)
    for who, net in flows.items():
        daily = net.where(member).sum(axis=1)
        for n in (5, 20):
            x[f"mkt_{who}_{n}"] = daily.rolling(n).sum() / total.rolling(n).sum()
    up = (closes / closes.shift(20) > 1).where(member & closes.shift(20).notna())
    x["breadth_20"] = up.astype(float).mean(axis=1)
    return x


def load_market() -> pd.DataFrame:
    index = pd.read_parquet(MARKET / "KS200.parquet")
    member = membership(index.index)
    closes, value, flows = {}, {}, {k: {} for k in ("foreign", "institution", "individual")}
    for t in member.columns:
        closes[t] = pd.read_parquet(PRICES / f"{t}.parquet", columns=["close"])["close"]
        f = pd.read_parquet(FLOWS / f"{t}.parquet")
        value[t] = f["trading_value"]
        for who in flows:
            flows[who][t] = f[f"net_{who}"]

    def wide(d):
        return pd.DataFrame(d).reindex(index=index.index, columns=member.columns).astype(float)
    vix, usd = (pd.read_parquet(MARKET / f"{n}.parquet")["close"] for n in ("VIX", "USDKRW"))
    x = market_features(index, vix, usd, member, wide(closes), {k: wide(v) for k, v in flows.items()}, wide(value))
    x["target"] = index["open"].shift(-1 - HORIZON) / index["open"].shift(-1) - 1
    x["next_day"] = index["open"].shift(-2) / index["open"].shift(-1) - 1  # t+1 시가 → t+2 시가
    return x.iloc[60:]


def models() -> dict:
    return {
        "logistic": lambda x, y, xt: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
        .fit(x, y).predict_proba(xt)[:, 1],
        "lgb": lambda x, y, xt: lgb.train(
            {**LGB_PARAMS, "objective": "binary", "seed": 0, "min_child_samples": min(2000, len(x) // 20)},
            lgb.Dataset(x, y), min(LGB_ROUNDS, 100 if len(x) < 5000 else LGB_ROUNDS)).predict(xt),
    }


def walk_forward(x: pd.DataFrame, target: pd.Series, dates: pd.Series) -> pd.DataFrame:
    days = pd.DatetimeIndex(np.sort(dates.unique()))
    y = (target > 0).astype(int)
    out = []
    for year in range(2019, 2027):
        test = (dates.dt.year == year) & target.notna()
        train = (dates < days[days.searchsorted(pd.Timestamp(year, 1, 1)) - PURGE]) & target.notna()
        part = pd.DataFrame({"date": dates[test], "y": y[test], "target": target[test]})
        part["major"] = int(y[train].mean() > 0.5)
        for name, fit in models().items():
            part[name] = fit(x[train], y[train], x[test])
        out.append(part)
    return pd.concat(out)


def shift_test(p: np.ndarray, y: np.ndarray, n: int = 1000) -> float:
    """예측을 시간축으로 돌려 짝을 어긋나게 했을 때의 AUC 95% 값. 겹치는 기간의 자기상관이 유지된다."""
    rng = np.random.default_rng(0)
    return float(np.quantile([roc_auc_score(y, np.roll(p, k)) for k in rng.integers(20, len(p) - 20, n)], 0.95))


def timing(signal: pd.Series, next_day: pd.Series) -> dict:
    """신호마다 5일씩 들고 가는 5개 묶음의 평균. signal 1 이면 지수, 0 이면 현금."""
    weight = signal.rolling(HORIZON, min_periods=1).mean()
    ret = weight * next_day - weight.diff().abs().fillna(weight.iloc[0]) * COST
    ret = ret.dropna()
    eq = (1 + ret).cumprod()
    return {"연수익률": eq.iloc[-1] ** (252 / len(ret)) - 1, "샤프": ret.mean() / ret.std() * 252**0.5,
            "최대낙폭": (eq / eq.cummax().clip(lower=1) - 1).min(), "보유비중": weight.mean()}


def report_market(pred: pd.DataFrame, next_day: pd.Series) -> None:
    for label, years in PERIODS.items():
        q = pred[pred["date"].dt.year.isin(years)].set_index("date")
        base = q["y"].mean()
        print(f"\n[시장] {label}: {len(q)}일, 실제로 오른 비율 {base:.1%} (= 늘 오른다고 찍은 정확도)")
        rows = {"그냥 보유": timing(pd.Series(1.0, index=q.index), next_day.reindex(q.index))}
        for m in ("logistic", "lgb"):
            up = q[m] > 0.5
            print(f"  {m:8} 정확도 {(up == q['y']).mean():.1%}, AUC {roc_auc_score(q['y'], q[m]):.3f} "
                  f"(무작위 95% {shift_test(q[m].to_numpy(), q['y'].to_numpy()):.3f}), 오른다고 한 날 {up.mean():.0%}, "
                  f"그때 맞은 비율 {q['y'][up].mean():.1%}, 내린다고 할 때 {1 - q['y'][~up].mean():.1%}")
            rows[m] = timing(up.astype(float), next_day.reindex(q.index))
        print(pd.DataFrame(rows).T.round(3).to_string())
        print("  연도별 정확도:", {m: ((q[m] > 0.5) == q["y"]).groupby(q.index.year).mean().round(2).to_dict() for m in ("logistic", "lgb")},
              "| 오른 비율:", q["y"].groupby(q.index.year).mean().round(2).to_dict())


def report_stocks(pred: pd.DataFrame) -> None:
    for label, years in PERIODS.items():
        q = pred[pred["date"].dt.year.isin(years)]
        base = (q["major"] == q["y"]).groupby(q["date"]).mean()
        print(f"\n[종목] {label}: {len(q):,}개, 실제로 오른 비율 {q['y'].mean():.1%}, 많은 쪽으로 찍은 정확도 {(q['major'] == q['y']).mean():.1%}")
        for m in ("logistic", "lgb"):
            hit = (q[m] > 0.5) == q["y"]
            gap = hit.groupby(q["date"]).mean() - base
            print(f"  {m:8} 정확도 {hit.mean():.1%}, 찍기와의 차이 {gap.mean() * 100:+.2f}%p (t={newey_west_t(gap, HORIZON):.1f}), "
                  f"AUC {roc_auc_score(q['y'], q[m]):.3f}, 오른다고 한 비율 {(q[m] > 0.5).mean():.0%}, "
                  f"연도별 차이 %p {(gap.groupby(gap.index.year).mean() * 100).round(1).to_dict()}")


def main() -> None:
    mk = load_market()
    cols = [c for c in mk.columns if c not in ("target", "next_day")]
    print(f"시장 입력값 {len(cols)}개, {mk.index[0].date()} ~ {mk.index[-1].date()}, 빈 값 {int(mk[cols].isna().sum().sum())}개")
    flat = mk.reset_index(names="date")
    market = walk_forward(flat[cols], flat["target"], flat["date"])
    report_market(market, mk["next_day"])

    df = pd.read_parquet(DATA / "results" / "final" / "dataset.parquet", columns=["date", "ticker", "target", *FEATURES])
    x = rank_by_day(df, FEATURES).join(df[["date"]]).merge(flat[["date", *cols]], on="date", how="left").drop(columns="date")
    stocks = walk_forward(x, df["target"], df["date"])
    report_stocks(stocks)
    out = DATA / "results" / "direction"
    out.mkdir(exist_ok=True)
    market.to_parquet(out / "market.parquet")
    stocks.to_parquet(out / "stocks.parquet")


if __name__ == "__main__":
    main()
