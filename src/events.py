"""공시가 나온 종목이 이후 시장(구성 종목 중간값)보다 더 오를지 예측한다. 설계는 README 6번 시험."""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import FEE, SLIPPAGE, tax_rate
from config import DATA, MARKET
from disclosures import MATERIAL, ROUTINE, load_events
from features import FEATURES, build
from load import load_flows, load_prices
from train import rank_by_day

PERIODS = {"2019~2024 (판정)": range(2019, 2025), "2025~2026 (참고)": range(2025, 2027)}
LGB = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.7,
           bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1)
ROUNDS = 200
SEEDS = (0, 1, 2)
RECENT = 20
EVENT_COLS = [*(f"ev_{k}" for k in MATERIAL), "corrected", "subsidiary", "n_events", *(f"recent_{k}" for k in ROUTINE)]
REACTION_COLS = ["react", "react_vol", "gap", "volume_jump"]


def event_table(events: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """종목·날짜마다 한 행: 그날의 주요 공시 종류와 최근 20거래일의 일상 공시 건수."""
    m = events[events["event"].isin(MATERIAL)]
    day = pd.crosstab([m["ticker"], m["date"]], m["event"]).reindex(columns=list(MATERIAL), fill_value=0)
    out = (day > 0).astype(int).add_prefix("ev_")
    out["n_events"] = day.sum(axis=1)
    flags = m.groupby(["ticker", "date"])[["corrected", "subsidiary"]].max().astype(int)
    out = out.join(flags).reset_index()
    pos = pd.Series(range(len(calendar)), index=calendar)
    at = out["date"].map(pos).to_numpy()
    for kind in ROUTINE:
        r = events[events["event"] == kind]
        when = {t: np.sort(g.map(pos).to_numpy()) for t, g in r.groupby("ticker")["date"]}
        out[f"recent_{kind}"] = [
            np.searchsorted(w, a, "right") - np.searchsorted(w, a - RECENT, "right") if (w := when.get(t)) is not None else 0
            for t, a in zip(out["ticker"], at)]
    return out


def reactions(tickers) -> pd.DataFrame:
    """공시일의 주가 반응. 그날 마감까지의 값만 쓴다."""
    parts = []
    for t in tickers:
        p, f = load_prices(t), load_flows(t)
        ret = p["close"].pct_change()
        value = f["trading_value"].reindex(p.index).fillna(0)
        parts.append(pd.DataFrame({
            "ticker": t, "ret": ret, "vol": ret.rolling(60, min_periods=20).std().shift(),
            "gap": (p["open"].where(p["open"] > 0) / p["close"].shift() - 1),
            "volume_jump": np.log1p(value) - np.log1p(value.rolling(20, min_periods=5).mean().shift())}))
    r = pd.concat(parts).rename_axis("date").reset_index()
    return r


def load_samples(horizon: int) -> pd.DataFrame:
    calendar = pd.read_parquet(MARKET / "KS200.parquet").index
    df = build(None, None, horizon)
    df[FEATURES] = rank_by_day(df, FEATURES)
    by_day = df.groupby("date")["target"]
    df["excess"] = df["target"] - by_day.transform("mean")
    df["y"] = (df["target"] > by_day.transform("median")).astype(int)
    r = df[["date", "ticker"]].merge(reactions(df["ticker"].unique()), on=["date", "ticker"], how="left")
    mid = r.groupby("date")["ret"].transform("median")
    df["react"] = (r["ret"] - mid).to_numpy()
    df["react_vol"] = df["react"] / r["vol"].clip(lower=0.002).to_numpy()
    df["gap"], df["volume_jump"] = r["gap"].to_numpy(), r["volume_jump"].to_numpy()
    df = df.replace([np.inf, -np.inf], np.nan)
    ev = event_table(load_events(calendar), calendar)
    return df.merge(ev, on=["date", "ticker"], how="inner", validate="1:1").sort_values(["date", "ticker"], ignore_index=True)


def fit_lgb(x, y, xt):
    return np.mean([lgb.train({**LGB, "seed": s}, lgb.Dataset(x, y), ROUNDS).predict(xt) for s in SEEDS], axis=0)


def fit_logistic(x, y, xt):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    return model.fit(x.fillna(0), y).predict_proba(xt.fillna(0))[:, 1]


def walk_forward(df: pd.DataFrame, horizon: int, label: str = "y") -> pd.DataFrame:
    calendar = pd.read_parquet(MARKET / "KS200.parquet").index
    base = FEATURES + REACTION_COLS
    out = []
    for year in range(2019, 2027):
        cut = calendar[calendar.searchsorted(pd.Timestamp(year, 1, 1)) - (horizon + 2)]
        tr, te = df["date"] < cut, df["date"].dt.year == year
        part = df.loc[te, ["date", "ticker", "y", "excess", *(f"ev_{k}" for k in MATERIAL), "react"]].copy()
        part["major"] = int(df.loc[tr, label].mean() > 0.5)
        y = df.loc[tr, label]
        part["lgb"] = fit_lgb(df.loc[tr, base + EVENT_COLS], y, df.loc[te, base + EVENT_COLS])
        part["lgb_no_event"] = fit_lgb(df.loc[tr, base], y, df.loc[te, base])
        part["logistic"] = fit_logistic(df.loc[tr, base + EVENT_COLS], y, df.loc[te, base + EVENT_COLS])
        out.append(part)
    return pd.concat(out, ignore_index=True)


def month_t(x: pd.Series, dates: pd.Series) -> float:
    """평균의 t값. 같은 달의 사건은 서로 닮았으므로 월별로 묶어 오차를 계산한다."""
    e = (x - x.mean()).groupby(dates.dt.to_period("M")).sum()
    return float(x.mean() * len(x) / np.sqrt((e**2).sum() * len(e) / (len(e) - 1)))


def auc_gap(q: pd.DataFrame, a: str, b: str, n: int = 1000) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    groups = [g.to_numpy() for g in q.reset_index(drop=True).groupby(q["date"].dt.to_period("M").to_numpy()).groups.values()]
    y, pa, pb = q["y"].to_numpy(), q[a].to_numpy(), q[b].to_numpy()
    gaps = []
    for _ in range(n):
        i = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        gaps.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return roc_auc_score(y, pa) - roc_auc_score(y, pb), *np.quantile(gaps, [0.025, 0.975])


def report(pred: pd.DataFrame, brief: bool = False) -> None:
    for label, years in PERIODS.items():
        q = pred[pred["date"].dt.year.isin(years)].reset_index(drop=True)
        base = (q["major"] == q["y"]).astype(float)
        print(f"\n{label}: 사건 {len(q):,}건, 중간값보다 더 오른 비율 {q['y'].mean():.1%}, 많은 쪽으로 찍기 {base.mean():.1%}")
        for m in ("lgb", "lgb_no_event", "logistic"):
            gap = ((q[m] > 0.5) == q["y"]).astype(float) - base
            bar = pred[m].shift().rolling(500, min_periods=100).quantile(0.8)[pred["date"].dt.year.isin(years)].to_numpy()
            pick = q[q[m].to_numpy() > bar]
            cost = 2 * (FEE + SLIPPAGE) + tax_rate(pd.DatetimeIndex(pick["date"]))
            net = pick["excess"] - cost
            print(f"  {m:13} 정확도 {(base + gap).mean():.1%} (찍기와의 차이 {gap.mean() * 100:+.2f}%p, t={month_t(gap, q['date']):.1f}), "
                  f"AUC {roc_auc_score(q['y'], q[m]):.3f} | 상위 {len(pick):,}건: 비용 전 {pick['excess'].mean():+.2%}, "
                  f"비용 후 {net.mean():+.2%} (t={month_t(net, pick['date']):.1f})")
        if brief:
            continue
        g = auc_gap(q, "lgb", "lgb_no_event")
        print(f"  공시 정보의 효과 (AUC 차이): {g[0]:+.4f}, 95% 구간 {g[1]:+.4f} ~ {g[2]:+.4f}")
        print("  연도별 정확도", ((q["lgb"] > 0.5) == q["y"]).groupby(q["date"].dt.year).mean().round(3).to_dict())


def by_kind(pred: pd.DataFrame) -> None:
    """탐색용: 공시 종류별 이후 초과수익. 종류가 많아 우연히 커 보이는 것이 섞인다."""
    q, rows = pred[pred["date"].dt.year < 2025], {}
    for k in MATERIAL:
        g = q[q[f"ev_{k}"] == 1]
        up, down = g[g["react"] > 0], g[g["react"] <= 0]
        rows[k] = {"건수": len(g), "초과수익%": g["excess"].mean() * 100, "t": month_t(g["excess"], g["date"]),
                   "당일 오른 뒤%": up["excess"].mean() * 100, "당일 내린 뒤%": down["excess"].mean() * 100}
    print("\n공시 종류별 이후 초과수익 (2019~2024, 비용 전, 탐색용)")
    print(pd.DataFrame(rows).T.round(2).sort_values("t").to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--control", action="store_true", help="정답을 섞은 경우와 힌트를 넣은 경우로 코드를 점검한다")
    args = parser.parse_args()
    df = load_samples(args.horizon)
    if args.control:
        rng = np.random.default_rng(0)
        df["shuffled"] = rng.permutation(df["y"])
        print("== 뒤섞은 정답으로 학습"), report(walk_forward(df, args.horizon, "shuffled"), brief=True)
        df["react"] = df["y"] * 0.7 + rng.normal(size=len(df))
        print("\n== 힌트를 넣고 학습"), report(walk_forward(df, args.horizon), brief=True)
        return
    print(f"{args.horizon}일, 표본 {len(df):,}건, {df['date'].min().date()} ~ {df['date'].max().date()}")
    pred = walk_forward(df, args.horizon)
    out = DATA / "results" / "events"
    out.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out / f"predictions_h{args.horizon}.parquet")
    report(pred)
    if args.horizon == 20:
        by_kind(pred)


if __name__ == "__main__":
    main()
