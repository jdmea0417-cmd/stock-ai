"""비용을 포함한 모의 매매. 규칙과 비용은 결과를 보기 전에 README 에 고정했다."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import HOLDOUT_START, HORIZON, MARKET, TEST_YEARS, results_dir
from evaluate import newey_west_t
from features import membership
from load import is_traded, load_predictions, load_prices

N_HOLD = 40
KEEP_FRACTION = 0.5
FEE = 0.00015
SLIPPAGE = 0.001
# KOSPI 매도 세율 (증권거래세 + 농어촌특별세)
SELL_TAX = [("2016-01-01", 0.0030), ("2019-06-03", 0.0025), ("2021-01-01", 0.0023),
            ("2023-01-01", 0.0020), ("2024-01-01", 0.0018), ("2025-01-01", 0.0015),
            ("2026-01-01", 0.0020)]


@dataclass
class Panel:
    """날짜 x 종목 행렬."""
    dates: pd.DatetimeIndex
    tickers: list
    open: np.ndarray      # 거래가 없으면 직전 종가
    close: np.ndarray     # 직전 종가로 채움
    tradable: np.ndarray  # 시가에 매매할 수 있음
    gone: np.ndarray      # 상장폐지됨
    member: np.ndarray


def load_panel(start: str, end: str) -> Panel:
    calendar = pd.read_parquet(MARKET / "KS200.parquet").index
    dates = calendar[(calendar >= start) & (calendar < end)]
    member = membership(calendar).loc[dates]
    member = member.loc[:, member.any()]
    cols = {k: [] for k in ("open", "close", "tradable", "gone")}
    for t in member.columns:
        p = load_prices(t)
        ok = is_traded(p)
        prev = p["close"].shift()
        jump = p["open"] / prev - 1
        last = p.index[-1]
        can = (ok & jump.abs().lt(0.295)).reindex(dates, fill_value=False)
        p = p.assign(open=np.where(ok, p["open"], prev)).reindex(dates)
        close = p["close"].ffill()
        cols["close"].append(close)
        cols["open"].append(p["open"].fillna(close))
        cols["tradable"].append(can)
        cols["gone"].append(pd.Series(dates > last, index=dates))
    arr = {k: np.column_stack(v) for k, v in cols.items()}
    return Panel(dates, list(member.columns), member=member.to_numpy(), **arr)


def tax_rate(dates: pd.DatetimeIndex) -> np.ndarray:
    starts = pd.DatetimeIndex([d for d, _ in SELL_TAX])
    return np.array([r for _, r in SELL_TAX])[starts.searchsorted(dates, side="right") - 1]


def simulate(panel: Panel, score: np.ndarray | None, rule: str, offset: int, every: int = HORIZON,
             slippage: float = SLIPPAGE, free: bool = False) -> pd.DataFrame:
    """매일의 평가액, 매매 대금, 비용. rule: naive | buffer | equal(구성 종목 전체)."""
    n_days, n = panel.close.shape
    tax = np.zeros(n_days) if free else tax_rate(panel.dates)
    fee, slip = (0.0, 0.0) if free else (FEE, slippage)
    shares, cash = np.zeros(n), 1.0
    equity, traded, costs = np.ones(n_days), np.zeros(n_days), np.zeros(n_days)
    for i in range(1, n_days):
        px, can = panel.open[i], panel.tradable[i]
        sell = np.zeros(n)
        buy_value = np.zeros(n)
        gone = panel.gone[i] & (shares > 0)
        sell[gone] = shares[gone]  # 상장폐지되면 마지막 종가로 정리한 것으로 본다
        # 점수가 하나도 없는 날(예측 구간이 끝난 뒤)에는 매매하지 않는다.
        has_signal = score is None or not np.isnan(score[i - 1]).all()
        if has_signal and (i - 1 - offset) >= 0 and (i - 1 - offset) % every == 0:
            sig = i - 1  # 전날 마감까지의 정보
            value = cash + np.nansum(shares * px)
            member = panel.member[sig]
            if rule == "equal":
                want = member & ~np.isnan(px)
            else:
                s = np.where(member, score[sig], np.nan)
                known = ~np.isnan(s)
                order = np.argsort(np.where(known, -s, np.inf), kind="stable")
                rank = np.empty(n)
                rank[order] = np.arange(1, n + 1)
                if rule == "naive":
                    want = known & (rank <= N_HOLD)
                else:
                    held = shares > 0
                    # 점수가 없는 날(거래정지 등)에는 지수에 남아 있는 한 그대로 둔다.
                    want = held & member & (~known | (rank <= KEEP_FRACTION * known.sum()))
                    # 팔고 싶어도 거래가 안 되는 종목은 자리를 계속 차지한다.
                    stuck = held & ~want & ~can & ~gone
                    room = N_HOLD - want.sum() - stuck.sum()
                    fresh = [k for k in order[: known.sum()] if can[k] and not held[k]][: max(room, 0)]
                    want[fresh] = True
            if rule == "buffer":
                out = (shares > 0) & ~want & can
                sell[out] = shares[out]
                new = want & (shares == 0)
                proceeds = np.nansum(sell * px) * (1 - fee - slip - tax[i])
                if new.any():
                    buy_value[new] = min((cash + proceeds) / new.sum(), value / N_HOLD * 1.5)
            else:
                goal = np.where(want, value / max(want.sum(), 1), 0.0)
                diff = np.where(can, goal - np.nan_to_num(shares * px), 0.0)
                sell = np.where(diff < 0, -diff / px, sell)
                buy_value = np.where(diff > 0, diff, 0.0)
                proceeds = np.nansum(sell * px) * (1 - fee - slip - tax[i])
                total = buy_value.sum() * (1 + fee + slip)
                if total > cash + proceeds:
                    buy_value *= max(cash + proceeds, 0) / total
        sold = np.nansum(sell * px)
        spend = buy_value.sum()
        if rule == "buffer" and spend > 0:  # 수수료까지 가진 현금 안에서
            limit = (cash + sold * (1 - fee - slip - tax[i])) / (1 + fee + slip)
            if spend > limit:
                buy_value *= limit / spend
                spend = limit
        cost = sold * (fee + slip + tax[i]) + spend * (fee + slip)
        shares = shares - sell
        shares[np.abs(shares) < 1e-15] = 0.0
        idx = buy_value > 0
        shares[idx] += buy_value[idx] / px[idx]
        cash += sold - spend - cost
        equity[i] = cash + np.nansum(shares * panel.close[i])
        traded[i], costs[i] = sold / equity[i - 1], cost / equity[i - 1]
    return pd.DataFrame({"equity": equity, "sold": traded, "cost": costs}, index=panel.dates)


def tranches(panel, score, rule, offsets=range(5), **kw) -> tuple[pd.DataFrame, list]:
    """시작일을 달리한 5개를 돌려 자금을 5등분한 것처럼 합친다."""
    runs = [simulate(panel, score, rule, offset=o, **kw) for o in offsets]
    mean = sum(runs) / len(runs)
    return mean, [cagr(r["equity"]) for r in runs]


def cagr(equity: pd.Series) -> float:
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / ((equity.index[-1] - equity.index[0]).days / 365.25)) - 1


def yearly(equity: pd.Series) -> pd.Series:
    last = equity.groupby(equity.index.year).last()
    return last / last.shift(fill_value=equity.iloc[0]) - 1


def stats(run: pd.DataFrame, bench: pd.Series) -> dict:
    eq = run["equity"]
    ret = eq.pct_change().dropna()
    active = ret - bench.pct_change().dropna()
    years = len(ret) / 252
    return {"cagr": cagr(eq), "vol": ret.std() * 252**0.5, "sharpe": ret.mean() / ret.std() * 252**0.5,
            "mdd": (eq / eq.cummax() - 1).min(),
            "ir_vs_equal": active.mean() / active.std() * 252**0.5 if active.std() > 1e-12 else np.nan,
            "active_t": newey_west_t(active, 5) if active.std() > 1e-12 else np.nan,
            "sold_per_year": run["sold"].sum() / years, "cost_per_year": run["cost"].sum() / years}


def score_matrix(pred: pd.DataFrame, panel: Panel, column: str) -> np.ndarray:
    return pred.pivot(index="date", columns="ticker", values=column).reindex(
        index=panel.dates, columns=panel.tickers).to_numpy()


def _job(args):
    name, panel, score, rule, kw = args
    return name, *tranches(panel, score, rule, **kw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--signal", default="lgb_all", help="predictions.parquet 의 점수 이름")
    args = parser.parse_args()
    horizon, signal = args.horizon, args.signal
    out = results_dir(horizon)
    pred = load_predictions(horizon)
    panel = load_panel(f"{TEST_YEARS[0]}-01-01", HOLDOUT_START)
    others = [m for m in ("lgb_price", "lgb_all", "lgb_fund", "ridge_all", "ridge_fund", "lstm",
                          "transformer", "control_shuffled")
              if m in pred and m != signal]
    s = {m: score_matrix(pred, panel, m) for m in (signal, *others)}
    main_score = s[signal]
    smooth = pd.DataFrame(main_score).rolling(5, min_periods=1).mean().where(~np.isnan(main_score)).to_numpy()

    jobs = [
        ("naive", panel, main_score, "naive", {}),
        ("buffer", panel, main_score, "buffer", {}),
        ("buffer_smooth", panel, smooth, "buffer", {}),
        # 아래는 참고용
        ("naive, 비용 0", panel, main_score, "naive", dict(free=True)),
        ("buffer, 비용 0", panel, main_score, "buffer", dict(free=True)),
        ("buffer, 슬리피지 0.05%", panel, main_score, "buffer", dict(slippage=0.0005)),
        ("buffer, 슬리피지 0.20%", panel, main_score, "buffer", dict(slippage=0.002)),
    ]
    jobs += [(f"buffer, {m}", panel, s[m], "buffer", {}) for m in others]
    timing = dict(every=horizon, offsets=range(0, horizon, horizon // 5))
    jobs = [(name, p, sc, rule, {**timing, **kw}) for name, p, sc, rule, kw in jobs]
    # 비교 대상은 예측 기간과 상관없이 늘 같게 둔다.
    jobs.insert(0, ("equal_weight", panel, None, "equal", dict(every=20, free=True)))
    with ProcessPoolExecutor(max_workers=6) as pool:
        runs = {name: (run, spread) for name, run, spread in pool.map(_job, jobs)}

    index = pd.read_parquet(MARKET / "KS200.parquet")["close"].reindex(panel.dates)
    index = pd.DataFrame({"equity": index / index.iloc[0], "sold": 0.0, "cost": 0.0})
    runs = {"KOSPI200": (index, [cagr(index["equity"])]), **runs}
    bench = runs["equal_weight"][0]["equity"]
    table = pd.DataFrame({k: {**stats(r, bench), "cagr_min": min(sp), "cagr_max": max(sp)}
                          for k, (r, sp) in runs.items()}).T
    by_year = pd.DataFrame({k: yearly(r["equity"]) for k, (r, _) in runs.items()}).T
    table.to_csv(out / f"backtest_summary_{signal}.csv", encoding="utf-8-sig")
    by_year.to_csv(out / f"backtest_yearly_{signal}.csv", encoding="utf-8-sig")
    pd.DataFrame({k: r["equity"] for k, (r, _) in runs.items()}).to_parquet(out / f"backtest_equity_{signal}.parquet")
    print(f"{panel.dates[0].date()} ~ {panel.dates[-1].date()}")
    print(table.round(3).to_string())
    print((by_year * 100).round(1).to_string())


if __name__ == "__main__":
    main()
