"""목표주가와 실적 숫자를 더하면 순위를 더 잘 맞히는지 시험한다. 설계와 합격 기준은 README 8번 시험.

    python src/trial_analyst.py --build                   # 입력값 만들기
    python src/trial_analyst.py --train 2019 2020 ...     # 연도별 학습 (따로 나눠 돌려도 된다)
    python src/trial_analyst.py                           # 비교
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from analyst import ANALYST_FEATURES, load_earnings, load_opinions, make_earnings, make_opinions
from backtest import load_panel, score_matrix, stats, tranches, yearly
from config import DATA, HORIZON, MARKET, TEST_YEARS, dataset_path
from deep import SEEDS, Data, fit, predict, split
from evaluate import daily_rank_ic, newey_west_t, summarize
from features import FEATURES
from load import load_flows, load_predictions, load_prices
from train import fit_lgb, rank_by_day

OUT = DATA / "results" / "analyst"
ALL = FEATURES + ANALYST_FEATURES
SETS = {"main": (dataset_path(HORIZON), OUT / "dataset.parquet"),              # 2019~2024 판정
        "late": (DATA / "results" / "final" / "dataset.parquet", OUT / "dataset_late.parquet")}  # 2025~2026 참고


def one(job) -> pd.DataFrame:
    ticker, er, market = job
    close = load_prices(ticker)["close"].astype(float)
    x = make_opinions(load_opinions(ticker), close)
    x = x.join(make_earnings(er, close, load_flows(ticker)["market_cap"], market))
    return x.rename_axis("date").reset_index().assign(ticker=ticker)


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    er, market = load_earnings(), pd.read_parquet(MARKET / "KS200.parquet")["close"]
    tickers = sorted(pd.read_parquet(SETS["late"][0], columns=["ticker"])["ticker"].unique())
    with ProcessPoolExecutor(6) as pool:
        x = pd.concat(pool.map(one, [(t, er[er["ticker"] == t], market) for t in tickers], chunksize=8), ignore_index=True)
    for source, path in SETS.values():
        df = pd.read_parquet(source).merge(x, on=["date", "ticker"], how="left", validate="1:1")
        df.to_parquet(path)
        have = df[ANALYST_FEATURES].notna().groupby(df["date"].dt.year).mean().round(2)
        print(f"{path.name}: {len(df):,}행\n{have.to_string()}")


def train(years) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, group in (("main", [y for y in years if y < 2025]), ("late", [y for y in years if y >= 2025])):
        if not group:
            continue
        path = SETS[name][1]
        data = Data(HORIZON, device, path, ALL)
        df = pd.read_parquet(path)
        x, y = rank_by_day(df, ALL), rank_by_day(df, ["target"])["target"]
        for year in group:
            t0, purge = time.time(), HORIZON + 2
            fit_rows, valid, test = split(data, year, purge)
            preds = [predict(fit("transformer", data, data.y, fit_rows, valid, s)[0], data, test) for s in SEEDS]
            rows, upto = test.cpu().numpy(), np.arange(int(valid.max()) + 1)
            out = data.df.iloc[rows].copy()
            out["transformer_new"] = torch.stack(preds).mean(0).cpu().numpy()
            for col, cols in (("lgb_new", ALL), ("lgb_same", FEATURES)):
                out[col] = fit_lgb(x.iloc[upto][cols], y.iloc[upto], x.iloc[rows][cols])
            out.to_parquet(OUT / f"{year}.parquet")
            print(f"  {year}: 학습 {len(fit_rows):,}행, {time.time() - t0:.0f}초", flush=True)


def compare(label: str, years, base: pd.DataFrame, end: str) -> None:
    pred = pd.concat([pd.read_parquet(OUT / f"{y}.parquet") for y in years], ignore_index=True)
    pred = pred.merge(base[["date", "ticker", "transformer"]], on=["date", "ticker"], how="left", validate="1:1")
    assert pred["transformer"].notna().all()
    print(f"\n== {label}: {pred['date'].min().date()} ~ {pred['date'].max().date()}, {len(pred):,}행")
    table, by_year = summarize(pred, ["transformer", "transformer_new", "lgb_same", "lgb_new"], HORIZON)
    print(table.round(4).to_string())
    print(by_year.round(3).to_string())
    empty = {t for t in pred["ticker"].unique() if load_opinions(t)["target"].gt(0).sum() == 0}
    for name, part in (("전체", pred), (f"목표주가가 있는 종목만 (뺀 종목 {len(empty)}개)", pred[~pred["ticker"].isin(empty)])):
        for new, old in (("transformer_new", "transformer"), ("lgb_new", "lgb_same")):
            gap = daily_rank_ic(part, new) - daily_rank_ic(part, old)
            wins = (gap.groupby(gap.index.year).mean() > 0).sum()
            print(f"IC 차이 {new}, {name}: {gap.mean():+.4f} (t={newey_west_t(gap, HORIZON):.2f}), 나은 해 {wins}/{len(years)}")
    panel = load_panel(f"{years[0]}-01-01", end)
    bench, _ = tranches(panel, None, "equal", every=20, free=True)
    index = pd.read_parquet(MARKET / "KS200.parquet")["close"].reindex(panel.dates)
    runs = {"KOSPI200": (pd.DataFrame({"equity": index / index.iloc[0], "sold": 0.0, "cost": 0.0}), [np.nan])}
    runs |= {c: tranches(panel, score_matrix(pred, panel, c), "buffer") for c in ("transformer", "transformer_new", "lgb_same", "lgb_new")}
    print(pd.DataFrame({k: {**stats(r, bench["equity"]), "min": min(s), "max": max(s)} for k, (r, s) in runs.items()}).T.round(3).to_string())
    print((pd.DataFrame({k: yearly(r["equity"]) for k, (r, _) in runs.items()}).T * 100).round(1).to_string())
    gap = (runs["transformer_new"][0]["equity"].pct_change() - runs["transformer"][0]["equity"].pct_change()).dropna()
    print(f"수익 차이: 연 {gap.mean() * 252:+.2%} (t={newey_west_t(gap, HORIZON):.2f})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--train", type=int, nargs="+", metavar="YEAR")
    args = parser.parse_args()
    if args.build:
        return build()
    if args.train:
        return train(args.train)
    compare("판정", list(TEST_YEARS), load_predictions(HORIZON), "2025-01-01")
    final = pd.read_parquet(DATA / "results" / "final" / "predictions.parquet")
    compare("참고", [2025, 2026], final, "2100-01-01")


if __name__ == "__main__":
    main()
