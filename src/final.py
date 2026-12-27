"""남겨 둔 2025년 이후 구간의 최종 확인. 한 번만 실행한다.

    python src/final.py --rehearsal   # 이미 본 2023~2024년으로 코드만 점검
    python src/final.py               # 최종 확인
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch

from backtest import cagr, load_panel, score_matrix, stats, tranches, yearly
from config import DATA, HOLDOUT_START, HORIZON, MARKET, dataset_path
from deep import SEEDS, Data, fit, predict, split
from evaluate import summarize
from features import FEATURES, build
from train import fit_lgb, rank_by_day

MODEL = "transformer"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args()
    out = DATA / "results" / ("rehearsal" if args.rehearsal else "final")
    if not args.rehearsal and (out / "summary.csv").exists():
        sys.exit("최종 확인은 이미 했습니다. 이 구간을 다시 시험하면 최종 확인의 의미가 없습니다.")
    out.mkdir(parents=True, exist_ok=True)

    if args.rehearsal:
        years, path, end = (2023, 2024), dataset_path(HORIZON), HOLDOUT_START
    else:
        years, path, end = (2025, 2026), out / "dataset.parquet", "2100-01-01"
        build(None, None, HORIZON).to_parquet(path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Data(HORIZON, device, path)
    df = pd.read_parquet(path)
    x, y = rank_by_day(df, FEATURES), rank_by_day(df, ["target"])["target"]
    purge = HORIZON + 2
    parts = []
    for year in years:
        train, valid, test = split(data, year, purge)
        preds = []
        for seed in SEEDS:
            model, score, epoch = fit(MODEL, data, data.y, train, valid, seed)
            preds.append(predict(model, data, test))
            print(f"  {year} 시드 {seed}: 학습 {len(train):,}행, 검증 IC {score:.4f} (에폭 {epoch})", flush=True)
        rows = test.cpu().numpy()
        part = data.df.iloc[rows].copy()
        part[MODEL] = torch.stack(preds).mean(0).cpu().numpy()
        # 참고용 LightGBM: 검증용으로 떼지 않고 경계까지 모두 학습에 쓴다.
        fit_rows = np.arange(int(valid.max()) + 1)
        part["lgb_all"] = fit_lgb(x.iloc[fit_rows], y.iloc[fit_rows], x.iloc[rows])
        parts.append(part)
    pred = pd.concat(parts, ignore_index=True)
    pred.to_parquet(out / "predictions.parquet")
    print(f"예측 {pred['date'].min().date()} ~ {pred['date'].max().date()}, {len(pred):,}행")
    summary, yearly_ic = summarize(pred, [MODEL, "lgb_all"], HORIZON)

    panel = load_panel(f"{years[0]}-01-01", end)
    s = {m: score_matrix(pred, panel, m) for m in (MODEL, "lgb_all")}
    runs = {
        "equal_weight": tranches(panel, None, "equal", every=20, free=True),
        "buffer (최종)": tranches(panel, s[MODEL], "buffer"),
        "buffer, 비용 0": tranches(panel, s[MODEL], "buffer", free=True),
        "buffer, lgb_all (참고)": tranches(panel, s["lgb_all"], "buffer"),
    }
    index = pd.read_parquet(MARKET / "KS200.parquet")["close"].reindex(panel.dates)
    index = pd.DataFrame({"equity": index / index.iloc[0], "sold": 0.0, "cost": 0.0})
    runs = {"KOSPI200": (index, [cagr(index["equity"])]), **runs}
    bench = runs["equal_weight"][0]["equity"]
    table = pd.DataFrame({k: {**stats(r, bench), "cagr_min": min(sp), "cagr_max": max(sp)}
                          for k, (r, sp) in runs.items()}).T
    by_year = pd.DataFrame({k: yearly(r["equity"]) for k, (r, _) in runs.items()}).T
    pd.DataFrame({k: r["equity"] for k, (r, _) in runs.items()}).to_parquet(out / "equity.parquet")
    table.to_csv(out / "backtest.csv", encoding="utf-8-sig")
    by_year.to_csv(out / "yearly.csv", encoding="utf-8-sig")
    summary.to_csv(out / "summary.csv")
    print(summary.round(4).to_string())
    print(yearly_ic.round(3).to_string())
    print(f"매매 {panel.dates[0].date()} ~ {panel.dates[-1].date()}")
    print(table.round(3).to_string())
    print((by_year * 100).round(1).to_string())


if __name__ == "__main__":
    main()
