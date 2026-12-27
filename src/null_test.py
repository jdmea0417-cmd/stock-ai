"""정답을 여러 번 뒤섞어, 아무 정보가 없을 때 평균 IC 가 어떻게 흩어지는지 본다.

뒤섞은 모델 하나의 IC 는 우연히 저변동성 같은 특성에 기울면 0 에서 벗어날 수 있다.
그래서 하나의 값이 아니라 분포의 중심이 0 인지, 실제 모델이 분포 밖에 있는지를 본다.

    python src/null_test.py --horizon 20            # 선형 모델 200번
    python src/null_test.py --horizon 20 --lgb 12   # LightGBM 12번 (시드 1개)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import TEST_YEARS, dataset_path, results_dir
from features import FEATURES
from train import LGB_PARAMS, LGB_ROUNDS, rank_by_day


class Setup:
    def __init__(self, horizon: int):
        df = pd.read_parquet(dataset_path(horizon), columns=["date", "ticker", "target", *FEATURES])
        self.x = rank_by_day(df, FEATURES).to_numpy()
        self.y = rank_by_day(df, ["target"])["target"].to_numpy()
        self.day = pd.factorize(df["date"])[0]  # 날짜순으로 정렬되어 있다
        days = pd.DatetimeIndex(df["date"].unique())
        year = df["date"].dt.year.to_numpy()
        self.folds = []
        for y in TEST_YEARS:
            cut = days.searchsorted(pd.Timestamp(y, 1, 1)) - (horizon + 2)
            self.folds.append((int((self.day < cut).sum()), np.flatnonzero(year == y)))
        self.test = np.concatenate([t for _, t in self.folds])

    def shuffled(self, seed: int) -> np.ndarray:
        key = np.random.default_rng(seed).random(len(self.y))
        return self.y[np.lexsort((key, self.day))]

    def mean_ic(self, pred: np.ndarray) -> float:
        d = pd.Series(self.day[self.test])
        a = pd.Series(pred).groupby(d).rank()
        b = pd.Series(self.y[self.test]).groupby(d).rank()
        a, b = a - a.groupby(d).transform("mean"), b - b.groupby(d).transform("mean")
        ic = (a * b).groupby(d).sum() / np.sqrt((a**2).groupby(d).sum() * (b**2).groupby(d).sum())
        return float(ic.mean())


def ridge_null(s: Setup, n: int) -> tuple[float, list]:
    def center(v):
        return v - v.mean(axis=0)
    solvers = []
    for n_train, test in s.folds:
        x = center(s.x[:n_train])
        inv = np.linalg.inv(x.T @ x + 1000.0 * np.eye(x.shape[1]))
        solvers.append((n_train, x, inv, s.x[test]))

    def run(y):
        return s.mean_ic(np.concatenate([xt @ (inv @ (x.T @ center(y[:k]))) for k, x, inv, xt in solvers]))
    return run(s.y), [run(s.shuffled(i)) for i in range(n)]


def lgb_null(args) -> float:
    horizon, seed = args
    s = Setup(horizon)
    y = s.shuffled(seed)
    params = {**LGB_PARAMS, "seed": seed, "num_threads": 2}
    return s.mean_ic(np.concatenate([
        lgb.train(params, lgb.Dataset(s.x[:k], y[:k]), LGB_ROUNDS).predict(s.x[t], num_threads=2)
        for k, t in s.folds]))


def report(name: str, real: float, null: list) -> None:
    null = np.array(null)
    se = null.std(ddof=1) / np.sqrt(len(null))
    print(f"{name}: 실제 {real:.4f} | 뒤섞음 {len(null)}번: 평균 {null.mean():+.4f} (±{se:.4f}), "
          f"표준편차 {null.std(ddof=1):.4f}, 범위 {null.min():+.4f}~{null.max():+.4f}, "
          f"실제 이상 {int((null >= real).sum())}번")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--ridge", type=int, default=200)
    parser.add_argument("--lgb", type=int, default=0)
    args = parser.parse_args()
    if args.lgb:
        with ProcessPoolExecutor(max_workers=6) as pool:
            null = list(pool.map(lgb_null, [(args.horizon, 100 + i) for i in range(args.lgb)]))
        real = pd.read_csv(results_dir(args.horizon) / "summary.csv", index_col=0).loc["lgb_all", "ic"]
        report(f"LightGBM {args.horizon}일", real, null)
    else:
        real, null = ridge_null(Setup(args.horizon), args.ridge)
        report(f"선형 {args.horizon}일", real, null)


if __name__ == "__main__":
    main()
