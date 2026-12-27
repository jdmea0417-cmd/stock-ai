"""연도별 전진 검증으로 모델을 비교한다. 설정값은 결과를 보기 전에 고정했다."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from config import TEST_YEARS, dataset_path, horizon_arg, results_dir
from evaluate import summarize
from features import FEATURES, FUND_FEATURES, PRICE_FEATURES

LGB_PARAMS = dict(
    objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=2000,
    feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1,
)
LGB_ROUNDS = 300
SEEDS = (0, 1, 2)

# 학습 없이 값 하나로 순위를 매기는 기준선: (컬럼, 부호)
BASELINES = {
    "base_reversal": ("ret_5", -1), "base_momentum": ("mom_120_20", 1),
    "base_low_vol": ("vol_20", -1), "base_foreign": ("foreign_20", 1),
}


def rank_by_day(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """날짜 안에서 순위를 매겨 -0.5~0.5 로 바꾼다. 빈 값은 가운데(0)."""
    return (df.groupby("date")[cols].rank(pct=True) - 0.5).fillna(0.0)


def shuffle_by_day(y: pd.Series, dates: pd.Series) -> pd.Series:
    """날짜 안에서 정답을 뒤섞은 대조군. IC 가 0 근처가 아니면 평가 방식에 문제가 있다.

    날마다 다르게 섞어야 한다. 같은 순서로 섞으면 종목끼리 짝이 고정되어 무작위가 아니다.
    """
    rng = np.random.default_rng(0)
    return y.groupby(dates).transform(lambda s: rng.permutation(s.to_numpy()))


def fit_ridge(x, y, x_test):
    return Ridge(alpha=1000.0).fit(x, y).predict(x_test)


def fit_lgb(x, y, x_test):
    preds = [lgb.train({**LGB_PARAMS, "seed": s}, lgb.Dataset(x, y), LGB_ROUNDS).predict(x_test)
             for s in SEEDS]
    return np.mean(preds, axis=0)


def main() -> None:
    horizon = horizon_arg()
    purge = horizon + 2  # 학습 표본의 보유 기간이 시험 구간과 겹치지 않도록 버리는 거래일
    df = pd.read_parquet(dataset_path(horizon))
    x = rank_by_day(df, FEATURES + FUND_FEATURES)
    y = rank_by_day(df, ["target"])["target"]
    shuffled = shuffle_by_day(y, df["date"])
    models = {
        "ridge_price": (fit_ridge, PRICE_FEATURES, y), "ridge_all": (fit_ridge, FEATURES, y),
        "lgb_price": (fit_lgb, PRICE_FEATURES, y), "lgb_all": (fit_lgb, FEATURES, y),
        "ridge_fund": (fit_ridge, FEATURES + FUND_FEATURES, y),
        "lgb_fund": (fit_lgb, FEATURES + FUND_FEATURES, y),
        "control_shuffled": (fit_lgb, FEATURES, shuffled),
    }
    days = pd.DatetimeIndex(np.sort(df["date"].unique()))
    parts = []
    for year in TEST_YEARS:
        test = df["date"].dt.year == year
        first = days.searchsorted(pd.Timestamp(year, 1, 1))
        train = df["date"] < days[first - purge]
        out = df.loc[test, ["date", "ticker", "target"]].copy()
        for name, (col, sign) in BASELINES.items():
            out[name] = sign * x.loc[test, col]
        for name, (fit, cols, target) in models.items():
            out[name] = fit(x.loc[train, cols], target[train], x.loc[test, cols])
        parts.append(out)
        print(f"{year}: 학습 {int(train.sum()):,}행 (~{df.loc[train, 'date'].max().date()}), 시험 {int(test.sum()):,}행")
    pred = pd.concat(parts, ignore_index=True)

    results = results_dir(horizon)
    pred.to_parquet(results / "predictions.parquet")
    summary, yearly = summarize(pred, list(BASELINES) + list(models), horizon)
    summary.to_csv(results / "summary.csv")
    yearly.to_csv(results / "yearly_ic.csv")
    print(summary.round(4).to_string())
    print(yearly.round(3).to_string())


if __name__ == "__main__":
    main()
