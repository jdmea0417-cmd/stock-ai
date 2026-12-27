"""예측력이 어디서 나오는지, 비용을 내고도 남는지 점검한다. 모델 조정에는 쓰지 않는다."""
import numpy as np
import pandas as pd

from config import horizon_arg
from evaluate import daily_rank_ic, newey_west_t
from load import load_predictions

MODELS = ["base_low_vol", "ridge_price", "ridge_all", "lgb_price", "lgb_all", "ridge_fund", "lgb_fund",
          "lstm", "transformer"]


def main() -> None:
    horizon = horizon_arg()
    pred = load_predictions(horizon)
    models = [m for m in MODELS if m in pred]
    df = pred.sort_values(["ticker", "date"])
    # 하루 늦게 사는 경우: 다음 거래일 표본의 예측 대상을 쓴다.
    df["late"] = df.groupby("ticker")["target"].shift(-1)
    ic = {m: daily_rank_ic(df, m) for m in models}

    print("같은 날 IC 차이: 투자자별 매매 추가, 재무 추가, 딥러닝")
    for a, b in (("ridge_all", "ridge_price"), ("lgb_all", "lgb_price"),
                 ("ridge_fund", "ridge_all"), ("lgb_fund", "lgb_all"),
                 ("lstm", "lgb_all"), ("transformer", "lgb_all")):
        if a not in ic:
            continue
        d = ic[a] - ic[b]
        print(f"  {a} - {b}: {d.mean():+.4f}, t={newey_west_t(d, horizon):.1f}")

    late = df.dropna(subset=["late"]).drop(columns="target").rename(columns={"late": "target"})
    print("하루 늦게 살 때의 IC:", {m: round(daily_rank_ic(late, m).mean(), 4) for m in models})

    # 변동성 순위로 설명되는 부분을 날짜별로 빼고 남는 예측력
    r = df.groupby("date")[models].rank(pct=True) - 0.5
    v, d = r["base_low_vol"], df["date"]
    resid = df[["date", "target"]].copy()
    for m in models[1:]:
        slope = (r[m] * v).groupby(d).sum() / (v**2).groupby(d).sum()
        resid[m] = r[m] - v * d.map(slope)
    print("저변동성 효과를 뺀 IC:", {m: round(daily_rank_ic(resid, m).mean(), 4) for m in models[1:]})

    print(f"예측 순위 5분위별 {horizon}일 초과수익률 % (Q1 하위 ~ Q5 상위), 상위 분위의 t값")
    df["excess"] = df["target"] - df.groupby("date")["target"].transform("mean")
    for m in models:
        q = np.ceil(df.groupby("date")[m].rank(pct=True, method="first") * 5).astype(int)
        t = df.groupby([d, q])["excess"].mean().unstack()
        med = df.groupby(q)["excess"].median()
        print(f"  {m:13}", (t.mean() * 100).round(2).tolist(), f"t={newey_west_t(t[5], horizon):.1f}",
              "| 연도별 상위", (t[5].groupby(t.index.year).mean() * 100).round(2).tolist(),
              "| 중앙값", (med * 100).round(2).tolist())


if __name__ == "__main__":
    main()
