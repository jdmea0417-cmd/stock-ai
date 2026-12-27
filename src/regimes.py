"""최종 확인 구간을 시장 국면별로 나눠 본다. 이미 나온 예측을 분석만 하며 모델은 바꾸지 않는다."""
import numpy as np
import pandas as pd

from backtest import load_panel, simulate, score_matrix, tranches
from config import DATA, MARKET
from evaluate import daily_rank_ic, newey_west_t
from load import load_predictions

FINAL = DATA / "results" / "final"
M = "transformer"


def main() -> None:
    new = pd.read_parquet(FINAL / "predictions.parquet")
    old = load_predictions(5)[["date", "ticker", "target", M]]
    ks = pd.read_parquet(MARKET / "KS200.parquet")
    ic_new, ic_old = daily_rank_ic(new, M), daily_rank_ic(old, M)

    peak, trough = ks["close"]["2025":].idxmax(), None
    trough = ks["close"][peak:].idxmin()
    phases = {"상승장": ("2025-01-02", peak), "급락장": (peak, trough), "그 뒤": (trough, "2026-12-21")}
    eq = pd.read_parquet(FINAL / "equity.parquet")[["KOSPI200", "equal_weight", "buffer (최종)"]]
    for name, (a, b) in phases.items():
        r = eq[a:b].iloc[-1] / eq[a:b].iloc[0] - 1
        x = ic_new[a:b]
        print(f"{name} {pd.Timestamp(a).date()}~{pd.Timestamp(b).date()}: 수익률 {(r * 100).round(1).to_dict()}, IC {x.mean():.3f}, IC 양수인 날 {(x > 0).mean():.0%}")

    fwd = ks["open"].shift(-6) / ks["open"].shift(-1) - 1  # 예측이 겨냥한 5일의 지수 등락
    vol = ks["close"].pct_change().rolling(20).std()
    for label, ic in (("2019~24", ic_old), ("2025~26", ic_new)):
        f, v = fwd.reindex(ic.index), vol.reindex(ic.index)
        by = {"지수 상승": ic[f > 0], "지수 하락": ic[f <= 0], "변동성 낮음": ic[v <= v.median()], "변동성 높음": ic[v > v.median()]}
        print(label, {k: f"{x.mean():.3f}" for k, x in by.items()})
        month = ic.groupby(ic.index.to_period("M")).mean()
        print(f"  월별 IC 양수 {(month > 0).sum()}/{len(month)}, 최저 {month.min():.3f} ({month.idxmin()})")

    r = eq.pct_change().dropna()
    for start, end in (("2025", "2026"),):
        q = r[start:end]
        x = np.column_stack([np.ones(len(q)), q["equal_weight"], q["KOSPI200"]])
        y = q["buffer (최종)"].to_numpy()
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        e = pd.Series(y - x @ beta + beta[0])
        print(f"시장 효과 제거: 동일 비중 베타 {beta[1]:.2f}, 지수 베타 {beta[2]:.2f}, 남는 수익 연 {beta[0] * 252:.1%} (t={newey_west_t(e, 5):.1f})")

    pct = new.groupby("date")[M].rank(pct=True)
    for t, n in (("005930", "삼성전자"), ("000660", "SK하이닉스")):
        k = new["ticker"] == t
        print(f"{n}: 평균 예측 순위 상위 {1 - pct[k].mean():.0%}, 상위 20%에 든 날 {(pct[k] > 0.8).mean():.0%}")

    # 같은 매매 규칙에 아무 뜻 없는 점수를 넣으면 비용 전 수익이 어떻게 흩어지는가
    panel = load_panel("2025-01-01", "2100-01-01")
    score = score_matrix(new, panel, M)
    real = tranches(panel, score, "buffer", free=True)[0]["equity"].iloc[-1]
    rng, rand = np.random.default_rng(0), []
    keep = 0.93  # 하루 자기상관. 실제 점수처럼 5일에 절반쯤 바뀌도록 맞춘 값
    for _ in range(200):
        z = rng.standard_normal(score.shape)
        for i in range(1, len(z)):
            z[i] = keep * z[i - 1] + (1 - keep**2) ** 0.5 * z[i]
        z[np.isnan(score)] = np.nan
        run = simulate(panel, z, "buffer", offset=int(rng.integers(5)), free=True)
        rand.append((run["equity"].iloc[-1], run["sold"].sum()))
    rand = np.array(rand)
    print(f"비용 전 최종 배수: 실제 {real:.2f}, 무작위 200번 중앙값 {np.median(rand[:, 0]):.2f}, 5~95% {np.percentile(rand[:, 0], 5):.2f}~{np.percentile(rand[:, 0], 95):.2f}, "
          f"실제 이상 {(rand[:, 0] >= real).sum()}번 (무작위 연 매도 회전 {rand[:, 1].mean() / (len(panel.dates) / 252):.1f}배)")


if __name__ == "__main__":
    main()
