"""모의투자에 쓸 모델을 학습해 저장하고, 직전 거래일의 순위를 만든다.

    python src/live.py             # 직전 거래일 기준 순위 -> data/paper/signal.parquet
    python src/live.py --monthly   # 이번 달에 아직 학습하지 않았으면 새로 학습
    python src/live.py --train     # 바로 새로 학습
"""
import argparse
import sys
from datetime import date, datetime

import pandas as pd
import torch

from config import DATA, HORIZON, KRX_OHLC, MARKET, PAPER, AFTER_MARKET_START
from deep import SEEDS, WINDOW, Data, TransformerModel, fit, make_channels, split
from features import FEATURES, MIN_HISTORY, build, make_features, membership
from load import is_traded, load_flows, load_prices
from train import rank_by_day

MODELS = PAPER / "models"
SIGNAL = PAPER / "signal.parquet"
MIN_SCORES = 180
MIN_VALID_IC = 0.02  # 세 시드 모두 최근 252일 검증 점수가 이보다 높아야 새 모델을 쓴다


def model_files() -> list:
    """만든 날짜순. 첫 번째는 재학습의 효과를 비교하는 기준 모델이다."""
    return sorted(MODELS.glob("????-??-??.pt"))


def train(today: date) -> bool:
    """지금까지의 자료 전부로 시드 3개를 새로 학습한다. 절차와 설정은 최종 확인과 같다."""
    MODELS.mkdir(parents=True, exist_ok=True)
    path = DATA / "dataset_live.parquet"
    build(None, None, HORIZON).to_parquet(path)
    data = Data(HORIZON, "cuda" if torch.cuda.is_available() else "cpu", path)
    fit_rows, valid, _ = split(data, today.year + 1, HORIZON + 2)  # 아직 오지 않은 해를 주면 전체를 쓴다
    states, scores = [], []
    for seed in SEEDS:
        model, score, epoch = fit("transformer", data, data.y, fit_rows, valid, seed)
        states.append({k: v.cpu() for k, v in model.state_dict().items()})
        scores.append(score)
        print(f"  시드 {seed}: 학습 {len(fit_rows):,}행, 검증 IC {score:.4f} (에폭 {epoch})", flush=True)
    until = str(data.df["date"].iloc[int(valid.max())].date())
    saved = {"states": states, "features": FEATURES, "until": until, "valid_ic": scores}
    ok = min(scores) >= MIN_VALID_IC
    target = MODELS / (f"{today}.pt" if ok else f"rejected-{today}.pt")
    torch.save(saved, target.with_suffix(".tmp"))
    target.with_suffix(".tmp").replace(target)  # 저장 중에 끊겨도 깨진 모델이 쓰이지 않게 한다
    print(f"새 모델 {'사용' if ok else '보류: 검증 점수가 낮아 이전 모델을 계속 씁니다'}, 학습 자료 ~{until}")
    return ok


def retrain_due(today: date) -> bool:
    """이번 달에 학습을 시도한 적이 없으면 True. 보류된 모델도 시도로 친다."""
    return not any(p.stem.removeprefix("rejected-")[:7] == f"{today:%Y-%m}" for p in MODELS.glob("*.pt"))


def load_models(path) -> list:
    saved = torch.load(path, weights_only=True)
    if saved["features"] != FEATURES:
        sys.exit("저장된 모델과 지금 코드의 입력값이 다릅니다.")
    models = []
    for state in saved["states"]:
        model = TransformerModel()
        model.load_state_dict(state)
        models.append(model.eval())
    return models


def score_day(day: pd.Timestamp, models: list, baseline: list) -> pd.DataFrame:
    """day 마감까지의 정보로 매긴 점수. 그 뒤의 자료가 있어도 쓰지 않는다. baseline 은 비교용 첫 모델."""
    market = pd.read_parquet(MARKET / "KS200.parquet")["close"][:day]
    member = membership(market.index).loc[day]
    rows, seqs = [], []
    for t in member.index[member]:
        prices, flows = load_prices(t)[:day], load_flows(t)[:day]
        if len(prices) <= MIN_HISTORY or prices.index[-1] != day or not is_traded(prices).iloc[-1]:
            continue
        if day not in flows.index:
            raise RuntimeError(f"{t}: {day.date()} 투자자별 매매가 없습니다")
        if day >= pd.Timestamp(AFTER_MARKET_START) and day not in pd.read_parquet(KRX_OHLC / f"{t}.parquet").index:
            raise RuntimeError(f"{t}: {day.date()} 정규장 종가가 없습니다")
        rows.append({"date": day, "ticker": t, "close": float(prices["close"].iloc[-1]),
                     **make_features(prices, flows, market).iloc[-1]})
        seqs.append(torch.tensor(make_channels(prices, flows, market).to_numpy()[-WINDOW:]))
    df = pd.DataFrame(rows)
    static = torch.tensor(rank_by_day(df, FEATURES).to_numpy("float32"))
    with torch.no_grad():
        for name, group in (("score", models), ("score_first", baseline)):
            df[name] = torch.stack([m(torch.stack(seqs), static) for m in group]).mean(0).numpy()
    df["rank"] = df["score"].rank(ascending=False, method="first").astype(int)
    return df[["date", "ticker", "close", "score", "score_first", "rank"]].sort_values("rank", ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--monthly", action="store_true")
    args = parser.parse_args()
    if args.monthly and not retrain_due(date.today()):
        print("이번 달에는 이미 학습했습니다.")
        return
    if args.train or args.monthly:
        train(date.today())
        return
    day = pd.read_parquet(MARKET / "KS200.parquet").index[-1]
    files = model_files()
    if not files:
        sys.exit("모델이 없습니다. python src/live.py --train 을 먼저 실행하세요.")
    signal = score_day(day, load_models(files[-1]), load_models(files[0]))
    if len(signal) < MIN_SCORES:
        sys.exit(f"점수가 {len(signal)}개뿐입니다. 데이터를 확인하세요.")
    signal["model"] = files[-1].stem
    signal["made"] = datetime.now().isoformat(timespec="seconds")
    signal.to_parquet(SIGNAL)
    history = PAPER / "signals"
    history.mkdir(exist_ok=True)
    signal.to_parquet(history / f"{day.date()}.parquet")
    print(f"{day.date()} 마감 기준 {len(signal)}개 종목의 순위를 저장했습니다. (모델 {files[-1].stem})")


if __name__ == "__main__":
    main()
