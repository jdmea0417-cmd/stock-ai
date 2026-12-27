"""LSTM 과 Transformer 를 LightGBM 과 같은 조건에서 학습한다. 설정값은 결과를 보기 전에 고정했다.

    python src/deep.py --model lstm
    python src/deep.py --model transformer

입력은 두 가지다.
  - 최근 60거래일의 일별 흐름 9개 (종목별로 과거 값만 써서 크기를 맞춘다)
  - LightGBM 과 똑같은 23개 입력값의 그날 순위
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from config import MARKET, TEST_YEARS, dataset_path, results_dir
from evaluate import summarize
from features import FEATURES
from load import is_traded, load_flows, load_prices
from train import rank_by_day

WINDOW = 60
CHANNELS = ["ret", "gap", "intraday", "range", "turnover", "foreign", "institution", "individual", "market"]
HIDDEN = 64
DROPOUT = 0.2
BATCH = 4096
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
MAX_EPOCHS = 20
PATIENCE = 3
VALID_DAYS = 252
SEEDS = (0, 1, 2)
AMP = True  # 학습 때만 bf16 으로 계산해 속도를 높인다. 예측은 32비트로 한다.


def make_channels(prices: pd.DataFrame, flows: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """한 종목의 일별 흐름. 각 날짜의 값은 그날까지의 정보만 쓴다."""
    ok = is_traded(prices)
    p = prices[["open", "high", "low", "close"]].where(ok)
    prev = prices["close"].shift()
    ret = prices["close"].pct_change()
    vol = ret.rolling(60, min_periods=20).std().clip(lower=0.002)
    mret = market.pct_change()
    mvol = mret.rolling(60, min_periods=20).std()
    f = flows.reindex(prices.index)
    value = f["trading_value"].fillna(0)
    turnover = value / f["market_cap"].ffill()
    spread = (p["high"] - p["low"]) / p["close"]
    traded_value = value.where(value > 0)
    x = pd.DataFrame({
        "ret": ret / vol,
        "gap": (p["open"] / prev - 1) / vol,
        "intraday": (p["close"] / p["open"] - 1) / vol,
        "range": spread / spread.rolling(60, min_periods=20).mean() - 1,
        "turnover": np.log(turnover.where(turnover > 0) / turnover.rolling(60, min_periods=20).mean()),
        "foreign": f["net_foreign"] / traded_value,
        "institution": f["net_institution"] / traded_value,
        "individual": f["net_individual"] / traded_value,
        "market": (mret / mvol).reindex(prices.index),
    })[CHANNELS]
    return x.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-5, 5).astype("float32")


class Data:
    """모든 종목의 일별 흐름을 한 줄로 이어 두고, 필요한 60일만 그때그때 잘라 쓴다."""

    def __init__(self, horizon: int, device: str, path=None, features=FEATURES):
        df = pd.read_parquet(path or dataset_path(horizon), columns=["date", "ticker", "target", *features])
        market = pd.read_parquet(MARKET / "KS200.parquet")["close"]
        bank, where, offset = [], [], 0
        for ticker, rows in df.groupby("ticker"):
            prices = load_prices(ticker)
            bank.append(make_channels(prices, load_flows(ticker), market).to_numpy())
            where.append(pd.Series(offset + prices.index.get_indexer(rows["date"]), index=rows.index))
            offset += len(prices)
        self.df = df[["date", "ticker", "target"]]
        self.bank = torch.tensor(np.concatenate(bank), device=device)
        self.last = torch.tensor(pd.concat(where).reindex(df.index).to_numpy(), device=device)
        self.static = torch.tensor(rank_by_day(df, list(features)).to_numpy("float32"), device=device)
        self.y = torch.tensor(rank_by_day(df, ["target"])["target"].to_numpy("float32"), device=device)
        self.day = torch.tensor(pd.factorize(df["date"])[0], device=device)
        self.back = torch.arange(-WINDOW + 1, 1, device=device)

    def batch(self, rows: torch.Tensor):
        return self.bank[self.last[rows, None] + self.back], self.static[rows]


class Head(nn.Module):
    def __init__(self, n_static: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(HIDDEN + n_static, HIDDEN), nn.ReLU(),
                                 nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))

    def forward(self, h, static):
        return self.net(torch.cat([h, static], dim=1)).squeeze(1)


class LSTMModel(nn.Module):
    def __init__(self, n_static: int = len(FEATURES)):
        super().__init__()
        self.lstm = nn.LSTM(len(CHANNELS), HIDDEN, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.head = Head(n_static)

    def forward(self, seq, static):
        out, _ = self.lstm(seq)
        return self.head(self.drop(out[:, -1]), static)


class TransformerModel(nn.Module):
    def __init__(self, n_static: int = len(FEATURES)):
        super().__init__()
        self.embed = nn.Linear(len(CHANNELS), HIDDEN)
        self.position = nn.Parameter(torch.randn(WINDOW, HIDDEN) * 0.02)
        layer = nn.TransformerEncoderLayer(HIDDEN, nhead=4, dim_feedforward=128, dropout=DROPOUT,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = Head(n_static)

    def forward(self, seq, static):
        return self.head(self.encoder(self.embed(seq) + self.position)[:, -1], static)


MODELS = {"lstm": LSTMModel, "transformer": TransformerModel}


@torch.no_grad()
def predict(model: nn.Module, data: Data, rows: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.cat([model(*data.batch(r)) for r in rows.split(16384)])


def daily_corr(pred: torch.Tensor, y: torch.Tensor, day: torch.Tensor) -> float:
    """검증용 점수: 날짜별 예측과 정답 순위의 상관계수 평균."""
    _, d = day.unique(return_inverse=True)
    n = int(d.max()) + 1

    def total(v):
        return torch.zeros(n, device=v.device).index_add_(0, d, v)
    count = total(torch.ones_like(y))
    a, b = pred - (total(pred) / count)[d], y - (total(y) / count)[d]
    return float((total(a * b) / (total(a * a) * total(b * b)).sqrt().clamp_min(1e-12)).mean())


def fit(name: str, data: Data, y: torch.Tensor, train: torch.Tensor, valid: torch.Tensor, seed: int):
    """검증 점수가 3번 연속 나아지지 않으면 멈추고 가장 좋았던 시점의 모델을 돌려준다."""
    torch.manual_seed(seed)
    model = MODELS[name](data.static.shape[1]).to(y.device)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best, best_state, best_epoch = -np.inf, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for rows in train[torch.randperm(len(train), device=train.device)].split(BATCH):
            with torch.autocast("cuda", torch.bfloat16, enabled=AMP and y.is_cuda):
                out = model(*data.batch(rows))
            loss = nn.functional.mse_loss(out.float(), y[rows])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        score = daily_corr(predict(model, data, valid), y[valid], data.day[valid])
        if score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best, best_epoch


def split(data: Data, year: int, purge: int):
    """시험 연도 이전 자료를 학습(앞)과 검증(마지막 252일)으로 나눈다. 두 경계 모두 purge 일을 버린다."""
    days = pd.DatetimeIndex(data.df["date"].unique())
    end = days.searchsorted(pd.Timestamp(year, 1, 1)) - purge
    start_valid = end - VALID_DAYS
    d = data.day
    train = torch.nonzero(d < start_valid - purge).squeeze(1)
    valid = torch.nonzero((d >= start_valid) & (d < end)).squeeze(1)
    test = torch.nonzero(torch.tensor((data.df["date"].dt.year == year).to_numpy(), device=d.device)).squeeze(1)
    return train, valid, test


def shuffle_labels(data: Data, seed: int) -> torch.Tensor:
    """날짜 안에서 정답을 뒤섞는다. 표본은 날짜순으로 정렬되어 있다."""
    key = np.random.default_rng(seed).random(len(data.df))
    order = np.lexsort((key, data.day.cpu().numpy()))
    return data.y[torch.tensor(order, device=data.y.device)]


def null_test(name: str, data: Data, horizon: int, n: int) -> None:
    """정답을 뒤섞어 학습하면 진짜 정답에 대한 IC 가 0 근처로 흩어져야 한다 (시드 1개씩)."""
    ics = []
    for i in range(n):
        y, preds, tests = shuffle_labels(data, 100 + i), [], []
        for year in TEST_YEARS:
            train, valid, test = split(data, year, horizon + 2)
            model, _, _ = fit(name, data, y, train, valid, i)
            preds.append(predict(model, data, test))
            tests.append(test)
        rows = torch.cat(tests)
        ics.append(daily_corr(torch.cat(preds), data.y[rows], data.day[rows]))
    ics = np.array(ics)
    print(f"{name} 뒤섞음 {n}번: 평균 {ics.mean():+.4f} (±{ics.std(ddof=1) / n**0.5:.4f}), "
          f"표준편차 {ics.std(ddof=1):.4f}, 범위 {ics.min():+.4f}~{ics.max():+.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--years", type=int, nargs="*", default=list(TEST_YEARS))
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    parser.add_argument("--trial-run", action="store_true", help="저장하지 않고 속도만 본다")
    parser.add_argument("--shuffle", type=int, default=0, help="정답을 N번 뒤섞어 시험한다")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Data(args.horizon, device)
    print(f"{args.model}, {device}, 표본 {len(data.df):,}개, "
          f"파라미터 {sum(p.numel() for p in MODELS[args.model]().parameters()):,}개", flush=True)
    if args.shuffle:
        null_test(args.model, data, args.horizon, args.shuffle)
        return
    parts = []
    for year in args.years:
        train, valid, test = split(data, year, args.horizon + 2)
        preds = []
        for seed in args.seeds:
            t0 = time.time()
            model, score, epoch = fit(args.model, data, data.y, train, valid, seed)
            preds.append(predict(model, data, test))
            print(f"  {year} 시드 {seed}: 학습 {len(train):,}행, 검증 IC {score:.4f} (에폭 {epoch}), "
                  f"{time.time() - t0:.0f}초", flush=True)
        out = data.df.iloc[test.cpu().numpy()].copy()
        out[args.model] = torch.stack(preds).mean(0).cpu().numpy()
        parts.append(out)
    if args.trial_run:
        return
    pred = pd.concat(parts, ignore_index=True)
    pred.drop(columns="target").to_parquet(results_dir(args.horizon) / f"predictions_{args.model}.parquet")
    summary, yearly = summarize(pred, [args.model], args.horizon)
    print(summary.round(4).to_string())
    print(yearly.round(3).to_string())


if __name__ == "__main__":
    main()
