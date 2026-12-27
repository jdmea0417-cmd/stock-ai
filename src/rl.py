"""강화학습(PPO)으로 날마다 교체할 종목 수를 정한다. 설계와 합격 기준은 README 7번 시험에 고정했다.

    python src/rl.py --control   # 정답을 아는 가짜 상황에서 제대로 배우는지 점검
    python src/rl.py --train 2021 2022 ...   # 그 연도에 쓸 정책 학습 (연도마다 따로 돌려도 된다)
    python src/rl.py             # 학습한 정책으로 평가
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from backtest import (FEE, KEEP_FRACTION, N_HOLD, SLIPPAGE, Panel, load_panel, score_matrix, simulate, stats, tax_rate,
                      tranches, yearly)
from config import DATA, HORIZON, MARKET
from evaluate import newey_west_t
from load import load_predictions

SIGNAL = "transformer"
ACTIONS = (0, 1, 2, 4, 8, 16, 40)
THRESHOLDS = tuple(round(0.1 * i, 1) for i in range(1, 10))
SEEDS = range(5)
ENVS, ROLLOUT, UPDATES, EPISODE = 1024, 32, 200, 120
GAMMA, LAMBDA, CLIP, LR, ENTROPY = 0.97, 0.95, 0.2, 3e-4, 0.01
EPOCHS, MINIBATCHES = 4, 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = DATA / "results" / "rl"


def cut(panel: Panel, start: str, end: str) -> tuple[Panel, slice]:
    a, b = panel.dates.searchsorted(pd.Timestamp(start)), panel.dates.searchsorted(pd.Timestamp(end))
    s = slice(a, b)
    return Panel(panel.dates[s], panel.tickers, panel.open[s], panel.close[s], panel.tradable[s], panel.gone[s],
                 panel.member[s]), s


def market_table(panel: Panel, score: np.ndarray) -> np.ndarray:
    """날짜별 공통 정보. 각 행은 그날 마감까지 알 수 있는 값이다."""
    index = pd.read_parquet(MARKET / "KS200.parquet")["close"]
    ret = index.pct_change()
    s = pd.DataFrame(np.where(panel.member, score, np.nan), index=panel.dates)
    rank = s.rank(axis=1, pct=True)
    # 점수를 매긴 날 d 의 결과(d+1 시가 -> d+6 시가)는 d+6 일에 알 수 있다.
    opens = pd.DataFrame(panel.open, index=panel.dates)
    realized = (opens / opens.shift(HORIZON) - 1).where(s.shift(HORIZON + 1).notna())
    ic = rank.shift(HORIZON + 1).corrwith(realized.rank(axis=1), axis=1)
    x = pd.DataFrame({
        "ret_5": index.pct_change(5) * 10, "ret_20": index.pct_change(20) * 5, "vol_20": ret.rolling(20).std() * 50,
    }).reindex(panel.dates)
    x["dispersion"] = np.log(s.std(axis=1) / 0.03)
    x["persistence"] = rank.corrwith(rank.shift(HORIZON), axis=1)
    x["recent_ic"] = ic.rolling(20, min_periods=5).mean() * 5
    x["tax"] = tax_rate(panel.dates) * 100
    return x.fillna(0.0).clip(-5, 5).to_numpy()


class Market:
    """여러 계좌를 한꺼번에 하루씩 굴린다. 돈 계산은 backtest.simulate 와 같다."""

    def __init__(self, panel: Panel, score: np.ndarray, common: np.ndarray, dtype=torch.float32, free: bool = False):
        def t(x, kind=dtype):
            return torch.tensor(np.asarray(x), device=DEVICE, dtype=kind)
        self.dates, self.dtype = panel.dates, dtype
        self.open, self.close = t(np.nan_to_num(panel.open)), t(np.nan_to_num(panel.close))
        self.can = t(panel.tradable, torch.bool) & (self.open > 0)
        self.gone, self.member = t(panel.gone, torch.bool), t(panel.member, torch.bool)
        s = np.where(panel.member, score, np.nan)
        self.known = t(~np.isnan(s), torch.bool)
        s = pd.DataFrame(s)
        self.z = t(s.sub(s.mean(axis=1), axis=0).div(s.std(axis=1), axis=0).fillna(0.0))
        order = s.rank(axis=1, ascending=False, method="first")
        self.rank = t(order.fillna(1e6))
        self.pct = t(s.rank(axis=1, pct=True).fillna(0.0))
        self.count = self.known.sum(1)
        self.common = t(common)
        self.tax = t(np.zeros(len(panel.dates)) if free else tax_rate(panel.dates))
        self.fee, self.slip = (0.0, 0.0) if free else (FEE, SLIPPAGE)
        bench = simulate(panel, None, "equal", 0, every=20, free=True)["equity"].to_numpy()
        self.bench = t(np.diff(np.log(bench), prepend=0.0))
        self.n = self.open.shape[1]

    def reset(self, size: int) -> dict:
        def zeros(*shape):
            return torch.zeros(*shape, device=DEVICE, dtype=self.dtype)
        return {"shares": zeros(size, self.n), "cash": zeros(size) + 1, "age": zeros(size, self.n),
                "idle": zeros(size), "equity": zeros(size) + 1}

    def pairs(self, st: dict, i: torch.Tensor):
        """보유 종목은 순위가 낮은 것부터, 새 후보는 높은 것부터 세운 짝. (보유 순서, 후보 순서, 짝이 있는지)"""
        sig = i - 1
        held = st["shares"] > 0
        big = torch.tensor(1e6, device=DEVICE, dtype=self.dtype)
        rank, ok = self.rank[sig], self.known[sig] & self.can[i]
        old = torch.where(held & ok, rank, -big).topk(N_HOLD, largest=True)
        new = torch.where(~held & ok, rank, big).topk(N_HOLD, largest=False)
        valid = (old.values > 0) & (new.values < big) & (new.values < old.values)
        return old.indices, new.indices, valid

    def swap_mask(self, st: dict, i: torch.Tensor, k: torch.Tensor, pairs=None) -> torch.Tensor:
        old, _, valid = pairs or self.pairs(st, i)
        take = valid & (torch.arange(N_HOLD, device=DEVICE) < k[:, None])
        return torch.zeros_like(st["shares"], dtype=torch.bool).scatter(1, old, take)

    def threshold_mask(self, st: dict, i: torch.Tensor, gap) -> torch.Tensor:
        old, new, valid = self.pairs(st, i)
        pct = self.pct[i - 1]
        take = valid & (pct.gather(1, new) - pct.gather(1, old) >= gap)
        return torch.zeros_like(st["shares"], dtype=torch.bool).scatter(1, old, take)

    def buffer_mask(self, st: dict, i: torch.Tensor) -> torch.Tensor:
        sig = i - 1
        return (st["shares"] > 0) & self.known[sig] & self.can[i] & (self.rank[sig] > KEEP_FRACTION * self.count[sig, None])

    def step(self, st: dict, i: torch.Tensor, extra: torch.Tensor, active=None) -> tuple[dict, torch.Tensor, dict]:
        """i 일 시가에 매매하고 i 일 종가로 평가한다. active 가 False 인 계좌는 상장폐지 정리만 한다."""
        sig = i - 1
        px, can, tax = self.open[i], self.can[i], self.tax[i]
        shares, cash = st["shares"], st["cash"]
        held = shares > 0
        act = self.count[sig] > 0
        if active is not None:
            act = act & active
        gone = self.gone[i] & held
        sell = gone | (act[:, None] & ((held & ~self.member[sig] & can) | extra))
        value = cash + (shares * px).sum(1)
        sold = (shares * px * sell).sum(1)
        have = cash + sold * (1 - self.fee - self.slip - tax)
        stay = held & ~sell
        room = (N_HOLD - stay.sum(1)).clamp_min(0) * act
        order = torch.where(~held & self.known[sig] & can, self.rank[sig], torch.full_like(px, 1e6)).topk(N_HOLD, largest=False)
        pick = (order.values < 1e6) & (torch.arange(N_HOLD, device=DEVICE) < room[:, None])
        fresh = torch.zeros_like(held).scatter(1, order.indices, pick)
        count = fresh.sum(1)
        each = torch.minimum(have / count.clamp_min(1), value / N_HOLD * 1.5)
        spend = torch.minimum(each * count, have / (1 + self.fee + self.slip))
        each = spend / count.clamp_min(1)
        cost = sold * (self.fee + self.slip + tax) + spend * (self.fee + self.slip)
        shares = torch.where(sell, 0.0, shares) + torch.where(fresh, each[:, None] / px.clamp_min(1e-9), 0.0)
        cash = cash + sold - spend - cost
        equity = cash + (shares * self.close[i]).sum(1)
        reward = torch.log(equity / st["equity"])
        new = {"shares": shares, "cash": cash, "equity": equity,
               "age": torch.where(shares > 0, st["age"] + 1, 0.0),
               "idle": torch.where(sold > 0, 0.0, st["idle"] + 1)}
        return new, reward, {"sold": sold / st["equity"], "cost": cost / st["equity"]}

    def observe(self, st: dict, i: torch.Tensor, pairs) -> torch.Tensor:
        old, new, valid = pairs
        sig = i - 1
        z, pct = self.z[sig], self.pct[sig]
        gap = (z.gather(1, new) - z.gather(1, old)) * valid
        total = gap.cumsum(1)
        gaps = torch.stack([total[:, k - 1] / k for k in ACTIONS[1:]], 1)
        held = st["shares"] > 0
        n = held.sum(1).clamp_min(1)
        own = torch.stack([(held & (pct > 0.8)).sum(1) / n, (held & (pct < 0.5)).sum(1) / n, (pct * held).sum(1) / n,
                           (st["age"].clamp_max(60) * held).sum(1) / n / 20, st["idle"].clamp_max(20) / 10], 1)
        return torch.cat([gaps, own, self.common[sig]], 1).float()


class Policy(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        def net(out):
            return nn.Sequential(nn.Linear(size, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, out))
        self.pi, self.v = net(len(ACTIONS)), net(1)
        nn.init.zeros_(self.pi[-1].bias)
        self.pi[-1].weight.data *= 0.01  # 처음에는 모든 행동을 고르게 해 본다

    def forward(self, x):
        return torch.distributions.Categorical(logits=self.pi(x)), self.v(x).squeeze(-1)


def train_ppo(m: Market, lo: int, hi: int, seed: int) -> Policy:
    """lo <= 매매일 < hi 구간에서 아무 날에나 시작해 최대 120일씩 연습한다."""
    torch.manual_seed(seed)
    kinds = torch.tensor(ACTIONS, device=DEVICE)
    length = min(EPISODE, (hi - lo) // 2)

    def starts(n):
        return torch.randint(lo, hi - length, (n,), device=DEVICE)
    st, i = m.reset(ENVS), starts(ENVS)
    left = torch.randint(1, length + 1, (ENVS,), device=DEVICE)  # 계좌마다 끝나는 날이 겹치지 않게 한다
    pairs = m.pairs(st, i)
    x = m.observe(st, i, pairs)
    policy = Policy(x.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(policy.parameters(), lr=LR, eps=1e-5)
    for _ in range(UPDATES):
        buf = {k: [] for k in ("x", "a", "logp", "v", "r", "end", "v_next")}
        for _ in range(ROLLOUT):
            with torch.no_grad():
                dist, v = policy(x)
                a = dist.sample()
                st, r, _ = m.step(st, i, m.swap_mask(st, i, kinds[a], pairs))
                r = (r - m.bench[i]).float() * 100
                i, left = i + 1, left - 1
                end = left <= 0
                i = i.clamp_max(hi - 1)
                seen, pairs = x, m.pairs(st, i)
                x = m.observe(st, i, pairs)
                v_next = policy(x)[1]
                for k, val in zip(buf, (seen, a, dist.log_prob(a), v, r, end, v_next)):
                    buf[k].append(val)
                if end.any():
                    fresh = m.reset(ENVS)
                    st = {k: torch.where(end.view(-1, *[1] * (val.dim() - 1)), fresh[k], val) for k, val in st.items()}
                    i, left = torch.where(end, starts(ENVS), i), torch.where(end, length, left)
                    j = end.nonzero().squeeze(1)  # 새로 시작한 계좌만 다시 계산한다
                    part = {k: val[j] for k, val in st.items()}
                    fixed = m.pairs(part, i[j])
                    x = x.index_copy(0, j, m.observe(part, i[j], fixed))
                    pairs = tuple(a.index_copy(0, j, b) for a, b in zip(pairs, fixed))
        b = {k: torch.stack(v) for k, v in buf.items()}
        adv, run = torch.zeros_like(b["r"]), 0.0
        for t in reversed(range(ROLLOUT)):  # 끝난 곳은 시간이 다 된 것이므로 다음 상태의 가치로 잇는다
            run = b["r"][t] + GAMMA * b["v_next"][t] - b["v"][t] + GAMMA * LAMBDA * (~b["end"][t]) * run
            adv[t] = run
        ret = adv + b["v"]
        flat = {k: v.flatten(0, 1) for k, v in {**b, "adv": adv, "ret": ret}.items()}
        for _ in range(EPOCHS):
            for idx in torch.randperm(ENVS * ROLLOUT, device=DEVICE).chunk(MINIBATCHES):
                dist, v = policy(flat["x"][idx])
                g = flat["adv"][idx]
                g = (g - g.mean()) / (g.std() + 1e-8)
                ratio = (dist.log_prob(flat["a"][idx]) - flat["logp"][idx]).exp()
                loss = -torch.minimum(ratio * g, ratio.clamp(1 - CLIP, 1 + CLIP) * g).mean() \
                    + 0.5 * (v - flat["ret"][idx]).pow(2).mean() - ENTROPY * dist.entropy().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
    return policy.eval()


@torch.no_grad()
def play(m: Market, lo: int, hi: int, size: int, choose) -> dict:
    """lo 일부터 매매한다. choose(상태, 날짜) -> (팔 종목, 매매하는 계좌인지, 고른 행동)."""
    st = m.reset(size)
    rows = {"equity": [torch.ones(size, device=DEVICE, dtype=m.dtype)], "sold": [], "cost": [], "action": []}
    for day in range(lo, hi):
        i = torch.full((size,), day, device=DEVICE)
        extra, active, a = choose(st, i)
        st, _, info = m.step(st, i, extra, active)
        rows["equity"].append(st["equity"])
        rows["sold"].append(info["sold"])
        rows["cost"].append(info["cost"])
        rows["action"].append(a)
    out = {k: torch.stack(v).cpu().numpy() for k, v in rows.items() if v[0] is not None}
    zero = np.zeros((1, size))
    return {**out, "sold": np.vstack([zero, out["sold"]]), "cost": np.vstack([zero, out["cost"]])}


def frame(run: dict, column, dates) -> pd.DataFrame:
    def pick(x):
        return x[:, column] if isinstance(column, int) else x.mean(axis=1)
    return pd.DataFrame({k: pick(run[k]) for k in ("equity", "sold", "cost")}, index=dates)


def use_policies(m: Market, by_year: dict):
    """해마다 그해의 정책 묶음(시드별)을 쓴다. 가장 확률이 높은 행동만 고른다."""
    kinds = torch.tensor(ACTIONS, device=DEVICE)

    def choose(st, i):
        pairs = m.pairs(st, i)
        x = m.observe(st, i, pairs)
        group = by_year[m.dates[int(i[0])].year]
        a = torch.stack([p.pi(x[j:j + 1]).argmax(1)[0] for j, p in enumerate(group)])
        return m.swap_mask(st, i, kinds[a], pairs), None, kinds[a]
    return choose


def best_threshold(m: Market, lo: int, hi: int) -> float:
    gaps = torch.tensor(THRESHOLDS, device=DEVICE, dtype=m.dtype)[:, None]
    run = play(m, lo, hi, len(THRESHOLDS), lambda st, i: (m.threshold_mask(st, i, gaps), None, None))
    return THRESHOLDS[int(run["equity"][-1].argmax())]


def position(m: Market, day: str) -> int:
    return int(m.dates.searchsorted(pd.Timestamp(day)))


def train_year(m: Market, year: int, first: str = "2019-01-01") -> None:
    """그 전해까지의 자료로 학습해 저장한다. 연도끼리 서로 상관없어 동시에 돌려도 된다."""
    lo, hi, t0 = position(m, first) + 1, position(m, f"{year}-01-01"), time.time()
    group = [train_ppo(m, lo, hi, s).state_dict() for s in SEEDS]
    gap = best_threshold(m, lo, hi)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"policies": group, "gap": gap}, OUT / f"{year}.pt")
    print(f"  {year}: 학습 {hi - lo}일, 간단한 규칙의 기준 {gap}, {time.time() - t0:.0f}초", flush=True)


def load_years(years) -> tuple[dict, dict]:
    policies, gaps = {}, {}
    for year in years:
        saved = torch.load(OUT / f"{year}.pt", weights_only=True, map_location=DEVICE)
        gaps[year], policies[year] = saved["gap"], []
        for state in saved["policies"]:
            policy = Policy(state["pi.0.weight"].shape[1]).to(DEVICE)
            policy.load_state_dict(state)
            policies[year].append(policy.eval())
    return policies, gaps


def evaluate(label: str, m: Market, panel: Panel, score: np.ndarray, start: str, end: str, policies: dict, gaps: dict) -> pd.DataFrame:
    part, s = cut(panel, start, end)
    lo, hi = s.start + 1, s.stop
    rl = play(m, lo, hi, len(SEEDS), use_policies(m, policies))
    simple = play(m, lo, hi, 1, lambda st, i: (m.threshold_mask(st, i, gaps[m.dates[int(i[0])].year]), None, None))
    now, spread = tranches(part, score[s], "buffer")
    bench, _ = tranches(part, None, "equal", every=20, free=True)
    index = pd.read_parquet(MARKET / "KS200.parquet")["close"].reindex(part.dates)
    runs = {"KOSPI200": pd.DataFrame({"equity": index / index.iloc[0], "sold": 0.0, "cost": 0.0}), "동일 비중": bench,
            "지금 규칙": now, "간단한 규칙": frame(simple, 0, part.dates), "강화학습": frame(rl, None, part.dates)}
    runs |= {f"  시드 {j}": frame(rl, j, part.dates) for j in range(len(SEEDS))}
    print(f"\n== {label}: {part.dates[0].date()} ~ {part.dates[-1].date()} (지금 규칙의 시작일별 연 수익률 {min(spread):.1%}~{max(spread):.1%})")
    print(pd.DataFrame({k: stats(r, bench["equity"]) for k, r in runs.items()}).T.round(3).to_string())
    print((pd.DataFrame({k: yearly(r["equity"]) for k, r in runs.items()}).T * 100).round(1).to_string())
    daily = {k: r["equity"].pct_change().dropna() for k, r in runs.items()}
    for other in ("간단한 규칙", "지금 규칙"):
        gap = daily["강화학습"] - daily[other]
        print(f"강화학습 - {other}: 연 {gap.mean() * 252:+.2%} (t={newey_west_t(gap, 5):.2f})")
    counts = pd.Series(rl["action"].flatten()).value_counts(normalize=True).sort_index()
    print("고른 교체 수의 비율:", {int(k): round(float(v), 2) for k, v in counts.items()})
    return pd.DataFrame({k: r["equity"] for k, r in runs.items()})


def load_all() -> tuple[Panel, np.ndarray]:
    old = load_predictions(HORIZON)[["date", "ticker", SIGNAL]]
    new = pd.read_parquet(DATA / "results" / "final" / "predictions.parquet")[["date", "ticker", SIGNAL]]
    panel = load_panel("2019-01-01", "2026-12-22")
    return panel, score_matrix(pd.concat([old, new]), panel, SIGNAL)


def control(panel: Panel, score: np.ndarray) -> None:
    """1) 점수가 쓸모없으면 비용만 드는 교체를 멈춰야 한다. 2) 점수가 맞는 때와 틀린 때를 알려 주면 맞을 때만 교체해야 한다."""
    rng = np.random.default_rng(0)
    noise = np.where(np.isnan(score), np.nan, rng.normal(size=score.shape))
    opens = pd.DataFrame(panel.open)
    future = (opens.shift(-1 - HORIZON) / opens.shift(-1) - 1).rank(axis=1, pct=True).fillna(0.5).to_numpy()
    on = np.repeat(rng.random(len(score) // 20 + 1) < 0.5, 20)[: len(score)]
    hint = np.where(on[:, None], np.where(np.isnan(score), np.nan, future * 2 + noise * 0.5), noise)
    for name, s, flag in (("쓸모없는 점수", noise, None), ("맞는 때를 알려 준 점수", hint, on)):
        common = market_table(panel, s)
        if flag is not None:
            common[:, 0] = flag * 2.0 - 1
        m = Market(panel, s, common)
        lo, a, b = 1, position(m, "2023-01-01"), position(m, "2024-01-01")
        group = [train_ppo(m, lo, a, seed) for seed in range(2)]
        run = play(m, a, b, 2, use_policies(m, {2023: group}))
        gap = best_threshold(m, lo, a)
        simple = play(m, a, b, 1, lambda st, i: (m.threshold_mask(st, i, gap), None, None))
        act = run["action"].mean(axis=1)
        line = f"{name}: 2023년 강화학습 {run['equity'][-1].mean() - 1:+.1%}, 간단한 규칙({gap}) {simple['equity'][-1, 0] - 1:+.1%}, 하루 평균 교체 {act.mean():.1f}개"
        if flag is not None:
            when = on[a - 1:b - 1]
            line += f" (맞는 때 {act[when].mean():.1f}개, 틀린 때 {act[~when].mean():.1f}개)"
        print(line, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--train", type=int, nargs="+", metavar="YEAR")
    args = parser.parse_args()
    panel, score = load_all()
    if args.control:
        return control(panel, score)
    m = Market(panel, score, market_table(panel, score))
    if args.train:
        for year in args.train:
            train_year(m, year)
        return
    policies, gaps = load_years(range(2021, 2027))
    evaluate("판정", m, panel, score, "2021-01-01", "2025-01-01", policies, gaps).to_parquet(OUT / "equity_2021_2024.parquet")
    evaluate("참고", m, panel, score, "2025-01-01", "2026-12-22", policies, gaps).to_parquet(OUT / "equity_2025_2026.parquet")


if __name__ == "__main__":
    main()
