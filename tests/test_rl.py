import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import rl  # noqa: E402
from backtest import simulate  # noqa: E402


@pytest.fixture(scope="module")
def world():
    panel, score = rl.load_all()
    part, s = rl.cut(panel, "2021-06-01", "2022-06-01")
    return part, score[s]


@pytest.mark.parametrize("free", [True, False])
def test_same_money_as_the_backtest(world, free):
    panel, score = world
    m = rl.Market(panel, score, rl.market_table(panel, score), torch.float64, free)
    offsets = torch.arange(5, device=rl.DEVICE)
    run = rl.play(m, 1, len(panel.dates), 5, lambda st, i: (
        m.buffer_mask(st, i), (i - 1 - offsets >= 0) & ((i - 1 - offsets) % 5 == 0), None))
    for o in range(5):
        want = simulate(panel, score, "buffer", o, free=free)
        np.testing.assert_allclose(run["equity"][:, o], want["equity"], rtol=1e-9)
        np.testing.assert_allclose(run["cost"][:, o], want["cost"], atol=1e-12)


def test_observation_ignores_the_future(world):
    panel, score = world
    cutoff = 150
    late = score.copy()
    late[cutoff:] = np.random.default_rng(0).normal(size=late[cutoff:].shape) * (late[cutoff:] == late[cutoff:])
    changed = type(panel)(panel.dates, panel.tickers, panel.open.copy(), panel.close.copy(), panel.tradable, panel.gone, panel.member)
    changed.open[cutoff:] *= 1.1
    changed.close[cutoff:] *= 0.9
    a, b = rl.market_table(panel, score), rl.market_table(changed, late)
    np.testing.assert_allclose(a[:cutoff], b[:cutoff])
    assert not np.allclose(a[cutoff:], b[cutoff:])


def test_swap_count(world):
    panel, score = world
    m = rl.Market(panel, score, rl.market_table(panel, score), torch.float64)
    st = m.reset(3)
    nothing = torch.zeros_like(st["shares"], dtype=torch.bool)
    st, _, _ = m.step(st, torch.full((3,), 1, device=rl.DEVICE), nothing)
    assert (st["shares"] > 0).sum(1).tolist() == [40, 40, 40]
    i = torch.full((3,), 30, device=rl.DEVICE)
    mask = m.swap_mask(st, i, torch.tensor([0, 4, 40], device=rl.DEVICE))
    n = mask.sum(1).tolist()
    assert n[0] == 0 and n[1] == 4 and n[2] > 4
    assert (m.rank[29][mask[1]].min() >= m.rank[29][(st["shares"][1] > 0) & ~mask[1] & m.known[29] & m.can[30]].max())
