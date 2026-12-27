import inspect
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import kis  # noqa: E402
import paper  # noqa: E402

NOW = datetime(2026, 12, 24, 9, 5)
NAMES = [f"{i:06d}" for i in range(200)]


class Broker:
    """체결까지 흉내 내는 가짜 증권사."""

    def __init__(self, cash=100_000_000, held=None, fail=None, halted=()):
        self.cash, self.held, self.orders = cash, dict(held or {}), []
        self.fail, self.halted = fail or (lambda n, side, t: None), set(halted)

    def balance(self):
        held = {t: {"name": t, "qty": q, "sellable": q, "price": 10_000} for t, q in self.held.items() if q}
        return {"cash": self.cash, "total": self.cash + sum(h["qty"] * 10_000 for h in held.values()), "held": held}

    def buyable_cash(self, ticker, price):
        return self.cash

    def quote(self, ticker):
        return {"price": 10_000, "open": 10_000, "base": 10_000}

    def orders_today(self):
        return [dict(o) for o in self.orders]

    def order(self, side, ticker, qty, price=0):
        error = self.fail(len(self.orders), side, ticker)
        if isinstance(error, kis.KisError):
            raise error
        filled = 0 if ticker in self.halted else qty
        self.orders.append({"ticker": ticker, "side": side, "qty": qty, "filled": filled, "price": 10_000.0, "rejected": 0})
        sign = 1 if side == "buy" else -1
        self.held[ticker] = self.held.get(ticker, 0) + sign * filled
        self.cash -= sign * filled * 10_000
        assert self.cash >= 0
        if error:  # 주문은 들어갔는데 응답을 못 받은 경우
            raise error
        return str(len(self.orders))


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    for name in ("STATE", "LOG", "EQUITY", "STOP"):
        monkeypatch.setattr(paper, name, tmp_path / name)
    monkeypatch.setattr(paper.time, "sleep", lambda s: None)
    monkeypatch.setattr(paper, "load_signal", lambda today: signal())
    monkeypatch.setattr(paper, "current_members", lambda: set(NAMES))
    return tmp_path


def signal(order=NAMES):
    return pd.DataFrame({"ticker": order, "rank": range(1, len(order) + 1), "close": 10_000.0})


def test_first_run_buys_top_40_equally():
    b = Broker()
    paper.run(b, True, NOW)
    assert [o["ticker"] for o in b.orders] == NAMES[:40]
    assert {o["qty"] for o in b.orders} == {247}  # 250만원 / 지정가 10,100원
    assert paper.load_state()["last_rebalance"] == "2026-12-24"


def test_plan_only_sends_nothing(folder):
    b = Broker()
    paper.run(b, False, NOW)
    assert not b.orders and not list(folder.iterdir())


def test_running_twice_does_not_repeat_orders():
    b = Broker()
    paper.run(b, True, NOW)
    paper.run(b, True, NOW)
    assert len(b.orders) == 40


def test_interrupted_run_continues_without_duplicates():
    def crash(n, side, t):
        if n == 15:
            raise KeyboardInterrupt
    b = Broker(fail=crash)
    with pytest.raises(KeyboardInterrupt):
        paper.run(b, True, NOW)
    b.fail = lambda n, side, t: None
    paper.run(b, True, NOW)
    tickers = [o["ticker"] for o in b.orders]
    assert len(tickers) == len(set(tickers)) and len(tickers) in (39, 40)


def test_order_without_reply_is_never_resent():
    b = Broker(fail=lambda n, side, t: kis.KisUnknown("Timeout") if t == NAMES[3] else None)
    paper.run(b, True, NOW)
    paper.run(b, True, NOW)
    assert [o["ticker"] for o in b.orders].count(NAMES[3]) == 1


def test_sells_only_below_half_or_out_of_index(monkeypatch):
    held = {NAMES[99]: 10, NAMES[100]: 10, NAMES[5]: 10, NAMES[6]: 10}
    monkeypatch.setattr(paper, "current_members", lambda: set(NAMES) - {NAMES[6]})
    b = Broker(cash=0, held=held)
    paper.run(b, True, NOW)
    assert {o["ticker"] for o in b.orders if o["side"] == "sell"} == {NAMES[100], NAMES[6]}


def test_unsold_stock_keeps_its_place():
    held = {t: 10 for t in NAMES[:38]} | {NAMES[150]: 10, NAMES[151]: 10}
    b = Broker(cash=10_000_000, held=held, halted=[NAMES[150]])
    paper.run(b, True, NOW)
    assert [o["ticker"] for o in b.orders if o["side"] == "buy"] == [NAMES[38]]


def test_buy_size_is_capped():
    held = {t: 100 for t in NAMES[:39]}
    b = Broker(cash=60_000_000, held=held)
    paper.run(b, True, NOW)
    assert b.orders[-1]["qty"] * 10_000 <= (60_000_000 + 39 * 1_000_000) / 40 * 1.5


def test_not_due_within_five_trading_days(monkeypatch):
    paper.save_state({"last_rebalance": "2026-12-21"})
    b = Broker()
    paper.run(b, True, NOW)
    assert not b.orders
    assert paper.days_since("2026-12-21") >= 3


def test_rejections_stop_the_run():
    b = Broker(fail=lambda n, side, t: kis.KisError("거부") if n >= 5 else None)
    with pytest.raises(paper.Halt):
        paper.run(b, True, NOW)
    closed = Broker(fail=lambda n, side, t: kis.KisError("장종료"))
    paper.STATE.unlink()
    with pytest.raises(paper.NotReady):
        paper.run(closed, True, NOW)
    assert "last_rebalance" not in paper.load_state()


def test_big_drop_and_stop_file_block_orders():
    paper.save_state({"last_total": 130_000_000})
    b = Broker()
    with pytest.raises(paper.Halt):
        paper.run(b, True, NOW)
    paper.save_state({})
    paper.STOP.write_text("확인 필요", encoding="utf-8")
    with pytest.raises(paper.Halt):
        paper.run(b, True, NOW)
    assert not b.orders


def test_no_orders_outside_market_hours():
    b = Broker()
    with pytest.raises(paper.NotReady):
        paper.run(b, True, datetime(2026, 12, 24, 8, 0))
    assert not b.orders


def test_holiday_is_skipped_without_sending(monkeypatch):
    b = Broker()
    monkeypatch.setattr(b, "quote", lambda t: {"price": 10_000, "open": 9_900, "base": 9_800})
    with pytest.raises(paper.NotReady):
        paper.run(b, True, NOW)
    assert not b.orders and not paper.STOP.exists()


def test_limit_price_is_a_valid_tick():
    for price in (1_500, 4_990, 19_990, 49_950, 199_900, 499_500, 1_177_000):
        p = paper.limit_price(price)
        assert price <= p <= price * 1.01 and p % paper.tick(p) == 0


def make_client(monkeypatch, reply):
    c = kis.KisMock.__new__(kis.KisMock)
    c.account, c.headers = {"CANO": "0", "ACNT_PRDT_CD": "01"}, {}
    calls = []

    class Reply:
        status_code, headers = 200, {}

        def json(self):
            return reply(len(calls))

    def request(method, url, **kw):
        calls.append((method, url))
        return Reply()
    monkeypatch.setattr(kis.requests, "request", request)
    monkeypatch.setattr(kis.time, "sleep", lambda s: None)
    return c, calls


def test_client_only_talks_to_the_mock_server(monkeypatch):
    c, calls = make_client(monkeypatch, lambda n: {"rt_cd": "0", "output": {"ODNO": "1"}})
    assert c.order("buy", "005930", 1, 1000) == "1"
    assert calls[0][1].startswith("https://openapivts.koreainvestment.com:29443/")
    with pytest.raises(kis.KisError):
        c._call("POST", "/x", "TTTC0012U", {})
    assert len(calls) == 1 and "openapi.koreainvestment.com" not in inspect.getsource(kis)


def test_rate_limited_order_is_retried_but_unclear_reply_is_not(monkeypatch):
    c, calls = make_client(monkeypatch, lambda n: {"rt_cd": "1", "msg_cd": kis.RATE_LIMIT} if n < 3
                           else {"rt_cd": "0", "output": {"ODNO": "7"}})
    assert c.order("sell", "005930", 1) == "7" and len(calls) == 3
    c, calls = make_client(monkeypatch, lambda n: {})
    with pytest.raises(kis.KisUnknown):
        c.order("sell", "005930", 1)
    assert len(calls) == 1


@pytest.mark.parametrize("text,expected", [("12345678", "01"), ("12345678-01", "01"), ("1234567", None), ("1234-abcd", None)])
def test_account_format(monkeypatch, tmp_path, text, expected):
    env = tmp_path / ".env"
    env.write_text(f"KIS_MOCK_APP_KEY=a\nKIS_MOCK_APP_SECRET=b\nKIS_MOCK_ACCOUNT={text}\n", encoding="utf-8")
    monkeypatch.setattr(kis, "ENV_FILE", env)
    if expected:
        assert kis.credentials()["cano"] == "12345678" and kis.credentials()["prod"] == expected
    else:
        with pytest.raises(kis.KisError):
            kis.credentials()
