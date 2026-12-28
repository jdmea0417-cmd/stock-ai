import json
import msvcrt
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import dashboard as d  # noqa: E402
from kis import KisError  # noqa: E402

NOON = datetime(2026, 12, 28, 12, 0)
MINE = {"time": "2026-12-28T09:03:27", "ticker": "000660", "side": "buy", "qty": "10", "limit": "1010", "ref_price": "1000",
        "status": "accepted", "why": ""}
FILL = {"ticker": "000660", "side": "buy", "qty": 10, "filled": 4, "price": 1000.0, "rejected": 0, "name": "하이닉스", "time": "090330"}


class Broker:
    calls = 0

    def orders_on(self, day):
        Broker.calls += 1
        return [dict(FILL)]

    def balance(self):
        return {"total": 100_007, "cash": 96_000, "held": {"000660": {"name": "하이닉스", "qty": 4, "sellable": 4, "price": 1000, "avg": 1000.0}}}


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "PAPER", tmp_path)
    monkeypatch.setattr(d, "MARKET", tmp_path)
    monkeypatch.setattr(d, "task_registered", lambda: True)
    (tmp_path / "logs").mkdir()
    pd.DataFrame({"close": 1.0}, index=pd.to_datetime(["2026-12-23", "2026-12-24"])).to_parquet(tmp_path / "KS200.parquet")
    pd.DataFrame([MINE]).to_csv(tmp_path / "orders.csv", index=False)
    Broker.calls = 0
    return tmp_path


def settle(viewer):
    for _ in range(200):
        if not viewer.loading:
            return
        time.sleep(0.01)
    raise AssertionError("조회가 끝나지 않음")


@pytest.mark.parametrize("filled,rejected,live,state", [
    (10, 0, True, "filled"), (4, 0, True, "partial"), (0, 0, True, "waiting"),
    (4, 0, False, "partial_end"), (0, 0, False, "unfilled_end"), (0, 10, True, "rejected")])
def test_order_state(filled, rejected, live, state):
    row, = d.merge_orders([MINE], [FILL | {"filled": filled, "rejected": rejected}], live)
    assert (row["state"], row["filled"], row["limit"]) == (state, filled, 1010)


def test_orders_that_do_not_match_are_not_hidden():
    assert d.merge_orders([MINE], None, True)[0]["state"] == "unchecked"
    assert d.merge_orders([MINE], [], True)[0]["state"] == "missing"
    assert d.merge_orders([MINE | {"status": "rejected", "why": "x"}], [], True)[0]["state"] == "rejected"
    row, = d.merge_orders([], [FILL], True)
    assert "기록에 없는" in row["why"] and row["time"] == "09:03"


def test_expected_balance_counts_only_the_unfilled_part():
    account = Broker().balance() | {"total": 100_000}
    e = d.expected(account, d.merge_orders([MINE], [FILL], True))
    assert e["count"] == 1 and e["cash"] == round(96_000 - 6 * 1010 * 1.00015) and e["stocks"] == 4_000 + 6_000
    done = d.expected(account, d.merge_orders([MINE], [FILL], False))  # 장이 끝나면 남은 주문은 사라진다
    assert done == {"count": 0, "cash": 96_000, "stocks": 4_000, "total": 100_000}
    sell = d.expected(account, d.merge_orders([MINE | {"side": "sell", "qty": "4", "limit": "0"}],
                                              [FILL | {"side": "sell", "qty": 4, "filled": 1}], True))
    assert (sell["cash"], sell["stocks"]) == (99_000, 1_000)


def test_refresh_then_keeps_result_for_next_start(folder):
    v = d.Viewer(Broker)
    assert v.state(None, NOON)["account"] is None
    settle(v)
    s = v.state(None, NOON)
    assert s["orders"][0]["state"] == "partial" and s["account"]["stocks"] == 4_000 and s["expected"]["count"] == 1
    again = d.Viewer(Broker)
    assert again.seen["account"]["total"] == 100_000


def test_does_not_query_while_orders_are_being_sent(folder):
    with (folder / "lock").open("w") as f:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        v = d.Viewer(Broker)
        s = v.state(None, NOON)
        v.refresh("2026-12-28", NOON, force=True)
        assert not v.loading and Broker.calls == 0 and s["auto"]["running"]
    assert not d.paper_running()


def test_does_not_query_while_auto_run_is_waiting_for_the_open(folder):
    (folder / "logs" / "2026-12-28.log").write_text("[08:50:01] update_data.py", encoding="utf-8")
    now = datetime.fromtimestamp((folder / "logs" / "2026-12-28.log").stat().st_mtime)
    log = folder / "logs" / f"{now:%Y-%m-%d}.log"
    log.write_text("[08:50:01] update_data.py", encoding="utf-8")
    assert d.auto_running(now)
    (folder / "last_done.txt").write_text(f"{now:%Y-%m-%d}")
    assert not d.auto_running(now)


def test_failure_is_shown_and_old_result_kept():
    v = d.Viewer(Broker)
    v.state(None, NOON), settle(v)

    def broken():
        raise KisError("점검 중")
    v.broker = broken
    v.refresh("2026-12-28", NOON), settle(v)
    s = v.state(None, NOON)
    assert "점검 중" in s["error"] and s["account"]["total"] == 100_000


def test_stale_rules():
    v = d.Viewer(Broker)
    v.seen |= {"at": "2026-12-28T15:40:00", "account": Broker().balance()}
    assert not v.stale("2026-12-28", datetime(2026, 12, 28, 23, 0))
    assert not v.stale("2026-12-29", datetime(2026, 12, 29, 8, 0))
    assert v.stale("2026-12-29", datetime(2026, 12, 29, 9, 30))
    assert v.stale("2026-12-28", datetime(2026, 12, 29, 8, 0))  # 전날 체결 결과를 아직 받지 않음
    v.seen["at"] = "2026-12-28T12:00:00"
    assert v.stale("2026-12-28", datetime(2026, 12, 28, 23, 0))


def test_rebalance_countdown(folder):
    (folder / "state.json").write_text('{"last_rebalance": "2026-12-28"}')
    assert d.rebalance_info(NOON)["left"] == 5
    assert d.rebalance_info(datetime(2026, 12, 29, 8, 0))["left"] == 4


def test_auto_info(folder):
    a = d.auto_info(datetime(2027, 1, 1, 12, 0), True)  # 금요일 낮
    assert a["next"] == "2027-01-04 08:50" and not a["done"]
    (folder / "STOP").write_text("이유", encoding="utf-8")
    (folder / "logs" / "2026-12-28.log").write_text("오늘은 주문하지 않습니다: 휴장일로 보입니다\n", encoding="utf-8")
    a = d.auto_info(NOON, True)
    assert a["stop"] == "이유" and "휴장일" in a["problem"]


def test_page_is_read_only_and_local(folder):
    code = Path(d.__file__).read_text(encoding="utf-8")
    assert not re.search(r"\.order\(|paper\.|import paper|order-cash", code)
    server = d.Server(("127.0.0.1", 0), d.Handler)
    d.Handler.viewer = d.Viewer(Broker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def status(path, method="GET", **headers):
        try:
            return urllib.request.urlopen(urllib.request.Request(base + path, method=method, headers=headers), timeout=5).status
        except urllib.error.HTTPError as exc:
            return exc.code
    try:
        assert status("/") == 200 and status("/api/state?day=../../.env") == 200
        assert status("/", Host="evil.example") == 403
        assert status("/api/refresh", "POST") == 404 and status("/api/refresh", "POST", **{"X-Dashboard": "1"}) == 200
        assert status("/.env") == 404
        settle(d.Handler.viewer)
        assert "token" not in json.dumps(json.load(urllib.request.urlopen(base + "/api/state", timeout=5)))
        assert d.already_running(server.server_address[1])
        with pytest.raises(OSError):
            d.Server(("127.0.0.1", server.server_address[1]), d.Handler)
    finally:
        server.shutdown()
        server.server_close()
