"""모의투자 주문. 규칙과 안전장치는 README 의 '모의투자 운영 규칙'에 정했다.

    python src/paper.py --offline    # 증권사에 접속하지 않고 1억원으로 새로 시작한다면 무엇을 살지 본다
    python src/paper.py              # 계좌를 읽어 오늘 할 일을 보여 준다 (주문하지 않음)
    python src/paper.py --send       # 모의투자 계좌에 주문한다 (09:01 이후)
"""
import argparse
import json
import msvcrt
import sys
import time
from datetime import datetime

import pandas as pd

from backtest import KEEP_FRACTION, N_HOLD
from config import HORIZON, MARKET, PAPER
from kis import KisError, KisMock, KisUnknown
from live import MIN_SCORES, SIGNAL

STATE = PAPER / "state.json"
LOG = PAPER / "orders.csv"
EQUITY = PAPER / "equity.csv"
STOP = PAPER / "STOP"
LOCK = PAPER / "lock"
EXIT_NOT_READY, EXIT_HALT = 3, 4  # auto.py 가 다시 시도할지 정할 때 쓴다
OPEN_AT, CLOSE_AT = "09:01", "15:15"
LIMIT_UP = 1.01          # 살 때는 현재가보다 1% 높은 지정가
MAX_WEIGHT = 1.5         # 한 종목 매수 한도: 평가액/40 의 1.5배
MAX_DROP = 0.20
MAX_REJECTS = 3
FILL_WAIT = 60           # 매도 체결을 기다리는 시간(초)


class Halt(RuntimeError):
    """사람이 확인하기 전에는 주문하면 안 되는 상황. STOP 파일을 만든다."""


class NotReady(RuntimeError):
    """오늘은 주문할 수 없지만 다음 날 저절로 풀리는 상황 (휴장일, 데이터 미갱신)."""


def tick(price: float) -> int:
    for below, size in ((2000, 1), (5000, 5), (20000, 10), (50000, 50), (200000, 100), (500000, 500)):
        if price < below:
            return size
    return 1000


def limit_price(price: int) -> int:
    top = price * LIMIT_UP
    return int(top // tick(top) * tick(top))


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")


def add_row(path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8")


def load_signal(today: str) -> pd.DataFrame:
    if not SIGNAL.exists():
        raise NotReady("순위 파일이 없습니다. update_data.py 와 live.py 를 먼저 실행하세요.")
    s = pd.read_parquet(SIGNAL)
    last = pd.read_parquet(MARKET / "KS200.parquet").index[-1]
    if s["made"].iloc[0][:10] != today:
        raise NotReady(f"순위가 오늘 만든 것이 아닙니다 ({s['made'].iloc[0][:10]})")
    if s["date"].iloc[0] != last or last >= pd.Timestamp(today):
        raise NotReady(f"순위의 기준일({s['date'].iloc[0].date()})이 직전 거래일이 아닙니다")
    if (pd.Timestamp(today) - last).days > 11 or len(s) < MIN_SCORES:
        raise NotReady(f"데이터가 오래됐거나 점수가 부족합니다 ({last.date()}, {len(s)}개)")
    return s


def days_since(day: str) -> int:
    """day 의 주문 뒤로 지난 거래일 수 (오늘 포함)."""
    calendar = pd.read_parquet(MARKET / "KS200.parquet").index
    return int((calendar >= pd.Timestamp(day)).sum())


def to_sell(signal: pd.DataFrame, held: set, members: set) -> list[str]:
    """지수에서 빠졌거나 순위가 상위 50% 밖으로 밀린 종목. 점수가 없는 날(거래정지)에는 그대로 둔다."""
    rank = signal.set_index("ticker")["rank"]
    cut = KEEP_FRACTION * len(signal)
    return sorted(t for t in held if t not in members or (t in rank.index and rank[t] > cut))


def to_buy(signal: pd.DataFrame, occupied: set, skip: set) -> list[str]:
    """빈자리만큼 순위가 높은 것부터. occupied 에는 못 판 종목과 이미 주문한 매수도 들어간다."""
    room = max(N_HOLD - len(occupied), 0)
    return [t for t in signal.sort_values("rank")["ticker"] if t not in occupied | skip][:room]


def budget(cash: float, total: float, count: int) -> float:
    return min(cash / count, total / N_HOLD * MAX_WEIGHT)


def current_members() -> set:
    u = pd.read_csv(PAPER.parent / "universe_kospi200.csv", dtype={"ticker": str})
    return set(u.loc[u["date"] == u["date"].max(), "ticker"])


def market_is_open(broker, signal: pd.DataFrame) -> bool:
    """오늘이 거래일이면 기준가가 직전 거래일 종가와 같다. 휴장일에는 기준가가 그 전날 것에 머문다."""
    sample = signal.sort_values("rank").head(3)
    return any(broker.quote(t)["base"] == round(c) for t, c in zip(sample["ticker"], sample["close"]))


class Session:
    """하루의 주문. 모든 주문은 보내기 전에 기록해서, 중간에 멈춰도 같은 종목을 두 번 주문하지 않는다."""

    def __init__(self, broker, state: dict, today: str, send: bool):
        self.broker, self.state, self.today, self.send = broker, state, today, send
        self.sent = state.get("sent", {}).get(today, {})
        self.rejects = 0

    def ordered(self) -> dict:
        """오늘 주문한 종목 -> 방향. 증권사 기록과 내 기록을 합친다."""
        mine = {t: o["side"] for t, o in self.sent.items() if o["status"] != "rejected"}
        return {**mine, **{o["ticker"]: o["side"] for o in self.broker.orders_today() if not o["rejected"]}}

    def _record(self, ticker: str, order: dict) -> None:
        self.sent[ticker] = order
        self.state["sent"] = {self.today: self.sent}
        save_state(self.state)

    def order(self, side: str, ticker: str, qty: int, price: int, ref: int) -> None:
        print(f"  {'매수' if side == 'buy' else '매도'} {ticker} {qty}주 " + (f"지정가 {price:,}원" if price else "시장가"))
        if not self.send:
            return
        if STOP.exists():
            raise Halt("STOP 파일이 생겨 주문을 멈춥니다")
        order = {"side": side, "qty": qty, "status": "sending"}
        self._record(ticker, order)
        try:
            order["no"] = self.broker.order(side, ticker, qty, price)
            order["status"], self.rejects = "accepted", 0
        except KisError as exc:
            order["status"], order["why"] = "rejected", str(exc)
            self.rejects += 1
            print(f"    거부: {exc}")
        except KisUnknown as exc:  # 들어갔을 수도 있으므로 다시 보내지 않는다
            order["status"], order["why"] = "unknown", str(exc)
            print(f"    응답 없음({exc}): 다시 보내지 않습니다")
        self._record(ticker, order)
        add_row(LOG, {"time": datetime.now().isoformat(timespec="seconds"), "ticker": ticker, "side": side,
                      "qty": qty, "limit": price, "ref_price": ref, "status": order["status"], "why": order.get("why", "")})
        if self.rejects >= MAX_REJECTS:
            why = f"주문이 {self.rejects}번 연속 거부됐습니다: {order.get('why')}"
            if all(o["status"] == "rejected" for o in self.sent.values()):
                raise NotReady(why + " (받아들여진 주문이 하나도 없습니다. 휴장일인지 확인하세요)")
            raise Halt(why)

    def wait_for_sells(self) -> None:
        for _ in range(FILL_WAIT // 5):
            time.sleep(5)
            if all(o["filled"] >= o["qty"] or o["rejected"] for o in self.broker.orders_today() if o["side"] == "sell"):
                return
        print("  아직 안 팔린 종목이 있습니다. 그 자리는 비우지 않고 진행합니다.")

    def rebalance(self, signal: pd.DataFrame, members: set) -> None:
        account = self.broker.balance()
        done = self.ordered()
        sells = [t for t in to_sell(signal, set(account["held"]), members) if t not in done]
        print(f"매도 {len(sells)}종목")
        for t in sells:
            h = account["held"][t]
            if h["sellable"] > 0:
                self.order("sell", t, h["sellable"], 0, h["price"])
        cash, occupied = account["cash"], set(account["held"])
        if self.send:
            if any(side == "sell" for side in self.ordered().values()):
                self.wait_for_sells()
            account = self.broker.balance()
            done = self.ordered()
            occupied = set(account["held"]) | {t for t, side in done.items() if side == "buy"}
            cash = account["cash"]
        else:
            occupied -= set(sells)
            cash += sum(account["held"][t]["qty"] * account["held"][t]["price"] for t in sells)
        buys = to_buy(signal, occupied, set(done))
        print(f"매수 {len(buys)}종목, 쓸 수 있는 현금 {cash:,}원")
        if not buys:
            return
        if self.send:
            top = self.broker.quote(buys[0])["price"]
            cash = min(cash, self.broker.buyable_cash(buys[0], limit_price(top)))
        each = budget(cash, account["total"], len(buys))
        for t in buys:
            q = self.broker.quote(t)
            if q["price"] <= 0 or q["base"] <= 0 or abs(q["price"] / q["base"] - 1) >= 0.295:
                print(f"  건너뜀 {t}: 거래정지 또는 상·하한가")
                continue
            price = limit_price(q["price"])
            qty = int(min(each, cash) // (price * 1.0002))
            if qty < 1:
                print(f"  건너뜀 {t}: 한 주({price:,}원)가 종목당 금액({each:,.0f}원)보다 비쌈")
                continue
            cash -= int(qty * price * 1.0002) + 1
            self.order("buy", t, qty, price, q["open"] or q["price"])


def check_equity(state: dict, total: int) -> None:
    before = state.get("last_total")
    if total <= 0:
        raise Halt("평가액이 0원입니다. 모의투자 계좌를 확인하세요")
    if before and total < before * (1 - MAX_DROP):
        raise Halt(f"평가액이 {before:,}원에서 {total:,}원으로 {1 - total / before:.0%} 줄었습니다")


def run(broker, send: bool, now: datetime) -> None:
    today = now.date().isoformat()
    if STOP.exists():
        raise Halt(f"STOP 파일이 있습니다: {STOP.read_text(encoding='utf-8').strip()}")
    signal, state = load_signal(today), load_state()
    account = broker.balance()
    print(f"평가액 {account['total']:,}원, 현금 {account['cash']:,}원, 보유 {len(account['held'])}종목")
    check_equity(state, account["total"])
    last = state.get("last_rebalance")
    if last and last != today and days_since(last) < HORIZON:
        print(f"오늘은 교체일이 아닙니다 (마지막 교체 {last}, {days_since(last)}거래일 지남)")
    else:
        if send and not OPEN_AT <= now.strftime("%H:%M") <= CLOSE_AT:
            raise NotReady(f"주문은 {OPEN_AT}~{CLOSE_AT} 에만 보냅니다")
        if send and not market_is_open(broker, signal):
            raise NotReady("휴장일로 보입니다")
        session = Session(broker, state, today, send)
        session.rebalance(signal, current_members())
        if send and any(o["status"] != "rejected" for o in session.sent.values()):
            state["last_rebalance"] = today
            save_state(state)
    if send:
        account = broker.balance()
        state["last_total"] = account["total"]
        save_state(state)
        index = pd.read_parquet(MARKET / "KS200.parquet")["close"]
        add_row(EQUITY, {"time": now.isoformat(timespec="seconds"), "total": account["total"], "cash": account["cash"],
                         "holdings": len(account["held"]), "ks200_prev_close": index.iloc[-1]})
        print(f"기록했습니다. 평가액 {account['total']:,}원, 보유 {len(account['held'])}종목")


class Offline:
    """증권사 없이 직전 종가로 계획만 볼 때 쓴다."""

    def __init__(self, cash: int):
        self.cash = cash
        self.close = pd.read_parquet(SIGNAL).set_index("ticker")["close"]

    def balance(self):
        return {"total": self.cash, "cash": self.cash, "held": {}}

    def orders_today(self):
        return []

    def quote(self, ticker):
        price = int(self.close[ticker])
        return {"price": price, "open": price, "base": price}


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--send", action="store_true", help="모의투자 계좌에 실제로 주문을 보낸다")
    mode.add_argument("--offline", type=int, nargs="?", const=100_000_000, metavar="원", help="접속하지 않고 계획만")
    args = parser.parse_args()
    PAPER.mkdir(parents=True, exist_ok=True)
    try:
        if args.offline:
            Session(Offline(args.offline), {}, datetime.now().date().isoformat(), False).rebalance(
                load_signal(datetime.now().date().isoformat()), current_members())
            return
        with LOCK.open("w") as lock:  # 자동 실행과 직접 실행이 겹치지 않게 한다. 프로그램이 끝나면 저절로 풀린다
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise NotReady("다른 창에서 이미 실행 중입니다") from None
            run(KisMock(), args.send, datetime.now())
        if not args.send:
            print("계획만 보여 드렸습니다. 주문은 보내지 않았습니다.")
    except Halt as exc:
        if args.send and not STOP.exists():
            STOP.write_text(f"{datetime.now():%Y-%m-%d %H:%M} {exc}", encoding="utf-8")
        print(f"멈춤: {exc}")
        sys.exit(EXIT_HALT)
    except NotReady as exc:
        print(f"오늘은 주문하지 않습니다: {exc}")
        sys.exit(EXIT_NOT_READY)
    except (KisError, KisUnknown) as exc:
        sys.exit(f"증권사 연결 문제: {exc}")


if __name__ == "__main__":
    main()
