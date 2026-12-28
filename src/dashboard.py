"""모의투자 현황 화면. dashboard.cmd 를 두 번 클릭하면 브라우저로 열린다.

조회만 한다. 주문을 내거나 바꾸는 기능은 없다. 이 PC 에서만 접속되고, 창을 닫으면 10분쯤 뒤 저절로 끝난다.
증권사 응답이 느려서(한 번에 10초 이상) 마지막 결과를 먼저 보여 주고 뒤에서 새로 조회한다.
자동 주문이 도는 동안에는 조회하지 않는다.
"""
import argparse
import csv
import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from config import HORIZON, MARKET, PAPER
from kis import KisError, KisMock, KisUnknown

APP, PORT = "stock-ai-dashboard", 8420
PAGE = Path(__file__).with_name("dashboard.html")
TASK = "stock-ai mock trading"
START_CASH = 100_000_000
FEE = 0.00015                    # 매수 수수료 (첫 주문의 실제 차감액과 일치)
OPEN, CLOSE, FINAL, AUTO_AT = "09:00", "15:30", "15:35", "08:50"
FRESH = 180                      # 장중에는 3분마다 새로 조회한다(초)
RETRY = 60                       # 조회가 실패하면 이만큼 쉬었다 다시 한다
BUSY = 900                       # 자동 실행 기록이 이 안에 바뀌었으면 아직 도는 중으로 본다
IDLE = 20                        # 30초 단위. 10분 동안 접속이 없으면 끝낸다


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip() if path.exists() else ""


def market_open(now: datetime) -> bool:
    return now.weekday() < 5 and OPEN <= f"{now:%H:%M}" < CLOSE


def last_close(now: datetime) -> datetime:
    """체결이 확정된 가장 최근 시각. 공휴일은 따지지 않는다."""
    at = datetime.combine(now.date(), datetime.strptime(FINAL, "%H:%M").time())
    while at > now or at.weekday() >= 5:
        at -= timedelta(days=1)
    return at


def paper_running() -> bool:
    """주문 프로그램이 잠금 파일을 잡고 있으면 읽을 수 없다."""
    try:
        with (PAPER / "lock").open("rb") as f:
            f.read(1)
    except FileNotFoundError:
        return False
    except PermissionError:
        return True
    return False


def auto_running(now: datetime) -> bool:
    if paper_running():
        return True
    log = PAPER / "logs" / f"{now:%Y-%m-%d}.log"
    if read_text(PAPER / "last_done.txt") == f"{now:%Y-%m-%d}" or "update_data.py" not in read_text(log):
        return False
    return now.timestamp() - log.stat().st_mtime < BUSY


def auto_info(now: datetime, registered: bool | None) -> dict:
    today = f"{now:%Y-%m-%d}"
    done = read_text(PAPER / "last_done.txt") == today
    found = re.findall(r"^(?:멈춤|오늘은 주문하지 않습니다|증권사 연결 문제): .*$",
                       read_text(PAPER / "logs" / f"{today}.log"), re.M)
    nxt = now
    if done or f"{now:%H:%M}" >= AUTO_AT:
        nxt += timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return {"registered": registered, "done": done, "running": auto_running(now), "stop": read_text(PAPER / "STOP"),
            "problem": found[-1] if found and not done else "", "next": f"{nxt:%Y-%m-%d} {AUTO_AT}"}


def rebalance_info(now: datetime) -> dict:
    state = json.loads(read_text(PAPER / "state.json") or "{}")
    last = state.get("last_rebalance")
    if not last:
        return {"last": None, "left": None}
    days = pd.read_parquet(MARKET / "KS200.parquet").index
    start = max(days[-1].date() + timedelta(days=1), date.fromisoformat(last))
    passed = int((days >= pd.Timestamp(last)).sum())
    if start < now.date():  # 아직 받지 않은 날. 공휴일을 모르므로 어림이다
        passed += int(np.busday_count(start, now.date()))
    return {"last": last, "left": max(HORIZON - passed, 0)}


def my_orders() -> dict[str, list[dict]]:
    path, days = PAPER / "orders.csv", {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                days.setdefault(r["time"][:10], []).append(r)
    return days


def equity() -> list[dict]:
    path, by_day = PAPER / "equity.csv", {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                by_day[r["time"][:10]] = {"day": r["time"][:10], "total": int(r["total"]), "cash": int(r["cash"])}
    return [by_day[d] for d in sorted(by_day)]


def merge_orders(mine: list[dict], fills: list[dict] | None, live: bool) -> list[dict]:
    """내 주문 기록에 증권사의 체결 결과를 붙인다. live 이면 안 된 수량이 아직 체결될 수 있다."""
    left, out = list(fills or []), []
    for m in mine:
        row = {"time": m["time"][11:16], "ticker": m["ticker"], "name": "", "side": m["side"], "qty": int(m["qty"]),
               "limit": int(float(m["limit"] or 0)), "filled": None, "price": 0, "why": m["why"], "state": "unchecked"}
        hit = next((f for f in left if (f["ticker"], f["side"]) == (m["ticker"], m["side"])), None)
        if m["status"] == "rejected":
            row |= {"state": "rejected", "filled": 0}
        elif hit:
            left.remove(hit)
            row |= result(hit, live)
        elif fills is not None:
            row["state"] = "missing"
        out.append(row)
    for f in left:  # 프로그램이 아니라 앱이나 홈페이지에서 직접 낸 주문
        t = f.get("time", "")
        out.append({"time": f"{t[:2]}:{t[2:4]}" if len(t) >= 4 else "", "ticker": f["ticker"], "side": f["side"], "qty": f["qty"],
                    "limit": 0, "why": "프로그램 기록에 없는 주문"} | result(f, live))
    return out


def result(f: dict, live: bool) -> dict:
    if f["rejected"]:
        state = "rejected"
    elif f["filled"] >= f["qty"]:
        state = "filled"
    elif live:
        state = "partial" if f["filled"] else "waiting"
    else:
        state = "partial_end" if f["filled"] else "unfilled_end"
    return {"name": f.get("name", ""), "filled": f["filled"], "price": f["price"], "state": state}


def expected(account: dict, orders: list[dict]) -> dict:
    """대기 중인 주문이 지정가에 모두 체결됐을 때의 현금과 주식."""
    cash, stocks, count = account["cash"], account["total"] - account["cash"], 0
    for o in orders:
        if o["state"] not in ("partial", "waiting"):
            continue
        rest, count = o["qty"] - o["filled"], count + 1
        now = account["held"].get(o["ticker"], {}).get("price") or o["limit"] or o["price"]
        if o["side"] == "buy":
            cash -= rest * (o["limit"] or now) * (1 + FEE)
            stocks += rest * now
        else:
            cash += rest * now
            stocks -= rest * now
    return {"count": count, "cash": round(cash), "stocks": round(stocks), "total": round(cash + stocks)}


class Viewer:
    """마지막 조회 결과를 들고 있으면서 필요할 때 뒤에서 새로 조회한다."""

    def __init__(self, broker=KisMock, file: Path | None = None):
        self.broker, self.file = broker, file or PAPER / "view.json"
        self.guard, self.loading, self.error, self.tried = threading.Lock(), False, "", 0.0
        self.registered = None
        try:
            self.seen = json.loads(read_text(self.file) or "{}")
        except ValueError:
            self.seen = {}
        self.seen.setdefault("fills", {})

    def stale(self, day: str, now: datetime) -> bool:
        at = self.seen.get("at")
        if not at or self.missing(day, now):
            return True
        at = datetime.fromisoformat(at)
        return (now - at).total_seconds() > FRESH if market_open(now) else at < last_close(now)

    def missing(self, day: str, now: datetime) -> bool:
        """지난 날짜의 확정된 체결 결과를 아직 받지 않았다."""
        got = self.seen["fills"].get(day)
        return day < f"{now:%Y-%m-%d}" and (not got or got["at"] < f"{day}T{FINAL}")

    def refresh(self, day: str, now: datetime, force: bool = False) -> None:
        wait = 10 if force else RETRY if self.error else 0
        with self.guard:
            if self.loading or time.monotonic() - self.tried < wait or auto_running(now):
                return
            self.loading = True
        threading.Thread(target=self._fetch, args=(day, now), daemon=True).start()

    def _fetch(self, day: str, now: datetime) -> None:
        error = ""
        try:
            broker, today = self.broker(), f"{now:%Y-%m-%d}"
            if self.registered is None or not self.seen.get("at"):
                self.registered = task_registered()
            fills = {today: broker.orders_on(now.date())}
            if self.missing(day, now):
                fills[day] = broker.orders_on(date.fromisoformat(day))
            account = broker.balance()
            # 증권사는 종목을 나눠 보내고 그 사이 시세가 움직인다. 합계가 아래 표와 맞도록 직접 더한다
            account["total"] = account["cash"] + sum(h["qty"] * h["price"] for h in account["held"].values())
            at = datetime.now().isoformat(timespec="seconds")
            seen = {"at": at, "account": account,
                    "fills": self.seen["fills"] | {d: {"at": at, "rows": rows} for d, rows in fills.items()}}
            temp = self.file.with_suffix(".tmp")
            temp.write_text(json.dumps(seen, ensure_ascii=False), encoding="utf-8")
            os.replace(temp, self.file)
            self.seen = seen
        except (KisError, KisUnknown) as exc:
            error = f"증권사 조회 실패: {exc}"
        except Exception as exc:  # 화면이 '조회 중'에 머물지 않게 한다
            error = f"조회 중 오류: {type(exc).__name__}"
        with self.guard:
            self.error, self.loading, self.tried = error, False, time.monotonic()

    def state(self, day: str | None, now: datetime) -> dict:
        today, mine = f"{now:%Y-%m-%d}", my_orders()
        days = sorted(set(mine) | {d for d, f in self.seen["fills"].items() if f["rows"]}, reverse=True)
        day = day if day in days else days[0] if days else today
        if self.stale(day, now):
            self.refresh(day, now)
        account, fills = self.seen.get("account"), self.seen["fills"]
        live = market_open(now)

        def orders_of(d: str) -> list[dict]:
            return merge_orders(mine.get(d, []), fills[d]["rows"] if d in fills else None, d == today and live)

        orders = orders_of(day)
        names = {f["ticker"]: f.get("name", "") for d in fills.values() for f in d["rows"]}
        names |= {t: h["name"] for t, h in (account or {}).get("held", {}).items()}
        for o in orders:
            o["name"] = o["name"] or names.get(o["ticker"], "")
        return {"now": now.isoformat(timespec="seconds"), "at": self.seen.get("at"), "loading": self.loading,
                "error": self.error, "market_open": live, "start_cash": START_CASH, "days": days, "day": day,
                "orders": orders, "account": account and {
                    "total": account["total"], "cash": account["cash"], "stocks": account["total"] - account["cash"]},
                "expected": account and expected(account, orders_of(today)),
                "holdings": [{"ticker": t, **{k: h.get(k, 0) for k in ("name", "qty", "avg", "price")}}
                             for t, h in (account or {}).get("held", {}).items()],
                "equity": equity(), "auto": auto_info(now, self.registered), "rebalance": rebalance_info(now)}


def task_registered() -> bool:
    return subprocess.run(["schtasks", "/query", "/tn", TASK], capture_output=True,
                          creationflags=subprocess.CREATE_NO_WINDOW).returncode == 0


class Handler(BaseHTTPRequestHandler):
    viewer: Viewer
    idle = 0

    def do_GET(self):
        url = urlparse(self.path)
        if not self.local():
            return
        if url.path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/ping":
            self.reply(json.dumps({"app": APP}).encode())
        elif url.path == "/api/state":
            self.send_state(url)
        else:
            self.send_error(404)

    def do_POST(self):
        """'새로 조회' 단추. 다른 사이트가 몰래 부르지 못하게 전용 헤더를 확인한다."""
        url = urlparse(self.path)
        if not self.local():
            return
        if url.path != "/api/refresh" or self.headers.get("X-Dashboard") != "1":
            self.send_error(404)
            return
        now = datetime.now()
        self.viewer.refresh(self.day(url) or f"{now:%Y-%m-%d}", now, force=True)
        self.send_state(url)

    @staticmethod
    def day(url) -> str | None:
        day = parse_qs(url.query).get("day", [""])[0]
        return day if re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) else None

    def send_state(self, url) -> None:
        self.reply(json.dumps(self.viewer.state(self.day(url), datetime.now()), ensure_ascii=False).encode())

    def local(self) -> bool:
        port = self.server.server_address[1]
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            Handler.idle = 0
            return True
        self.send_error(403)
        return False

    def reply(self, body: bytes, kind: str = "application/json; charset=utf-8") -> None:
        self.send_response(200)
        for key, value in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                           "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                           "Content-Security-Policy": "default-src 'self'; style-src 'unsafe-inline'; "
                                                      "script-src 'unsafe-inline'; img-src data:"}.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # pythonw 에는 출력할 창이 없다
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # Windows 에서는 True 면 같은 포트를 두 프로그램이 함께 잡는다
    daemon_threads = True


def already_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=3) as r:
            return json.load(r).get("app") == APP
    except (OSError, ValueError):
        return False


def stop_when_idle(server: Server) -> None:
    while Handler.idle < IDLE:  # 절전 중에는 세지 않도록 시각이 아니라 횟수로 잰다
        time.sleep(30)
        Handler.idle += 1
    server.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    address = f"http://127.0.0.1:{args.port}/"
    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except OSError:
        if not already_running(args.port):
            raise
        server = None
    if not args.no_browser:
        webbrowser.open(address)
    if server:
        Handler.viewer = Viewer()
        threading.Thread(target=stop_when_idle, args=(server,), daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(0, f"모의투자 현황 화면을 열지 못했습니다.\n{exc}", "stock-ai", 0x30)
        sys.exit(1)
