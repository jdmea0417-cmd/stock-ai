"""평일 08:50 과 Windows 로그인 때 작업 스케줄러가 실행한다. 하루에 한 번만 끝까지 돈다.

데이터 갱신 -> 순위 -> 09:01 까지 기다림 -> 모의 주문.

그달의 첫 실행이면 주문이 끝난 뒤 새로 학습한다. 새 모델은 다음 거래일부터 쓴다.

    python src/auto.py --dry   # 기다리지 않고 계획까지만 (주문하지 않음)

기록은 data/paper/logs/날짜.log 에 남고, 문제가 있을 때만 알림 창을 띄운다.
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from config import PAPER, ROOT
from paper import EXIT_NOT_READY, OPEN_AT, CLOSE_AT

PYTHON = str(Path(sys.executable).with_name("python.exe"))
START_AT = "08:50"
DONE = PAPER / "last_done.txt"
TRIES, WAIT = 3, 120  # 접속이 안 되면 2분 간격으로 세 번. 주문은 다시 실행해도 겹치지 않는다


def skip_reason(now: datetime, done: str) -> str | None:
    if now.weekday() >= 5:
        return "주말"
    if f"{now:%H:%M}" < START_AT:
        return f"{START_AT} 전 (그때 다시 시작됨)"
    if f"{now:%H:%M}" > CLOSE_AT:
        return "장이 끝난 시각"
    if done == f"{now:%Y-%m-%d}":
        return "오늘은 이미 실행함"
    return None


def step(log, script: str, *args: str) -> int:
    code = 1
    for i in range(TRIES):
        print(f"\n[{datetime.now():%H:%M:%S}] {script} {' '.join(args)}", file=log, flush=True)
        code = subprocess.run([PYTHON, f"src/{script}", *args], cwd=ROOT, stdout=log, stderr=log,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
                              creationflags=subprocess.CREATE_NO_WINDOW).returncode
        if code != 1 or i == TRIES - 1:  # 1 은 접속 문제나 예상 못 한 오류
            break
        time.sleep(WAIT)
    print(f"[{datetime.now():%H:%M:%S}] 종료 코드 {code}", file=log, flush=True)
    return code


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry", action="store_true")
    dry = parser.parse_args().dry
    folder = PAPER / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y-%m-%d}{'-dry' if dry else ''}.log"
    with path.open("a", encoding="utf-8") as log:
        reason = None if dry else skip_reason(datetime.now(), DONE.read_text().strip() if DONE.exists() else "")
        if reason:
            print(f"\n[{datetime.now():%H:%M:%S}] 실행하지 않음: {reason}", file=log)
            return 0
        code, name = 0, ""
        for name in ("update_data.py", "live.py"):
            code = step(log, name)
            if code:
                break
        if not code:
            name = "paper.py"
            while not dry and f"{datetime.now():%H:%M}" < OPEN_AT:
                time.sleep(5)
            code = step(log, name, *([] if dry else ["--send"]))
            if code == 0 and not dry:
                DONE.write_text(f"{datetime.now():%Y-%m-%d}")
            if code in (0, EXIT_NOT_READY) and not dry:
                trained = step(log, "live.py", "--monthly")
                if trained:
                    code, name = trained, "재학습"
    if code not in (0, EXIT_NOT_READY) and not dry:
        ctypes.windll.user32.MessageBoxW(
            0, f"모의투자 자동 실행이 {name} 에서 멈췄습니다.\n기록: {path}", "stock-ai 모의투자", 0x30 | 0x40000)
    return code


if __name__ == "__main__":
    sys.exit(main())
