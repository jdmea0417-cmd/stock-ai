"""목표주가와 실적 공시로 만든 입력값 (README 8번 시험). d 일의 자료는 d+1 일 마감 기준 값부터 쓴다."""
import re

import numpy as np
import pandas as pd

from collect_analyst import EARNINGS, OPINIONS

OPINION_FEATURES = ["tp_rev_20", "tp_rev_60", "tp_breadth_60", "tp_upside"]
EARNINGS_FEATURES = ["er_yoy", "er_qoq", "er_sales", "er_react"]
ANALYST_FEATURES = OPINION_FEATURES + EARNINGS_FEATURES
UNITS = {"원": 1, "천원": 1e3, "백만원": 1e6, "억원": 1e8, "십억원": 1e9, "조원": 1e12}
MAX_AGE = 100        # 실적을 쓰는 날수 (달력 기준)
SAME_QUARTER = 45    # 앞 공시와 이 날수 안이면 같은 분기의 정정·확정 공시로 본다
TURN = {"흑자전환", "적자전환", "적자지속", "흑자지속", "적전", "흑전", "적지"}


def number(cell: str) -> float:
    s = cell.replace(",", "").replace("△", "-").replace("▲", "-").replace("%", "")
    if re.fullmatch(r"\(\d+(\.\d+)?\)", s):
        s = "-" + s[1:-1]
    return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else np.nan


def is_quarter(period: str) -> bool:
    """당기 칸의 기간 표기가 한 분기인지. 월별·연간·누적은 버린다."""
    p = re.sub(r"\s+", "", period)
    span = re.search(r"(\d{2,4})[.\-/년](\d{1,2})[.\-/월]\d{1,2}일?\)?~\(?'?(\d{2,4})[.\-/년](\d{1,2})[.\-/월]", p)
    if span:
        y1, m1, y2, m2 = map(int, span.groups())
        return (y2 % 100 - y1 % 100) * 12 + m2 - m1 == 2
    months = re.search(r"\d{2,4}[.년](\d{1,2})월?~(\d{1,2})(?![.\d])", p)  # '16.04~06
    if months:
        return int(months[2]) - int(months[1]) == 2
    return bool(re.search(r"[1-4]Q|Q[1-4]|[1-4]/4|[1-4]분기", p, re.I))


def parse(text: str) -> dict | None:
    """공시 본문에서 당기·전기·전년동기의 매출과 영업이익(원)을 읽는다. 읽을 수 없으면 None."""
    if "정정" in text[:200] or text.count("실적내용") > 1:  # 정정 공시는 고친 표가 맨 뒤에 있다
        text = text[max(text.rfind("실적내용"), 0):]
    unit = re.search(r"단위\s*:\s*([가-힣]+)", text)
    period = re.search(r"전년동기대비(.*?)매출액", text)
    if not unit or unit[1] not in UNITS or not period or not is_quarter(period[1]):
        return None
    out = {}
    for name, item in (("sales", "매출액"), ("op", "영업이익")):
        m = re.search(item + r"\s*당해실적(.*?)누계실적", text)
        cells = re.sub(r"\([^)]*(%|전환|지속)[^)]*\)", " ", m[1]).split() if m else []
        if len(cells) not in (5, 7):  # 2025년 무렵부터 흑자·적자 전환 칸이 따로 있어 7칸이다
            cells = [c for c in cells if c not in TURN]
        if len(cells) not in (5, 7):
            return None
        now, before, year_ago = cells[0], cells[1], cells[3 if len(cells) == 5 else 4]
        out |= {name: number(now), f"{name}_prev": number(before), f"{name}_yoy": number(year_ago)}
    if np.isnan(out["op"]):
        return None
    return {k: v * UNITS[unit[1]] for k, v in out.items()}


def load_earnings() -> pd.DataFrame:
    """분기 실적 공시. 같은 분기에 여러 번 공시하면 연결 기준이 개별 기준보다 우선한다."""
    raw = pd.concat([pd.read_parquet(p) for p in sorted(EARNINGS.glob("*.parquet"))], ignore_index=True)
    raw = raw[~raw["report_nm"].str.contains("월별", regex=False)]
    parsed = raw["text"].map(parse)
    df = raw.loc[parsed.notna(), ["ticker", "rcept_dt", "rcept_no", "report_nm"]].reset_index(drop=True)
    df = df.join(pd.DataFrame(parsed.dropna().tolist()))
    df["date"] = pd.to_datetime(df["rcept_dt"].astype(str))
    df["group"] = df["report_nm"].str.contains("연결", regex=False)
    df = df.sort_values(["ticker", "rcept_no"], ignore_index=True)
    new = df["ticker"].ne(df["ticker"].shift()) | (df["date"].diff().dt.days > SAME_QUARTER)
    df["cluster"] = new.cumsum()
    df["first"] = df.groupby("cluster")["date"].transform("min")
    seen_group = df.groupby("cluster")["group"].cummax()
    return df[df["group"] | ~seen_group].drop(columns=["rcept_dt", "report_nm"])


def load_opinions(ticker: str) -> pd.DataFrame:
    path = OPINIONS / f"{ticker}.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["date", "broker", "opinion", "target", "prev_close"])


def make_opinions(op: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """close 는 수정주가. 목표주가는 그날 전일 종가와의 비율로 바꿔 액면분할의 영향을 없앤다."""
    x = pd.DataFrame(np.nan, index=close.index, columns=OPINION_FEATURES)
    op = op[(op["target"] > 0) & (op["prev_close"] > 0)].copy()
    if op.empty:
        return x
    # 전일 종가 = 의견일 전 거래일의 수정 종가로 맞춘다
    at = close.index.searchsorted(op["date"]) - 1
    op = op[at >= 0]
    at = at[at >= 0]
    op["level"] = op["target"].to_numpy(float) / op["prev_close"].to_numpy(float) * close.to_numpy(float)[at]
    op = op[(op["level"] / close.to_numpy(float)[at]).between(0.2, 5)]  # 잘못 적힌 값
    if op.empty:
        return x
    op = op.sort_values("date", kind="stable").drop_duplicates(["date", "broker"], keep="last")
    prev = op.groupby("broker")[["level", "date"]].shift()
    op["rev"] = np.log(op["level"] / prev["level"]).where((op["date"] - prev["date"]).dt.days <= 365)
    use = close.index.searchsorted(op["date"], side="right")  # d 보다 뒤인 첫 거래일
    n = len(close)
    keep = use < n
    op, use = op[keep], use[keep]
    ok = op["rev"].notna().to_numpy()
    rev = op["rev"].to_numpy()
    size = pd.Series(np.bincount(use[ok], minlength=n), close.index)
    total = pd.Series(np.bincount(use[ok], rev[ok], minlength=n), close.index)
    sign = pd.Series(np.bincount(use[ok], np.sign(np.where(np.abs(rev[ok]) < 0.005, 0, rev[ok])), minlength=n), close.index)
    for w in (20, 60):
        count = size.rolling(w, min_periods=1).sum()
        x[f"tp_rev_{w}"] = total.rolling(w, min_periods=1).sum() / count.where(count > 0)
    x["tp_breadth_60"] = sign.rolling(60, min_periods=1).sum() / count.where(count > 0)
    wide = pd.DataFrame({"i": use, "broker": op["broker"].to_numpy(), "level": op["level"].to_numpy()})
    wide = wide.drop_duplicates(["i", "broker"], keep="last").pivot(index="i", columns="broker", values="level")
    wide = wide.reindex(range(n)).ffill(limit=119)
    x["tp_upside"] = wide.median(axis=1).to_numpy() / close.to_numpy(float) - 1
    return x


def make_earnings(er: pd.DataFrame, close: pd.Series, cap: pd.Series, market: pd.Series) -> pd.DataFrame:
    x = pd.DataFrame(np.nan, index=close.index, columns=EARNINGS_FEATURES)
    if er.empty:
        return x
    er = er.sort_values("rcept_no").copy()
    c, m = close.to_numpy(float), market.reindex(close.index).ffill().to_numpy(float)
    before = close.index.searchsorted(er["first"]) - 1                 # 첫 공시일 전 거래일
    after = close.index.searchsorted(er["first"], side="right")        # 첫 공시일 다음 거래일
    ok = (before >= 0) & (after < len(c))
    b, a = np.where(ok, before, 0), np.where(ok, after, 0)
    er["react"] = np.where(ok, c[a] / c[b] - m[a] / m[b], np.nan)
    left = pd.DataFrame({"day": close.index})
    r = pd.merge_asof(left, er.rename(columns={"date": "filed"}), left_on="day", right_on="filed", allow_exact_matches=False)
    r.index = close.index
    r = r.where((r["day"] - r["filed"]).dt.days <= MAX_AGE)
    cap = cap.reindex(close.index).ffill()
    x["er_yoy"] = (r["op"] - r["op_yoy"]).astype(float) / cap
    x["er_qoq"] = (r["op"] - r["op_prev"]).astype(float) / cap
    x["er_sales"] = (r["sales"].astype(float) / r["sales_yoy"].astype(float).where(r["sales_yoy"].astype(float) > 0) - 1)
    x["er_react"] = r["react"].astype(float)
    return x.replace([np.inf, -np.inf], np.nan)
