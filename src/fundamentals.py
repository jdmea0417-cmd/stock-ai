"""DART 원본을 "언제부터 알 수 있었는지"가 붙은 분기별 재무표로 바꾼다."""
import pandas as pd

from collect_dart import RAW, REPORTS
from config import DATA

PATH = DATA / "fundamentals.parquet"
ACCOUNTS = {
    ("BS", "자산총계"): "assets", ("BS", "부채총계"): "debt", ("BS", "자본총계"): "equity",
    ("IS", "매출액"): "sales", ("IS", "영업이익"): "op", ("IS", "영업이익(손실)"): "op",
    ("IS", "당기순이익(손실)"): "net",
}
MIN_ASSETS = 1e10
FLOWS = ["sales", "op", "net"]
KEY = ["ticker", "fs", "year", "quarter"]


def to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype("string").str.replace(",", ""), errors="coerce").astype(float)


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """회사·분기마다 한 행. x: 해당 분기(사업보고서는 1년), x_cum: 누적, x_prev_cum: 전년 동기 누적."""
    raw = raw.assign(item=[ACCOUNTS.get(k) for k in zip(raw["sj_div"], raw["account_nm"])])
    raw = raw.dropna(subset=["item"]).rename(columns={"stock_code": "ticker", "fs_div": "fs"})
    raw["year"], raw["quarter"] = raw["bsns_year"].astype(int), raw["reprt_code"].map(REPORTS)
    raw["filed"] = pd.to_datetime(raw["rcept_no"].str[:8])
    raw["end"] = pd.to_datetime(raw["thstrm_dt"].str.extract(r"(\d{4}\.\d{2}\.\d{2})\s*현재")[0], format="%Y.%m.%d")
    annual = raw["quarter"] == 4
    raw["now"] = to_number(raw["thstrm_amount"])
    raw["cum"] = raw["now"].where(annual, to_number(raw["thstrm_add_amount"]))
    raw["prev_cum"] = to_number(raw["frmtrm_amount"]).where(annual, to_number(raw["frmtrm_add_amount"]))
    raw = raw.drop_duplicates([*KEY, "item"])
    out = raw.groupby(KEY).agg(filed=("filed", "max"), end=("end", "max"))
    for col, suffix in (("now", ""), ("cum", "_cum"), ("prev_cum", "_prev_cum")):
        wide = raw.pivot(index=KEY, columns="item", values=col)
        wide = wide if col == "now" else wide[FLOWS]
        out = out.join(wide.add_suffix(suffix))
    return out.reset_index()


def lookup(df: pd.DataFrame, years: int, quarter, cols: list[str]) -> pd.DataFrame:
    """각 행에서 years 년 전 (quarter 분기 또는 같은 분기) 보고서의 값."""
    want = df[KEY].copy()
    want["year"] -= years
    if quarter is not None:
        want["quarter"] = quarter
    return want.merge(df[[*KEY, *cols]], on=KEY, how="left")[cols].set_axis(df.index)


def build(raw: pd.DataFrame) -> pd.DataFrame:
    df = tidy(raw)
    # 자산이 100억 미만이면 원 단위가 아니다. 달러로 공시하거나(두산밥캣 2023년 말부터)
    # 단위를 잘못 적은 경우(SK네트웍스 2017년 3분기)여서 시가총액과 비교할 수 없으므로 버린다.
    df = df[df["assets"].isna() | (df["assets"] >= MIN_ASSETS)].reset_index(drop=True)
    has_cfs = df.groupby(["ticker", "year", "quarter"])["fs"].transform(lambda s: (s == "CFS").any())
    q4 = df["quarter"] == 4
    available = df["filed"].copy()

    # 최근 1년 합계 = 올해 누적 + 작년 1년 - 작년 같은 기간 누적
    annual = lookup(df, 1, 4, ["filed", *[f"{c}_cum" for c in FLOWS]])
    for c in FLOWS:
        ttm = df[f"{c}_cum"] + annual[f"{c}_cum"] - df[f"{c}_prev_cum"]
        df[f"{c}_ttm"] = df[f"{c}_cum"].where(q4, ttm)
    available = available.where(q4 | annual["filed"].isna(), pd.concat([available, annual["filed"]], axis=1).max(axis=1))

    # 이번 분기만의 영업이익 = 누적 - 직전 분기까지의 누적. 전년 같은 분기와 비교한다.
    prior = lookup(df.assign(quarter=df["quarter"] - 1), 0, None, ["filed", "op_cum", "op_prev_cum"])
    first = df["quarter"] == 1
    before = prior["op_cum"].where(~first, 0.0), prior["op_prev_cum"].where(~first, 0.0)
    df["op_change"] = (df["op_cum"] - before[0]) - (df["op_prev_cum"] - before[1])
    last_year = lookup(df, 1, None, ["filed", "assets"]).rename(columns={"assets": "assets_prev"})
    df["assets_prev"] = last_year["assets_prev"]
    before_ttm = lookup(df, 1, None, ["op_ttm"])
    df["op_ttm_prev"] = before_ttm["op_ttm"]
    # 계산에 쓴 보고서가 모두 공시된 뒤에만 알 수 있다 (정정 공시는 정정일 기준).
    df["available"] = pd.concat([available, prior["filed"].where(~first), last_year["filed"]], axis=1).max(axis=1)

    df = df[(df["fs"] == "CFS") | ~has_cfs]
    cols = ["ticker", "end", "filed", "available", "assets", "debt", "equity", "sales_ttm", "op_ttm",
            "net_ttm", "op_change", "assets_prev", "op_ttm_prev"]
    df = df[cols].dropna(subset=["end", "assets"]).sort_values(["ticker", "available", "end"])
    # 옛 분기가 뒤늦게 정정돼도 이미 나온 최신 분기를 덮어쓰지 않는다.
    newest = df["end"] >= df.groupby("ticker")["end"].cummax()
    return df[newest].drop_duplicates(["ticker", "available"], keep="last").reset_index(drop=True)


def main() -> None:
    raw = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("*.parquet"))], ignore_index=True)
    df = build(raw)
    df.to_parquet(PATH)
    print(f"{df['ticker'].nunique()}개 회사, {len(df):,}개 분기, 빈 값 비율:")
    print(df.isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
