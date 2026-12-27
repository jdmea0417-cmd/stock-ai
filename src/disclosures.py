"""공시 제목을 종류로 나누고, 종목·날짜별 사건 표로 바꾼다."""
import re

import pandas as pd

from collect_disclosures import RAW

# 주가에 영향을 줄 만한 공시. 앞에서부터 처음 맞는 종류로 정한다.
MATERIAL = {
    "contract_end": r"공급계약해지",
    "contract": r"공급계약체결",
    "guidance": r"전망|장래사업|기업가치제고",
    "earnings": r"영업실적|매출액또는손익구조",
    "report": r"^(분기|반기|사업)보고서",
    "treasury_sell": r"자기주식처분|자기주식.*해지",
    "buyback": r"자기주식|자사주|주식소각",
    "dilution": r"유상증자결정|전환사채권발행|신주인수권부사채권발행|교환사채권발행|감자결정",
    "dividend": r"배당결정",
    "invest": r"타법인주식및출자증권(취득|양수)|신규시설투자|유형자산(취득|양수)",
    "divest": r"타법인주식및출자증권(처분|양도)|유형자산(처분|양도)|영업(정지|양도)",
    "split": r"무상증자결정|주식분할결정|주식병합결정",
    "merger": r"합병|분할|주식교환|주식의포괄적",
    "key": r"투자판단관련주요경영사항",
    "rumor": r"조회공시|풍문",
    "trouble": r"소송|횡령|배임|벌금|과징금|생산중단|중대재해|불성실|부도|회생",
}
# 사건으로 치지는 않지만 최근 며칠 사이 있었는지 입력값으로 쓰는 공시
ROUTINE = {
    "insider": r"임원.주요주주특정증권등소유", "holder": r"대량보유|최대주주등소유주식변동",
    "ir": r"기업설명회",
}


def classify(title: str) -> str | None:
    name = re.sub(r"\[.*?\]|\s", "", title)
    # '주요사항보고서(자기주식취득결정)' 은 괄호 안이 진짜 종류다. 나머지 괄호는 부가 설명이라 뺀다.
    inner = re.match(r"주요사항보고서\((.*)\)", name)
    name = inner.group(1) if inner else re.sub(r"\(.*?\)", "", name)
    for kind, pattern in {**MATERIAL, **ROUTINE}.items():
        if re.search(pattern, name):
            return kind
    return None


def load_events(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """공시 한 건에 한 행. date 는 그 공시를 알고 난 뒤 처음 맞는 장 마감일이다.

    접수 시각은 목록에 없다. 거래일에 접수되면 그날 저녁에는 알 수 있으므로 다음 날 시가부터 매매할 수 있다.
    휴일에 접수되면 다음 거래일로 미룬다.
    """
    df = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("*.parquet"))], ignore_index=True)
    df = df.drop_duplicates("rcept_no")
    titles = pd.Series(df["report_nm"].unique())
    df["event"] = df["report_nm"].map(dict(zip(titles, titles.map(classify))))
    df["corrected"] = df["report_nm"].str.contains("정정")
    df["subsidiary"] = df["report_nm"].str.contains("자회사의|종속회사의")
    filed = pd.to_datetime(df["rcept_dt"])
    at = calendar.searchsorted(filed)
    df = df[at < len(calendar)].assign(filed=filed, date=calendar[at[at < len(calendar)]])
    return df.dropna(subset=["event"])[["stock_code", "date", "filed", "event", "corrected", "subsidiary", "report_nm"]].rename(
        columns={"stock_code": "ticker"})
