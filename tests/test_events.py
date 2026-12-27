import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import MARKET  # noqa: E402
from disclosures import classify, load_events  # noqa: E402
from events import event_table  # noqa: E402

CALENDAR = pd.read_parquet(MARKET / "KS200.parquet").index


@pytest.mark.parametrize("title,kind", [
    ("주요사항보고서(자기주식취득결정)", "buyback"),
    ("[기재정정]주요사항보고서(자기주식처분결정)", "treasury_sell"),
    ("주요사항보고서(자기주식취득신탁계약해지결정)", "treasury_sell"),
    ("주요사항보고서(유상증자결정)(자회사의 주요경영사항)", "dilution"),
    ("연결재무제표기준영업실적(잠정)(공정공시)", "earnings"),
    ("영업실적등에대한전망(공정공시)", "guidance"),
    ("단일판매ㆍ공급계약체결", "contract"), ("단일판매ㆍ공급계약해지", "contract_end"),
    ("분기보고서 (2023.09)", "report"), ("주식분할결정", "split"), ("주요사항보고서(회사분할결정)", "merger"),
    ("임원ㆍ주요주주특정증권등소유상황보고서", "insider"), ("결산실적공시예고(안내공시)", None), ("주주총회소집결의", None),
])
def test_classify(title, kind):
    assert classify(title) == kind


def test_events_are_never_dated_before_filing():
    e = load_events(CALENDAR)
    assert (e["date"] >= e["filed"]).all() and e["date"].isin(CALENDAR).all()


def test_event_table_does_not_use_later_disclosures():
    e = load_events(CALENDAR)
    e = e[e["ticker"].isin(["005930", "000660", "000100"])]
    full = event_table(e, CALENDAR)
    for day in ("2019-05-15", "2022-08-16"):
        cut = event_table(e[e["date"] <= day], CALENDAR)
        pd.testing.assert_frame_equal(full[full["date"] <= day].reset_index(drop=True), cut.reset_index(drop=True))
