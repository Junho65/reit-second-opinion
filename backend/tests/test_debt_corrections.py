"""공시 원문으로 차입 목록을 고치는 표(app.debt_corrections): 표의 모순, 값과 근거 줄의 대조, DB에 적용, 지금 남은 차입과 차환 계산."""
import io
import re
import zipfile
from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.current_debts import load_debt_view
from app.debt_corrections import (
    CORRECTIONS,
    DUPLICATE_LINKS,
    KTOP_BENCHMARKS,
    KTOP_RATES,
    SHINHAN_HEADER,
    Correction,
    Fill,
    Filed,
    Link,
    Listed,
    Repaid,
    Source,
    apply_corrections,
    stale_rows,
    validate,
    verify,
)
from app.models import BenchmarkRate, Debt, DebtExtraction, Disclosure, RefiCache, Reit
from app.refi_batch import compute_refinancing
from app.refinancing import latest_refinancing

D = Decimal


# 여러 행의 값이 한 줄에 모인 근거(케이탑 금리 표, 신한 차입금 표의 머리). 여기서 값을 찾으면 다른 행의 값과 맞아도 통과한다
SHARED_LINES = {KTOP_RATES, KTOP_BENCHMARKS, SHINHAN_HEADER}
BENCHMARK_WORDS = {"CD_91D": "CD", "MOR_3M": "3개월 MOR", "MOR_6M": "6개월 MOR"}
RATE_TYPE_WORDS = {"fixed": ("고정",), "floating": ("변동", *BENCHMARK_WORDS.values())}


def own_text(item: Correction) -> str:
    return " ".join(line for source in item.sources for line in source.evidence if line not in SHARED_LINES)


def test_the_table_has_no_contradiction():
    validate()


def test_every_filled_value_is_written_in_its_own_evidence_line():
    """근거 줄은 원문 그대로라, 채운 만기, 금리, 기준금리, 금리 유형, 대주가 그 행 자신의 근거 줄에 있어야 한다. 옮겨 적다 틀리면 걸린다.
    금액 가중평균처럼 이 서비스가 계산한 금리는 원문에 없으므로 따로 검사한다(아래). 금리 기준일은 보고서의 기준일이라 보지 않는다."""
    for item in CORRECTIONS:
        if not isinstance(item, Fill):
            continue
        text = own_text(item)
        for name, value in item.values.items():
            if name == "maturity_date":
                assert value.isoformat() in text or value.strftime("%Y.%m.%d") in text, (item.row, value)
            elif name in ("rate_pct", "spread_pct"):
                if name == "rate_pct" and "가중평균" in item.note:
                    continue
                shown = {f"{value:.2f}%", f"{value.normalize()}%", f"{value / 100:.4f}", f"+ {value:.2f}%", f"+{value:.2f}%"}
                assert any(form in text for form in shown), (item.row, name, value)
            elif name == "lender":
                assert value in text, (item.row, value)
            elif name == "benchmark_index":
                assert BENCHMARK_WORDS[value] in text, (item.row, value)
            elif name == "rate_type":
                assert any(word in text for word in RATE_TYPE_WORDS[value]), (item.row, value)


LOAN_ROW = re.compile(r"\|\d{4}-\d{2}-\d{2}\|(\d{4}-\d{2}-\d{2})\|(\d+\.\d+)%\|([\d,]+)")


@pytest.mark.parametrize("item", [i for i in CORRECTIONS if isinstance(i, Fill) and i.reit == "NH올원리츠"], ids=lambda i: i.row.lender)
def test_nh_rows_add_up_to_the_listed_amount_and_rate(item):
    """NH올원리츠 차입금 표(단위 천원)의 대주별 행을 합치면 일괄 적재 목록의 금액이 되고, 금리는 같거나 금액 가중평균이다."""
    loans = [(date.fromisoformat(m), D(r), D(a.replace(",", ""))) for m, r, a in LOAN_ROW.findall(item.sources[0].evidence[0])]
    assert loans
    total = sum(amount for _, _, amount in loans)
    assert total == D(item.row.amount_million_krw) * 1000
    assert {maturity for maturity, _, _ in loans} == {item.values["maturity_date"]}
    weighted = (sum(rate * amount for _, rate, amount in loans) / total).quantize(D("0.0001"))
    assert weighted == item.values["rate_pct"]
    assert ("가중평균" in item.note) == (len({rate for _, rate, _ in loans}) > 1)


def test_each_double_counted_list_adds_up_to_the_amount_of_its_filing():
    """두 번 센 차입: 일괄 적재 행(대주별)의 금액을 합치면 같은 돈을 적은 공시(근거)의 차입금액(원)이다.
    이미 만기가 지나 차환된 차입(한화리츠 전단채)은 그 차환 행에 이으므로 근거 공시와 잇는 행의 공시가 다를 수 있다."""
    groups: dict[tuple, list[Link]] = {}
    for item in DUPLICATE_LINKS:
        if isinstance(item.row, Listed):
            groups.setdefault((item.reit, item.row.file, item.new), []).append(item)
    assert len(groups) == 4
    for (_, _, new), items in groups.items():
        source = items[0].sources[0]
        filed = [line for line in source.evidence if line.startswith("차입금액(원)|")]
        assert len(filed) == 1
        assert sum(D(item.row.amount_million_krw) for item in items) * 1_000_000 == D(filed[0].split("|")[1].replace(",", ""))


SRC = Source("20260101000001", "가리츠 사업보고서", "2026-03-01", ("근거 줄",))
ROW = Listed("가리츠_secured_loan.json", "A은행", "1000", "2025-12-31")


@pytest.mark.parametrize(
    "table",
    [
        (Fill("가리츠", ROW, {"rate_pct": D("4")}, "2025-12-31", (Source("2026", "t", "2026-03-01", ("x",)),)),),  # 접수번호가 짧다
        (Fill("가리츠", ROW, {"rate_pct": D("4")}, "2025-12-31", (Source("20260101000001", "t", "2026-03-01", ()),)),),  # 근거 줄이 없다
        (Fill("가리츠", ROW, {"rate_pct": D("4")}, "2025-12-31", ()),),  # 출처가 없다
        (Fill("가리츠", ROW, {"amount_million_krw": D("4")}, "2025-12-31", (SRC,)),),  # 고칠 수 없는 열
        (Fill("가리츠", ROW, {"rate_pct": 4.0}, "2025-12-31", (SRC,)),),  # 값의 꼴이 Decimal이 아니다
        (Fill("가리츠", ROW, {"rate_type": "variable"}, "2025-12-31", (SRC,)),),  # 모르는 금리 유형
        (Fill("가리츠", ROW, {"rate_pct": D("40")}, "2025-12-31", (SRC,)),),  # 금리가 너무 크다
        (Fill("가리츠", ROW, {"lender": "B은행"}, "2025-12-31", (SRC,)),),  # 일괄 적재 행의 대주를 바꾸면 다시 못 찾는다
        (Fill("가리츠", Listed("f", "A", "1", "2025-12-31", "2027-01-01"), {"maturity_date": date(2027, 2, 1)}, "2025-12-31", (SRC,)),),
        (Fill("가리츠", ROW, {}, "2025-12-31", (SRC,)),),  # 바꾸는 값도 설명도 없다
        (Fill("가리츠", ROW, {"rate_pct": D("4")}, "2025-13-31", (SRC,)),),  # 날짜가 아니다
        (
            Fill("가리츠", ROW, {"rate_pct": D("4")}, "2025-12-31", (SRC,)),
            Fill("가리츠", ROW, {"rate_pct": D("5")}, "2025-12-31", (SRC,)),
        ),  # 같은 열을 두 번
        (Link("가리츠", ROW, Filed("20260101000002"), (SRC,)), Repaid("가리츠", ROW, "2026-01-01", (SRC,))),  # 대체와 상환을 함께
        (Link("가리츠", Filed("20260101000002"), Filed("20260101000002"), (SRC,)),),  # 자기 자신으로 대체
        (Repaid("가리츠", ROW, "2026-06-30", (SRC,)),),  # 근거 공시보다 늦은 상환일(예정)
        (
            Link("가리츠", ROW, Filed("20260101000002"), (SRC,)),
            Link("가리츠", Filed("20260101000002"), Filed("20260101000003"), (SRC,)),
        ),  # 대신한 차입이 다시 대체된다(사슬): 처음 차입을 마지막 차입에 바로 잇는다
        (
            Link("가리츠", ROW, Filed("20260101000002"), (SRC,)),
            Repaid("가리츠", Filed("20260101000002"), "2026-01-01", (SRC,)),
        ),  # 대신한 차입을 갚았다(사슬)
    ],
)
def test_a_contradictory_table_is_rejected(table):
    with pytest.raises(ValueError):
        validate(table)


def filing(*members: list[str]) -> bytes:
    """OpenDART document.xml 응답처럼 본문과 첨부 감사보고서를 zip으로 싼다. 표의 칸은 TD다."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for i, rows in enumerate(members):
            xml = "<DOCUMENT><BODY><TABLE>" + "".join(
                "<TR>" + "".join(f"<TD>{cell}</TD>" for cell in row.split("|")) + "</TR>" for row in rows
            ) + "</TABLE></BODY></DOCUMENT>"
            archive.writestr(f"m{i}.xml", xml)
    return buffer.getvalue()


def test_verify_reads_the_attached_audit_report_and_reports_the_missing_line():
    """차입금 주석은 첨부 감사보고서(zip의 두 번째 파일)에만 있는 경우가 많아 모든 파일에서 찾는다. 같은 공시는 한 번만 받는다."""
    found = Source("20260101000001", "t", "2026-03-01", ("삼성화재 역삼_장기차입금1|리치게이트|2027-03-11|CD 91일물|0.0175",))
    typo = Source("20260101000001", "t", "2026-03-01", ("삼성화재 역삼_장기차입금1|리치게이트|2027-03-11|CD 91일물|0.0157",))
    table = (
        Fill("가리츠", ROW, {"spread_pct": D("1.75")}, "2025-12-31", (found,)),
        Fill("가리츠", Listed("f", "B은행", "1", "2025-12-31"), {"spread_pct": D("1.57")}, "2025-12-31", (typo,)),
    )
    page = filing(["사업보고서 본문|차입금은 감사보고서 참조"], ["삼성화재 역삼_장기차입금1|리치게이트|2027-03-11|CD 91일물|0.0175|45,000,000"])
    calls = []

    def fetcher(url, params):
        calls.append(params["rcept_no"])
        return page

    problems = verify(table, key="K", fetcher=fetcher)
    assert len(problems) == 1 and "0.0157" in problems[0] and "B은행" in problems[0]
    assert calls == ["20260101000001"]


# --- DB -------------------------------------------------------------------------------------------------------

FILE = "가리츠_secured_loan.json"
SNAPSHOT = date(2025, 12, 31)
TODAY = date(2026, 11, 26)
FILED = "20260301000001"


def base_debt(reit_id: int, lender: str | None, amount: int, **kw) -> Debt:
    return Debt(
        reit_id=reit_id, instrument="loan", lender=lender, amount_million_krw=amount, snapshot_as_of=SNAPSHOT,
        import_source=f"milleans:{FILE}", **kw,
    )


@pytest.fixture
def seeded(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit = Reit(name="가리츠")
        session.add(reit)
        session.flush()
        session.add_all(
            [
                base_debt(reit.id, "A은행", 1000),  # 만기와 가산금리를 채운다
                base_debt(reit.id, "B은행", 500, rate_pct=D("3.5"), rate_type="floating"),  # 연장 공시가 대신한다
                base_debt(reit.id, "C은행", 300, rate_pct=D("4.0"), rate_type="fixed", maturity_date=date(2027, 4, 1)),  # 갚았다
                base_debt(reit.id, "D은행", 200, maturity_date=date(2027, 1, 1)),  # 같은 대주, 금액의 행이 둘
                base_debt(reit.id, "D은행", 200, maturity_date=date(2027, 2, 1)),
            ]
        )
        disclosure = Disclosure(rcept_no=FILED, reit_id=reit.id, report_name="부동산투자회사자금차입", kind="borrowing",
                                filed_at=date(2026, 3, 1), url=f"https://dart/{FILED}")
        session.add(disclosure)
        session.flush()
        extraction = DebtExtraction(disclosure_id=disclosure.id, reit_id=reit.id, status="approved", model="api:test",
                                    prompt_version="v1", source_text="원문")
        session.add(extraction)
        session.flush()
        session.add(
            Debt(reit_id=reit.id, instrument="loan", amount_million_krw=500, maturity_date=date(2027, 3, 1), snapshot_as_of=date(2026, 3, 1),
                 extraction_id=extraction.id, extraction_tranche=0, import_source=f"extraction:{extraction.id}",
                 source_document=f"https://dart/{FILED}")
        )
        for code, day, value in [("CD_91D", SNAPSHOT, 3.0), ("CD_91D", TODAY, 2.8), ("KTB_3Y", TODAY, 3.0), ("KTB_5Y", TODAY, 3.2)]:
            session.add(BenchmarkRate(code=code, as_of=day, value_pct=value, source="test"))
    return migrated_engine


def src(*evidence: str) -> Source:
    return Source("20260301000002", "가리츠 분기보고서 (2026.09)", "2026-11-10", evidence or ("근거",))


def listed(lender: str | None, amount: str = "1000", maturity: str | None = None) -> Listed:
    return Listed(FILE, lender, amount, SNAPSHOT.isoformat(), maturity)


TABLE = (
    Fill("가리츠", listed("A은행"), {"maturity_date": date(2027, 6, 1), "spread_pct": D("1.5"), "benchmark_index": "CD_91D",
                                     "rate_type": "floating"}, "2025-12-31", (src("A은행|2027-06-01|CD+1.50%"),), "만기가 빠져 있었다"),
    Link("가리츠", listed("B은행", "500"), Filed(FILED), (src("기존 대출금 연장 건"),), "연장"),
    Repaid("가리츠", listed("C은행", "300"), "2026-09-30", (src("C은행 대출 상환"),), "갚았다"),
    Fill("가리츠", Filed(FILED), {"rate_pct": D("4.1"), "lender": "B은행"}, "2026-09-30", (src("B은행|4.10%"),)),
)


def rows(engine) -> dict[str, Debt]:
    with Session(engine) as session:
        return {f"{d.lender}:{d.extraction_id is not None}": d for d in session.scalars(select(Debt).order_by(Debt.id))}


def test_apply_fills_links_and_marks_repaid_and_is_repeatable(seeded):
    for expected in ("set", "unchanged"):
        with Session(seeded) as session, session.begin():
            assert [r.status for r in apply_corrections(session, TABLE)] == [expected] * 4
    by = rows(seeded)
    a, b, c, new = by["A은행:False"], by["B은행:False"], by["C은행:False"], by["B은행:True"]
    assert (a.maturity_date, a.spread_pct, a.benchmark_index, a.rate_type) == (date(2027, 6, 1), D("1.5"), "CD_91D", "floating")
    assert b.superseded_by_id == new.id and b.repaid_on is None
    assert c.repaid_on == date(2026, 9, 30) and c.superseded_by_id is None
    assert (new.rate_pct, new.lender) == (D("4.1"), "B은행")
    # 고친 내용과 근거는 JSONB를 거쳐도 표의 순서와 값 그대로다
    assert a.corrections == [
        {
            "kind": "fill",
            "fields": {"maturity_date": "2027-06-01", "spread_pct": "1.5", "benchmark_index": "CD_91D", "rate_type": "floating"},
            "as_of": "2025-12-31",
            "note": "만기가 빠져 있었다",
            "sources": [
                {
                    "title": "가리츠 분기보고서 (2026.09)",
                    "rcept_no": "20260301000002",
                    "filed_at": "2026-11-10",
                    "url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260301000002",
                    "evidence": ["A은행|2027-06-01|CD+1.50%"],
                }
            ],
        }
    ]
    assert b.corrections[0]["kind"] == "link" and b.corrections[0]["fields"]["replaced_by_id"] == new.id
    assert c.corrections[0]["fields"] == {"repaid_on": "2026-09-30"}


def test_replaced_and_repaid_debts_leave_the_current_list_but_stay_in_the_base(seeded):
    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE)
    with Session(seeded) as session:
        view = load_debt_view(session)
        current = {(d.lender, d.extraction_id is not None) for rows_ in view.current.values() for d in rows_}
        assert current == {("A은행", False), ("D은행", False), ("B은행", True)}
        assert {d.lender for d in view.base} == {"A은행", "B은행", "C은행", "D은행"}  # 가산금리 표본은 그대로


def test_a_row_is_found_again_after_the_list_is_reloaded(seeded):
    """일괄 적재를 다시 하면 행이 새로 만들어진다. 행 번호가 아니라 (파일, 대주, 금액, 기준일)로 찾으므로 다시 돌리면 고침이 되살아난다."""
    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE)
        reit_id = session.scalar(select(Reit.id))
        session.execute(delete(Debt).where(Debt.import_source.like("milleans:%")))
        session.add(base_debt(reit_id, "A은행", 1000))
        session.add(base_debt(reit_id, "B은행", 500))
        session.add(base_debt(reit_id, "C은행", 300))
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_corrections(session, TABLE[:3])] == ["set", "set", "set"]
    assert rows(seeded)["A은행:False"].maturity_date == date(2027, 6, 1)


def test_two_rows_with_the_same_lender_and_amount_are_told_apart_by_maturity(seeded):
    loose = Fill("가리츠", listed("D은행", "200"), {"rate_pct": D("4")}, "2025-12-31", (src(),))
    exact = Fill("가리츠", listed("D은행", "200", "2027-02-01"), {"rate_pct": D("4")}, "2025-12-31", (src(),))
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_corrections(session, (loose, exact))] == ["ambiguous", "set"]
    with Session(seeded) as session:
        rates = {d.maturity_date: d.rate_pct for d in session.scalars(select(Debt).where(Debt.lender == "D은행"))}
    assert rates == {date(2027, 1, 1): None, date(2027, 2, 1): D("4.0000")}


@pytest.mark.parametrize(
    "item",
    [
        Fill("가리츠", Listed(FILE, "A은행", "1000", "2026-06-30"), {"rate_pct": D("4")}, "2026-06-30", (src(),)),  # 다른 기준일
        Fill("가리츠", Listed("나리츠_secured_loan.json", "A은행", "1000", "2025-12-31"), {"rate_pct": D("4")}, "2025-12-31", (src(),)),
        Fill("나리츠", listed("A은행"), {"rate_pct": D("4")}, "2025-12-31", (src(),)),  # 다른 리츠
        Fill("가리츠", Filed("20269999000001"), {"rate_pct": D("4")}, "2026-09-30", (src(),)),  # 승인하지 않은 공시
        Link("가리츠", listed("A은행"), Filed("20269999000001"), (src(),)),  # 대신할 차입이 없다
    ],
)
def test_a_row_that_is_not_in_the_database_is_reported_and_left_alone(seeded, item):
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_corrections(session, (item,))] == ["no_row"]
    a = rows(seeded)["A은행:False"]
    assert a.rate_pct is None and a.superseded_by_id is None and a.corrections is None


def test_a_listed_row_without_a_lender_is_found_by_its_missing_lender(seeded):
    """대주 칸이 빈 일괄 적재 행(사모사채 등)은 대주 None으로 찾는다. 대주가 있는 같은 금액의 행과는 섞이지 않는다."""
    with Session(seeded) as session, session.begin():
        session.add(base_debt(session.scalar(select(Reit.id)), None, 700))
    same = Link("가리츠", listed(None, "700"), Filed(FILED), (src("차입금액(원)|700,000,000"),), "같은 차입")
    other = Fill("가리츠", listed(None, "1000"), {"rate_pct": D("4")}, "2025-12-31", (src(),))
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_corrections(session, (same, other))] == ["set", "no_row"]
    by = rows(seeded)
    assert by["None:False"].superseded_by_id == by["None:True"].id
    assert by["A은행:False"].rate_pct is None
    assert "대주 없음" in same.row.describe()


def test_a_debt_already_replaced_by_another_row_is_not_relinked(seeded):
    with Session(seeded) as session, session.begin():
        b = session.scalar(select(Debt).where(Debt.lender == "B은행"))
        other = session.scalars(select(Debt).where(Debt.lender == "D은행")).first().id
        b.superseded_by_id = other  # 사람이 승인 화면에서 먼저 이었다
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_corrections(session, TABLE[1:2])] == ["conflict"]
    assert rows(seeded)["B은행:False"].superseded_by_id == other


def test_changing_only_the_note_rewrites_the_record_and_says_so(seeded):
    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE[:1])
    reworded = Fill(TABLE[0].reit, TABLE[0].row, TABLE[0].values, TABLE[0].as_of, TABLE[0].sources, "설명을 고쳤다")
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_corrections(session, (reworded,))] == ["noted"]
    assert rows(seeded)["A은행:False"].corrections[0]["note"] == "설명을 고쳤다"


def test_a_record_left_without_its_table_entry_is_listed(seeded):
    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE)
    with Session(seeded) as session, session.begin():
        results = apply_corrections(session, TABLE[:1])
        stale = [(d.lender, d.extraction_id is not None) for d in stale_rows(session, results)]
    # 연장 공시의 행(대주를 B은행으로 채웠다)도 따로 든다
    assert stale == [("B은행", False), ("C은행", False), ("B은행", True)]


def test_a_field_dropped_from_the_table_keeps_its_record_and_is_listed(seeded):
    """표의 채우기에서 열 하나를 빼도 그 값은 되돌리지 않으므로, 예전 기록을 남기고 그 행을 알린다. 다시 돌려도 같다."""
    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE)
    fewer = Fill(TABLE[3].reit, TABLE[3].row, {"rate_pct": D("4.1")}, TABLE[3].as_of, TABLE[3].sources)
    for expected in ("noted", "unchanged"):
        with Session(seeded) as session, session.begin():
            results = apply_corrections(session, (*TABLE[:3], fewer))
            assert [r.status for r in results] == ["unchanged", "unchanged", "unchanged", expected]
            assert [(d.lender, d.extraction_id is not None) for d in stale_rows(session, results)] == [("B은행", True)]
    new = rows(seeded)["B은행:True"]
    assert new.lender == "B은행"
    assert [c["fields"] for c in new.corrections] == [{"rate_pct": "4.1"}, {"rate_pct": "4.1", "lender": "B은행"}]


def test_a_link_that_cannot_be_applied_now_keeps_its_record(seeded):
    """대신할 차입을 이번에 찾지 못해도(예: 그 공시의 승인을 되돌렸다) 이미 이은 값은 남아 있으니 기록도 지우지 않는다."""
    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE)
    before = rows(seeded)["B은행:False"].corrections
    gone = Link(TABLE[1].reit, TABLE[1].row, Filed("20269999000001"), TABLE[1].sources, TABLE[1].note)
    with Session(seeded) as session, session.begin():
        results = apply_corrections(session, (TABLE[0], gone, *TABLE[2:]))
        assert [r.status for r in results] == ["unchanged", "no_row", "unchanged", "unchanged"]
        assert stale_rows(session, results) == []  # 찾지 못한 것은 no_row로 이미 알린다
    b = rows(seeded)["B은행:False"]
    assert b.corrections == before and b.superseded_by_id is not None


def test_a_link_stays_when_its_replacement_is_later_repaid(seeded):
    """이은 뒤 새 차입이 다시 연장되거나 갚아져도 그 대체는 그대로 맞으니, 다시 돌려도 충돌로 보지 않는다. 처음 이을 때만 막는다."""
    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE)
        session.scalar(select(Debt).where(Debt.extraction_id.is_not(None))).repaid_on = date(2026, 10, 31)
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_corrections(session, TABLE)] == ["unchanged"] * 4
        b = session.scalar(select(Debt).where(Debt.lender == "B은행", Debt.extraction_id.is_(None)))
        b.superseded_by_id, b.corrections = None, None
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_corrections(session, TABLE[1:2])] == ["conflict"]
    assert rows(seeded)["B은행:False"].superseded_by_id is None


def test_a_replaced_debt_is_not_also_marked_repaid(seeded):
    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE[1:2])
    paid = Repaid("가리츠", listed("B은행", "500"), "2026-09-30", (src(),))
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_corrections(session, (paid,))] == ["conflict"]
    b = rows(seeded)["B은행:False"]
    assert b.repaid_on is None and [c["kind"] for c in b.corrections] == ["link"]


def test_the_command_lists_rows_whose_corrections_left_the_table(seeded, monkeypatch, capsys):
    """명령은 세션을 닫은 뒤 출력하므로 알릴 행을 세션 안에서 글로 만든다. 실제 표의 행은 테스트 DB에 없어 1로 끝난다."""
    from app import debt_corrections

    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE)
    monkeypatch.setattr("app.db.make_engine", lambda: seeded)
    assert debt_corrections.main([]) == 1
    out = capsys.readouterr().out
    with Session(seeded) as session:
        corrected = session.scalars(select(Debt.id).where(Debt.corrections.is_not(None))).all()
    assert len(corrected) == 4
    for debt_id in corrected:
        assert f"차입 {debt_id}번(" in out


def test_the_refinancing_screen_gets_the_corrected_debts_and_their_sources(seeded):
    with Session(seeded) as session, session.begin():
        compute_refinancing(session, today=TODAY)
    before = rows_by_reit(seeded)
    no_maturity = {e["name"] for e in before["excluded"] if e["reason"] == "만기를 알 수 없다"}
    assert no_maturity == {"대출(담보 불명) · A은행", "대출(담보 불명) · B은행"}
    assert "대출(담보 불명) · C은행" in {e["name"] for e in before["excluded"]}  # 갚은 차입이 아직 남아 있다고 본다
    assert before["corrected"] == []

    with Session(seeded) as session, session.begin():
        apply_corrections(session, TABLE)
        compute_refinancing(session, today=TODAY)
    after = rows_by_reit(seeded)
    names = {e["name"] for e in after["excluded"]} | {loan["name"] for loan in after["loans"]}
    assert "대출(담보 불명) · C은행" not in names and not any(e["reason"] == "만기를 알 수 없다" for e in after["excluded"])
    a = next(loan for loan in after["loans"] if loan["name"] == "대출(담보 불명) · A은행")
    assert a["spread_basis"] == "공시된 가산금리" and a["current_rate_pct"] == pytest.approx(4.5)  # 기준일 CD 3.0 + 1.5
    states = sorted((c["name"], c["state"]) for c in after["corrected"])
    assert states == sorted(
        [
            ("대출(담보 불명) · A은행", "current"),
            ("대출(담보 불명) · B은행", "replaced"),
            ("대출(담보 불명) · C은행", "repaid"),
            ("대출(담보 불명) · B은행", "current"),  # 연장 공시의 행(금리와 대주를 채웠다)
        ]
    )
    assert after["corrected"][0]["corrections"][0]["sources"][0]["url"].endswith("20260301000002")
    assert any("공시 원문" in note for note in after["notes"])
    with Session(seeded) as session:
        screen = latest_refinancing(session, reit_name="가리츠")[0]
    assert screen["corrected"] == after["corrected"]


def test_a_check_without_new_values_is_not_counted_as_a_fix(seeded):
    """값 없이 근거만 남긴 고침(원문 확인)은 화면 경고에서 "고쳤다"가 아니라 "확인했고 값은 그대로 뒀다"로 센다."""
    checked = Fill("가리츠", listed("D은행", "200", "2027-01-01"), {}, "2025-12-31", (src(),), "금리의 뜻을 확인했다")
    with Session(seeded) as session, session.begin():
        apply_corrections(session, (checked,))
        compute_refinancing(session, today=TODAY)
    notes = rows_by_reit(seeded)["notes"]
    assert any("1건은 공시 원문을 다시 확인했고 값은 그대로 뒀다" in note for note in notes)
    assert not any("고쳤다" in note for note in notes)


def rows_by_reit(engine) -> dict:
    with Session(engine) as session:
        return session.scalars(select(RefiCache).where(RefiCache.shift_pct == 0)).one().assumptions
