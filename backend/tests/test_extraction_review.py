"""추출 결과의 승인: 어떤 차입을 대체하는지 제안하는 규칙, debt 행 만들기, 되돌리기, 그리고 차환 후 배당 계산에 이어지는지.

손으로 계산한 값: 기준일(2026-06-30) 목록에 대출 A(갚은은행, 400억, 고정 5.0%, 가산금리 1.0%p, 만기 2026-12-01)와 대출 B(1,000억, CD + 1.0%p, 만기 2027-03-01).
지금 CD 3.5%(기준일엔 3.0%)에서 A는 5.0% -> 4.5%라 연 이자 2억 감소, B는 4.0% -> 4.5%라 5억 증가. 합 +3억.
A를 갚은 새 대출 N(400억, 고정 4.6%, 만기 2027-06-01)을 승인하면 A가 빠지고 N이 4.6% -> 4.5%라 0.4억 감소 -> 합 +4.6억.
A를 빼지 않고 N만 더하면 +2.6억이 되는데, 그게 같은 돈을 두 번 센 값이다.
"""
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.extraction.review import (
    ApprovalError,
    amounts_in,
    approve,
    build_plan,
    describe_plan,
    parse_replace,
    reject,
    replaced_by_text,
    revert,
    supersede,
    unsupersede,
)
from app.models import Debt, DebtExtraction, Disclosure, RefiCache, Reit
from app.refi_batch import compute_refinancing
from test_refinancing_batch import SNAPSHOT, TODAY, add_rates, add_reit

OK = {"ok": True, "issues": []}


def tranche(**overrides):
    values = dict(
        label="대출", instrument="loan", bond_type=None, amount_krw=40_000_000_000, currency="KRW", drawdown_date="2026-10-16", maturity_date="2027-06-01",
        term_months=None, rate_type="fixed", fixed_rate_pct=4.6, benchmark=None, spread_pct=None, lenders=["B은행"], secured=None, collateral=None,
        replaces="만기 도래하는 대출(400억원, 만기일: 2026.12.01)",
        evidence=[{"field": "rate_type", "quote": "연 4.6% 고정"}, {"field": "amount", "quote": "400억원"}],
    )
    values.update(overrides)
    return values


def add_extraction(session, reit_id, rcept_no, *tranches, filed=date(2026, 10, 16), checks=OK, notes=None, status="pending"):
    disclosure = Disclosure(rcept_no=rcept_no, reit_id=reit_id, report_name="부동산투자회사자금차입", kind="borrowing", filed_at=filed, url=f"https://dart/{rcept_no}", parsed={"amount_krw": 4e10})
    session.add(disclosure)
    session.flush()
    extraction = DebtExtraction(
        disclosure_id=disclosure.id, reit_id=reit_id, status=status, model="api:test", prompt_version="v1", source_text="원문",
        result={"tranches": list(tranches) or [tranche()], "notes": notes}, checks=checks,
    )
    session.add(extraction)
    session.flush()
    return extraction


@pytest.fixture
def world(migrated_engine):
    """테스트리츠: 기준일 목록 B(1,000억 CD+1.0, 만기 2027-03-01)에 A(400억 고정 5.0%, 만기 2026-12-01)를 더했다."""
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        reit = add_reit(session)
        loan_a = Debt(reit_id=reit.id, instrument="loan", lender="갚은은행", rate_type="fixed", rate_pct=5.0, benchmark_index="CD_91D", spread_pct=1.0,
                      amount_million_krw=40000, maturity_date=date(2026, 12, 1), snapshot_as_of=SNAPSHOT)
        session.add(loan_a)
        session.flush()
        ids = {"reit": reit.id, "A": loan_a.id, "B": session.scalar(select(Debt.id).where(Debt.reit_id == reit.id, Debt.id != loan_a.id))}
    return migrated_engine, ids


def extra_interest(engine):
    with Session(engine) as session:
        base = session.scalar(select(RefiCache).where(RefiCache.shift_pct == 0))
        return float(base.extra_interest_low), base.assumptions


# --- 문장에서 금액과 만기 읽기 ---------------------------------------------------


def test_amounts_are_read_in_won_from_every_way_filings_write_them():
    values = [v for _, v in amounts_in("1,070억원, 66억, 66,000,000,000원, 800억원 중 600억원")]
    assert values == [1.07e11, 6.6e9, 6.6e10, 8e10, 6e10]


def debt(id, million, maturity):
    return SimpleNamespace(id=id, amount_million_krw=Decimal(million), maturity_date=maturity)


def test_a_replaced_debt_is_certain_only_when_the_amount_and_the_maturity_date_both_match_close_together():
    debts = [debt(1, 107000, date(2026, 7, 21)), debt(2, 107000, date(2027, 1, 1)), debt(3, 50000, date(2026, 7, 21))]
    strong, weak = replaced_by_text("만기되는 단기사채(1,070억원, 만기일 : 2026.07.21)", debts)
    assert [d.id for d, _ in strong] == [1]  # 금액과 날짜가 함께 맞는 것
    assert [d.id for d, _ in weak] == [2]  # 금액만 맞는 것은 후보
    # 주말로 며칠 밀린 만기(3일 이내)는 같은 것으로 본다
    assert [d.id for d, _ in replaced_by_text("만기 2026년 7월 24일 단기사채 1,070억원", debts[:1])[0]] == [1]
    assert replaced_by_text("만기 2026년 7월 25일 단기사채 1,070억원", debts[:1])[0] == []


def test_a_partial_repayment_or_a_far_away_date_is_never_certain():
    one = [debt(1, 80000, date(2026, 11, 21))]
    assert replaced_by_text("2026년 11월 21일 만기 전자단기사채 일부(800억원 중 600억원)", one)[0] == []  # '일부'
    far = "기존 대출 800억원 " + "가" * 80 + " 2026.11.21"
    assert replaced_by_text(far, one)[0] == []  # 금액과 날짜가 멀리 떨어져 있다
    assert replaced_by_text(None, one) == ([], [])


def test_replace_option_format():
    assert parse_replace(["0:1,2", "1:3"]) == {0: [1, 2], 1: [3]}
    with pytest.raises(ApprovalError):
        parse_replace(["abc"])


# --- 승인 ---------------------------------------------------------------------------


def test_approval_adds_a_debt_row_that_keeps_the_disclosed_terms_and_replaces_the_matching_debt(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        extraction = add_extraction(session, ids["reit"], "N1", tranche(lenders=["B은행", "C은행"]), notes="메모")
        plan = build_plan(session, extraction.id, today=TODAY)
        assert [d.id for d, _ in plan.tranches[0].strong] == [ids["A"]]
        assert "→ 대체(자동): 차입" in "\n".join(describe_plan(plan))

        result = approve(session, extraction.id, note="확인함", today=TODAY)
        new = session.get(Debt, result["created"][0])
        assert (new.instrument, new.lender, new.rate_type, float(new.rate_pct), new.original_currency) == ("loan", "B은행, C은행", "fixed", 4.6, "KRW")
        assert new.amount_million_krw == Decimal("40000") and new.maturity_date == date(2027, 6, 1) and new.snapshot_as_of == date(2026, 10, 16)
        assert (new.extraction_id, new.extraction_tranche, new.source_document) == (extraction.id, 0, "https://dart/N1")
        assert "rate_type: 연 4.6% 고정" in new.evidence and "메모" in new.remarks
        assert session.get(Debt, ids["A"]).superseded_by_id == new.id  # 갚은 대출은 대체됐다고 표시
        assert session.get(Debt, ids["B"]).superseded_by_id is None  # 상관없는 차입은 그대로
        assert (extraction.status, extraction.review_note) == ("approved", "확인함") and extraction.reviewed_at is not None


def test_a_candidate_that_only_matches_the_amount_is_applied_only_when_the_reviewer_names_it(world):
    engine, ids = world
    text = "기존 대출 400억원 상환"  # 날짜가 없어 A는 후보일 뿐이다
    with Session(engine) as session, session.begin():
        first = add_extraction(session, ids["reit"], "N1", tranche(replaces=text))
        plan = build_plan(session, first.id, today=TODAY)
        assert plan.tranches[0].strong == [] and [d.id for d, _ in plan.tranches[0].weak] == [ids["A"]]
        assert approve(session, first.id, today=TODAY)["superseded"] == []
        assert session.get(Debt, ids["A"]).superseded_by_id is None

        second = add_extraction(session, ids["reit"], "N2", tranche(replaces=text, maturity_date="2027-07-01"), filed=date(2026, 10, 20))
        result = approve(session, second.id, replace={0: [ids["A"]]}, today=TODAY)
        assert result["superseded"][0][0] == ids["A"] and result["superseded"][0][2] == "직접 지정"


def test_approval_is_refused_for_checks_with_errors_filings_older_than_the_list_and_debts_of_other_reits(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        bad = add_extraction(session, ids["reit"], "N1", tranche(), checks={"ok": False, "issues": [{"level": "error"}]})
        with pytest.raises(ApprovalError, match="--force"):
            approve(session, bad.id, today=TODAY)
        old = add_extraction(session, ids["reit"], "N2", tranche(), filed=date(2026, 6, 1))
        with pytest.raises(ApprovalError, match="기준일"):
            approve(session, old.id, today=TODAY)
        fine = add_extraction(session, ids["reit"], "N3", tranche())
        with pytest.raises(ApprovalError, match="남아 있는 차입이 아니다"):
            approve(session, fine.id, replace={0: [999999]}, today=TODAY)
        assert approve(session, bad.id, force=True, today=TODAY)["created"]  # 사람이 알고 승인하면 된다
        with pytest.raises(ApprovalError, match="이미 approved"):
            approve(session, bad.id, today=TODAY)


def test_a_correction_of_the_same_borrowing_replaces_the_earlier_row_and_rejects_the_earlier_pending_filing(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        first = add_extraction(session, ids["reit"], "N1", tranche(rate_type="undetermined", fixed_rate_pct=None, replaces=None))
        correction = add_extraction(session, ids["reit"], "N2", tranche(replaces=None), filed=date(2026, 10, 20))
        plan = build_plan(session, first.id, today=TODAY)
        assert [e.id for e in plan.later_pending] == [correction.id]  # 먼저 공시한 쪽에 "뒤 공시가 있다"고 알린다

        result = approve(session, correction.id, today=TODAY)
        assert result["rejected"] == [first.id] and first.status == "rejected" and "N2" in first.review_note
        assert session.scalars(select(Debt).where(Debt.extraction_id == first.id)).all() == []  # 거절된 쪽은 행이 없다


def test_a_correction_after_the_first_filing_was_approved_supersedes_that_row(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        first = add_extraction(session, ids["reit"], "N1", tranche(rate_type="undetermined", fixed_rate_pct=None))
        row_one = session.get(Debt, approve(session, first.id, today=TODAY)["created"][0])
        correction = add_extraction(session, ids["reit"], "N2", tranche(replaces=None), filed=date(2026, 10, 20))
        result = approve(session, correction.id, today=TODAY)
        assert row_one.superseded_by_id == result["created"][0]  # 이전 행은 정정 행으로 대체
        assert session.get(Debt, ids["A"]).superseded_by_id == row_one.id  # 갚은 대출은 처음 대체한 쪽을 유지


def test_the_corrected_filing_inherits_what_the_rejected_earlier_filing_replaced(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        add_extraction(session, ids["reit"], "N1", tranche(rate_type="undetermined", fixed_rate_pct=None))  # 날짜 있는 차환 문장 -> A를 가리킨다
        correction = add_extraction(session, ids["reit"], "N2", tranche(replaces="기존 대출 상환"), filed=date(2026, 10, 20))  # 정정에서는 문장이 줄었다
        result = approve(session, correction.id, today=TODAY)
        assert [old for old, _, _ in result["superseded"]] == [ids["A"]] and "앞선 공시" in result["superseded"][0][2]


def test_a_filing_split_in_two_covers_the_earlier_one_with_the_same_total(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        whole = add_extraction(session, ids["reit"], "N1", tranche(replaces=None, amount_krw=60_000_000_000))
        split = add_extraction(
            session, ids["reit"], "N2", tranche(replaces=None, label="고정분", amount_krw=30_000_000_000), tranche(replaces=None, label="변동분", amount_krw=30_000_000_000),
            filed=date(2026, 10, 20),
        )
        assert [e.id for e in build_plan(session, split.id, today=TODAY).earlier_pending] == [whole.id]


def test_reject_and_revert(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        extraction = add_extraction(session, ids["reit"], "N1", tranche())
        approve(session, extraction.id, today=TODAY)
        assert session.get(Debt, ids["A"]).superseded_by_id is not None
        with pytest.raises(ApprovalError, match="revert"):
            reject(session, extraction.id, note="x")

        assert revert(session, extraction.id) == 1
        assert session.get(Debt, ids["A"]).superseded_by_id is None  # 대체됐던 차입이 되살아난다
        assert extraction.status == "pending" and session.scalars(select(Debt).where(Debt.extraction_id == extraction.id)).all() == []

        reject(session, extraction.id, note="모델이 잘못 읽음")
        assert (extraction.status, extraction.review_note) == ("rejected", "모델이 잘못 읽음")
        with pytest.raises(ApprovalError, match="승인 상태가 아니다"):
            revert(session, extraction.id)


def test_a_tentative_filing_split_into_issues_later_can_be_linked_by_hand(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        tentative = add_extraction(session, ids["reit"], "N1", tranche(replaces=None, amount_krw=60_000_000_000, maturity_date="2028-06-01"))
        final = add_extraction(
            session, ids["reit"], "N2", tranche(replaces=None, amount_krw=30_000_000_000, maturity_date="2027-06-01"), tranche(replaces=None, amount_krw=30_000_000_000, maturity_date="2028-06-01"),
            filed=date(2026, 10, 20),
        )
        old = session.get(Debt, approve(session, tentative.id, today=TODAY)["created"][0])
        new = [session.get(Debt, i) for i in approve(session, final.id, today=TODAY)["created"]]
        assert old.superseded_by_id is None  # 만기별 금액이 달라 코드는 같은 차입으로 보지 못한다(그래서 이중으로 남는다)

        supersede(session, old.id, new[1].id)
        assert old.superseded_by_id == new[1].id
        with pytest.raises(ApprovalError, match="이미"):
            supersede(session, old.id, new[0].id)
        with pytest.raises(ApprovalError, match="서로 다른"):
            supersede(session, new[0].id, new[0].id)
        with pytest.raises(ApprovalError, match="같은 리츠"):
            other = Reit(name="다른리츠")
            session.add(other)
            session.flush()
            stranger = Debt(reit_id=other.id, instrument="loan", snapshot_as_of=SNAPSHOT)
            session.add(stranger)
            session.flush()
            supersede(session, new[0].id, stranger.id)

        assert unsupersede(session, old.id).superseded_by_id is None
        with pytest.raises(ApprovalError, match="대체된 적이 없다"):
            unsupersede(session, old.id)

        # 공시로 갚았다고 확인한 차입(app.debt_corrections)은 대체하지도, 대신하게 하지도 않는다
        new[0].repaid_on = date(2026, 9, 30)
        with pytest.raises(ApprovalError, match="갚았다고"):
            supersede(session, new[0].id, new[1].id)
        with pytest.raises(ApprovalError, match="갚아 남아 있지 않다"):
            supersede(session, old.id, new[0].id)
        assert old.superseded_by_id is None and new[0].superseded_by_id is None


def test_tranche_kinds_map_to_debt_instruments_and_unsupported_ones_are_refused(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        short_term = add_extraction(session, ids["reit"], "N1", tranche(instrument="other", bond_type="전자단기사채", label="전자단기사채", replaces=None))
        assert session.get(Debt, approve(session, short_term.id, today=TODAY)["created"][0]).instrument == "unsecured_bond"
        mystery = add_extraction(session, ids["reit"], "N2", tranche(instrument="other", bond_type=None, label="기타 차입", replaces=None), filed=date(2026, 10, 20))
        with pytest.raises(ApprovalError, match="차입 종류를 정할 수 없다"):
            approve(session, mystery.id, today=TODAY)


def test_a_maturity_extension_replaces_the_same_loan_with_an_earlier_maturity(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        extension = add_extraction(
            session, ids["reit"], "N1", tranche(label="갚은은행 대출 (만기 연장)", lenders=["갚은은행"], replaces=None, maturity_date="2027-12-01"),
        )
        plan = build_plan(session, extension.id, today=TODAY)
        assert [d.id for d, why in plan.tranches[0].strong] == [ids["A"]] and "만기 연장" in plan.tranches[0].strong[0][1]
        approve(session, extension.id, today=TODAY)
        assert session.get(Debt, ids["A"]).superseded_by_id is not None


# --- 차환 후 배당 계산에 이어지는지 -----------------------------------------------------


def test_without_any_approval_the_calculation_is_unchanged_and_lists_the_new_filing_as_unreflected(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        add_extraction(session, ids["reit"], "N1", tranche())
        compute_refinancing(session, today=TODAY)
    extra, assumptions = extra_interest(engine)
    assert extra == pytest.approx(3e8)  # A -2억, B +5억
    assert [n["url"] for n in assumptions["newer_borrowings"]] == ["https://dart/N1"]
    assert assumptions["applied"] == {"added": [], "replaced": []}


def test_an_approved_borrowing_replaces_the_repaid_one_instead_of_counting_the_same_money_twice(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        extraction = add_extraction(session, ids["reit"], "N1", tranche())
        approve(session, extraction.id, today=TODAY)
        compute_refinancing(session, today=TODAY)
    extra, assumptions = extra_interest(engine)
    assert extra == pytest.approx(4.6e8)  # N -0.4억, B +5억 (A는 빠졌다)
    assert assumptions["newer_borrowings"] == []  # 처리한 공시는 "아직 반영하지 못함"에서 빠진다
    names = [loan["name"] for loan in assumptions["loans"]]
    assert len(names) == 2 and not any("갚은은행" in n for n in names)
    added, replaced = assumptions["applied"]["added"], assumptions["applied"]["replaced"]
    assert [(a["url"], a["principal_krw"], a["maturity_date"]) for a in added] == [("https://dart/N1", 4e10, "2027-06-01")]
    assert [(r["name"], r["replaced_by"], r["url"]) for r in replaced] == [("대출(담보 불명) · 갚은은행", "대출(담보 불명) · B은행", "https://dart/N1")]
    assert any("확인해 반영한 차입이 1건" in note for note in assumptions["notes"])
    assert not any("반영하지 못해" in note for note in assumptions["notes"])


def test_reverting_restores_the_original_calculation(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        extraction = add_extraction(session, ids["reit"], "N1", tranche())
        approve(session, extraction.id, today=TODAY)
        revert(session, extraction.id)
        compute_refinancing(session, today=TODAY)
    assert extra_interest(engine)[0] == pytest.approx(3e8)


def test_a_filing_older_than_a_newly_loaded_debt_list_is_not_counted_twice(world):
    engine, ids = world
    with Session(engine) as session, session.begin():
        extraction = add_extraction(session, ids["reit"], "N1", tranche())
        approve(session, extraction.id, today=TODAY)
        # 승인한 공시(2026-10-16)보다 늦은 기준일로 목록을 다시 적재했다고 하자: 공시 내용은 새 목록에 이미 들어 있다
        session.add(Debt(reit_id=ids["reit"], instrument="loan", rate_type="fixed", rate_pct=4.6, spread_pct=1.0, benchmark_index="CD_91D", lender="B은행",
                         amount_million_krw=40000, maturity_date=date(2027, 6, 1), snapshot_as_of=date(2026, 10, 31)))
        compute_refinancing(session, today=TODAY)
    _, assumptions = extra_interest(engine)
    assert assumptions["snapshot_as_of"] == "2026-10-31"
    assert [loan["name"] for loan in assumptions["loans"]] == ["대출(담보 불명) · B은행"]  # 새 기준일 목록의 행만, 승인한 행은 쓰지 않는다
    assert assumptions["applied"]["added"] == []


def test_a_reit_with_only_approved_filings_is_calculated_too(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        add_rates(session)
        reit = Reit(name="공시만리츠")
        session.add(reit)
        session.flush()
        extraction = add_extraction(session, reit.id, "N1", tranche(replaces=None, rate_type="floating", fixed_rate_pct=None, benchmark="CD_91D", spread_pct=1.0))
        approve(session, extraction.id, today=TODAY)
        run = compute_refinancing(session, today=TODAY)
    assert run.stored == {"공시만리츠": 3}
    extra, assumptions = extra_interest(migrated_engine)
    assert assumptions["snapshot_as_of"] is None
    assert extra == pytest.approx(0.0)  # CD(공시 접수일 기준) 3.5 + 1.0 -> 지금 3.5 + 1.0, 변화 없음
    # 기준일이 없는 리츠의 안내 문장에 파이썬의 None이 그대로 찍히지 않는다
    assert any("확인해 반영한 차입이 1건" in note for note in assumptions["notes"])
    assert not any("None" in note for note in assumptions["notes"])
