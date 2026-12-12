"""Q&A 도구 get_ownership(지분 구조)과 compare_refinancing(리츠 비교). 임시 Postgres에서 확인한다.

지분 구조는 Neo4j 없이 Postgres의 점과 연결로 만들고, 지분율은 GET /graph와 같이 정수 %로 반올림해 소수를 내보내지 않는다.
리츠 비교는 refi_cache의 현재 금리 시나리오로 줄 세우고, 견줄 수 없는 리츠는 이유를 달아 따로 적는다.
"""
import re
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.models import Debt, Disclosure, Reit
from app.ownership import curated, repo
from app.qa import guard, tools

IGIS_JSON = Path(curated.DATA_DIR) / "igis_residence.json"
PRECISE_SHARE = re.compile(r"\d+\.\d+\s*%")
EXAMPLES_JS = Path(__file__).resolve().parents[2] / "frontend" / "src" / "qaShared.js"


@pytest.fixture
def session(migrated_engine):
    with Session(migrated_engine) as s:
        yield s


# --- 지분 구조 --------------------------------------------------------------------------------------------------


def seed_igis(session):
    reit = Reit(name="이지스레지던스리츠", corp_code="01436628")
    session.add(reit)
    session.flush()
    curated.load_file(session, IGIS_JSON)
    # build_graph는 오늘을 기준으로 1년 안 만기를 가르므로 날짜도 오늘에서 잡는다
    session.add(
        Debt(
            reit_id=reit.id, instrument="loan", amount_million_krw=101_388, maturity_date=date.today() + timedelta(days=100),
            snapshot_as_of=date(2026, 6, 30), matched_assets=["이지스458호"], consolidation_scope="non_consolidated_lookthrough", lookthrough_only=True,
        )
    )
    session.commit()
    return reit


def seed_dart_only(session):
    """OpenDART 표로만 만든 한 단계 구조: 주주 하나(30%), 출자처 둘(100%, 0.4%)."""
    reit = Reit(name="나리츠", corp_code="00000002")
    session.add(reit)
    session.flush()
    session.add(Disclosure(rcept_no="20260911000001", reit_id=reit.id, report_name="반기보고서 (2026.06)", filed_at=date(2026, 9, 11)))
    root = repo.reit_entity(session, reit)
    holder = repo.upsert_entity(session, key="name:주주", name="주주(주)", kind="holder", origin="dart", label="주주")
    sub = repo.upsert_entity(session, key="name:나자리츠", name="나자리츠", kind="subsidiary", origin="dart", label="나(자리츠)")
    tiny = repo.upsert_entity(session, key="name:작은회사", name="작은회사", kind="company", origin="dart", label="작은회사")
    common = dict(basis="shares", origin="dart", as_of=date(2026, 6, 30), rcept_no="20260911000001")
    repo.upsert_edge(session, holder, root, share=Decimal("0.3"), note="최대주주", **common)
    repo.upsert_edge(session, root, sub, share=Decimal("1"), note="경영참여", **common)
    repo.upsert_edge(session, root, tiny, share=Decimal("0.004"), note="단순투자", **common)
    session.commit()
    return reit


def test_ownership_rounds_every_share_and_shows_paths_and_debts(session):
    reit = seed_igis(session)
    box = tools.Toolbox(session, None, reit_id=reit.id)

    result = box.run("get_ownership", {})

    assert result.ok and result.summary.startswith("출자처 17곳")
    content = result.content
    # 지분율은 정수 %와 범위만. 공시 원문의 38.34%나 근거 줄의 소수는 나오지 않는다
    assert PRECISE_SHARE.findall(content) == []
    assert "38.34" not in content and "7.91" not in content
    assert "- 이지스 151호(펀드): 실질 지분 51%" in content  # 50.512%를 반올림
    assert "직접 지분: 이지스레지던스리츠 46%, 이지스 166호(재간접) 10%" in content
    assert "경로: 이지스레지던스리츠 → 이지스 151호(46%); 이지스레지던스리츠 → 이지스 166호(재간접)(41%) → 이지스 151호(10%)" in content
    assert "실질 지분 99% 초과" in content and "실질 지분 1% 미만" in content  # 99.98%를 100%로, 0.27%를 0%로 쓰지 않는다
    assert "펀드 전체 좌수 기준" in content and "기준일 2026-06-30" in content
    # Illini Tower에 붙은 1년 안 만기 차입
    assert "배정된 차입: 1,014억 원, 그중 1년 안 만기 1,014억 원" in content
    # 차환 후 배당 계산의 귀속 몫과 섞어 쓰지 않게 기준을 밝힌다
    assert "그 점 전체의 차입이고 리츠 귀속 몫이 아니다" in content and "값이 다를 수 있다" in content
    assert "좌수" in content.split("참고:")[-1]  # GET /graph와 같은 기준 안내
    # 근거는 공시 문서마다 하나이고 인용에도 소수가 없다
    sources = list(box.sources.values())
    assert 1 <= len(sources) <= tools.MAX_OWNERSHIP_SOURCES
    assert len({s.rcept_no for s in sources}) == len(sources)
    for source in sources:
        assert source.kind == "ownership" and source.url.startswith("https://dart.fss.or.kr/dsaf001/main.do?rcpNo=")
        assert PRECISE_SHARE.findall(source.quote) == [] and "정수 %로 반올림" in source.quote
        assert f"[{source.id}]" in content
    assert box.evidence == [content]


def test_a_dart_only_reit_says_it_is_one_level_and_lists_holders(session):
    reit = seed_dart_only(session)
    box = tools.Toolbox(session, None)

    result = box.run("get_ownership", {"reit": "나리츠"})

    assert result.ok and result.summary == "출자처 2곳, 주주 1곳"
    content = result.content
    assert "한 단계" in content and "펀드 아래는 아직 공시 원문으로 확인하지 않았다" in content
    assert "- 주주: 30% (관계 최대주주, 주식 수 기준, 기준일 2026-06-30) [S1]" in content
    assert "- 나(자리츠): 실질 지분 100% [S1]" in content  # 이름에 붙은 (자리츠)를 다시 붙이지 않는다
    assert "- 작은회사(회사): 실질 지분 1% 미만 [S1]" in content
    assert "출자 목적: 단순투자" in content
    assert "경로:" not in content  # 한 단계뿐이라 따로 적을 경로가 없다
    (source,) = box.sources.values()
    assert source.title == "지분 구조: 나리츠 (반기보고서 (2026.06))" and source.filed_at == "2026-09-11"
    again = box.run("get_ownership", {"reit": "나리츠"})
    assert again.ok and list(box.sources) == ["S1"]  # 다시 불러도 같은 문서에 새 번호를 매기지 않는다


def test_ownership_without_a_stored_structure_says_so(session):
    session.add_all([Reit(name="빈리츠", corp_code="00000009"), Reit(name="코드없는리츠")])
    session.commit()
    box = tools.Toolbox(session, None)
    for name in ("빈리츠", "코드없는리츠"):
        result = box.run("get_ownership", {"reit": name})
        assert result.ok and "지분 구조 자료가 아직" in result.content
    assert box.sources == {}


def test_share_text_never_writes_decimals():
    assert tools.share_text(0.29) == "29%"  # int(0.29 * 100)이면 28%가 된다
    assert tools.share_text(0.0, "below") == "1% 미만" and tools.share_text(0.99, "above") == "99% 초과"
    assert tools.share_text(1.0) == "100%" and tools.share_text(None) == "알 수 없음"


# --- 리츠 비교 -------------------------------------------------------------------------------------------------


def loan(name, principal, share=1.0):
    return dict(name=name, principal_krw=principal, share=share, maturity_date="2027-04-01", benchmark="CD_91D", spread_low_pct=1.2, spread_high_pct=1.6, spread_basis="공시")


def cache_row(reit, *, as_of=date(2026, 11, 13), loans=(), excluded=(), dps=100.0, base=None):
    scenario = dict(shift_pct=0.0, extra_interest_low=1e9, extra_interest_high=3e9, dps_low=90.0, dps_high=96.0, price_low=None, price_high=None)
    if not loans:  # refi_batch는 1년 안 만기 차입이 없으면 이자 증가 0, 차환 후 배당 = 현재 배당으로 적는다
        scenario.update(extra_interest_low=0.0, extra_interest_high=0.0, dps_low=dps, dps_high=dps)
    scenario.update(base or {})
    return dict(
        reit_id=reit.id, reit=reit.name, as_of=as_of, loans=list(loans), excluded=list(excluded), current_dps=dps,
        scenarios=[dict(scenario, shift_pct=-1.0), scenario],
    )


def rank_lines(content):
    return [line for line in content.splitlines() if re.match(r"(?:공동 )?\d+위 ", line)]


def verdict(content):
    return next(line for line in content.splitlines() if line.startswith((tools.SETTLED, tools.UNSETTLED)))


def add_reits(session, *names):
    reits = {name: Reit(name=name) for name in names}
    session.add_all(reits.values())
    session.commit()
    return reits


@pytest.fixture
def compared(session, monkeypatch):
    r = add_reits(session, "가리츠", "나리츠", "다리츠", "라리츠", "마리츠", "바리츠", "사리츠")
    rows = [
        # 가: 원금 2,000억 중 절반만 리츠 몫(연결 대상이 아닌 차입) -> 귀속 1,000억
        cache_row(r["가리츠"], loans=[loan("가 대출", 200e9, share=0.5)], base=dict(extra_interest_low=2e9, extra_interest_high=4e9, dps_low=80.0, dps_high=90.0)),
        # 나: 1년 안 만기로 확인됐지만 기준금리가 없어 뺀 외화 차입 500억이 있다 -> 넣으면 최대 2,300억
        cache_row(r["나리츠"], loans=[loan("나 대출", 150e9), loan("나 사채", 30e9)], excluded=[dict(name="나 외화", reason="기준금리 없음", principal_krw=50e9)],
                  base=dict(extra_interest_low=-2e9, extra_interest_high=1e9, dps_low=99.0, dps_high=103.0)),
        cache_row(r["다리츠"], loans=[loan("다 대출", 50e9)], dps=None, base=dict(dps_low=None, dps_high=None)),
        # 라: 계산에 넣은 차입 없이 만기를 모르는 차입만 있다 -> 0인지 알 수 없어 빠진다
        cache_row(r["라리츠"], loans=[], excluded=[dict(name="라 대출", reason="만기를 알 수 없다", principal_krw=20e9)]),
        # 마: 1년 안 만기 차입이 없다 -> 값이 0이라 순위에 든다
        cache_row(r["마리츠"], loans=[]),
        # 바: 이 리츠만 예전 날 계산이 가장 최근이다 -> 빠지지 않고 기준일을 달아 견준다
        cache_row(r["바리츠"], as_of=date(2026, 10, 1), loans=[loan("바 대출", 30e9)]),
        # 사리츠는 계산이 없다
    ]
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: rows)
    return r


def test_compare_ranks_debt_due_by_the_reits_attributed_share_and_lists_who_is_left_out(session, compared):
    box = tools.Toolbox(session, None)

    result = box.run("compare_refinancing", {"metric": "debt_due_1y"})

    assert result.ok and result.summary == "5곳 비교, 2곳 빠짐"
    content = result.content
    # 귀속 몫으로 줄 세운다: 나 1,800억 > 가 1,000억(원금 2,000억의 절반) > 다 500억 > 바 300억 > 마 0원
    assert rank_lines(content) == [
        "1위 나리츠: 1,800억 원 (차입 2건). 계산에서 뺀 1년 안 만기 차입 1건(원금 500억 원)은 값에 없다(넣으면 최대 2,300억 원)",
        "2위 가리츠: 1,000억 원 (차입 1건, 원금 합계 2,000억 원 중 리츠 귀속 몫)",
        "3위 다리츠: 500억 원 (차입 1건)",
        "4위 바리츠: 300억 원 (차입 1건) (금리 기준일 2026-10-01)",
        "5위 마리츠: 0원 (1년 안에 만기가 오는 차입이 없다)",
    ]
    assert "비교한 리츠 5곳" in content and "순위에 없다" in content
    assert "라리츠: 계산에 넣은 1년 안 만기 차입이 없다. 만기를 알 수 없어 뺀 차입 1건(원금 200억 원)이 있어 값을 알 수 없다" in content
    assert "사리츠: 차환 후 배당 계산이 없다" in content
    # 뺀 차입을 모두 넣어도 나리츠를 넘는 리츠가 없다(라 최대 200억, 가 1,000억)
    assert verdict(content) == f"{tools.SETTLED}: 1위 나리츠는 계산에서 뺀 차입을 모두 넣어도 비교한 다른 리츠보다 많다."
    assert tools.UNSETTLED not in content
    (source,) = box.sources.values()
    assert source.kind == "refinancing"
    assert source.title == "차환 후 배당 계산: 리츠 5곳 비교 (금리 기준일 2026-11-13, 다른 기준일 계산 1곳 포함)"
    assert "1위 나리츠" in source.quote and f"[{source.id}]" in content.splitlines()[0]


def test_one_reit_recomputed_on_a_later_day_does_not_shrink_the_comparison(session, monkeypatch):
    # refi_batch --reit로 한 리츠만 다음 날 다시 계산한 경우. 리츠마다 가장 최근 계산을 쓰므로 비교는 그대로 3곳이다
    r = add_reits(session, "가리츠", "나리츠", "다리츠")
    rows = [
        cache_row(r["가리츠"], as_of=date(2026, 11, 14), loans=[loan("가 대출", 90e9)]),
        cache_row(r["나리츠"], loans=[loan("나 대출", 1390e9)]),
        cache_row(r["다리츠"], loans=[loan("다 대출", 500e9)]),
    ]
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: rows)
    box = tools.Toolbox(session, None)

    result = box.run("compare_refinancing", {"metric": "debt_due_1y"})

    assert result.summary == "3곳 비교, 0곳 빠짐"
    assert rank_lines(result.content) == [
        "1위 나리츠: 1조 3,900억 원 (차입 1건)",
        "2위 다리츠: 5,000억 원 (차입 1건)",
        "3위 가리츠: 900억 원 (차입 1건) (금리 기준일 2026-11-14)",
    ]
    assert "금리 기준일이 2026-11-13가 아닌 1곳은 줄 끝에 기준일을 적었다" in result.content
    (source,) = box.sources.values()
    assert source.title == "차환 후 배당 계산: 리츠 3곳 비교 (금리 기준일 2026-11-13, 다른 기준일 계산 1곳 포함)"


def test_excluded_debt_that_could_overtake_the_top_is_shown_and_blocks_a_superlative(session, monkeypatch):
    # 다: 귀속 지분율을 몰라 뺀 1년 안 만기 차입 600억과 만기를 모르는 차입 50억. 넣으면 최대 1,450억이라 1위 1,390억을 넘을 수 있다
    r = add_reits(session, "가리츠", "나리츠", "다리츠")
    rows = [
        cache_row(r["가리츠"], loans=[loan("가 대출", 100e9)]),
        cache_row(r["나리츠"], loans=[loan("나 대출", 139e9)]),
        cache_row(r["다리츠"], loans=[loan("다 대출", 80e9)], excluded=[
            dict(name="다 펀드 대출", reason="이 리츠의 지분 구조를 아직 적지 않았다", principal_krw=60e9),
            dict(name="다 사채", reason="만기를 알 수 없다", principal_krw=5e9),
        ]),
    ]
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: rows)

    result = tools.Toolbox(session, None).run("compare_refinancing", {"metric": "debt_due_1y"})

    assert rank_lines(result.content)[1] == (
        "2위 가리츠: 1,000억 원 (차입 1건)"
    )
    assert rank_lines(result.content)[2] == (
        "3위 다리츠: 800억 원 (차입 1건). 계산에서 뺀 1년 안 만기 차입 1건(원금 600억 원), 만기를 알 수 없어 뺀 차입 1건(원금 50.0억 원)은 값에 없다(넣으면 최대 1,450억 원)"
    )
    assert verdict(result.content) == f"{tools.UNSETTLED}: 계산에서 뺀 차입을 넣으면 1위 나리츠와 다리츠의 순서가 바뀔 수 있다. 순위는 계산에 넣은 차입만으로 매긴 순서다."


def test_reits_without_debt_due_rank_as_zero_in_ascending_order(session, compared):
    box = tools.Toolbox(session, None)

    result = box.run("compare_refinancing", {"metric": "debt_due_1y", "order": "asc", "limit": 2})

    # 1년 안 만기 차입이 없는 마리츠가 가장 작은 값(0원)이다. 만기를 모르는 차입만 있는 라리츠도 0일 수 있어 1위를 단정하지 않는다
    assert rank_lines(result.content) == ["1위 마리츠: 0원 (1년 안에 만기가 오는 차입이 없다)", "2위 바리츠: 300억 원 (차입 1건) (금리 기준일 2026-10-01)"]
    assert verdict(result.content).startswith(f"{tools.UNSETTLED}: 계산에서 뺀 차입을 넣으면 1위 마리츠와 라리츠의")


def test_compare_dividend_change_uses_the_midpoint_and_flags_overlapping_ranges(session, compared):
    box = tools.Toolbox(session, None)

    result = box.run("compare_refinancing", {"metric": "dividend_change"})

    content = result.content
    assert "작은 값부터(많이 줄어드는 것부터)" in content.splitlines()[0]
    # 가: (80-100)/100 = -20%, (90-100)/100 = -10%, 가운데 -15%. 바: -10% ~ -4%. 마: 차입이 없어 0%. 나: -1% ~ +3%
    assert rank_lines(content) == [
        "1위 가리츠: 가운데 -15.0% (범위 -20.0% ~ -10.0%; 차환 후 1주 배당 80 ~ 90원, 현재 100원)",
        "2위 바리츠: 가운데 -7.0% (범위 -10.0% ~ -4.0%; 차환 후 1주 배당 90 ~ 96원, 현재 100원) (금리 기준일 2026-10-01)",
        "3위 마리츠: 가운데 +0.0% (범위 +0.0% ~ +0.0%; 차환 후 1주 배당 100 ~ 100원, 현재 100원, 1년 안에 만기가 오는 차입이 없다)",
        "4위 나리츠: 가운데 +1.0% (범위 -1.0% ~ +3.0%; 차환 후 1주 배당 99 ~ 103원, 현재 100원). 계산에서 뺀 1년 안 만기 차입 1건(원금 500억 원)은 값에 없다",
    ]
    # 가의 위쪽 끝(-10%)이 바의 아래쪽 끝(-10%)에 닿아 가운데 값의 순서만으로 '가장'이라 하지 않는다
    assert verdict(content) == f"{tools.UNSETTLED}: 1위 가리츠의 범위가 바리츠의 범위와 겹친다. 순위는 범위의 가운데 값으로 매긴 순서다."
    assert "다리츠: 현재 배당이나 주식 수 자료가 없어" in content
    assert "(차환 후 1주 배당 − 현재 1회 1주 배당) ÷ 현재 1회 1주 배당" in content


def test_dividend_change_descending_puts_an_unchanged_dividend_above_a_cut(session, compared):
    result = tools.Toolbox(session, None).run("compare_refinancing", {"metric": "dividend_change", "order": "desc"})

    assert [line.split(":")[0] for line in rank_lines(result.content)] == ["1위 나리츠", "2위 마리츠", "3위 바리츠", "4위 가리츠"]
    assert verdict(result.content) == f"{tools.UNSETTLED}: 1위 나리츠의 범위가 마리츠의 범위와 겹친다. 순위는 범위의 가운데 값으로 매긴 순서다."


def test_separate_ranges_let_the_top_stand(session, monkeypatch):
    r = add_reits(session, "가리츠", "나리츠")
    rows = [
        cache_row(r["가리츠"], loans=[loan("대출", 100e9)], base=dict(extra_interest_low=50e8, extra_interest_high=60e8)),
        cache_row(r["나리츠"], loans=[loan("대출", 100e9)], base=dict(extra_interest_low=10e8, extra_interest_high=49e8)),
    ]
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: rows)

    result = tools.Toolbox(session, None).run("compare_refinancing", {"metric": "extra_interest"})

    assert verdict(result.content) == f"{tools.SETTLED}: 1위 가리츠의 범위는 비교한 다른 리츠의 범위와 겹치지 않는다."
    assert tools.UNSETTLED not in result.content


def test_excluded_debt_blocks_a_superlative_on_interest_even_without_overlap(session, monkeypatch):
    # 범위는 겹치지 않지만 나리츠에 귀속 지분율을 몰라 뺀 1년 안 만기 차입이 있다. 그 차입의 이자는 값에 없어 1위가 바뀔 수 있다
    r = add_reits(session, "가리츠", "나리츠")
    rows = [
        cache_row(r["가리츠"], loans=[loan("대출", 100e9)], base=dict(extra_interest_low=50e8, extra_interest_high=60e8)),
        cache_row(r["나리츠"], loans=[loan("대출", 100e9)], excluded=[dict(name="펀드 대출", reason="지분 구조 없음", principal_krw=500e9)],
                  base=dict(extra_interest_low=10e8, extra_interest_high=49e8)),
    ]
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: rows)

    result = tools.Toolbox(session, None).run("compare_refinancing", {"metric": "extra_interest"})

    assert verdict(result.content) == f"{tools.UNSETTLED}: 나리츠에는 계산에서 뺀 차입이 있어 그 차입을 넣으면 1위가 바뀔 수 있다. 순위는 계산에 넣은 차입만으로 매긴 순서다."


def test_compare_respects_order_and_limit(session, compared):
    box = tools.Toolbox(session, None)

    result = box.run("compare_refinancing", {"metric": "extra_interest", "order": "asc", "limit": 1})

    assert rank_lines(result.content) == [
        "1위 나리츠: 가운데 -5.0억 원 (범위 -20.0억 원 ~ 10.0억 원). 계산에서 뺀 1년 안 만기 차입 1건(원금 500억 원)은 값에 없다"
    ]
    assert "그 밖의 4곳은 보여 주지 않았다(limit 1)" in result.content
    assert "비교한 리츠 5곳" in result.content  # limit은 보여 주는 줄 수만 줄인다
    assert verdict(result.content).startswith(f"{tools.UNSETTLED}: 1위 나리츠의 범위가 마리츠")


def test_equal_shown_values_share_a_rank_so_a_name_order_is_never_a_superlative(session, monkeypatch):
    r = add_reits(session, "가리츠", "나리츠", "다리츠")
    rows = [
        cache_row(r["가리츠"], loans=[loan("대출", 100e9)]),
        cache_row(r["나리츠"], loans=[loan("대출", 100.01e9)]),  # 보여 주는 값은 같은 1,000억 원
        cache_row(r["다리츠"], loans=[loan("대출", 50e9)]),
    ]
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: rows)

    result = tools.Toolbox(session, None).run("compare_refinancing", {"metric": "debt_due_1y"})

    assert rank_lines(result.content) == ["공동 1위 나리츠: 1,000억 원 (차입 1건)", "공동 1위 가리츠: 1,000억 원 (차입 1건)", "3위 다리츠: 500억 원 (차입 1건)"]
    assert "공동 순위" in result.content
    assert verdict(result.content) == f"{tools.UNSETTLED}: 나리츠, 가리츠가 공동 1위다. 한 리츠를 '가장'이라고 하지 않는다."


def test_compare_rejects_unknown_metrics_and_extra_fields(session, compared):
    box = tools.Toolbox(session, None)
    for bad in ({"metric": "price"}, {}, {"metric": "debt_due_1y", "limit": 99}, {"metric": "debt_due_1y", "sql": "x"}):
        result = box.run("compare_refinancing", bad)
        assert not result.ok and "입력" in result.content
    assert box.sources == {} and box.evidence == []


def test_compare_without_any_calculation_says_so(session, monkeypatch):
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: [])
    result = tools.Toolbox(session, None).run("compare_refinancing", {"metric": "debt_due_1y"})
    assert result.ok and "계산이 아직 없어" in result.content


def test_the_rank_numbers_the_model_repeats_are_grounded(session, compared):
    box = tools.Toolbox(session, None)
    box.run("compare_refinancing", {"metric": "debt_due_1y"})
    answer = (
        "1년 안에 만기가 오는 차입은 비교한 5곳 중 나리츠가 1,800억 원으로 가장 많고, 계산에서 뺀 차입을 넣으면 최대 2,300억 원입니다 [S1]. "
        "가리츠는 1,000억 원이고, 바리츠는 금리 기준일 2026-10-01 계산입니다 [S1]."
    )
    assert guard.ungrounded_numbers(answer, box.evidence) == []


# --- 등록과 화면 ---------------------------------------------------------------------------------------------------


def test_new_tools_are_registered_with_labels_and_readable_event_input():
    names = [d["name"] for d in tools.TOOL_DEFINITIONS]
    assert names[-2:] == ["get_ownership", "compare_refinancing"]
    assert tools.TOOL_LABELS["get_ownership"] == "지분 구조 조회" and tools.TOOL_LABELS["compare_refinancing"] == "리츠 비교"
    compare = next(d for d in tools.TOOL_DEFINITIONS if d["name"] == "compare_refinancing")
    assert compare["input_schema"]["properties"]["metric"]["enum"] == list(tools.METRICS)
    assert tools.tool_event_input("compare_refinancing", {"metric": "debt_due_1y", "order": "desc", "limit": 5}) == {
        "metric": "1년 안 만기 차입",
        "order": "큰 값부터",
        "limit": 5,
    }


def test_example_questions_name_a_reit_or_compare_and_are_not_read_as_advice():
    source = EXAMPLES_JS.read_text(encoding="utf-8")
    block = re.search(r"export const EXAMPLES = \[(.*?)\]", source, re.S).group(1)
    examples = re.findall(r"'([^']+)'", block)
    assert len(examples) >= 3
    for question in examples:
        assert not guard.asks_for_advice(question), question
        assert "리츠" in question, question  # 리츠 이름이 있거나 여러 리츠를 견주는 질문
