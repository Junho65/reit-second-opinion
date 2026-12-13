"""Q&A 도구(get_valuation, get_refinancing, search_disclosures): 리츠 찾기, 입력 검사, 가치 조회·배당 계산 글, 공시 검색의 근거 번호. 임시 Postgres에서 확인한다."""
from datetime import date, datetime
from decimal import Decimal
from types import SimpleNamespace

import pytest
from sqlalchemy.orm import Session

from app.models import Asset, Reit
from app.qa import tools


@pytest.fixture
def session(migrated_engine):
    with Session(migrated_engine) as s:
        yield s


@pytest.fixture
def reits(session):
    han = Reit(name="한화리츠", corp_code="00000001")
    lotte = Reit(name="롯데리츠", corp_code="00000002")
    lotte_two = Reit(name="롯데위탁관리리츠", corp_code="00000003")
    session.add_all([han, lotte, lotte_two])
    session.commit()
    session.add_all(
        [
            Asset(reit_id=han.id, name="한화빌딩", address="서울 중구", acquisition_price=Decimal("321000000000"), currency="KRW", acquired_at=date(2025, 3, 1)),
            Asset(reit_id=han.id, name="판교사옥", address="경기 성남", acquisition_price=Decimal("150000000000"), currency="KRW", acquired_at=date(2024, 6, 1)),
        ]
    )
    session.commit()
    return han, lotte, lotte_two


def valuation_row(asset_id, **overrides):
    row = dict(
        asset_id=asset_id,
        estimated_value=330e9,
        land_value=200e9,
        building_value=130e9,
        range_low=290e9,
        range_high=375e9,
        fsd=0.12,
        purchase_percentile=42.5,
        within_range=True,
        model_version="2026-10",
        computed_at=datetime(2026, 11, 1, 9, 0),
    )
    row.update(overrides)
    return row


def refinancing_row(**overrides):
    row = dict(
        as_of=date(2026, 11, 10),
        snapshot_as_of="2026-06-30",
        horizon_from="2026-11-10",
        horizon_to="2027-11-10",
        benchmarks={"CD_91D": {"value_pct": 2.8}, "KTB_3Y": {"value_pct": 3.1}},
        current_dps=250.0,
        dps_period_end="2026-06-30",
        periods_per_year=2,
        price=4000.0,
        price_as_of="2026-11-10",
        shares=100_000_000,
        scenarios=[
            dict(shift_pct=-1.0, extra_interest_low=-2e9, extra_interest_high=-1e9, dps_low=255.0, dps_high=260.0, price_low=4100.0, price_high=4200.0),
            dict(shift_pct=0.0, extra_interest_low=1e9, extra_interest_high=3e9, dps_low=240.0, dps_high=248.0, price_low=3800.0, price_high=3950.0),
        ],
        loans=[dict(name="A은행 대출", principal_krw=50e9, maturity_date="2027-04-01", benchmark="CD_91D", spread_low_pct=1.2, spread_high_pct=1.6, spread_basis="공시 가산금리")],
        excluded=[dict(name="B사채", reason="무담보사채는 가산금리를 알 수 없다")],
        not_due=3,
        already_matured=0,
        applied={},
        newer_borrowings=[],
        notes=["시험용 비고"],
    )
    row.update(overrides)
    return row


def hit(chunk_id, text="차입금은 3년 만기로 조달한다.", section="3. 자금 차입", **overrides):
    values = dict(
        chunk_id=chunk_id,
        rcept_no="20260101000001",
        reit_id=1,
        reit="한화리츠",
        report_name="투자설명서",
        kind="borrowing",
        filed_at=date(2026, 1, 5),
        section=section,
        text=text,
        url="https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260101000001",
        score=0.9,
    )
    values.update(overrides)
    return SimpleNamespace(**values)  # retrieval.Hit과 같은 속성


def test_resolve_reit_by_name_context_and_partial(session, reits):
    han, lotte, lotte_two = reits
    box = tools.Toolbox(session, None, reit_id=han.id)
    assert box.resolve_reit(None).id == han.id  # 화면에서 고른 리츠
    assert box.resolve_reit("롯데리츠").id == lotte.id  # 이름이 정확히 같으면 그 리츠
    assert box.resolve_reit("한화").id == han.id  # 일부만 써도 하나뿐이면 찾는다
    with pytest.raises(LookupError, match="여러 곳"):
        box.resolve_reit("롯데")
    with pytest.raises(LookupError, match="찾지 못"):
        box.resolve_reit("없는리츠")
    with pytest.raises(LookupError, match="리츠를 정해야"):
        tools.Toolbox(session, None).resolve_reit(None)


def test_unknown_tool_and_bad_input_come_back_as_errors_not_exceptions(session, reits):
    box = tools.Toolbox(session, None, reit_id=reits[0].id)
    assert not box.run("delete_everything", {}).ok
    bad = box.run("search_disclosures", {"query": "", "limit": 99})
    assert not bad.ok and "입력" in bad.content
    extra = box.run("get_valuation", {"reit": "한화리츠", "sql": "drop table reit"})
    assert not extra.ok
    assert box.sources == {} and box.evidence == []  # 실패한 결과는 근거로 쓰지 않는다


def test_valuation_lists_every_asset_and_numbers_only_estimated_ones(session, reits, monkeypatch):
    han = reits[0]
    assets = {a.name: a.id for a in session.query(Asset).filter_by(reit_id=han.id)}
    monkeypatch.setattr(tools, "latest_valuations", lambda s, reit_name=None: [valuation_row(assets["한화빌딩"])])
    box = tools.Toolbox(session, None, reit_id=han.id)

    result = box.run("get_valuation", {})

    assert result.ok and result.summary == "자산 2건 중 추정 1건"
    assert "한화빌딩" in result.content and "판교사옥" in result.content
    assert "3,210억 원" in result.content  # 편입가
    assert "추정 범위 안" in result.content
    assert "가치 모델 추정 없음" in result.content  # 판교사옥
    assert "exp(±FSD)" in result.content and "68%" in result.content  # 범위를 읽는 법은 도구 설명이 아니라 결과에 있어야 모델이 근거로 인용한다
    assert list(box.sources) == ["S1"]  # 추정이 있는 자산만 근거가 된다
    source = box.sources["S1"]
    assert source.kind == "valuation" and "한화빌딩" in source.title
    assert "[S1]" in result.content
    assert box.evidence == [result.content]


def test_valuation_shows_the_appraisal_with_its_basis_and_a_dart_source(session, reits, monkeypatch):
    han = reits[0]
    asset = session.query(Asset).filter_by(reit_id=han.id, name="한화빌딩").one()
    asset.appraisal_value = Decimal("322000000000")
    asset.appraisal_detail = {
        "method": "mean",
        "opinions": [
            {"firm": "가감정평가법인", "value": 321000000000, "as_of": "2025-01-10", "side": "매수자 측"},
            {"firm": "나감정평가법인", "value": 323000000000, "as_of": "2025-01-10", "side": None},
        ],
        "source": {
            "title": "한화리츠 투자설명서",
            "rcept_no": "20250201000001",
            "filed_at": "2025-02-01",
            "url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20250201000001",
            "asset_name": "한화 본사빌딩",
            "evidence": ["감정평가액|321,000백만원(2025.01.10, 가감정평가법인)323,000백만원(2025.01.10, 나감정평가법인)"],
        },
        "note": None,
    }
    session.commit()
    row = valuation_row(asset.id, appraisal_percentile=38.0, appraisal_within_range=True)
    monkeypatch.setattr(tools, "latest_valuations", lambda s, reit_name=None: [row])
    box = tools.Toolbox(session, None, reit_id=han.id)

    result = box.run("get_valuation", {})

    assert result.ok
    assert (
        "편입 시점 감정가: 3,220억 원 (2곳의 평균(이 서비스가 계산) - 가감정평가법인(매수자 측) 3,210억 원, 기준일 2025-01-10; "
        "나감정평가법인 3,230억 원, 기준일 2025-01-10), 원문 이름 '한화 본사빌딩', 출처 한화리츠 투자설명서 [S1]"
    ) in result.content
    assert "감정가의 위치: 추정 분포에서 상위 38%, 추정 범위 안" in result.content  # 분위는 화면처럼 정수로만 준다
    appraisal, valuation = box.sources["S1"], box.sources["S2"]
    assert appraisal.kind == "disclosure" and appraisal.rcept_no == "20250201000001" and appraisal.url.endswith("20250201000001")
    # 공시 근거의 인용은 원문 그대로다. 서비스가 낸 평균(3,220억)은 넣지 않는다
    assert appraisal.quote == "감정평가액 | 321,000백만원(2025.01.10, 가감정평가법인)323,000백만원(2025.01.10, 나감정평가법인)"
    assert "3,220" not in appraisal.quote
    # 서비스 계산 근거에는 편입가와 감정가의 위치를 각각 이름을 붙여 적는다
    assert valuation.kind == "valuation"
    assert "편입가의 위치 추정 분포에서 상위 43%, 추정 범위 안" in valuation.quote  # 42.5는 화면처럼 올린다
    assert "감정가 3,220억 원, 감정가의 위치 추정 분포에서 상위 38%, 추정 범위 안" in valuation.quote


def test_refinancing_text_has_assumptions_exclusions_and_a_source(session, reits, monkeypatch):
    han = reits[0]
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: [refinancing_row()])
    box = tools.Toolbox(session, None)

    result = box.run("get_refinancing", {"reit": "한화리츠"})

    assert result.ok
    assert "CD 91일 2.8%" in result.content
    assert "차환 후 1주 배당 240 ~ 248원" in result.content
    assert "(기준일 2026-06-30, 연 " in result.content  # 결산일이거나 배당기준일이라 '기준일'로 쓴다
    assert "계산에서 뺀 차입 1건" in result.content and "B사채" in result.content
    assert "예측이 아니다" in result.content
    assert "차환 후 1주 배당 = 현재 1회 배당 − 차환으로 늘어난 연 이자 ÷ 주식 수 ÷ 연 배당 횟수" in result.content  # 계산식도 결과에 있어야 한다
    assert "주가 환산 = 차환 후 연 배당 × (현재 주가 ÷ 현재 연 배당)" in result.content
    assert box.sources["S1"].kind == "refinancing"
    assert "240" in box.sources["S1"].quote  # 현재 금리 시나리오가 인용문이 된다
    assert han.name in box.sources["S1"].title


def test_refinancing_without_a_calculation_says_so(session, reits, monkeypatch):
    monkeypatch.setattr(tools, "latest_refinancing", lambda s, reit_id=None: [])
    result = tools.Toolbox(session, None).run("get_refinancing", {"reit": "롯데리츠"})
    assert result.ok and "아직 계산되지 않았다" in result.content
    assert not result.content.count("[S")


def test_search_numbers_each_paragraph_once_and_passes_filters(session, reits):
    han = reits[0]
    seen = []

    def searcher(s, embedder, query, *, reit_id=None, kinds=None, k=6):
        seen.append(dict(query=query, reit_id=reit_id, kinds=kinds, k=k))
        return [hit(11), hit(12, text="담보는 부동산 근저당이다.", section="3. 자금 차입 > 담보"), hit(11)]

    box = tools.Toolbox(session, None, reit_id=han.id, searcher=searcher)
    first = box.run("search_disclosures", {"query": "차입 만기", "kind": "borrowing", "limit": 4})
    second = box.run("search_disclosures", {"query": "담보", "reit": "한화리츠"})

    assert seen[0] == dict(query="차입 만기", reit_id=han.id, kinds=["borrowing"], k=4)
    assert seen[1]["kinds"] is None and seen[1]["k"] == 6
    assert first.ok and first.summary == "문단 3개"
    assert list(box.sources) == ["S1", "S2"]  # 같은 문단(11)은 번호를 다시 받지 않는다
    assert "[S1] 한화리츠 투자설명서 (2026-01-05) | 3. 자금 차입" in first.content
    assert second.ok and list(box.sources) == ["S1", "S2"]
    assert box.sources["S1"].url.startswith("https://dart.fss.or.kr")
    assert box.sources["S1"].rcept_no == "20260101000001"


def test_search_with_no_hits_is_not_an_error_and_makes_no_source(session, reits):
    box = tools.Toolbox(session, None, reit_id=reits[0].id, searcher=lambda *a, **k: [])
    result = box.run("search_disclosures", {"query": "존재하지 않는 내용"})
    assert result.ok and "찾지 못했다" in result.content
    assert box.sources == {}


def test_event_input_is_clipped():
    shown = tools.tool_event_input("search_disclosures", {"query": "가" * 400, "limit": 3})
    assert len(shown["query"]) == 120 and shown["limit"] == 3
    assert tools.tool_event_input("x", "not a dict") == {}


def test_a_crashing_tool_is_reported_to_the_model_without_internals(session, reits):
    def broken(*args, **kwargs):
        raise RuntimeError("model file C:/secret/path is missing")

    box = tools.Toolbox(session, None, reit_id=reits[0].id, searcher=broken)
    result = box.run("search_disclosures", {"query": "차입"})
    assert not result.ok and result.summary == "도구 오류"
    assert "secret" not in result.content and "RuntimeError" not in result.content


def test_a_lookup_bug_inside_a_tool_is_a_tool_error_not_a_reit_message(session, reits):
    """리츠를 못 찾은 경우(ReitLookupError)만 메시지를 그대로 돌려주고, 코드 안의 KeyError나 IndexError는 도구 오류로 다룬다."""
    box = tools.Toolbox(session, None, reit_id=reits[0].id)

    def buggy(raw):
        return {}["asset_id"]

    box._handlers["get_valuation"] = buggy
    result = box.run("get_valuation", {})

    assert not result.ok and result.summary == "도구 오류" and "asset_id" not in result.content
    missing = box.run("get_refinancing", {"reit": "없는리츠"})
    assert not missing.ok and "찾지 못했다" in missing.content and missing.summary != "도구 오류"
