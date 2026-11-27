"""편입 자산의 감정가 표(app.appraisals): 투자설명서에서 읽은 값, 평균, 원문 근거 줄 대조, DB에 채우기."""
import io
import zipfile
from decimal import Decimal

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.appraisals import APPRAISALS, Appraisal, Opinion, apply_appraisals, validate, verify
from app.asset_links import LINKS
from app.models import Asset, Reit


def by_asset(name: str) -> Appraisal:
    return next(item for item in APPRAISALS if item.asset == name)


def make(*opinions, reit="a", asset="b", rcept_no="20260101000001", evidence=("근거 줄",)) -> Appraisal:
    return Appraisal(reit, asset, tuple(opinions), "s", rcept_no, "2026-01-01", source_name=asset, evidence=evidence)


def document(*lines: str) -> bytes:
    """OpenDART document.xml 응답처럼 문단마다 한 줄인 원문을 zip으로 싼다."""
    xml = "<DOCUMENT><BODY>" + "".join(f"<P>{line}</P>" for line in lines) + "</BODY></DOCUMENT>"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.xml", xml)
    return buffer.getvalue()


def test_the_table_has_no_contradiction():
    validate()


def test_every_validated_asset_has_an_appraisal():
    """편입가 검증 대상(학습 표본과 이은 자산)마다 감정가가 있어야 카드에 감정가가 빠지지 않는다."""
    assert {(link.reit, link.asset) for link in LINKS} == {(item.reit, item.asset) for item in APPRAISALS}


@pytest.mark.parametrize(
    "asset, value_million, method",
    [
        ("장교동 한화빌딩", Decimal("808100"), "mean"),  # 경일 808,000과 대일 808,200의 평균
        ("삼성생명 잠실빌딩", Decimal("208160"), "mean"),  # 대화 207,900과 대일 208,420의 평균
        ("SK플래닛판교사옥", Decimal("360700"), "single"),
        ("이마트타워", Decimal("370000"), "single"),
        ("에이원타워 당산", Decimal("163500"), "single"),
    ],
)
def test_two_appraisals_are_averaged_and_one_is_used_as_is(asset, value_million, method):
    item = by_asset(asset)
    assert item.value_million_krw == value_million
    assert item.value_krw == value_million * 1_000_000
    detail = item.detail()
    assert detail["method"] == method
    assert [o["value"] for o in detail["opinions"]] == [o.value_million_krw * 1_000_000 for o in item.opinions]
    assert detail["source"]["url"] == f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={item.rcept_no}"
    assert detail["source"]["evidence"] == list(item.evidence) and detail["source"]["asset_name"] == item.source_name


def test_every_value_is_written_in_its_evidence():
    """근거 줄은 원문 그대로라, 적은 금액(백만원 또는 억원)이 근거 줄 어딘가에 있어야 한다. 값을 옮겨 적다 틀리면 걸린다."""
    for item in APPRAISALS:
        text = " ".join(item.evidence)
        for opinion in item.opinions:
            million = f"{opinion.value_million_krw:,}"
            eok = f"{opinion.value_million_krw // 100:,}억원"
            assert million in text or (opinion.value_million_krw % 100 == 0 and eok in text), (item.asset, opinion)


def test_an_uneven_mean_is_rounded_to_the_column_scale():
    item = make(Opinion("x", 1, "2026-01-01"), Opinion("y", 2, "2026-01-01"), Opinion("z", 2, "2026-01-01"))
    assert item.value_krw == Decimal("1666666.67")


@pytest.mark.parametrize(
    "table",
    [
        (by_asset("이마트타워"), by_asset("이마트타워")),  # 같은 자산이 두 번
        (make(),),  # 평가가 없다
        (make(Opinion("x", 1, "2026-01-01"), evidence=()),),  # 근거 줄이 없다
        (make(Opinion("x", 1, "2026-01-01"), rcept_no="2026010100"),),  # 접수번호가 짧다
        (make(Opinion("x", 1, "2026-13-40")),),  # 날짜가 아니다
        (make(Opinion("x", 0, "2026-01-01")),),  # 0원
    ],
)
def test_a_contradictory_table_is_rejected(table):
    with pytest.raises(ValueError):
        validate(table)


def test_verify_finds_evidence_in_the_document_and_reports_the_missing_line():
    """표의 칸은 원문에서 ' | '로 나뉘고, 근거 줄은 '|' 하나로 맞춘 글에서 그대로 찾는다."""
    ok = make(Opinion("x", 360_700, "2025-08-22"), evidence=("SK-P타워|360,700|360,700|2025.08.22|경일감정평가법인",))
    typo = make(Opinion("x", 360_700, "2025-08-22"), asset="c", evidence=("SK-P타워|360,700|306,700|2025.08.22|경일감정평가법인",))
    page = document("[매입 시점 당시 투자부동산 감정평가내역]", "SK-P타워 | 360,700 | 360,700 | 2025.08.22 | 경일감정평가법인")
    calls = []

    def fetcher(url, params):
        calls.append(params["rcept_no"])
        return page

    problems = verify([ok, typo], key="K", fetcher=fetcher)
    assert len(problems) == 1 and "306,700" in problems[0] and problems[0].startswith("a c:")
    assert calls == ["20260101000001"]  # 같은 문서는 한 번만 받는다


@pytest.fixture
def seeded(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit = Reit(name="한화리츠")
        session.add(reit)
        session.flush()
        session.add(Asset(reit_id=reit.id, name="장교동 한화빌딩", acquisition_price=Decimal("808000000000"), currency="KRW"))
    return migrated_engine


def test_apply_fills_the_mean_and_its_basis_and_is_repeatable(seeded):
    item = by_asset("장교동 한화빌딩")
    for expected in ("set", "unchanged"):
        with Session(seeded) as session, session.begin():
            assert [r.status for r in apply_appraisals(session, [item])] == [expected]
    with Session(seeded) as session:
        asset = session.scalar(select(Asset))
        assert asset.appraisal_value == Decimal("808100000000.00")
        assert asset.appraisal_detail == item.detail()  # JSONB를 거쳐도 같다
        assert [o["firm"] for o in asset.appraisal_detail["opinions"]] == ["경일감정평가법인", "대일감정평가법인"]
        assert asset.acquisition_price == Decimal("808000000000.00")  # 편입가는 건드리지 않는다


def test_apply_replaces_a_different_value(seeded):
    with Session(seeded) as session, session.begin():
        session.scalar(select(Asset)).appraisal_value = Decimal("1")
        assert [r.status for r in apply_appraisals(session, [by_asset("장교동 한화빌딩")])] == ["set"]
    with Session(seeded) as session:
        assert session.scalar(select(Asset)).appraisal_value == Decimal("808100000000.00")


@pytest.mark.parametrize(
    "item",
    [
        make(Opinion("x", 1, "2026-01-01"), reit="한화리츠", asset="없는 자산"),
        make(Opinion("x", 1, "2026-01-01"), reit="없는 리츠", asset="장교동 한화빌딩"),
    ],
)
def test_apply_reports_an_asset_that_is_not_in_the_database(seeded, item):
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_appraisals(session, [item])] == ["no_asset"]
    with Session(seeded) as session:
        asset = session.scalar(select(Asset))
        assert asset.appraisal_value is None and asset.appraisal_detail is None
