"""편입 자산과 학습 표본 행의 연결표(app.asset_links)."""
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.asset_links import LINKS, Link, apply_links, excluded_source_ids, train_args, validate
from app.models import Asset, Reit, Sample


def test_the_table_has_no_contradiction():
    validate()


def test_train_args_leave_out_every_row_of_a_linked_building():
    # SK-P타워는 표본에 같은 건물 행이 넷이다. 하나라도 학습에 남으면 모델이 편입가를 본 것이다.
    assert {571, 1123, 1124, 1972} <= set(excluded_source_ids())
    assert {link.source_id for link in LINKS} <= set(excluded_source_ids())

    args = train_args()
    assert args[0] == "--exclude-ids"
    split = args.index("--as-of")
    assert args[1:split] == [str(i) for i in excluded_source_ids()]
    assert args[split + 1 :] == ["815=2026-08-13"]  # 당산은 표본 행이 2020년 매매라 편입일로 가격 기준일을 옮긴다


def test_train_args_omit_as_of_when_no_link_needs_it():
    assert train_args([Link("리츠", "자산", 10)]) == ["--exclude-ids", "10"]


@pytest.mark.parametrize(
    "links",
    [
        (Link("a", "b", 1, same_building=(2,)), Link("c", "d", 2)),  # 한 행을 두 자산이 쓴다
        (Link("a", "b", 1, same_building=(1,)),),  # 이은 행이 같은 건물 행에도 있다
        (Link("a", "b", 1, as_of="2026-13-40"),),  # 날짜가 아니다
    ],
)
def test_a_contradictory_table_is_rejected(links):
    with pytest.raises(ValueError):
        validate(links)


@pytest.fixture
def seeded(migrated_engine):
    with Session(migrated_engine) as session, session.begin():
        reit = Reit(name="SK리츠")
        session.add(reit)
        session.flush()
        session.add(Asset(reit_id=reit.id, name="SK플래닛판교사옥"))
        session.add(Sample(source_id=571, country="Republic of Korea", deal_type="transaction", currency="KRW"))
    return migrated_engine


LINK = Link("SK리츠", "SK플래닛판교사옥", 571)


def test_apply_links_fills_sample_id_and_is_repeatable(seeded):
    for expected in ("linked", "unchanged"):
        with Session(seeded) as session, session.begin():
            assert [r.status for r in apply_links(session, [LINK])] == [expected]
    with Session(seeded) as session:
        asset = session.scalar(select(Asset))
        assert asset.sample_id == session.scalar(select(Sample.id).where(Sample.source_id == 571))


def test_apply_links_replaces_a_link_to_another_row(seeded):
    with Session(seeded) as session, session.begin():
        other = Sample(source_id=1123, country="Republic of Korea", deal_type="transaction", currency="KRW")
        session.add(other)
        session.flush()
        session.scalar(select(Asset)).sample_id = other.id
        assert [r.status for r in apply_links(session, [LINK])] == ["linked"]
    with Session(seeded) as session:
        assert session.scalar(select(Asset)).sample_id == session.scalar(select(Sample.id).where(Sample.source_id == 571))


@pytest.mark.parametrize(
    "link, status",
    [
        (Link("SK리츠", "없는 자산", 571), "no_asset"),
        (Link("없는 리츠", "SK플래닛판교사옥", 571), "no_asset"),
        (Link("SK리츠", "SK플래닛판교사옥", 999999), "no_sample"),
    ],
)
def test_apply_links_reports_what_is_not_in_the_database(seeded, link, status):
    with Session(seeded) as session, session.begin():
        assert [r.status for r in apply_links(session, [link])] == [status]
    with Session(seeded) as session:
        assert session.scalar(select(Asset)).sample_id is None
