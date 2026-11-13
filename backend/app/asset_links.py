"""편입 자산을 같은 건물의 학습 표본 행과 잇는다(asset.sample_id). 실행은 `python -m app.asset_links`.

가치 모델은 연면적, 대지면적, 준공연도, 좌표 같은 건물 특성을 학습 표본(sample)의 행에서 읽는다. 공시에서 채운 asset에는 그
특성이 없어서, 같은 건물의 표본 행을 asset.sample_id로 잇는다. 어느 행이 같은 건물인지는 사람이 확인해 아래 표에 적었다
(표본과 공시의 연면적, 대지면적, 준공연도, 가격과 날짜가 같은지 본 결과). 공시 추출은 이 연결을 건드리지 않는다.

같은 건물의 행이 여럿이면(매매 두 건, 감정 두 건) 하나만 잇고, 나머지는 same_building에 적는다. 번들을 학습할 때
그 행들도 모두 학습에서 빼야 한다. 하나라도 남으면 모델이 그 건물의 가격을 본 것이라 검증이 되지 않는다.
`--train-args`가 번들 학습에 넘길 인자(--exclude-ids, --as-of)를 이 표에서 만든다.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Asset, Reit, Sample


@dataclass(frozen=True)
class Link:
    reit: str  # reit.name
    asset: str  # asset.name
    source_id: int  # 이을 표본 행(sample.source_id)
    same_building: tuple[int, ...] = ()  # 같은 건물의 다른 표본 행. 번들 학습에서 함께 뺀다
    as_of: str | None = None  # 표본 행의 날짜가 편입일과 다를 때 추정 기준일('YYYY-MM-DD'). 번들에 같은 날짜로 담긴다
    note: str = ""


LINKS: tuple[Link, ...] = (
    Link("한화리츠", "장교동 한화빌딩", 624, note="표본에는 2024-08-12 매매 한 건뿐이다(8,080억)"),
    Link(
        "SK리츠",
        "SK플래닛판교사옥",
        571,
        same_building=(1123, 1124, 1972),
        note="표본 이름은 SK-P타워. 같은 건물 행이 넷이다: 2025-11-28과 11-26 매매(3,607억), 2025-12-31과 2026-06-30 감정. "
        "편입일의 매매 행을 잇고 나머지도 학습에서 뺀다",
    ),
    Link("삼성FN리츠", "삼성생명 잠실빌딩", 563, note="2026-03-05 매매 행(2,079억, 편입일 2026-03-17)"),
    Link(
        "한화리츠",
        "이마트타워",
        1375,
        note="표본 이름은 순화동 오렌지센터. 공시의 이마트타워(오렌지센터)와 대지 2,732.2㎡, 연면적 34,172.72㎡, 가격 3,500억이 같다",
    ),
    Link(
        "삼성FN리츠",
        "에이원타워 당산",
        815,
        as_of="2026-08-13",
        note="표본 행은 2020-02-28 매매(1,303억) 한 건뿐이다(그 뒤 소유자가 바뀌어 편입가 1,630억은 표본에 없다). "
        "건물 특성은 그 행에서 읽고, 날짜만 편입일 2026-08-13으로 바꾼다",
    ),
)


def excluded_source_ids(links: Sequence[Link] = LINKS) -> list[int]:
    """번들을 학습할 때 뺄 표본 행: 이은 행과 같은 건물의 다른 행."""
    ids: set[int] = set()
    for link in links:
        ids.add(link.source_id)
        ids.update(link.same_building)
    return sorted(ids)


def train_args(links: Sequence[Link] = LINKS) -> list[str]:
    """tools/train_bundle.py에 넘길 --exclude-ids와 --as-of."""
    args = ["--exclude-ids", *map(str, excluded_source_ids(links))]
    as_of = [f"{link.source_id}={link.as_of}" for link in links if link.as_of]
    if as_of:
        args += ["--as-of", *as_of]
    return args


@dataclass(frozen=True)
class LinkResult:
    link: Link
    status: str  # linked | unchanged | no_asset | no_sample


def apply_links(session: Session, links: Sequence[Link] = LINKS) -> list[LinkResult]:
    """표의 자산마다 asset.sample_id를 채운다. 여러 번 돌려도 같다. DB에 아직 없는 자산이나 표본은 건너뛴다."""
    results = []
    for link in links:
        asset = session.scalar(
            select(Asset).join(Reit, Asset.reit_id == Reit.id).where(Reit.name == link.reit, Asset.name == link.asset)
        )
        if asset is None:
            results.append(LinkResult(link, "no_asset"))
            continue
        sample = session.scalar(select(Sample).where(Sample.source_id == link.source_id))
        if sample is None:
            results.append(LinkResult(link, "no_sample"))
            continue
        if asset.sample_id == sample.id:
            results.append(LinkResult(link, "unchanged"))
        else:
            asset.sample_id = sample.id
            results.append(LinkResult(link, "linked"))
    return results


STATUS_TEXT = {
    "linked": "연결함",
    "unchanged": "이미 연결됨",
    "no_asset": "자산이 DB에 없다(공시 추출 전)",
    "no_sample": "표본이 DB에 없다(python -m app.ingest samples)",
}


def validate(links: Sequence[Link] = LINKS) -> None:
    """표 자체의 모순을 잡는다: 같은 행을 두 번 쓰거나, 기준일이 날짜가 아닌 경우."""
    seen: set[int] = set()
    for link in links:
        rows = (link.source_id, *link.same_building)
        if seen & set(rows) or len(set(rows)) != len(rows):
            raise ValueError(f"표본 행이 겹친다: {link.reit} {link.asset}")
        seen.update(rows)
        if link.as_of:
            date.fromisoformat(link.as_of)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="편입 자산을 같은 건물의 학습 표본 행과 잇는다(asset.sample_id)")
    parser.add_argument("--train-args", action="store_true", help="번들 학습에 넘길 --exclude-ids와 --as-of를 출력한다(DB를 쓰지 않는다)")
    args = parser.parse_args(argv)
    validate()

    if args.train_args:
        print(" ".join(train_args()))
        return 0

    from app.db import make_engine

    with Session(make_engine()) as session, session.begin():
        results = apply_links(session)
    for result in results:
        print(f"  {result.link.reit} {result.link.asset} <- 표본 {result.link.source_id}: {STATUS_TEXT[result.status]}")
    return 1 if any(result.status == "no_sample" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
