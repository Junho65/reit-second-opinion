"""연결 대상이 아닌(look-through) 차입이 리츠에 귀속되는 몫: 지분 그래프의 실질 지분.

펀드나 해외 법인이 빌린 돈은 리츠의 재무제표에 연결되지 않지만, 그 이자는 지분만큼 리츠의 배당에 영향을 준다.
그래서 차환 후 배당 계산은 이 차입의 이자 증가에 실질 지분(리츠에서 그 점까지 가는 모든 경로의 지분율 곱을 더한 값)을 곱해 넣는다.
차입을 어느 점에 붙일지는 지분 그래프를 Neo4j에 옮길 때와 같은 규칙(build.lookthrough_claims)이다.
지분을 정하지 못하면 None과 그 이유를 돌려주고, 계산에서는 이유와 함께 빠진다.

지분율은 공시의 좌수(주식 수) 기준이다. 종류가 다른 좌수나 우선주는 배당을 받는 권리가 달라 경제적 몫과 같지 않을 수 있다.
"""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.current_debts import DebtView
from app.models import OwnershipEdge, OwnershipEntity
from app.ownership.build import lookthrough_claims
from app.ownership.graph import CycleError, Edge, effective_shares
from app.precision import exact_share_text
from app.refi_inputs import Attribution, is_lookthrough

CAVEAT = "지분율은 공시의 좌수·주식 수 기준이라 경제적 몫과 다를 수 있다"


def lookthrough_attributions(session: Session, view: DebtView) -> dict[int, Attribution]:
    """현재 차입 가운데 look-through인 것(debt.id)의 리츠 귀속 몫."""
    lookthrough = {reit_id: [d for d in rows if is_lookthrough(d)] for reit_id, rows in view.current.items()}
    lookthrough = {reit_id: rows for reit_id, rows in lookthrough.items() if rows}
    if not lookthrough:
        return {}

    entities = session.scalars(select(OwnershipEntity).order_by(OwnershipEntity.id)).all()
    by_id = {e.id: e for e in entities}
    root_of = {e.reit_id: e for e in entities if e.reit_id is not None}
    structured = {e.debt_reit_id for e in entities if e.debt_reit_id is not None}
    edges = [
        Edge(owner=by_id[r.owner_id].key, owned=by_id[r.owned_id].key, share=float(r.share), basis=r.basis)
        for r in session.scalars(select(OwnershipEdge).order_by(OwnershipEdge.id))
    ]
    claims = lookthrough_claims(entities, lookthrough)

    out: dict[int, Attribution] = {}
    for reit_id, rows in lookthrough.items():
        if reit_id not in structured:
            for debt in rows:
                out[debt.id] = Attribution(None, "이 리츠의 지분 구조를 아직 적지 않아 귀속 지분율을 알 수 없다")
            continue
        root = root_of.get(reit_id)
        try:
            shares = effective_shares(edges, root.key) if root is not None else {}
        except CycleError:
            shares = {}
        for debt in rows:
            owners = claims.get(debt.id, [])
            if not owners:
                named = ", ".join(debt.matched_assets or []) or "공시에 대상 자산이 없다"
                out[debt.id] = Attribution(None, f"이 차입이 속한 점을 지분 구조에서 찾지 못했다(공시의 대상: {named})")
            elif len(owners) > 1:
                out[debt.id] = Attribution(None, "이 차입이 지분 구조의 점 둘 이상에 걸려 귀속 지분율을 정할 수 없다")
            else:
                node = by_id[owners[0]]
                share = shares.get(node.key)
                name = node.label or node.name
                if share is None:
                    out[debt.id] = Attribution(None, f"지분 구조에서 리츠로부터 {name}까지 닿는 경로가 없다")
                else:
                    share = min(share, 1.0)
                    # 계산에는 정밀한 지분을 쓰고, 화면과 Q&A에 나가는 문구에는 정수 %만 적는다(app.precision)
                    out[debt.id] = Attribution(share, f"지분 구조상 {name}의 실질 지분 {exact_share_text(share)} 만큼만 넣었다({CAVEAT})")
    return out
