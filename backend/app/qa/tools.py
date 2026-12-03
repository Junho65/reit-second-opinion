"""에이전트가 부르는 도구 3개: 가치 조회(편입가 검증), 배당 계산(차환 후 배당), 공시 검색(RAG).

세 도구 모두 미리 계산해 둔 표(valuation_cache, refi_cache)나 색인(chunk)을 읽기만 한다. LLM이 직접 계산하지 않게 하려는 것이 기획서의 이유다
(같은 입력에도 결과가 달라질 수 있음). 도구 결과마다 근거(Source)에 S1, S2... 번호를 붙이고, 모델은 답에 [S1]처럼 그 번호를 쓴다.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Asset, Reit
from app.refinancing import latest_refinancing
from app.valuation import latest_valuations

log = logging.getLogger(__name__)

MAX_RESULT_CHARS = 14000
QUOTE_CHARS = 360
HIT_CHARS = 1500

# 검색 도구의 kind -> disclosure.kind
KIND_GROUPS: dict[str, list[str]] = {
    "borrowing": ["borrowing"],
    "acquisition": ["acquisition", "tangible_asset_decision"],
    "disposal": ["disposal", "tangible_asset_decision"],
    "dividend": ["dividend_decision"],
    "equity_offering": ["equity_offering"],
    "periodic_report": ["annual", "semiannual", "quarterly"],
}


@dataclass
class Source:
    id: str
    kind: Literal["disclosure", "valuation", "refinancing"]
    title: str
    quote: str
    section: str | None = None
    url: str | None = None
    rcept_no: str | None = None
    filed_at: str | None = None

    def as_event(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolResult:
    content: str
    ok: bool = True
    summary: str = ""


class ReitLookupError(LookupError):
    """리츠 이름을 못 찾았거나 여러 곳에 맞을 때. 모델에게 그대로 알려 다시 부르게 한다(다른 LookupError는 코드 오류라 이렇게 다루지 않는다)."""


class ReitInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reit: str | None = Field(default=None, max_length=60)


class ValuationInput(ReitInput):
    pass


class RefinancingInput(ReitInput):
    pass


class SearchInput(ReitInput):
    query: str = Field(min_length=1, max_length=300)
    kind: Literal["borrowing", "acquisition", "disposal", "dividend", "equity_offering", "periodic_report"] | None = None
    limit: int = Field(default=6, ge=1, le=8)


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_valuation",
        "description": (
            "편입가 검증 결과를 읽는다. 리츠가 산 자산마다 가치 모델의 추정(토지와 건물 구분), 추정 범위, "
            "편입가가 추정 분포에서 상위 몇 %인지, 범위 안인지를 돌려준다. 편입 시점 감정가(투자설명서의 감정평가 표. 두 곳이면 서비스가 낸 평균과 "
            "기관별 값, 기준일)와 감정가의 위치도 함께 나오고, 감정가의 출처 문서가 근거 번호로 붙는다. 가치 모델은 수도권 오피스와 미국 상업용 부동산만 추정하므로 추정이 없는 자산도 있고, "
            "그 이유가 함께 나온다. 이 값은 미리 계산된 것이니 직접 계산하지 말고 그대로 인용한다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"reit": {"type": "string", "description": "리츠 이름(예: 한화리츠). 화면에서 고른 리츠가 있으면 생략해도 된다."}},
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "get_refinancing",
        "description": (
            "차환 후 배당을 읽는다. 1년 안에 만기가 오는 차입을 현재 기준금리 + 가산금리로 다시 조달한다고 가정했을 때의 연 이자 증가, 차환 후 1주 배당 범위, "
            "주가 환산 범위를 기준금리 -1%p, 현재, +1%p 시나리오별로 돌려준다. 계산에 넣은 차입, 뺀 차입과 이유, 계산 방법과 가정도 함께 나온다. "
            "금리 예측이 아니라 가정에 따른 계산이다. 미리 계산된 값이니 직접 계산하지 말고 그대로 인용한다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"reit": {"type": "string", "description": "리츠 이름(예: 롯데리츠). 화면에서 고른 리츠가 있으면 생략해도 된다."}},
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "search_disclosures",
        "description": (
            "공시 원문에서 질문과 관련된 문단을 찾는다(사업보고서, 반기보고서, 자금차입 결정, 부동산 취득과 처분, 금전배당 결정, 유상증자 등). "
            "차입 조건, 취득 자산의 내용, 배당 정책, 지분 구조처럼 계산 도구에 없는 사실은 여기서 찾는다. 결과는 문단 원문과 공시 이름, 목차 위치다. "
            "검색어는 공시에 실제로 쓰일 법한 낱말로(숫자, 자산 이름, 용어) 쓰고, 한 번에 못 찾으면 다른 낱말로 다시 찾는다."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "검색어. 공시에 나올 법한 낱말과 숫자를 쓴다(예: 롯데호텔 L7 홍대 취득가액)."},
                "reit": {"type": "string", "description": "특정 리츠로 좁힐 때 리츠 이름. 생략하면 화면에서 고른 리츠, 그것도 없으면 전체."},
                "kind": {
                    "type": "string",
                    "enum": list(KIND_GROUPS),
                    "description": "공시 종류로 좁힐 때. borrowing 자금차입, acquisition 부동산 취득, disposal 처분, dividend 금전배당, equity_offering 유상증자, periodic_report 사업·반기·분기보고서",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 8, "description": "돌려받을 문단 수(기본 6)"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
]


# --- 표기 ---------------------------------------------------------------------------------------------------


def eok(value: float | None) -> str:
    """원 단위 금액을 억 원으로. 1조 이상은 조와 억."""
    if value is None:
        return "알 수 없음"
    sign = "-" if value < 0 else ""
    won = abs(value)
    total_eok = won / 1e8
    if total_eok >= 10000:
        jo, rest = divmod(round(total_eok), 10000)
        return f"{sign}{jo:,}조 {rest:,}억 원" if rest else f"{sign}{jo:,}조 원"
    if total_eok >= 100:
        return f"{sign}{total_eok:,.0f}억 원"
    return f"{sign}{total_eok:,.1f}억 원"


def money(value: float | None, currency: str | None) -> str:
    if value is None:
        return "알 수 없음"
    if currency in (None, "KRW"):
        return eok(value)
    return f"{value:,.0f} {currency}"


def _won(value: float | None) -> str:
    return "알 수 없음" if value is None else f"{value:,.0f}원"


def appraisal_facts(detail: dict[str, Any] | None, currency: str | None) -> str | None:
    """감정가의 근거 한 줄: 기관별 값과 기준일. 평가가 여럿이면 그 평균은 이 서비스가 낸 값이라고 적는다."""
    if not detail or not detail.get("opinions"):
        return None
    parts = []
    for opinion in detail["opinions"]:
        side = f"({opinion['side']})" if opinion.get("side") else ""
        parts.append(f"{opinion['firm']}{side} {money(opinion['value'], currency)}, 기준일 {opinion['as_of']}")
    opinions = "; ".join(parts)
    return f"{len(parts)}곳의 평균(이 서비스가 계산) - {opinions}" if detail.get("method") == "mean" else opinions


def _trim(text: str, limit: int) -> str:
    text = " ".join(text.split()) if "\n" not in text else text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _day(value: Any) -> str | None:
    return value.isoformat() if isinstance(value, date) else (str(value) if value else None)


# --- 도구 상자 ----------------------------------------------------------------------------------------------


Searcher = Callable[..., Sequence[Any]]


class Toolbox:
    """질문 하나에 쓰는 도구 모음. 근거 번호와 근거 글(숫자 확인용)을 여기에 모은다."""

    def __init__(self, session: Session, embedder: Any, *, reit_id: int | None = None, searcher: Searcher | None = None):
        self.session = session
        self.embedder = embedder
        self.context_reit_id = reit_id
        self._searcher = searcher
        self.sources: dict[str, Source] = {}
        self.evidence: list[str] = []
        self._chunk_ids: dict[int, str] = {}
        self._handlers = {"get_valuation": self._valuation, "get_refinancing": self._refinancing, "search_disclosures": self._search}

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return TOOL_DEFINITIONS

    # 번호 붙이기
    def _add(self, **fields: Any) -> Source:
        source = Source(id=f"S{len(self.sources) + 1}", **fields)
        self.sources[source.id] = source
        return source

    def run(self, name: str, raw_input: Any) -> ToolResult:
        handler = self._handlers.get(name)
        if handler is None:
            return ToolResult(f"알 수 없는 도구: {name}", ok=False, summary="알 수 없는 도구")
        try:
            result = handler(raw_input if isinstance(raw_input, dict) else {})
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return ToolResult(f"입력이 맞지 않는다: {problems}", ok=False, summary="입력 오류")
        except ReitLookupError as exc:  # 리츠를 못 찾았거나 여러 곳이 맞음
            return ToolResult(str(exc), ok=False, summary=str(exc)[:60])
        except Exception:  # noqa: BLE001  모델 파일이 없거나 DB가 막히는 등. 이 도구만 못 쓰고 나머지로 답하게 한다
            log.exception("Q&A 도구 %s 실패", name)
            self.session.rollback()
            return ToolResult("이 도구가 지금 동작하지 않는다. 다른 도구로 답할 수 있는 부분만 답하고, 확인하지 못한 부분은 확인하지 못했다고 말한다.", ok=False, summary="도구 오류")
        result.content = _trim_result(result.content)
        if result.ok:
            self.evidence.append(result.content)
        return result

    # 리츠 찾기
    def resolve_reit(self, text: str | None) -> Reit:
        reits = list(self.session.scalars(select(Reit).order_by(Reit.id)))
        if not text:
            if self.context_reit_id is None:
                raise ReitLookupError("리츠를 정해야 한다. reit에 리츠 이름을 넣어 다시 부른다.")
            found = next((r for r in reits if r.id == self.context_reit_id), None)
            if found is None:
                raise ReitLookupError("화면에서 고른 리츠를 찾지 못했다.")
            return found
        key = text.strip()
        exact = [r for r in reits if r.name == key]
        if exact:
            return exact[0]
        loose = [r for r in reits if key in r.name or r.name in key]
        if len(loose) == 1:
            return loose[0]
        if len(loose) > 1:
            longest = max(loose, key=lambda r: len(r.name))
            if sum(1 for r in loose if r.name in key) == 1 and longest.name in key:
                return longest
            raise ReitLookupError(f"'{key}'에 맞는 리츠가 여러 곳이다: {', '.join(r.name for r in loose)}. 하나를 골라 다시 부른다.")
        raise ReitLookupError(f"'{key}'에 맞는 리츠를 찾지 못했다. 이 서비스는 국내 상장리츠 {len(reits)}곳을 다룬다.")

    # --- 가치 조회 ---
    def _valuation(self, raw: dict[str, Any]) -> ToolResult:
        params = ValuationInput.model_validate(raw)
        reit = self.resolve_reit(params.reit)
        estimated = {row["asset_id"]: row for row in latest_valuations(self.session, reit_name=reit.name)}
        assets = list(self.session.scalars(select(Asset).where(Asset.reit_id == reit.id).order_by(Asset.acquired_at.desc().nullslast(), Asset.id)))
        if not assets:
            return ToolResult(f"{reit.name}: 공시에서 확인한 편입 자산이 아직 이 서비스에 없다.", summary="편입 자산 없음")

        lines = [f"{reit.name}의 편입 자산 {len(assets)}건 (편입가 검증)"]
        with_estimate = 0
        for asset in assets:
            row = estimated.get(asset.id)
            head = f"- {asset.name}"
            facts = [part for part in (asset.address, f"취득 {_day(asset.acquired_at)}" if asset.acquired_at else None) if part]
            lines.append(head + (f" ({', '.join(facts)})" if facts else ""))
            price = float(asset.acquisition_price) if asset.acquisition_price is not None else None
            lines.append(f"  편입가: {money(price, asset.currency)}")
            appraisal = float(asset.appraisal_value) if asset.appraisal_value is not None else None
            if appraisal is not None:
                lines.append(self._appraisal_line(reit, asset, appraisal))
            if row is None:
                lines.append("  가치 모델 추정 없음: 학습 표본과 연결된 입력 자료가 없거나 모델 범위(수도권 오피스, 미국 상업용 부동산) 밖이라 추정하지 않았다.")
                continue
            with_estimate += 1
            lines.append(
                f"  모델 추정: {eok(row['estimated_value'])} (토지 {eok(row['land_value'])} + 건물 {eok(row['building_value'])}), "
                f"추정 범위 {eok(row['range_low'])} ~ {eok(row['range_high'])} (±1 FSD, 로그 오차 {row['fsd']:.3f})"
            )
            place = f"추정 분포에서 상위 {row['purchase_percentile']:.1f}%" if row["purchase_percentile"] is not None else "위치 계산 없음"
            verdict = "추정 범위 안" if row["within_range"] else "추정 범위 밖(추가 확인 필요)"
            lines.append(f"  편입가의 위치: {place}, {verdict}")
            appraisal_place = None
            if appraisal is not None and row.get("appraisal_percentile") is not None:
                appraisal_verdict = "추정 범위 안" if row.get("appraisal_within_range") else "추정 범위 밖"
                appraisal_place = f"추정 분포에서 상위 {row['appraisal_percentile']:.1f}%, {appraisal_verdict}"
                lines.append(f"  감정가의 위치: {appraisal_place}")
            lines.append(f"  모델 버전 {row['model_version']}, 계산일 {_day(row['computed_at'].date() if hasattr(row['computed_at'], 'date') else row['computed_at'])}")
            self._add(
                kind="valuation",
                title=f"편입가 검증: {reit.name} {asset.name}",
                quote=_trim(
                    f"편입가 {money(price, asset.currency)}, 모델 추정 {eok(row['estimated_value'])}, "
                    f"추정 범위 {eok(row['range_low'])}~{eok(row['range_high'])}, 편입가의 위치 {place}, {verdict}"
                    + (f". 감정가 {money(appraisal, asset.currency)}" if appraisal is not None else "")
                    + (f", 감정가의 위치 {appraisal_place}" if appraisal_place else ""),
                    QUOTE_CHARS,
                ),
            )
            lines[-1] += f" [{self._last_id()}]"
        lines.append(
            "추정 범위는 모델 추정 × exp(±FSD)이다. FSD는 모델의 교차검증 로그 오차의 68% 분위수라서, 이 범위는 그 오차의 약 68%를 덮도록 정한 폭이다. "
            "폭을 그렇게 정한 것이지 실제 가격이 범위에 68% 들어온다고 따로 검증한 결과가 아니다. "
            "확정 가격이 아니다. 추정이 없는 자산을 '적정' 또는 '고가'라고 말하지 않는다."
        )
        return ToolResult("\n".join(lines), summary=f"자산 {len(assets)}건 중 추정 {with_estimate}건")

    def _appraisal_line(self, reit: Reit, asset: Asset, appraisal: float) -> str:
        """편입 시점 감정가 한 줄. 감정평가 표가 실린 문서를 근거로 달아 DART 원문으로 이어지게 한다.

        공시 근거의 인용(quote)은 원문에서 그대로 가져온 근거 줄만 쓴다. 평균은 이 서비스가 낸 값이라 이 줄에만 적는다.
        """
        detail = asset.appraisal_detail or {}
        facts = appraisal_facts(detail, asset.currency)
        line = f"  편입 시점 감정가: {money(appraisal, asset.currency)}" + (f" ({facts})" if facts else "")
        source = detail.get("source")
        if not source:
            return line
        named = source.get("asset_name")
        if named and named != asset.name:
            line += f", 원문 이름 '{named}'"
        evidence = [text.replace("|", " | ") for text in source.get("evidence") or []]
        if not evidence:
            return f"{line}, 출처 {source.get('title')}({source.get('filed_at')})"
        self._add(
            kind="disclosure",
            title=f"감정가: {reit.name} {asset.name}",
            quote=_trim(" … ".join(evidence), QUOTE_CHARS),
            section=source.get("title"),
            url=source.get("url"),
            rcept_no=source.get("rcept_no"),
            filed_at=source.get("filed_at"),
        )
        return f"{line}, 출처 {source.get('title')} [{self._last_id()}]"

    def _last_id(self) -> str:
        return f"S{len(self.sources)}"

    # --- 배당 계산 ---
    def _refinancing(self, raw: dict[str, Any]) -> ToolResult:
        params = RefinancingInput.model_validate(raw)
        reit = self.resolve_reit(params.reit)
        rows = latest_refinancing(self.session, reit_id=reit.id)
        if not rows:
            return ToolResult(f"{reit.name}: 차환 후 배당이 아직 계산되지 않았다(차입 자료가 없는 리츠일 수 있다).", summary="계산 없음")
        row = rows[0]

        lines = [
            f"{reit.name} 차환 후 배당 전망 (금리 기준일 {_day(row['as_of'])}, 차입 목록 공시 기준일 {row['snapshot_as_of']}, 계산 구간 {row['horizon_from']} ~ {row['horizon_to']})"
        ]
        bench = row["benchmarks"]
        names = {"CD_91D": "CD 91일", "KTB_3Y": "국고채 3년", "KTB_5Y": "국고채 5년"}
        lines.append("기준금리: " + ", ".join(f"{names.get(code, code)} {info['value_pct']}%" for code, info in bench.items() if isinstance(info, dict) and "value_pct" in info))
        if row["current_dps"] is not None:
            lines.append(
                f"현재 배당: 1주당 {_won(row['current_dps'])}(결산 {row['dps_period_end']}, 연 {row['periods_per_year']}회), 주가 {_won(row['price'])}({row['price_as_of']}), 주식 수 {row['shares']:,}주"
                if row["shares"]
                else f"현재 배당: 1주당 {_won(row['current_dps'])}(결산 {row['dps_period_end']})"
            )
        else:
            lines.append("현재 배당 자료가 없어 주당 배당과 주가 환산은 계산하지 못했다.")
        lines.append("시나리오(기준금리가 더 움직일 때; 연 이자 증가는 음수면 이자 감소):")
        base_line = ""
        for sc in row["scenarios"]:
            label = "현재 금리" if sc["shift_pct"] == 0 else f"{sc['shift_pct']:+.1f}%p"
            text = f"- {label}: 연 이자 증가 {eok(sc['extra_interest_low'])} ~ {eok(sc['extra_interest_high'])}"
            if sc["dps_low"] is not None:
                text += f", 차환 후 1주 배당 {sc['dps_low']:,.0f} ~ {sc['dps_high']:,.0f}원"
            if sc["price_low"] is not None:
                text += f", 주가 환산 {sc['price_low']:,.0f} ~ {sc['price_high']:,.0f}원"
            lines.append(text)
            if sc["shift_pct"] == 0:
                base_line = text[2:]

        loans = row["loans"]
        total = sum(float(loan.get("principal_krw") or 0) for loan in loans)
        lines.append(f"계산에 넣은 1년 안 만기 차입 {len(loans)}건(원금 합계 {eok(total)}):")
        for loan in loans[:8]:
            spread = (
                f"{loan['spread_low_pct']}~{loan['spread_high_pct']}%p" if loan.get("spread_low_pct") != loan.get("spread_high_pct") else f"{loan.get('spread_low_pct')}%p"
            )
            lines.append(
                f"  · {_trim(str(loan.get('name', '')), 80)}: 원금 {eok(loan.get('principal_krw'))}, 만기 {loan.get('maturity_date')}, "
                f"기준 {loan.get('benchmark')} + 가산금리 {spread}({loan.get('spread_basis')})"
            )
        if len(loans) > 8:
            lines.append(f"  · 그 밖의 {len(loans) - 8}건")
        excluded = row["excluded"]
        if excluded:
            lines.append(f"계산에서 뺀 차입 {len(excluded)}건:")
            for item in excluded[:6]:
                lines.append(f"  · {_trim(str(item.get('name', item)), 80)}: {item.get('reason', '이유 없음')}")
        lines.append(f"1년보다 먼 만기 {row['not_due']}건, 이미 만기가 지난 {row['already_matured']}건은 계산하지 않았다.")
        applied = row["applied"]
        if applied.get("added") or applied.get("replaced"):
            lines.append(f"공시를 확인해 반영한 차입 {len(applied.get('added', []))}건, 그 때문에 뺀 기존 차입 {len(applied.get('replaced', []))}건.")
        if row["newer_borrowings"]:
            lines.append(f"차입 목록 기준일 이후 공시됐지만 아직 확인하지 않아 반영하지 못한 자금차입 공시 {len(row['newer_borrowings'])}건이 있다.")
        for note in row["notes"]:
            lines.append(f"비고: {note}")
        lines.append(
            "계산 방법: 차환 후 1주 배당 = 현재 1회 배당 − 차환으로 늘어난 연 이자 ÷ 주식 수 ÷ 연 배당 횟수. 이자 말고 수익과 비용, 주식 수는 현재와 같다고 가정한다. "
            "주가 환산 = 차환 후 연 배당 × (현재 주가 ÷ 현재 연 배당), 곧 주가 대비 배당 배수가 현재와 같다는 가정이다."
        )
        lines.append("차환 후 배당은 '1년 안 만기 차입을 현재 기준금리 + 가산금리로 다시 조달한다'는 가정에 따른 계산이며 금리나 배당의 예측이 아니다.")

        source = self._add(
            kind="refinancing",
            title=f"차환 후 배당 계산: {reit.name} (금리 기준일 {_day(row['as_of'])})",
            quote=_trim(base_line or f"{len(loans)}건 계산", QUOTE_CHARS),
        )
        lines[0] += f" [{source.id}]"
        return ToolResult("\n".join(lines), summary=f"차입 {len(loans)}건, 시나리오 {len(row['scenarios'])}개")

    # --- 공시 검색 ---
    def _search(self, raw: dict[str, Any]) -> ToolResult:
        params = SearchInput.model_validate(raw)
        reit_id = self.context_reit_id
        reit_name = None
        if params.reit:
            reit = self.resolve_reit(params.reit)
            reit_id, reit_name = reit.id, reit.name
        kinds = KIND_GROUPS[params.kind] if params.kind else None
        searcher = self._searcher
        if searcher is None:
            from app.qa.retrieval import search as searcher  # 색인과 임베딩 모듈은 처음 검색할 때만 읽는다

        hits = list(searcher(self.session, self.embedder, params.query, reit_id=reit_id, kinds=kinds, k=params.limit))
        if not hits:
            where = f" ({reit_name})" if reit_name else ""
            return ToolResult(f"'{params.query}'와 관련된 공시 문단을 찾지 못했다{where}. 다른 낱말로 다시 찾거나 리츠와 종류 제한을 풀어 본다.", summary="찾은 문단 없음")

        lines = [f"'{params.query}' 검색 결과 {len(hits)}개 문단:"]
        for hit in hits:
            source_id = self._chunk_ids.get(hit.chunk_id)
            if source_id is None:
                filed = _day(hit.filed_at)
                source = self._add(
                    kind="disclosure",
                    title=f"{hit.reit} {hit.report_name}" + (f" ({filed})" if filed else ""),
                    section=hit.section,
                    quote=_trim(hit.text, QUOTE_CHARS),
                    url=hit.url,
                    rcept_no=hit.rcept_no,
                    filed_at=filed,
                )
                source_id = self._chunk_ids[hit.chunk_id] = source.id
            header = f"[{source_id}] {hit.reit} {hit.report_name}" + (f" ({_day(hit.filed_at)})" if hit.filed_at else "")
            if hit.section:
                header += f" | {hit.section}"
            lines.append(header)
            lines.append(_trim(hit.text, HIT_CHARS))
        return ToolResult("\n".join(lines), summary=f"문단 {len(hits)}개")


def _trim_result(content: str) -> str:
    if len(content) <= MAX_RESULT_CHARS:
        return content
    return content[: MAX_RESULT_CHARS - 40].rstrip() + "\n(길어서 여기까지만 보여 준다)"


def tool_event_input(name: str, raw: Any) -> dict[str, Any]:
    """SSE로 보여 줄 도구 입력(길이만 제한)."""
    if not isinstance(raw, dict):
        return {}
    return {k: (v if not isinstance(v, str) else v[:120]) for k, v in raw.items()}


TOOL_LABELS = {"get_valuation": "편입가 검증 조회", "get_refinancing": "차환 후 배당 조회", "search_disclosures": "공시 검색"}

__all__ = ["Source", "ToolResult", "Toolbox", "TOOL_DEFINITIONS", "TOOL_LABELS", "KIND_GROUPS", "eok", "tool_event_input"]

