"""편입가 검증의 지표를 번들에서 다시 계산해 보여 준다. 실행은 `python -m app.valuation_report --bundle <번들.json>`.

기획서의 평가 지표는 두 개다: 표본 외 중앙값 오차(MdAPE)와 추정 범위 포함 비율. 둘 다 번들이 담은 5겹 교차검증의 로그 오차
(`calibration.residuals`, log(실제 / 추정))에서 나오고, 이 도구는 그 값으로 지표를 다시 계산해 번들에 적힌 값과 맞춰 본다.
numpy 없이 돌아서 `api` 이미지에서도 실행할 수 있다(번들 JSON만 읽는다).

읽는 법(숫자를 쓰기 전에 알아 둘 것):
- MdAPE의 분모. 학습 도구(tools/train_bundle.py)는 |exp(r) - 1| = |실제 / 추정 - 1|의 중앙값을 쓴다. 분모가 추정이다. 보통의 APE는
  분모가 실제 값이라 |추정 / 실제 - 1| = |exp(-r) - 1|이고, 두 값은 다르다. 번들과 README의 22.5%는 앞의 것이다. 둘 다 적는다.
- 포함 비율. FSD가 |r|의 68% 분위수라서 교차검증에서 ±1 FSD 안에 드는 비율은 계산 방식상 약 68%다. 지표가 아니라 범위를 정한 방법이다.
  범위가 실제로 가격을 담는지는 학습에서 뺀 편입 자산(표본 외)에서만 볼 수 있고, 그 수는 적다.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

COVERAGE_WIDTHS = (1.0, 1.5)  # FSD의 배수. README의 범위(±1 FSD)와 미달 시 대안(±1.5 FSD)


def quantile(values: Sequence[float], q: float) -> float:
    """선형 보간 분위수(q는 0~1). numpy.quantile의 기본 방식과 같다."""
    xs = sorted(values)
    if not xs:
        raise ValueError("값이 없다")
    position = (len(xs) - 1) * q
    low = int(math.floor(position))
    high = min(low + 1, len(xs) - 1)
    return xs[low] + (xs[high] - xs[low]) * (position - low)


@dataclass(frozen=True)
class CrossValidation:
    n: int
    mdape_over_estimate_pct: float  # 분모가 추정: 학습 도구와 번들의 mdape_pct
    mdape_over_actual_pct: float  # 분모가 실제 값: 보통의 APE
    fsd: float  # |log 오차|의 68% 분위수
    coverage: dict[float, float]  # FSD 배수 -> 그 폭 안에 드는 비율(%). 배수 1은 방법상 약 68%다


def cross_validation(residuals: Sequence[float]) -> CrossValidation:
    """교차검증 로그 오차(log(실제 / 추정))에서 지표를 다시 계산한다."""
    if not residuals:
        raise ValueError("교차검증 오차가 없다")
    fsd = quantile([abs(r) for r in residuals], 0.68)
    return CrossValidation(
        n=len(residuals),
        mdape_over_estimate_pct=statistics.median(abs(math.exp(r) - 1) for r in residuals) * 100,
        mdape_over_actual_pct=statistics.median(abs(math.exp(-r) - 1) for r in residuals) * 100,
        fsd=fsd,
        coverage={width: sum(abs(r) <= width * fsd for r in residuals) / len(residuals) * 100 for width in COVERAGE_WIDTHS},
    )


@dataclass(frozen=True)
class HeldOut:
    """학습에서 뺀 편입 자산 하나의 표본 외 결과(valuation_cache에서 읽는다)."""

    name: str
    estimated: float
    price: float | None
    appraisal: float | None
    low: float
    high: float
    price_in_range: bool | None


def held_out_summary(rows: Sequence[HeldOut]) -> dict[str, Any]:
    """표본 외 편입 자산의 포함 개수와 오차 중앙값(분모는 추정, 교차검증과 같다). 5곳 안팎이라 판정할 수 없는 크기다."""
    priced = [r for r in rows if r.price is not None and r.estimated > 0]
    inside = [r for r in priced if r.price_in_range]
    errors = [abs(r.price / r.estimated - 1) * 100 for r in priced if r.price is not None]
    return {
        "assets": len(rows),
        "priced": len(priced),
        "inside": len(inside),
        "inside_pct": len(inside) / len(priced) * 100 if priced else None,
        "median_error_over_estimate_pct": statistics.median(errors) if errors else None,
    }


def load_residuals(path: Path) -> tuple[dict[str, Any], list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    calibration = payload["calibration"]
    return payload, [float(r) for r in calibration["residuals"]]


def held_out_rows(session: Any, version: str) -> list[HeldOut]:
    """번들 버전으로 계산해 valuation_cache에 넣은 자산(= 번들이 학습에서 뺀 편입 자산)."""
    from app.valuation import latest_valuations

    return [
        HeldOut(
            name=f"{row['reit']} {row['asset_name']}",
            estimated=row["estimated_value"],
            price=row["acquisition_price"],
            appraisal=row["appraisal_value"],
            low=row["range_low"],
            high=row["range_high"],
            price_in_range=row["within_range"],
        )
        for row in latest_valuations(session)
        if row["model_version"] == version
    ]


def render(payload: dict[str, Any], cv: CrossValidation, held_out: Sequence[HeldOut] | None) -> str:
    stored_mdape = payload["calibration"].get("mdape_pct")
    stored_fsd = payload["calibration"].get("fsd")
    lines = [
        f"번들 {payload['version']} ({payload['country']}), 학습 {payload['n_train']}건, 교차검증 {payload['calibration']['folds']}겹, 오차 {cv.n}개",
        "",
        "교차검증(표본 외, 학습에서 빼고 추정한 오차)",
        f"  MdAPE, 분모가 추정(번들과 README의 값)  {cv.mdape_over_estimate_pct:6.2f}%   번들에 적힌 값 {stored_mdape:.2f}%",
        f"  MdAPE, 분모가 실제(보통의 APE)          {cv.mdape_over_actual_pct:6.2f}%",
        f"  FSD(|로그 오차|의 68% 분위수)           {cv.fsd:6.4f}    번들에 적힌 값 {stored_fsd:.4f}",
    ]
    for width, share in cv.coverage.items():
        note = "  (FSD를 이 비율로 정했으므로 방법상 약 68%다)" if width == 1.0 else "  (미달 시 대안의 폭)"
        lines.append(f"  ±{width:g} FSD 안에 든 비율                  {share:6.1f}%{note}")
    lines.append(
        "  재계산 값과 번들 기록 "
        + ("일치" if stored_mdape is not None and stored_fsd is not None and abs(stored_mdape - cv.mdape_over_estimate_pct) < 1e-6 and abs(stored_fsd - cv.fsd) < 1e-9 else "불일치(확인 필요)")
    )

    if held_out is None:
        lines += ["", "학습에서 뺀 편입 자산: DB에 연결하지 않아 보지 않았다(--no-db를 빼면 읽는다)"]
        return "\n".join(lines)

    summary = held_out_summary(held_out)
    lines += ["", f"학습에서 뺀 편입 자산(표본 외 {summary['assets']}곳, 금액은 억 원)"]
    for row in held_out:
        place = "범위 안" if row.price_in_range else "범위 밖" if row.price_in_range is False else "비교 안 함"
        price = f"{row.price / 1e8:,.0f}" if row.price is not None else "-"
        ratio = f"{row.price / row.estimated:.2f}" if row.price is not None and row.estimated > 0 else "-"
        lines.append(
            f"  {row.name:24} 추정 {row.estimated / 1e8:7,.0f}  범위 {row.low / 1e8:6,.0f}~{row.high / 1e8:6,.0f}  편입가 {price:>6}  편입가/추정 {ratio:>5}  {place}"
        )
    if summary["priced"]:
        lines.append(
            f"  범위 안 {summary['inside']}/{summary['priced']}곳({summary['inside_pct']:.0f}%), 편입가와 추정의 차이 중앙값 {summary['median_error_over_estimate_pct']:.1f}%(분모는 추정)."
            f" {summary['priced']}곳으로는 맞다 틀리다를 말할 수 없다"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="번들의 교차검증 오차에서 MdAPE와 범위 포함 비율을 다시 계산한다")
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--no-db", action="store_true", help="DB를 읽지 않고 번들만 본다(학습에서 뺀 편입 자산을 건너뛴다)")
    args = parser.parse_args(argv)

    payload, residuals = load_residuals(args.bundle)
    cv = cross_validation(residuals)
    rows = None
    if not args.no_db:
        from sqlalchemy.orm import Session

        from app.db import make_engine

        with Session(make_engine()) as session:
            rows = held_out_rows(session, str(payload["version"]))
    print(render(payload, cv, rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
