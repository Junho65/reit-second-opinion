"""app.valuation_report: 교차검증 오차에서 MdAPE와 포함 비율을 다시 계산한다. 번들 파일(artifacts/는 git에 없다)과 DB 없이 합성 오차로 확인한다."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

from app.valuation_report import HeldOut, cross_validation, held_out_summary, quantile, render


def test_quantile_interpolates_linearly_like_numpy():
    values = [4.0, 1.0, 3.0, 2.0]
    assert quantile(values, 0.0) == 1.0
    assert quantile(values, 1.0) == 4.0
    assert quantile(values, 0.5) == pytest.approx(2.5)
    assert quantile(values, 0.68) == pytest.approx(3.04)  # 위치 (4-1)*0.68 = 2.04 -> 3 + 0.04*(4-3)
    assert quantile([7.0], 0.68) == 7.0
    with pytest.raises(ValueError):
        quantile([], 0.5)


def test_mdape_uses_the_estimate_as_the_denominator_like_the_training_tool_and_also_reports_the_actual_one():
    # r = log(실제 / 추정). 실제가 추정의 1.5배면 분모가 추정일 때 오차 50%, 분모가 실제일 때 |1/1.5 - 1| = 33.3%
    cv = cross_validation([math.log(1.5)] * 3)
    assert cv.mdape_over_estimate_pct == pytest.approx(50.0)
    assert cv.mdape_over_actual_pct == pytest.approx(100 / 3)
    # 반대 방향(실제가 추정의 2/3)이면 두 값이 서로 바뀐다
    cv = cross_validation([math.log(2 / 3)] * 3)
    assert cv.mdape_over_estimate_pct == pytest.approx(100 / 3)
    assert cv.mdape_over_actual_pct == pytest.approx(50.0)


def test_coverage_at_one_fsd_is_about_68_percent_by_construction_and_wider_covers_more():
    residuals = [i / 100 for i in range(-50, 50)]  # 100개, 고르게 흩어진 오차
    cv = cross_validation(residuals)
    assert cv.fsd == pytest.approx(quantile([abs(r) for r in residuals], 0.68))
    assert 66 <= cv.coverage[1.0] <= 70
    assert cv.coverage[1.5] > cv.coverage[1.0]
    assert cv.n == 100


def test_cross_validation_needs_errors():
    with pytest.raises(ValueError):
        cross_validation([])


def _held_out(price, estimated, inside, name="가 나"):
    return HeldOut(name=name, estimated=estimated, price=price, appraisal=None, low=estimated * 0.7, high=estimated * 1.4, price_in_range=inside)


def test_held_out_summary_counts_assets_inside_the_range_and_skips_those_without_a_price():
    rows = [_held_out(115.0, 100.0, True), _held_out(206.0, 100.0, False), _held_out(100.0, 100.0, True), _held_out(None, 100.0, None)]
    summary = held_out_summary(rows)
    assert summary["assets"] == 4
    assert summary["priced"] == 3
    assert summary["inside"] == 2
    assert summary["inside_pct"] == pytest.approx(200 / 3)
    assert summary["median_error_over_estimate_pct"] == pytest.approx(15.0)  # 15%, 106%, 0%의 중앙값
    assert held_out_summary([])["inside_pct"] is None


def test_render_matches_the_bundle_record_and_says_the_held_out_count_is_too_small_to_judge():
    residuals = [i / 100 for i in range(-50, 50)]
    cv = cross_validation(residuals)
    payload = {
        "version": "kr-test",
        "country": "Republic of Korea",
        "n_train": 100,
        "calibration": {"folds": 5, "fsd": cv.fsd, "mdape_pct": cv.mdape_over_estimate_pct},
    }
    text = render(payload, cv, [_held_out(115.0, 100.0, True)])
    assert "일치" in text and "불일치" not in text
    assert "방법상 약 68%" in text
    assert "맞다 틀리다를 말할 수 없다" in text

    wrong = {**payload, "calibration": {"folds": 5, "fsd": cv.fsd, "mdape_pct": cv.mdape_over_estimate_pct + 1}}
    assert "불일치" in render(wrong, cv, None)


def test_the_report_runs_without_the_model_libraries():
    """api 이미지에서도 돌 수 있어야 한다(numpy, pandas, scipy를 가져오지 않는다)."""
    code = (
        "import sys\n"
        "import app.valuation_report\n"
        "heavy = [m for m in ('numpy', 'pandas', 'scipy') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert done.returncode == 0, done.stderr
