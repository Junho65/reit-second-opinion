"""app.refi_backtest: 차환 가정의 과거 사례 검증. 사례 목록은 개발 DB의 행에 묶여 있어서(DB 없이는 확인 못 한다) 여기서는 합성 차입으로
계산 규칙(표본 모드, 실제 금리의 정의, 맞았다는 기준, 사례 규칙)을 확인한다."""
import math
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from app.refi_backtest import (
    PAIRS,
    Pair,
    check_pair,
    evaluate_pair,
    pool_rows,
    rate_in_text,
    realized_rate,
    summarize,
    wilson,
)
from app.refi_inputs import BenchmarkHistory

T0 = date(2026, 3, 31)


def history(cd: float = 3.0, kts: float = 3.5) -> BenchmarkHistory:
    days = [T0 + timedelta(days=n) for n in range(-400, 400)]
    return BenchmarkHistory({"CD_91D": {d: cd for d in days}, "KTB_3Y": {d: kts for d in days}})


def debt(**kw):
    base = dict(
        id=1, reit_id=1, instrument="loan", collateral_type=None, original_currency=None, benchmark_index=None, spread_pct=None,
        rate_pct=None, all_in_rate_pct=None, rate_type=None, drawdown_date=None, maturity_date=None, snapshot_as_of=T0,
        lookthrough_only=False, consolidation_scope=None, lender="은행", fund_or_trust_name=None, bond_type=None,
        amount_million_krw=10000, amount_original=None, extraction_id=None, corrections=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def pool(n_extra_after: int = 0):
    """같은 유형(대출, 담보 불명) 공시 가산금리 표본: 0.5, 0.7, 0.9, 1.1, 1.3. 기준일은 t0 이전이다."""
    rows = [
        debt(id=100 + i, reit_id=2, spread_pct=spread, rate_pct=4.0, drawdown_date=T0 - timedelta(days=100), snapshot_as_of=T0 - timedelta(days=50))
        for i, spread in enumerate([0.5, 0.7, 0.9, 1.1, 1.3])
    ]
    for i in range(n_extra_after):  # t0 뒤에 차입한 행: 예측 시점에는 없던 정보
        rows.append(debt(id=200 + i, reit_id=2, spread_pct=2.0, rate_pct=5.0, drawdown_date=T0 + timedelta(days=10), snapshot_as_of=T0 + timedelta(days=20)))
    return rows


def old_loan():
    return debt(id=1, rate_pct=3.5, drawdown_date=T0 - timedelta(days=300), maturity_date=T0 + timedelta(days=60), snapshot_as_of=T0)


def new_loan(rate=4.0, **kw):
    fields = dict(id=2, rate_pct=rate, rate_type="fixed", drawdown_date=T0 + timedelta(days=60), maturity_date=T0 + timedelta(days=425), extraction_id=9)
    fields.update(kw)
    return debt(**fields)


PAIR = Pair(1, 2, "가나리츠", 4.0)


def test_pool_modes_keep_the_answer_era_out_of_pit_and_strict_but_not_out_of_shipped():
    rows = pool(n_extra_after=2)
    assert len(pool_rows("pit", rows, T0)) == 5  # t0 뒤에 차입한 2건이 빠진다
    assert len(pool_rows("strict", rows, T0)) == 5  # 기준일이 t0 뒤인 2건이 빠진다
    assert len(pool_rows("shipped", rows, T0)) == 7
    assert pool_rows("pit", [debt(drawdown_date=None, snapshot_as_of=T0 + timedelta(days=1))], T0) == []  # 차입일이 없으면 기준일로 본다
    # pit만 t0까지 차입한 행을 쓰고(기준일이 t0 뒤인 목록에서도), strict는 기준일이 t0 이전인 목록만 쓴다
    later_list = debt(drawdown_date=T0 - timedelta(days=5), snapshot_as_of=T0 + timedelta(days=5))
    assert later_list in pool_rows("pit", [later_list], T0)
    assert pool_rows("strict", [later_list], T0) == []
    with pytest.raises(ValueError):
        pool_rows("future", [], T0)


def test_evaluate_pair_builds_the_range_the_shipped_rule_gives_and_checks_the_realized_rate():
    outcome = evaluate_pair(PAIR, old_loan(), new_loan(4.0), reit="가나리츠", mode="pit", history=history(), bulk=pool())
    assert outcome.computable
    assert outcome.benchmark == "CD_91D" and outcome.bench_t0 == 3.0
    assert outcome.spread_low == pytest.approx(0.628) and outcome.spread_high == pytest.approx(1.172)  # 5건의 16~84% 분위
    assert outcome.range_low == pytest.approx(3.628) and outcome.range_high == pytest.approx(4.172)
    assert outcome.hit and outcome.hit_band and outcome.hit_oracle
    assert outcome.horizon_days == 60
    assert outcome.err_unchanged == pytest.approx(0.5)  # 4.0 - 옛 금리 3.5
    assert outcome.err_mid == pytest.approx(4.0 - 3.9)
    assert outcome.type_changed is False and outcome.short_term is False

    miss = evaluate_pair(PAIR, old_loan(), new_loan(5.0), reit="가나리츠", mode="pit", history=history(), bulk=pool())
    assert not miss.hit and miss.hit_band  # -1~+1%p 시나리오까지 합치면 5.0이 든다(범위 상한 4.172 + 1)
    far = evaluate_pair(PAIR, old_loan(), new_loan(6.0), reit="가나리츠", mode="pit", history=history(), bulk=pool())
    assert not far.hit and not far.hit_band


def test_the_oracle_range_uses_the_benchmark_on_the_drawdown_day():
    moving = {T0 + timedelta(days=n): (3.0 if n < 30 else 3.8) for n in range(-400, 400)}
    hist = BenchmarkHistory({"CD_91D": moving, "KTB_3Y": {d: 3.5 for d in moving}})
    outcome = evaluate_pair(PAIR, old_loan(), new_loan(4.6), reit="가나리츠", mode="pit", history=hist, bulk=pool())
    assert not outcome.hit  # 예측 시점 기준금리 3.0 + 0.628~1.172 = 3.628~4.172
    assert outcome.hit_oracle  # 차입일 기준금리 3.8 + 0.628~1.172 = 4.428~4.972
    assert outcome.bench_move == pytest.approx(0.8)


def test_pit_pool_does_not_see_loans_drawn_after_the_prediction_date():
    rows = pool(n_extra_after=3)
    pit = evaluate_pair(PAIR, old_loan(), new_loan(), reit="가나리츠", mode="pit", history=history(), bulk=rows)
    shipped = evaluate_pair(PAIR, old_loan(), new_loan(), reit="가나리츠", mode="shipped", history=history(), bulk=rows)
    assert pit.spread_high < shipped.spread_high  # 뒤에 생긴 스프레드 2.0이 shipped의 상한을 올린다
    assert "5건" in pit.spread_basis and "8건" in shipped.spread_basis


def test_a_loan_the_shipped_rule_drops_is_reported_with_the_reason():
    no_rate = debt(id=1, rate_pct=None, drawdown_date=None, maturity_date=T0 + timedelta(days=60), snapshot_as_of=T0)
    outcome = evaluate_pair(PAIR, no_rate, new_loan(), reit="가나리츠", mode="pit", history=history(), bulk=pool())
    assert not outcome.computable and "현재 금리" in outcome.reason
    thin = evaluate_pair(PAIR, old_loan(), new_loan(), reit="가나리츠", mode="strict", history=history(), bulk=pool()[:2])
    assert not thin.computable and "근거가 없다" in thin.reason


def test_realized_rate_fixed_is_the_disclosed_rate_and_floating_is_rebuilt_on_the_drawdown_day():
    hist = history(cd=3.0)
    assert realized_rate(new_loan(4.4), hist) == (4.4, "공시된 고정금리")
    floating = new_loan(3.9, rate_type="floating", benchmark_index="CD_91D", spread_pct=0.78)  # 3.9는 보고서 기준일의 값이다
    rate, basis = realized_rate(floating, hist)
    assert rate == pytest.approx(3.78) and "차입일" in basis
    unsupported = new_loan(4.05, rate_type="floating", benchmark_index="MOR_6M", spread_pct=0.42)
    rate, basis = realized_rate(unsupported, hist)
    assert rate is None and "MOR_6M" in basis
    assert realized_rate(new_loan(None), hist)[0] is None
    assert realized_rate(new_loan(3.9, rate_type="floating", benchmark_index="CD_91D"), hist)[0] is None  # 가산금리가 없다


def test_floating_new_loan_with_an_unsupported_benchmark_is_left_out_not_guessed():
    mor = new_loan(4.05, rate_type="floating", benchmark_index="MOR_6M", spread_pct=0.42)
    outcome = evaluate_pair(PAIR, old_loan(), mor, reit="가나리츠", mode="pit", history=history(), bulk=pool())
    assert not outcome.computable and "MOR_6M" in outcome.reason


def test_spread_is_compared_directly_only_when_the_disclosed_benchmark_is_the_one_the_rule_uses():
    cd = new_loan(3.78, rate_type="floating", benchmark_index="CD_91D", spread_pct=0.78)
    outcome = evaluate_pair(PAIR, old_loan(), cd, reit="가나리츠", mode="pit", history=history(), bulk=pool())
    assert outcome.spread_in_range is True  # 0.628 <= 0.78 <= 1.172
    low = new_loan(3.5, rate_type="floating", benchmark_index="CD_91D", spread_pct=0.5)
    assert evaluate_pair(PAIR, old_loan(), low, reit="가나리츠", mode="pit", history=history(), bulk=pool()).spread_in_range is False
    fixed = evaluate_pair(PAIR, old_loan(), new_loan(), reit="가나리츠", mode="pit", history=history(), bulk=pool())
    assert fixed.spread_in_range is None and "가산금리가 없다" in fixed.spread_note


def test_summary_counts_hits_and_compares_with_the_unchanged_rate():
    outcomes = [
        evaluate_pair(PAIR, old_loan(), new_loan(rate), reit="가나리츠", mode="pit", history=history(), bulk=pool())
        for rate in (3.9, 4.0, 5.0, 3.5)
    ]
    s = summarize("시험", outcomes)
    assert (s.n, s.hit, s.hit_band) == (4, 2, 4)
    assert s.closer_than_unchanged == 3  # 3.5는 옛 금리 3.5와 같아서 '그대로'가 더 가깝다(가운데 3.9와 0.4 차이)
    assert summarize("빈", []).n == 0


def test_wilson_interval():
    low, high = wilson(5, 10)
    assert low == pytest.approx(23.7, abs=0.1) and high == pytest.approx(76.3, abs=0.1)
    assert wilson(0, 5)[0] == 0.0 and wilson(5, 5)[1] == 100.0
    assert math.isnan(wilson(0, 0)[0])


def test_rate_in_text_does_not_match_inside_a_longer_number():
    assert rate_in_text("금리 연 4.30% 적용", 4.3)
    assert rate_in_text("발행금리: 4.640%", 4.64)
    assert not rate_in_text("금리 14.30%", 4.3)
    assert not rate_in_text("금리 4.305%", 4.3)


def make_rows(new_kw=None, old_kw=None, bridge=None):
    old = debt(id=1, reit_id=1, rate_pct=3.5, drawdown_date=T0 - timedelta(days=300), maturity_date=T0 + timedelta(days=60), **(old_kw or {}))
    new = new_loan(4.0, reit_id=1)
    for key, value in (new_kw or {}).items():
        setattr(new, key, value)
    rows = {1: old, 2: new}
    if bridge is not None:
        rows[3] = bridge
    return rows


NAMES = {1: "가나리츠"}


def test_check_pair_accepts_a_real_rollover_and_rejects_a_correction_of_the_same_loan():
    assert check_pair(PAIR, make_rows(), NAMES) == []
    same_loan = make_rows(new_kw={"drawdown_date": T0 - timedelta(days=300), "maturity_date": T0 + timedelta(days=60)})
    assert any("정정" in p or "멀다" in p for p in check_pair(PAIR, same_loan, NAMES))
    assert any("리츠" in p for p in check_pair(Pair(1, 2, "다른리츠", 4.0), make_rows(), NAMES))
    assert any("금리" in p for p in check_pair(Pair(1, 2, "가나리츠", 4.5), make_rows(), NAMES))
    assert check_pair(Pair(1, 99, "가나리츠", 4.0), make_rows(), NAMES)[0].startswith("debt 행이 없다")


def test_check_pair_follows_a_short_bridge_but_not_a_long_one():
    old_maturity = T0 + timedelta(days=60)
    bridge = debt(id=3, reit_id=1, drawdown_date=old_maturity, maturity_date=old_maturity + timedelta(days=14))
    rows = make_rows(new_kw={"drawdown_date": old_maturity + timedelta(days=14), "maturity_date": old_maturity + timedelta(days=380)}, bridge=bridge)
    assert check_pair(Pair(1, 2, "가나리츠", 4.0, via=(3,)), rows, NAMES) == []
    long_bridge = debt(id=3, reit_id=1, drawdown_date=old_maturity, maturity_date=old_maturity + timedelta(days=90))
    rows[3] = long_bridge
    assert any("브리지" in p for p in check_pair(Pair(1, 2, "가나리츠", 4.0, via=(3,)), rows, NAMES))


def test_the_case_list_counts_each_new_loan_once_and_each_old_loan_once_per_roll():
    assert len({p.new_id for p in PAIRS}) == len(PAIRS)  # 새 차입 하나는 사례 하나(합쳐진 대출을 여러 번 세지 않는다)
    assert len({p.old_id for p in PAIRS}) == len(PAIRS)
    assert all(p.old_id != p.new_id for p in PAIRS)
