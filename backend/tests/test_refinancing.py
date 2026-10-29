"""차환 후 배당 엔진 검증.

IGIS_* 값은 기획서 예시 화면(이지스레지던스리츠, 2026.6 공시와 2026.10.16 시세)의 입력이다.
화면에 적힌 결과(반기 배당 119~122원, 주가 환산 2,610~2,680원, 연 이자 증가 20~23억 원)를
엔진이 그대로 내는지 확인한다.
"""
import pytest

from app.engine.refinancing import Loan, refinance

SHARES = 36_866_202
DPS_HALF = 150
PRICE = 3_290
FX = 1_348.5
BENCHMARKS = {"CD": 3.25, "SOFR": 3.89}

IGIS_LOANS = [
    Loan("자리츠 삼성증권", 500e8, 5.20, "CD", (2.38, 2.88), share=1.0),
    Loan("458호 Illini Tower", 71.4e6 * FX, 3.60, "SOFR", (1.6, 1.6), share=0.9998),
]


def test_igis_example_matches_proposal_screen():
    result = refinance(IGIS_LOANS, BENCHMARKS, dps=DPS_HALF, shares=SHARES, price=PRICE)

    low, high = result.extra_interest_krw
    assert (round(low / 1e8), round(high / 1e8)) == (20, 23)

    dps_low, dps_high = result.dps
    assert (round(dps_low), round(dps_high)) == (119, 122)

    price_low, price_high = result.price
    assert (round(price_low, -1), round(price_high, -1)) == (2_610, 2_680)


def test_hand_calculation_single_loan():
    # 1,000억 원을 4% -> 5%로 차환: 연 이자 10억 원 증가, 1억 주이면 주당 연 10원, 반기 5원
    loan = Loan("단일 차입", 1000e8, 4.0, "CD", (2.0, 2.0))
    result = refinance([loan], {"CD": 3.0}, dps=100, shares=1e8, price=2_000)

    assert result.extra_interest_krw == pytest.approx((10e8, 10e8))
    assert result.dps == pytest.approx((95, 95))
    # 주가 배수 = 2,000 / (100 x 2) = 10배 -> 95 x 2 x 10 = 1,900
    assert result.price == pytest.approx((1_900, 1_900))


def test_higher_benchmark_shift_lowers_dividend():
    base = refinance(IGIS_LOANS, BENCHMARKS, dps=DPS_HALF, shares=SHARES, price=PRICE)
    shifted = refinance(
        IGIS_LOANS, BENCHMARKS, dps=DPS_HALF, shares=SHARES, price=PRICE, shift_pct=1.0
    )
    assert shifted.dps[0] < base.dps[0]
    assert shifted.dps[1] < base.dps[1]


def test_cheaper_refinancing_raises_dividend():
    loan = Loan("고금리 차입", 1000e8, 6.0, "CD", (1.0, 1.0))
    result = refinance([loan], {"CD": 3.25}, dps=100, shares=1e8, price=2_000)

    assert result.extra_interest_krw[0] < 0
    assert result.dps[0] > 100


def test_no_loans_leaves_dividend_unchanged():
    result = refinance([], BENCHMARKS, dps=DPS_HALF, shares=SHARES, price=PRICE)
    assert result.dps == (DPS_HALF, DPS_HALF)
    assert result.price == pytest.approx((PRICE, PRICE))


def test_range_is_ordered_low_to_high():
    result = refinance(IGIS_LOANS, BENCHMARKS, dps=DPS_HALF, shares=SHARES, price=PRICE)
    assert result.dps[0] <= result.dps[1]
    assert result.price[0] <= result.price[1]
    assert result.extra_interest_krw[0] <= result.extra_interest_krw[1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shares": 0},
        {"price": 0},
        {"dps": 0},
    ],
)
def test_rejects_invalid_market_inputs(kwargs):
    inputs = {"dps": DPS_HALF, "shares": SHARES, "price": PRICE, **kwargs}
    with pytest.raises(ValueError):
        refinance(IGIS_LOANS, BENCHMARKS, **inputs)


def test_rejects_unknown_benchmark():
    with pytest.raises(ValueError, match="TONA"):
        refinance(
            [Loan("엔화 차입", 1e10, 1.0, "TONA", (1.0, 1.0))],
            BENCHMARKS,
            dps=DPS_HALF,
            shares=SHARES,
            price=PRICE,
        )


def test_rejects_reversed_spread_range():
    with pytest.raises(ValueError, match="가산금리"):
        refinance(
            [Loan("역순", 1e10, 4.0, "CD", (2.9, 2.4))],
            BENCHMARKS,
            dps=DPS_HALF,
            shares=SHARES,
            price=PRICE,
        )
