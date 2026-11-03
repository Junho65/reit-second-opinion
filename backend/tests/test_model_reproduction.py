"""장교동 한화빌딩 leave-one-out estimate: the vendored model prices it exactly as milleans does.

fixtures/hanwha_loo/ holds what milleans produced for the proposal's example screen (한화빌딩 left out of 434 Korean
rows): the fitted spec, the building's row with its rail access stored at the learned tau, and milleans' own numbers.
The numbers come from figures/loo_hanwha.py in the proposal folder (663,836,101,904.6378 KRW, 6,638억 원).
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from app.model import builders_model as bm

FIXTURES = Path(__file__).parent / "fixtures" / "hanwha_loo"


@pytest.fixture(scope="module")
def spec():
    return bm.BuildersModelSpec.from_dict(json.loads((FIXTURES / "spec.json").read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def target():
    return pd.read_parquet(FIXTURES / "target.parquet")


@pytest.fixture(scope="module")
def milleans():
    return json.loads((FIXTURES / "milleans_numbers.json").read_text(encoding="utf-8"))


def test_estimate_matches_milleans(spec, target, milleans):
    comp = bm.predict_components(target, spec).iloc[0]
    assert comp["total"] == pytest.approx(milleans["estimate_krw"], rel=1e-9)
    assert comp["land_value"] == pytest.approx(milleans["land_krw"], rel=1e-9)
    assert comp["building_value"] == pytest.approx(milleans["building_krw"], rel=1e-9)
    assert comp["land_value"] + comp["building_value"] == pytest.approx(comp["total"], rel=1e-12)


def test_estimate_is_the_proposals_6638_eok(spec, target):
    estimate = float(bm.predict(target, spec)[0])
    assert round(estimate / 1e8) == 6638


def test_stored_rail_access_is_only_read_at_the_specs_own_tau(spec, target):
    # Pricing without the rail downloads works only while the stored value was computed at the spec's tau.
    stale = target.copy()
    stale["rail_access_tau"] = stale["rail_access_tau"] + 1.0
    assert bm.rail_access_values(stale, spec.rail_access_tau["Republic of Korea"]).isna().all()

    other_month = target.copy()
    other_month["rail_access_month"] = "2020-01"
    assert bm.rail_access_values(other_month, spec.rail_access_tau["Republic of Korea"]).isna().all()


def test_a_row_without_rail_access_gets_no_price(spec, target):
    bare = target.drop(columns=["rail_access", "rail_access_tau", "rail_access_month"])
    assert pd.isna(bm.predict(bare, spec)[0])
