"""단순 가치 모델(app/simple_model.py): 행 고르기, 구분소유와 토지만 산 행, 모수 복원, 교차검증 분할."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app import simple_model as sm

TRUE = {"a0": 0.4, "a_cbd": 0.3, "g": 0.04, "d": 0.025, "b_Office": 15.2, "b_Retail": 14.6}


def synthetic(n: int = 240, seed: int = 1, noise: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "id": np.arange(n),
        "country": "Republic of Korea",
        "type": rng.choice(["Office", "Retail"], n),
        "land_area": rng.uniform(800, 9000, n),
        "gross_floor_area": rng.uniform(2000, 90000, n),
        "public_land_price": rng.uniform(2e6, 4e7, n),
        "completion_year": rng.integers(1985, 2022, n).astype(float),
        "contract_date": [f"{y}-06-30" for y in rng.integers(2012, 2027, n)],
        "is_cbd": rng.integers(0, 2, n).astype(float),
        "land_use_zone": rng.choice(["일반상업지역", "제3종일반주거지역", "준공업지역"], n),
        "size_basis": "GFA",
    })
    year = frame["contract_date"].str[:4].astype(float)
    age = (year - frame["completion_year"]).clip(lower=0)
    trend = TRUE["g"] * (year - sm.YEAR_CENTER)
    land = frame["land_area"] * frame["public_land_price"] * np.exp(TRUE["a0"] + TRUE["a_cbd"] * frame["is_cbd"] + trend)
    unit = frame["type"].map({"Office": TRUE["b_Office"], "Retail": TRUE["b_Retail"]})
    building = frame["gross_floor_area"] * np.exp(unit - TRUE["d"] * age + trend)
    frame["price"] = (land + building) * np.exp(rng.normal(0, noise, n) if noise else 0.0)
    return frame


def test_fit_recovers_parameters_without_noise():
    spec = sm.fit(synthetic())
    for name, value in TRUE.items():
        assert spec.params[name] == pytest.approx(value, abs=1e-4), name
    assert spec.types == ["Office", "Retail"]


def test_prediction_splits_land_and_building_and_round_trips():
    frame = synthetic()
    spec = sm.fit(frame)
    parts = sm.predict_components(frame, spec)
    assert np.allclose(parts["total"], parts["land_value"] + parts["building_value"])
    assert np.allclose(parts["total"], frame["price"], rtol=1e-6)
    again = sm.SimpleSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert np.allclose(sm.predict(frame, again), parts["total"])


def test_strata_row_prices_owned_areas_and_land_only_row_has_no_building():
    frame = synthetic(n=3)
    frame["is_strata"] = [1.0, 0.0, 0.0]
    frame["owned_gross_floor_area"] = [1000.0, np.nan, np.nan]
    frame["owned_land_area"] = [100.0, np.nan, np.nan]
    frame["land_only_basis"] = [None, "redevelopment", None]
    x = sm.inputs(frame)
    assert (x.loc[0, "land"], x.loc[0, "size"]) == (100.0, 1000.0)
    assert x.loc[1, "size"] == 0.0
    parts = sm.predict_components(frame, sm.fit(synthetic()))
    assert parts.loc[1, "building_value"] == 0.0
    assert parts.loc[1, "land_value"] > 0


def test_eligible_drops_listings_early_rows_and_rows_without_land_or_size():
    frame = synthetic(n=6)
    frame.loc[0, "listing"] = 1.0
    frame.loc[1, "contract_date"] = "2005-01-01"
    frame.loc[2, "land_area"] = 0.0
    frame.loc[3, "gross_floor_area"] = np.nan
    frame.loc[4, "price"] = 0.0
    assert sm.eligible(frame).tolist() == [False, False, False, False, False, True]


def test_missing_land_price_takes_zone_median():
    frame = synthetic()
    spec = sm.fit(frame)
    row = frame.iloc[[0]].copy()
    row["public_land_price"] = np.nan
    expected = spec.zone_land_price[sm.zone_class(row).iloc[0]]
    filled = sm._filled(sm.inputs(row), spec.zone_land_price, spec.age_fill)
    assert filled["land_price"].iloc[0] == expected


def test_kfold_split_covers_every_row_once():
    folds = sm.kfold_indices(427, 5, seed=0)
    assert [len(f) for f in folds] == [86, 86, 85, 85, 85]
    assert sorted(np.concatenate(folds).tolist()) == list(range(427))


def test_cross_validation_scores_every_row_out_of_fold():
    frame = synthetic(noise=0.2)
    cv = sm.cross_validate(frame, folds=5, seed=0)
    assert sorted(cv["row"]) == list(range(len(frame)))
    metrics = sm.summary(cv["residual"].to_numpy())
    assert 0.1 < metrics["fsd"] < 0.35
    assert metrics["mdape_pct"] > 0
