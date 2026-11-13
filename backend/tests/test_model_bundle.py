import json
import math
from pathlib import Path

import numpy as np
import pytest

from app.model import bundle as model_bundle

FIXTURES = Path(__file__).parent / "fixtures" / "hanwha_loo"


def write_bundle(tmp_path, **overrides):
    payload = {
        "version": "kr-test",
        "country": "Republic of Korea",
        "trained_at": "2026-11-05T00:00:00+00:00",
        "milleans_head": "abc",
        "stack": {"numpy": "2.2.6", "pandas": "2.2.2", "scipy": "1.13.1"},
        "n_train": 434,
        "excluded_source_ids": [624],
        "spec": json.loads((FIXTURES / "spec.json").read_text(encoding="utf-8")),
        "calibration": {"folds": 5, "residuals": [-0.2, 0.0, 0.1, 0.3], "fsd": 0.25, "mdape_pct": 20.0},
        "rail_access": {"624": {"value": 1078066.9648664505, "month": "2024-08"}},
    }
    payload.update(overrides)
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_bundle_loads_with_its_spec_calibration_and_rail_access(tmp_path):
    bundle = model_bundle.load_bundle(write_bundle(tmp_path))
    assert bundle.version == "kr-test" and bundle.n_train == 434
    assert bundle.excluded_source_ids == frozenset({624})
    assert bundle.rail_access == {624: (1078066.9648664505, "2024-08")}
    assert bundle.rail_tau == pytest.approx(13.887382657657653)
    assert list(bundle.residuals) == [-0.2, 0.0, 0.1, 0.3]


def test_as_of_dates_are_read_when_present_and_absent_in_an_older_bundle(tmp_path):
    assert model_bundle.load_bundle(write_bundle(tmp_path)).as_of == {}
    assert model_bundle.load_bundle(write_bundle(tmp_path, as_of={"815": "2026-08-13"})).as_of == {815: "2026-08-13"}


def test_a_bundle_missing_a_part_or_without_residuals_is_refused(tmp_path):
    payload = json.loads(write_bundle(tmp_path).read_text(encoding="utf-8"))
    del payload["rail_access"]
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(model_bundle.BundleError, match="rail_access"):
        model_bundle.load_bundle(broken)

    empty = write_bundle(tmp_path, calibration={"folds": 5, "residuals": [], "fsd": 0.25, "mdape_pct": 1.0})
    with pytest.raises(model_bundle.BundleError, match="residuals"):
        model_bundle.load_bundle(empty)


def test_stack_mismatch_names_the_libraries_that_differ(tmp_path):
    bundle = model_bundle.load_bundle(write_bundle(tmp_path, stack={"numpy": "2.2.6", "pandas": "3.1.0", "scipy": "1.13.1"}))
    assert model_bundle.stack_mismatch(bundle) == [f"pandas 3.1.0 -> {__import__('pandas').__version__}"]
    assert model_bundle.stack_mismatch(model_bundle.load_bundle(write_bundle(tmp_path, stack={}))) == []


def test_value_range_is_the_estimate_times_exp_of_plus_and_minus_fsd():
    low, high = model_bundle.value_range(100.0, math.log(2))
    assert low == pytest.approx(50.0) and high == pytest.approx(200.0)


def test_upper_share_counts_the_outcomes_above_the_price(tmp_path):
    bundle = model_bundle.load_bundle(write_bundle(tmp_path))  # residuals -0.2, 0.0, 0.1, 0.3
    # price = estimate x exp(0.05): residuals above 0.05 are 0.1 and 0.3 -> half of them
    assert model_bundle.upper_share_pct(bundle, 100.0 * math.exp(0.05), 100.0) == 50.0
    assert model_bundle.upper_share_pct(bundle, 100.0 * math.exp(-0.5), 100.0) == 100.0
    assert model_bundle.upper_share_pct(bundle, 100.0 * math.exp(0.5), 100.0) == 0.0
