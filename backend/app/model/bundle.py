"""A trained model as the pricing side uses it. Written by tools/train_bundle.py on the machine that trains.

A bundle is one country's fitted spec, the out-of-fold log errors that calibrate it, and the rail access of every
row of that country at the learned tau (the pricing side has no rail downloads to compute it from).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy

from app.model import builders_model as bm


class BundleError(ValueError):
    pass


@dataclass(frozen=True)
class Bundle:
    version: str
    country: str
    trained_at: str
    milleans_head: str
    stack: Dict[str, str]
    n_train: int
    excluded_source_ids: frozenset
    spec: bm.BuildersModelSpec
    residuals: np.ndarray  # out-of-fold log(actual / predicted)
    fsd: float  # 68th percentile of |residual|: the half-width of the range, in log units
    mdape_pct: float
    rail_access: Dict[int, Tuple[float, str]]  # source id -> (people reachable, 'YYYY-MM')
    # source id -> 'YYYY-MM-DD': a held-out row priced at this date instead of its own (its rail access above was taken
    # at that month). For a building whose only row is an older sale.
    as_of: Dict[int, str] = field(default_factory=dict)

    @property
    def rail_tau(self) -> float | None:
        return self.spec.rail_access_tau.get(self.country)


def load_bundle(path: str | Path) -> Bundle:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        calibration = payload["calibration"]
        residuals = np.asarray(calibration["residuals"], dtype=float)
        if len(residuals) == 0 or not np.isfinite(residuals).all():
            raise BundleError("calibration residuals are empty or not finite")
        return Bundle(
            version=str(payload["version"]),
            country=str(payload["country"]),
            trained_at=str(payload["trained_at"]),
            milleans_head=str(payload.get("milleans_head", "")),
            stack={str(k): str(v) for k, v in payload.get("stack", {}).items()},
            n_train=int(payload["n_train"]),
            excluded_source_ids=frozenset(int(i) for i in payload["excluded_source_ids"]),
            spec=bm.BuildersModelSpec.from_dict(payload["spec"]),
            residuals=residuals,
            fsd=float(calibration["fsd"]),
            mdape_pct=float(calibration["mdape_pct"]),
            rail_access={int(k): (float(v["value"]), str(v["month"])) for k, v in payload["rail_access"].items()},
            as_of={int(k): str(v) for k, v in payload.get("as_of", {}).items()},
        )
    except KeyError as exc:
        raise BundleError(f"bundle {path} lacks {exc}") from exc


def stack_mismatch(bundle: Bundle) -> List[str]:
    """Libraries whose version differs from the one the bundle was trained with (the numbers are only
    reproduced on the same stack; see app/model/VENDORED.md)."""
    here = {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}
    return [f"{name} {bundle.stack[name]} -> {here[name]}" for name in here if name in bundle.stack and bundle.stack[name] != here[name]]


def with_rail_access(bundle: Bundle, frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with the stored rail access columns the spec reads, taken from the bundle by the rows' `id`."""
    out = frame.copy()
    tau = bundle.rail_tau
    values, months = [], []
    for source_id in out["id"]:
        value, month = bundle.rail_access.get(int(source_id), (math.nan, None))
        values.append(value)
        months.append(month)
    out["rail_access"] = values
    out["rail_access_tau"] = math.nan if tau is None else tau
    out["rail_access_month"] = months
    return out


def estimate(bundle: Bundle, frame: pd.DataFrame) -> pd.DataFrame:
    """total, land_value and building_value per row of `frame` (NaN where the row cannot be priced, for example
    a Korean row without stored rail access)."""
    priced = with_rail_access(bundle, frame)
    parts = bm.predict_components(priced, bundle.spec)
    return parts[["total", "land_value", "building_value"]].astype(float)


def value_range(estimated: float, fsd: float) -> Tuple[float, float]:
    """The estimate times exp(-fsd) and exp(+fsd)."""
    return estimated * math.exp(-fsd), estimated * math.exp(fsd)


def upper_share_pct(bundle: Bundle, price: float, estimated: float) -> float:
    """Where `price` sits among the model's out-of-fold outcomes for this estimate, as the share (percent) of
    outcomes that came out above it: 29 means a price this high or higher happened 29% of the time."""
    return float(np.mean(bundle.residuals > math.log(price / estimated)) * 100.0)
