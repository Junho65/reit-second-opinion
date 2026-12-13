"""단순 가치 모델: 건물 가치를 토지 가치와 건물 가치의 합으로 추정한다(원가법 형태). 변수는 7개다.

    추정 가치 = 토지 + 건물
    토지 = 대지면적 × 공시지가 × exp(a0 + a_cbd × 업무지구 + g × (거래연도 - 2020))
    건물 = 연면적 × exp(b_용도 - d × 경과연수 + g × (거래연도 - 2020))

변수: 대지면적, 공시지가, 연면적, 경과연수(거래연도 - 준공연도), 거래연도, 용도, 주요 업무지구 표시(is_cbd, 종로와 중구 외에 강남, 서초, 영등포, 분당과 판교도 1).
모수는 log(실제 가격 / 추정)의 제곱합이 가장 작아지는 값이다(scipy least_squares). 용도별 건물 단가(b_용도)를 빼면
모수는 4개(a0, a_cbd, g, d)다.

구분소유 행은 소유한 전유면적과 대지권 면적으로, 토지만 산 행(재개발 부지 등)은 건물 없이 계산한다. 공시지가가 없는 행은
학습 행에서 같은 용도지역(상업, 주거, 공업, 녹지, 관리)의 공시지가 중앙값을 쓴다.

numpy, pandas, scipy만 쓴다. 서비스(API와 app.valuation_batch)는 이 모듈을 쓰지 않는다. 이전 작업 모델과 견주는 기준선이고 결과는 docs/evidence/simple_baseline.md에 있다.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

YEAR_CENTER = 2020
ZONES = ("상업", "주거", "공업", "녹지", "관리")
OTHER_ZONE = "기타"
MAX_AGE = 80.0
MIN_YEAR = 2008  # 이보다 이른 거래는 공시지가와 시세의 관계가 달라 쓰지 않는다


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").astype(float)


def _text(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(pd.NA, index=frame.index, dtype="string")
    return frame[column].astype("string").str.strip()


def _year(value: Any) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA or value is pd.NaT:
        return math.nan
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return float(value.year)
    match = re.match(r"\s*(\d{4})", str(value))
    return float(match.group(1)) if match else math.nan


def zone_class(frame: pd.DataFrame) -> pd.Series:
    """용도지역 이름 -> 상업, 주거, 공업, 녹지, 관리, 기타."""
    zone = _text(frame, "land_use_zone").str.extract(f"({'|'.join(ZONES)})")[0]
    return zone.fillna(OTHER_ZONE).astype(str)


def inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """모델이 읽는 값: 대지면적, 공시지가(원/㎡, 없으면 NaN), 연면적, 경과연수(없으면 NaN), 거래연도, 용도, 주요 업무지구 표시(is_cbd), 용도지역."""
    land = _num(frame, "land_area").fillna(0.0).clip(lower=0.0)
    size = _num(frame, "effective_size")
    size = size.where(size.notna(), _num(frame, "gross_floor_area")).fillna(0.0).clip(lower=0.0)

    # 구분소유: 가격은 소유한 층과 대지권의 값이므로 소유 면적으로 계산한다.
    owned_size = _num(frame, "owned_gross_floor_area")
    strata = (_num(frame, "is_strata") == 1) & (owned_size > 0)
    land = land.where(~strata, _num(frame, "owned_land_area").fillna(0.0).clip(lower=0.0))
    size = size.where(~strata, owned_size)

    # 토지만 산 행: 건물 값이 가격에 들어 있지 않다.
    land_only = _text(frame, "land_only_basis").notna() & (_text(frame, "land_only_basis") != "")
    size = size.where(~land_only, 0.0)

    year = pd.Series([_year(v) for v in frame.get("contract_date", pd.Series(None, index=frame.index))],
                     index=frame.index, dtype=float)
    year = year.where(year.notna(), _num(frame, "transaction_year"))
    age = (year - _num(frame, "completion_year")).clip(lower=0.0, upper=MAX_AGE)

    land_price = _num(frame, "public_land_price").where(lambda s: s > 0)
    return pd.DataFrame({
        "land": land,
        "land_price": land_price,
        "size": size,
        "age": age,
        "year": year,
        "type": _text(frame, "type").fillna("Other").astype(str),
        "cbd": _num(frame, "is_cbd").fillna(0.0).clip(0.0, 1.0),
        "zone": zone_class(frame),
    }, index=frame.index)


def eligible(frame: pd.DataFrame) -> pd.Series:
    """학습과 추정에 쓸 수 있는 행: 가격이 있고, 대지면적이 있고, 건물 면적이 있거나 토지만 산 행.
    호가(listing = 1, 거래가 아닌 매도 희망가)와 MIN_YEAR 이전 거래는 뺀다."""
    x = inputs(frame)
    price = _num(frame, "price")
    basis = _text(frame, "size_basis").str.upper()
    land_only = _text(frame, "land_only_basis").notna() & (_text(frame, "land_only_basis") != "")
    has_size = (x["size"] > 0) & (basis != "NONE").fillna(True)
    listing = _num(frame, "listing") == 1
    recent = x["year"] >= MIN_YEAR
    ok = (price > 0) & (x["land"] > 0) & (has_size | land_only) & ~listing & recent
    return ok.fillna(False).astype(bool)


@dataclass
class SimpleSpec:
    types: List[str]
    params: Dict[str, float]
    zone_land_price: Dict[str, float]  # 공시지가가 없는 행에 쓰는 용도지역별 중앙값(원/㎡)
    age_fill: float  # 준공연도가 없는 행의 경과연수
    year_center: int = YEAR_CENTER
    n_train: int = 0
    variables: List[str] = field(default_factory=lambda: [
        "대지면적", "공시지가", "연면적", "경과연수", "거래연도", "용도", "도심 여부"])  # is_cbd. 번들 JSON에 적히는 이름이라 기존 번들과 같게 둔다

    def to_dict(self) -> Dict[str, Any]:
        return {"types": self.types, "params": self.params, "zone_land_price": self.zone_land_price,
                "age_fill": self.age_fill, "year_center": self.year_center, "n_train": self.n_train,
                "variables": self.variables}

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SimpleSpec":
        return cls(types=list(payload["types"]), params={k: float(v) for k, v in payload["params"].items()},
                   zone_land_price={k: float(v) for k, v in payload["zone_land_price"].items()},
                   age_fill=float(payload["age_fill"]), year_center=int(payload.get("year_center", YEAR_CENTER)),
                   n_train=int(payload.get("n_train", 0)), variables=list(payload.get("variables", [])))


def _filled(x: pd.DataFrame, zone_land_price: Dict[str, float], age_fill: float) -> pd.DataFrame:
    out = x.copy()
    fallback = out["zone"].map(zone_land_price).astype(float)
    if OTHER_ZONE in zone_land_price:
        fallback = fallback.fillna(zone_land_price[OTHER_ZONE])
    out["land_price"] = out["land_price"].where(out["land_price"].notna(), fallback)
    out["age"] = out["age"].fillna(age_fill)
    return out


def _parts(x: pd.DataFrame, types: Sequence[str], theta: np.ndarray, year_center: int) -> tuple[np.ndarray, np.ndarray]:
    a0, a_cbd, g, d = theta[:4]
    b = dict(zip(types, theta[4:]))
    trend = g * (x["year"].to_numpy() - year_center)
    land = x["land"].to_numpy() * x["land_price"].to_numpy() * np.exp(a0 + a_cbd * x["cbd"].to_numpy() + trend)
    unit = np.array([b.get(t, np.nan) for t in x["type"]], dtype=float)
    building = x["size"].to_numpy() * np.exp(unit - d * x["age"].to_numpy() + trend)
    building = np.where(x["size"].to_numpy() > 0, building, 0.0)
    return land, building


def fit(frame: pd.DataFrame) -> SimpleSpec:
    """frame의 가격에 모수를 맞춘다. frame은 eligible()을 통과한 행이어야 한다."""
    x = inputs(frame)
    price = _num(frame, "price").to_numpy()
    known = x[x["land_price"].notna()]
    zone_land_price = {str(z): float(v) for z, v in known.groupby("zone")["land_price"].median().items()}
    zone_land_price.setdefault(OTHER_ZONE, float(known["land_price"].median()))
    age_fill = float(x["age"].median())
    x = _filled(x, zone_land_price, age_fill)
    types = sorted(x["type"].unique())

    theta0 = np.r_[math.log(1.5), 0.0, 0.03, 0.02, np.full(len(types), math.log(2.5e6))]
    log_price = np.log(price)

    def residuals(theta: np.ndarray) -> np.ndarray:
        land, building = _parts(x, types, theta, YEAR_CENTER)
        return log_price - np.log(np.maximum(land + building, 1.0))

    result = least_squares(residuals, theta0, method="trf", x_scale="jac", max_nfev=5000)
    names = ["a0", "a_cbd", "g", "d"] + [f"b_{t}" for t in types]
    return SimpleSpec(types=types, params={n: float(v) for n, v in zip(names, result.x)},
                      zone_land_price=zone_land_price, age_fill=age_fill, n_train=len(frame))


def _theta(spec: SimpleSpec) -> np.ndarray:
    p = spec.params
    return np.r_[p["a0"], p["a_cbd"], p["g"], p["d"], [p[f"b_{t}"] for t in spec.types]]


def predict_components(frame: pd.DataFrame, spec: SimpleSpec) -> pd.DataFrame:
    """행마다 total, land_value, building_value(학습에 없던 용도는 NaN)."""
    x = _filled(inputs(frame), spec.zone_land_price, spec.age_fill)
    land, building = _parts(x, spec.types, _theta(spec), spec.year_center)
    return pd.DataFrame({"total": land + building, "land_value": land, "building_value": building}, index=frame.index)


def predict(frame: pd.DataFrame, spec: SimpleSpec) -> np.ndarray:
    return predict_components(frame, spec)["total"].to_numpy()


def kfold_indices(n: int, folds: int, seed: int = 0) -> List[np.ndarray]:
    """섞은 뒤 나누는 k겹 분할. sklearn KFold(shuffle=True, random_state=seed)의 검증 폴드와 같다(폴드 안은 행 순서)."""
    order = np.arange(n)
    np.random.RandomState(seed).shuffle(order)
    sizes = np.full(folds, n // folds)
    sizes[: n % folds] += 1
    bounds = np.r_[0, np.cumsum(sizes)]
    return [np.sort(order[bounds[i]:bounds[i + 1]]) for i in range(folds)]


def cross_validate(frame: pd.DataFrame, folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """k겹 교차검증의 행별 log(실제 / 추정). 반환 순서는 분할 순서(검증 폴드를 차례로 이은 순서)다."""
    frame = frame.reset_index(drop=True)
    price = _num(frame, "price").to_numpy()
    rows = []
    for fold, test in enumerate(kfold_indices(len(frame), folds, seed)):
        train = np.setdiff1d(np.arange(len(frame)), test)
        spec = fit(frame.iloc[train].reset_index(drop=True))
        predicted = predict(frame.iloc[test].reset_index(drop=True), spec)
        for i, value in zip(test, predicted):
            rows.append({"row": int(i), "fold": fold, "residual": float(np.log(price[i] / value))})
    return pd.DataFrame(rows)


def summary(residuals: np.ndarray) -> Dict[str, float]:
    """FSD(|오차|의 68% 분위수, 로그)와 MdAPE(%)."""
    residuals = np.asarray(residuals, dtype=float)
    return {"fsd": float(np.quantile(np.abs(residuals), 0.68)),
            "mdape_pct": float(np.median(np.abs(np.exp(residuals) - 1.0)) * 100.0)}
