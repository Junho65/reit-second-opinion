"""The part of milleans investor_tools/rail_access_kr.py that needs neither Django nor the rail downloads.

The original computes labor-market access by urban rail from the rail network, the opening dates and 주민등록
population laid on SGIS 행정동 boundaries (about 100 MB of caches, 264 MB of boundaries). Pricing needs it in two
ways:

* training learns the decay (tau) by recomputing access at every step -- that needs the downloads and is NOT
  vendored here: ``available()`` is False and ``get()`` raises, so ``builders_model.fit`` on Korean rows stops with
  RailAccessError instead of fitting without the term. Train where the downloads are (see VENDORED.md).
* pricing reads each row's stored ``rail_access`` (valid when its ``rail_access_tau`` equals the spec's tau and its
  ``rail_access_month`` is the row's own month). That path uses only ``frame_months``/``frame_keys``/``coverable``
  below, copied unchanged from the original.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

FIRST_POP_YEAR = 2008  # the 주민등록 screen's first year-end


class RailAccessError(RuntimeError):
    pass


def available() -> bool:
    """Whether this machine can compute access. Never here: the rail network and population downloads are not vendored."""
    return False


def get(log=print):
    raise RailAccessError(
        "rail access cannot be computed here: the rail network and 주민등록 downloads are not vendored "
        "(train where milleans' data/cache/rail_kr and data/cache/population/kr_jumin exist)"
    )


class AccessEvaluator:
    def __init__(self, *args, **kwargs):
        get()


def coverable(month: Optional[str]) -> bool:
    """Whether a year-end before this month is published (FIRST_POP_YEAR on)."""
    return month is not None and int(month[:4]) - 1 >= FIRST_POP_YEAR


def month_key(date) -> Optional[str]:
    t = pd.Timestamp(date) if date is not None and not pd.isna(date) else None
    return None if t is None else f"{t.year:04d}-{t.month:02d}"


def site_key(lat, lon, month: str) -> Tuple[float, float, str]:
    return (round(float(lat), 6), round(float(lon), 6), month)


def frame_months(frame: pd.DataFrame, today=None) -> List[Optional[str]]:
    """'YYYY-MM' per row by frame_keys' date rule, whether or not the row has a coordinate."""
    t = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    for column in ("contract_date", "closing_date", "date"):
        if column in frame.columns:
            # format="mixed": closing_date is free text in two formats (see transaction_year).
            t = t.fillna(pd.to_datetime(frame[column], errors="coerce", format="mixed"))
    if today is not None:
        t = t.fillna(pd.Timestamp(today))
    return [None if pd.isna(d) else month_key(d) for d in t]


def frame_keys(frame: pd.DataFrame, today=None) -> List[Optional[Tuple[float, float, str]]]:
    """(lat, lon, month) per row, the month taken from the row's date by the pooled dataset's own rule
    (pooled_price_features.transaction_year: contract_date, else closing_date, else date -- where the pricing engine
    puts a REIT asset's valuation reference date). A row with no coordinate, no date (and no `today`), or a date
    before any published year-end (coverable) gets None."""
    lat = pd.to_numeric(frame["latitude"], errors="coerce") if "latitude" in frame.columns else pd.Series(np.nan, index=frame.index)
    lon = pd.to_numeric(frame["longitude"], errors="coerce") if "longitude" in frame.columns else pd.Series(np.nan, index=frame.index)
    out = []
    for a, b, m in zip(lat, lon, frame_months(frame, today)):
        ok = np.isfinite(a) and np.isfinite(b) and coverable(m)
        out.append(site_key(a, b, m) if ok else None)
    return out
