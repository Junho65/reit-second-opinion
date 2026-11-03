"""Effective US minimum wage at a coordinate: max(federal, state or state-set region, local ordinance).

Read by builders_model's residential minimum-wage term (MIN_WAGE_RESIDENTIAL_COUNTRIES). Two files:

* ``data/reference/us_minimum_wage.json`` -- curated rates, every one from an official source (the entry's
  ``sources``): the federal floor, all 50 states + DC, the regional rates state law sets (New York City /
  Long Island-Westchester / rest of state; Oregon's Portland metro / standard / nonurban), and every city
  and county general minimum wage ordinance. Each rate is a dated schedule, so a lookup is "the rate in
  force on ``as_of``".
* ``data/reference/us_minimum_wage_boundaries.geojson`` -- the Census Bureau (TIGERweb) polygons the
  lookup needs: every state, the counties that decide a region or carry a county ordinance, the
  ordinance places, and every incorporated place inside a county whose ordinance covers only its
  unincorporated area. Written by ``manage.py fetch_us_minimum_wage_boundaries``.

The jurisdiction is decided by the coordinate, not the address: a Los Angeles mailing address can sit in
unincorporated county land, and the city's ordinance does not reach it.

Nothing here fills a gap. A coordinate outside every state polygon, an ordinance whose rate could not be
confirmed, or an Oregon Portland-metro county with no urban growth boundary loaded yields NaN, and the
price model then gives that residential asset no additive price -- the same rule as a missing rail
distance.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_DATA_DIR = Path(__file__).resolve().parent / "data"
RATES_PATH = _DATA_DIR / "us_minimum_wage.json"
BOUNDARIES_PATH = _DATA_DIR / "us_minimum_wage_boundaries.geojson"

# Locality levels (the "level" field of a locality entry).
PLACE = "place"                                  # inside the city's limits
COUNTY_ALL = "county_all"                        # the whole county, cities included
COUNTY_UNINCORPORATED = "county_unincorporated"  # the county outside every incorporated place
COUNTY_EXCEPT = "county_except"                  # the county minus listed municipalities (Cook County's opt-outs)
LEVELS = (PLACE, COUNTY_ALL, COUNTY_UNINCORPORATED, COUNTY_EXCEPT)


def rate_on(schedule: Sequence[Sequence], as_of) -> Optional[float]:
    """The rate in force on ``as_of`` from ``[[effective_date, rate], ...]``; None before the first entry."""
    when = pd.Timestamp(as_of)
    best = None
    for date, rate in sorted(schedule, key=lambda item: str(item[0])):
        if pd.Timestamp(date) <= when and rate is not None:
            best = float(rate)
    return best


@dataclass
class Resolution:
    """Which jurisdictions a coordinate falls in, and the rate each sets on ``as_of``."""

    state: Optional[str] = None
    region: Optional[str] = None
    localities: List[str] = field(default_factory=list)
    rates: Dict[str, float] = field(default_factory=dict)
    rate: float = math.nan
    reason: str = ""

    @property
    def binding(self) -> Optional[str]:
        """The jurisdiction whose rate is the effective one (highest; the first listed on a tie)."""
        if not self.rates or not np.isfinite(self.rate):
            return None
        return next(key for key, value in self.rates.items() if value == self.rate)


class _Tables:
    def __init__(self, rates: dict, features: list, places_in_county: Optional[dict] = None):
        from shapely import make_valid
        from shapely.geometry import shape
        from shapely.prepared import prep

        self.rates = rates
        self.federal = rates["federal"]["schedule"]
        self.states = rates["states"]
        self.region_rates = rates.get("region_rates") or {}
        self.regions = rates.get("regions") or {}
        self.localities = rates.get("localities") or []
        self.fips_to_state = {str(v["fips"]): k for k, v in self.states.items() if v.get("fips")}
        self.geoms: Dict[Tuple[str, str], object] = {}
        for feat in features:
            props = feat.get("properties") or {}
            key = (str(props["kind"]), str(props["geoid"]))
            self.geoms[key] = prep(make_valid(shape(feat["geometry"])))
        self.state_geoms = [(geoid, g) for (kind, geoid), g in self.geoms.items() if kind == "state"]
        # Incorporated places per county, for county_unincorporated ordinances. Derived from the polygons,
        # so it lives in the boundaries file (fetch_us_minimum_wage_boundaries), not the curated rates.
        source = places_in_county if places_in_county is not None else rates.get("places_in_county")
        self.places_in_county: Dict[str, List[str]] = {
            str(k): [str(g) for g in v] for k, v in (source or {}).items()}

    def contains(self, kind: str, geoid: str, point) -> bool:
        geom = self.geoms.get((kind, str(geoid)))
        return bool(geom is not None and geom.contains(point))


@lru_cache(maxsize=4)
def _load(rates_path: str = str(RATES_PATH), boundaries_path: str = str(BOUNDARIES_PATH)) -> _Tables:
    with open(rates_path, encoding="utf-8") as handle:
        rates = json.load(handle)
    with open(boundaries_path, encoding="utf-8") as handle:
        boundaries = json.load(handle)
    return _Tables(rates, boundaries["features"], boundaries.get("places_in_county") or {})


def resolve(lat, lon, as_of, tables: Optional[_Tables] = None) -> Resolution:
    """Effective minimum wage at (lat, lon) on ``as_of``. NaN with a reason when it cannot be decided."""
    from shapely.geometry import Point

    out = Resolution()
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        out.reason = "no coordinate"
        return out
    if not (np.isfinite(lat) and np.isfinite(lon)):
        out.reason = "no coordinate"
        return out
    t = tables or _load()
    point = Point(lon, lat)

    state_fips = next((geoid for geoid, geom in t.state_geoms if geom.contains(point)), None)
    if state_fips is None or state_fips not in t.fips_to_state:
        out.reason = "outside every US state polygon"
        return out
    out.state = t.fips_to_state[state_fips]
    federal = rate_on(t.federal, as_of)
    if federal is not None:
        out.rates["federal"] = federal

    state_entry = t.states[out.state]
    region_def = t.regions.get(out.state)
    if region_def:
        region = None
        for key, counties in (region_def.get("by_county") or {}).items():
            if any(t.contains("county", geoid, point) for geoid in counties):
                region = key
                break
        if region is None and any(t.contains("region", key, point) for key in region_def.get("by_polygon", [])):
            region = next(key for key in region_def["by_polygon"] if t.contains("region", key, point))
        if region is None and any(t.contains("county", g, point) for g in region_def.get("unresolved_counties", [])):
            out.reason = f"{out.state}: {region_def.get('unresolved_reason') or 'region not decidable here'}"
            return out
        region = region or region_def.get("default")
        out.region = region
        regional = rate_on((t.region_rates.get(region) or {}).get("schedule") or [], as_of)
        if regional is None:
            out.reason = f"{region}: no confirmed rate on {as_of}"
            return out
        out.rates[region] = regional
    else:
        state_rate = rate_on(state_entry.get("schedule") or [], as_of)
        if state_rate is not None:
            out.rates[out.state] = state_rate
        elif not state_entry.get("federal_floor"):
            # A state below the federal floor (GA and WY's $5.15, or no state law) adds nothing to the
            # federal $7.25; any other state with no rate on file is a gap, not a zero.
            out.reason = f"{out.state}: no confirmed state rate on {as_of}"
            return out

    for entry in t.localities:
        if entry.get("state") != out.state:
            continue
        if not _locality_covers(entry, point, t):
            continue
        out.localities.append(entry["key"])
        local = rate_on(entry.get("schedule") or [], as_of) if entry.get("confirmed", True) else None
        if local is None:
            # Inside an ordinance whose rate on as_of is not confirmed: refuse rather than read the state rate.
            if entry.get("confirmed", True) is False or not entry.get("schedule"):
                out.reason = f"{entry['key']}: rate not confirmed"
                out.rates = {}
                return out
            continue  # the ordinance had not started yet on as_of
        out.rates[entry["key"]] = local

    out.rate = max(out.rates.values()) if out.rates else math.nan
    return out


def _locality_covers(entry: dict, point, t: _Tables) -> bool:
    level, geoid = entry.get("level"), str(entry.get("census_geoid") or "")
    if level == PLACE:
        return t.contains("place", geoid, point)
    if level == COUNTY_ALL:
        return t.contains("county", geoid, point)
    if level == COUNTY_UNINCORPORATED:
        if not t.contains("county", geoid, point):
            return False
        return not any(t.contains("place", p, point) for p in t.places_in_county.get(geoid, []))
    if level == COUNTY_EXCEPT:
        if not t.contains("county", geoid, point):
            return False
        return not any(t.contains("place", p, point) for p in entry.get("excluded_places") or [])
    raise ValueError(f"{entry.get('key')}: unknown level {level!r}")


def effective_rates(frame: pd.DataFrame, as_of) -> pd.Series:
    """Effective minimum wage per row from its latitude/longitude; NaN where undecidable."""
    lat = pd.to_numeric(frame["latitude"], errors="coerce") if "latitude" in frame.columns else None
    lon = pd.to_numeric(frame["longitude"], errors="coerce") if "longitude" in frame.columns else None
    if lat is None or lon is None:
        return pd.Series(math.nan, index=frame.index, dtype=float)
    return pd.Series([resolve(a, b, as_of).rate for a, b in zip(lat, lon)], index=frame.index, dtype=float)
