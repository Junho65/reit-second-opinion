"""Shared features of the pooled cross-country price dataset, plus a legacy design matrix.

The builder's model (builders_model) reads this module's helpers -- size bases,
transaction_year, YEAR_SCALE, INTERACT_MIN_ROWS and the like. build_design and
PooledPriceSpec are the design matrix of the pooled log-linear OLS model that the builder's
model replaced on 2026-09-06, and everything from here down to "The model" describes that
legacy model, not the builder's model.

Design matrix for the pooled cross-country OLS price model (legacy).

ONE builder, called by both the trainer (`scripts/modeling/train_price_model.py
--model linear`, target ``price``) and the pricing engine at inference
(`REITPricingEngine._build_pooled_price_design`). That is the whole point of this
module: the pooled model's columns are mostly *derived* (country one-hots, size
coalesced across five different area bases, per-country interaction blocks), and
`_predict_price_usd` fills any feature the caller failed to supply with 0.0
without raising. Duplicating the derivation in the engine would therefore not
produce an error when the two drifted -- it would silently price every asset at
the reference country's intercept. So the derivation lives here once.

The model
---------
Target is ``log(price)`` in **nominal local currency** -- deliberately NOT
converted to USD. A currency rescale is a multiplicative factor on price, hence
an additive constant in log space, so the country dummy's own intercept absorbs
it (measured 2026-09-06: country dummies alone take R^2 from 0.009 to 0.940 on a
mixed-currency pool). Converting first and then also carrying country dummies
just adds the conversion's own error -- a fixed FX rate applied to transactions
spanning 2009-2026 is wrong by the FX drift over that window, and CV MAPE was
443% converted vs 113% unconverted on the same rows. There is deliberately no FX
constant anywhere in this file.

    log(price) = country dummies                    (currency + market level)
               + shared block                       (thin countries borrow this)
               + country x shared block             for countries with n >= INTERACT_MIN_ROWS
               + year, country x year                (time drift, extrapolable)
               + units-basis x type
               + Korea x log(개별공시지가)

Why the interaction set is gated on n rather than applied to every country:
country x (everything) is algebraically a separate regression per country, so it
throws away the pooling that lets a thin market borrow hedonic slopes from a
thick one. Measured 2026-09-06 by sweeping the threshold: interacting only Korea
(n=308) / US (n=183) / Japan (n=43) gives CV MdAPE 33.9% and MAPE 58%, while
letting Belgium (n=8) in takes MAPE to 763% and the full set to ~700%. The
boundary between 8 and 11 rows is sharp. 40-80 rows as the pooled-vs-own
crossover matches the independent 2026-07-30 measurement.

Why ``year`` is a plain number and not year dummies or a spline: after
controlling for everything else, the year profile of the residuals is close to
flat from 2019 on and no functional form explains even 30% of it (linear R^2
0.211, piecewise-linear 0.294). Dummies and a 2020/2022-knot spline both scored
better on the full sample only by fitting 2016 (n=10) and 2018 (n=14); restricted
to 2017+ where the pool is dense, plain linear year wins outright (32.0% vs 32.1%
spline vs 32.6% dummies). A number also extrapolates, which a dummy cannot -- a
valuation reference date past the last trained year would zero every year dummy
and silently price at the base year.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Area columns in coalesce priority. These are DIFFERENT measurement bases
# (NRA < GLA < GBA ~ GFA), and which one a row carries is decided almost entirely
# by its country: Korea is 315/318 gross_floor_area, the US is 70 net_rentable_area
# + 60 gross_building_area and only 11 GFA. Collapsing them into one column without
# saying which was used mixes bases; the `basis` one-hots below carry the level
# difference and the country interaction carries the rest.
AREA_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("gross_floor_area", "GFA"),
    ("gross_building_area", "GBA"),
    ("gross_leasable_area", "GLA"),
    ("net_rentable_area", "NRA"),
    ("net_leasable_area", "NLA"),
)

# Types whose market convention is a per-unit price (hotel key, apartment door),
# and which are exactly the types that carry `units` but no area at all. For these
# the unit count IS the size the builder's model prices against.
UNIT_SIZE_TYPES: Tuple[str, ...] = ("Residential", "Lodging", "Senior Housing")

SIZE_BASIS_UNITS = "UNITS"
SIZE_BASIS_NONE = "NONE"

# Basis labels that should collapse into one. Deliberately EMPTY.
#
# NLA was briefly folded into NRA on the reasoning that both are "net" measures
# under two regional standards. That was wrong, and reverted the same day. Net
# Rentable Area (BOMA, US) adds a grossed-up share of the common areas; Net
# Lettable Area (PCA, Australia/Asia-Pacific) excludes them. They differ by the
# load factor, which is exactly the 10-20% the basis dummy exists to absorb.
#
# The pool's own rows carrying two bases at once show it directly -- NRA sits ON
# the gross figure while NLA sits well below it:
#     GBA + NRA   Arizona Republic  25,384 / 25,384 = 1.000
#     GBA + NRA   8187 California      190 /    190 = 1.000
#     GBA + NLA   DPL Gunma         22,514 / 23,755 = 0.948
#     GLA + NLA   Stockland         46,259 / 51,316 = 0.901
#     GBA + NLA   Virgin Australia  12,427 / 16,177 = 0.768
#     GBA + NLA   (Singapore)        6,968 / 20,307 = 0.343
#
# Merging cost nothing on score either way (CV MdAPE 32.04% separate vs 32.14%
# merged, sd 1.15), so there was never anything to buy with the accuracy that a
# wrong equivalence would cost. Keep the map empty unless two labels are the same
# measurement, not merely the same adjective.
BASIS_ALIASES: Dict[str, str] = {}

# land_area is deliberately NOT a size fallback. Measured 2026-09-06: rows priced
# off land area score CV MdAPE 88.7% against 33-42% for every other basis, so they
# are dropped rather than kept with a bad size. (Land value enters for Korea via
# 개별공시지가 instead, which is a price per sqm rather than a size.)
TYPE_DUMMY_PREFIX = "type_"

# A country needs at least this many training rows before it gets its own slopes.
INTERACT_MIN_ROWS = 30

# Subtypes that get their own intercept AND their own size slope, on top of their
# parent type's. This is NOT a general subtype one-hot: plain subtype dummies were
# measured 2026-09-06 and every threshold made the model worse (n>=30: 31.57%,
# n>=5: 32.10%, against 31.26% with none), because a subtype that prices like its
# parent adds a parameter and no signal.
#
# Automotive earns one because a petrol station's value is not in its floor area
# at all -- the building is a canopy and a kiosk, and the money is in the land
# (frontage, traffic, 공시지가). Forcing it onto the shared Retail size elasticity
# is a specification error, and fixing it is worth more than anything else tried
# on this model: CV MdAPE 31.26% -> 28.96%, MAPE 56% -> 54%, >200% tail 21.8 ->
# 19.3, for two parameters. Its own size slope is +0.650 (se 0.083), clearly
# distinct.
#
# Logistics (n=69) was the next candidate and is deliberately NOT here: adding it
# moves MdAPE by 0.12pp (inside a 0.75 seed sd) while making the tail worse, and
# its standalone slope is +0.349 with se 0.521 -- indistinguishable from the
# shared one, so there is no different relationship to model.
#
# The Lodging grades (Full Service 22 / Limited Service 14 / Select Service 7) fail
# for a DIFFERENT reason and are also excluded: they are confounded with country.
# The US pool is Full Service 11 / Limited 2 while Korea's is the mirror image,
# Limited 10 / Full 4, so a "Full Service" dummy reads as "US or Japanese hotel"
# and fights the country dummies and x_<country>__t_Lodging for the same variance.
# Adding them makes the thing they were meant to fix worse: Lodging MdAPE 42.2% ->
# 50.5%, overall 33.22% -> 33.60%. The general rule this leaves: a subtype earns a
# block when it prices by a DIFFERENT MECHANISM than its parent (Automotive is land,
# not floor area), not when it is merely a better or worse grade of the same thing.
SUBTYPE_OWN_SLOPE: Tuple[str, ...] = ("Automotive",)

# ...and only when the training data actually has enough of them to estimate on.
SUBTYPE_MIN_ROWS = 30

# Year is centered and divided by 10 so its coefficient is "per decade" and the
# column sits on the same scale as the one-hots. Centering matters more than it
# looks: the same country x log(CPI) interaction scored MAPE 1913% uncentered and
# 58% centered -- identical fit, pure conditioning.
YEAR_SCALE = 10.0

IS_CBD_DEFAULT = 0.0
# city_tier is ordinal 1..4; 0 is out of range, so a missing value takes the
# neutral middle, matching the pricing engine's own inference default.
CITY_TIER_DEFAULT = 2.0


@dataclass
class PooledPriceSpec:
    """Everything needed to rebuild the training design matrix at inference.

    Persisted inside the model bundle. `columns` is authoritative: `build_design`
    reindexes onto it, so a column that was constant during training (and hence
    dropped) can never reappear at inference and shift every coefficient.
    """

    countries: List[str] = field(default_factory=list)
    interact_countries: List[str] = field(default_factory=list)
    reference_country: Optional[str] = None
    types: List[str] = field(default_factory=list)
    bases: List[str] = field(default_factory=list)
    year_center: float = 2015.0
    columns: List[str] = field(default_factory=list)
    land_price_country: str = "Republic of Korea"
    # Mean of log(개별공시지가) over the training rows that have one. The land-price
    # term is entered as a deviation from this, so a row WITHOUT a 공시지가
    # contributes 0 = "at the average" instead of 0 = "land is worth 1원/㎡".
    # Getting this wrong is not a small bias: log(공시지가) sits around 14.3, so a
    # raw zero removes 14.3 * beta from the prediction -- measured at 126x too
    # low on a REIT asset whose comp twin had the value populated.
    land_price_log_center: float = 0.0
    # Whether the "this parcel has a 개별공시지가 on file" flag is part of the
    # design. It is emitted ONLY when the training rows of the land-price country
    # are split between having and not having a value. When they all have one the
    # flag is identical to that country's own indicator, and because that country
    # is also the reference (so its dummy is omitted), OLS hands the flag the
    # entire country intercept -- after which any asset missing a 공시지가 loses
    # that intercept and prices 11x low. Measured, not hypothetical.
    land_price_flag_used: bool = False
    # Subtypes granted their own intercept and size slope (see SUBTYPE_OWN_SLOPE).
    slope_subtypes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "countries": list(self.countries),
            "interact_countries": list(self.interact_countries),
            "reference_country": self.reference_country,
            "types": list(self.types),
            "bases": list(self.bases),
            "year_center": float(self.year_center),
            "columns": list(self.columns),
            "land_price_country": self.land_price_country,
            "land_price_log_center": float(self.land_price_log_center),
            "land_price_flag_used": bool(self.land_price_flag_used),
            "slope_subtypes": list(self.slope_subtypes),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PooledPriceSpec":
        return cls(
            countries=list(payload.get("countries") or []),
            interact_countries=list(payload.get("interact_countries") or []),
            reference_country=payload.get("reference_country"),
            types=list(payload.get("types") or []),
            bases=list(payload.get("bases") or []),
            year_center=float(payload.get("year_center", 2015.0)),
            columns=list(payload.get("columns") or []),
            land_price_country=payload.get("land_price_country") or "Republic of Korea",
            land_price_log_center=float(payload.get("land_price_log_center", 0.0)),
            land_price_flag_used=bool(payload.get("land_price_flag_used", False)),
            slope_subtypes=list(payload.get("slope_subtypes") or []),
        )


def _num(frame: pd.DataFrame, col: str) -> pd.Series:
    if col not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[col], errors="coerce")


def effective_size(frame: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Coalesce a usable size and say which basis it came from.

    Returns (size, basis). Basis is one of the AREA_COLUMNS tags, ``UNITS`` when
    the row is a per-unit type carrying no area, or ``NONE`` when there is nothing
    usable (such a row cannot be priced and is dropped upstream).
    """
    size = pd.Series(np.nan, index=frame.index, dtype="float64")
    basis = pd.Series(SIZE_BASIS_NONE, index=frame.index, dtype="object")
    for column, tag in AREA_COLUMNS:
        values = _num(frame, column)
        fill = size.isna() & values.notna() & (values > 0)
        size = size.where(~fill, values)
        basis = basis.where(~fill, BASIS_ALIASES.get(tag, tag))

    # `units` (a count of keys/doors) stands in as the size for the per-unit asset
    # classes when no area is recorded. It is NOT square metres and the basis label
    # says so, which is what lets each consumer treat it correctly:
    #
    #   builder's model  -- dimensionally fine. m is a price PER UNIT there, so
    #                       (KRW/sqm)*sqm + (KRW/key)*keys both come out in KRW.
    #                       Needs a per-country UNITS intercept in the m exponent;
    #                       see builders_model.build_matrices.
    #   log-linear arm   -- NOT fine. One `log_size` column with one slope has to
    #                       serve both metres and counts, and the b_UNITS dummy can
    #                       only shift the intercept, not the unit of account.
    #
    # The AREA columns themselves remain square metres without exception; this is a
    # separate size dimension, flagged as such, not a unit mixed into them.
    type_series = frame["type"].astype("string") if "type" in frame.columns else pd.Series(
        pd.NA, index=frame.index, dtype="string"
    )
    units = _num(frame, "units")
    unit_fill = (
        size.isna()
        & type_series.isin(UNIT_SIZE_TYPES).fillna(False)
        & units.notna()
        & (units > 0)
    )
    size = size.where(~unit_fill, units)
    basis = basis.where(~unit_fill, SIZE_BASIS_UNITS)
    return size, basis


def transaction_year(frame: pd.DataFrame) -> pd.Series:
    """Transaction year from contract_date, falling back to closing_date, then date.

    format="mixed" is required, not cosmetic: closing_date is a free-text column
    (some rows "YYYY-MM-DD HH:MM:SS" from an old str(datetime) write, others plain
    "YYYY-MM-DD"). Without it, pandas infers a single format from an early value and
    silently coerces every row that doesn't match to NaT instead of raising -- found
    2026-09-10 when 6 of 20 newly-inserted rows (plus 1 pre-existing row) vanished
    from the usable pool despite having a perfectly valid closing_date, because an
    earlier "...00:00:00"-suffixed row in the same column had set the inferred format.
    """
    out = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    for column in ("contract_date", "closing_date", "date"):
        if column not in frame.columns:
            continue
        parsed = pd.to_datetime(frame[column], errors="coerce", format="mixed")
        out = out.fillna(parsed)
    return out.dt.year.astype("float64")


def _shared_block(frame: pd.DataFrame, spec: PooledPriceSpec) -> pd.DataFrame:
    """log_size + type one-hots + size-basis one-hots + is_cbd + city_tier.

    This is the block thin countries share and thick countries also get their own
    copy of. Type and basis use the spec's own category lists (not whatever this
    frame happens to contain) so a single-row inference frame produces the same
    columns as training.
    """
    size, basis = effective_size(frame)
    block = pd.DataFrame(index=frame.index)
    block["log_size"] = np.log(size.where(size > 0))

    for type_name in spec.types:
        column = f"{TYPE_DUMMY_PREFIX}{type_name}"
        if column in frame.columns:
            block[f"t_{type_name}"] = _num(frame, column).fillna(0.0)
        else:
            source = frame["type"].astype("string") if "type" in frame.columns else None
            block[f"t_{type_name}"] = (
                (source == type_name).astype(float) if source is not None else 0.0
            )
    for basis_name in spec.bases:
        block[f"b_{basis_name}"] = (basis == basis_name).astype(float)

    block["is_cbd"] = _num(frame, "is_cbd").fillna(IS_CBD_DEFAULT)
    block["city_tier"] = _num(frame, "city_tier").fillna(CITY_TIER_DEFAULT)
    return block


def build_design(frame: pd.DataFrame, spec: PooledPriceSpec) -> pd.DataFrame:
    """Build the pooled design matrix for `frame` under `spec`.

    When ``spec.columns`` is populated the result is reindexed onto it exactly:
    missing columns become 0.0 and extra ones are dropped, so training and
    inference cannot disagree about column order or membership.
    """
    country = (
        frame["country"].astype("string").str.strip()
        if "country" in frame.columns
        else pd.Series(pd.NA, index=frame.index, dtype="string")
    )
    shared = _shared_block(frame, spec)
    design = shared.copy()

    # Country intercepts. The reference country is omitted because the design
    # carries an intercept; every other country in the spec gets a column.
    for name in spec.countries:
        if name == spec.reference_country:
            continue
        design[f"c_{name}"] = (country == name).astype(float)

    # Per-country slope deviations for the thick markets. Parameterised as
    # shared + deviation rather than country-block-only: algebraically identical,
    # far better conditioned (the block-only form scored MAPE 1.7e16% where this
    # one scores 58% on the same rows).
    for name in spec.interact_countries:
        flag = (country == name).astype(float)
        for column in shared.columns:
            design[f"x_{name}__{column}"] = shared[column] * flag

    year = transaction_year(frame)
    centered = (year - spec.year_center) / YEAR_SCALE
    design["year_c"] = centered
    for name in spec.interact_countries:
        design[f"yx_{name}"] = centered * (country == name).astype(float)

    # units-basis x type: a hotel key and an apartment door are both "units" but
    # not the same unit of account, so the per-unit rows get their own level and
    # slope by type.
    _, basis = effective_size(frame)
    is_units = (basis == SIZE_BASIS_UNITS).astype(float)
    for type_name in UNIT_SIZE_TYPES:
        if type_name not in spec.types:
            continue
        flag = is_units * shared.get(f"t_{type_name}", pd.Series(0.0, index=frame.index))
        design[f"u_{type_name}"] = flag
        design[f"us_{type_name}"] = flag * shared["log_size"].fillna(0.0)

    # Subtype blocks. A petrol station's price does not scale with floor area the
    # way the rest of Retail does, so it needs its own intercept AND slope rather
    # than a shared one -- see SUBTYPE_OWN_SLOPE.
    subtype = (
        frame["subtype"].astype("string").str.strip()
        if "subtype" in frame.columns
        else pd.Series(pd.NA, index=frame.index, dtype="string")
    )
    for name in spec.slope_subtypes:
        flag = (subtype == name).astype(float)
        design[f"st_{name}"] = flag
        design[f"sts_{name}"] = flag * shared["log_size"].fillna(0.0)

    # 개별공시지가 (원/㎡), Korea only -- VWorld/토지이음 are Korean cadastral
    # services, so this is structurally 0 elsewhere and cannot contaminate other
    # countries' fits.
    land_price = _num(frame, "public_land_price")
    in_land_country = (country == spec.land_price_country).astype(float)
    has_land_price = (land_price.notna() & (land_price > 0)).astype(float)
    # Entered CENTERED, so "no 공시지가 on file" contributes nothing rather than
    # asserting a land price of 1원/㎡. The companion flag then carries the level
    # difference between known and unknown parcels, which is the only part a
    # missing row should shift.
    log_land_price = np.log(land_price.where(land_price > 0)) - spec.land_price_log_center
    design[f"lp_{spec.land_price_country}"] = (
        log_land_price.fillna(0.0) * in_land_country * has_land_price
    )
    if spec.land_price_flag_used:
        design[f"lpflag_{spec.land_price_country}"] = has_land_price * in_land_country

    design = design.astype("float64")
    if spec.columns:
        design = design.reindex(columns=spec.columns, fill_value=0.0)
        design = design.fillna(0.0)
    return design


def fit_spec(
    frame: pd.DataFrame,
    interact_min_rows: int = INTERACT_MIN_ROWS,
    land_price_country: str = "Republic of Korea",
) -> PooledPriceSpec:
    """Derive the spec from a training frame, then freeze its column list."""
    country = frame["country"].astype("string").str.strip()
    counts = country.value_counts()
    countries = [str(c) for c in counts.index if pd.notna(c)]
    if not countries:
        raise ValueError("No country values in the training frame; the pooled model needs them.")
    # Reference = the largest market, so the intercept is estimated off the most
    # data and every other country's dummy is a deviation from a well-pinned base.
    reference = countries[0]
    interact = [c for c in countries if counts[c] >= interact_min_rows]

    types = sorted(
        {
            str(column)[len(TYPE_DUMMY_PREFIX):]
            for column in frame.columns
            if str(column).startswith(TYPE_DUMMY_PREFIX) and str(column).count("_") == 1
        }
    )
    if not types and "type" in frame.columns:
        types = sorted({str(t) for t in frame["type"].dropna().unique()})
    # Drop the first type for the same reason as the reference country.
    types = types[1:] if len(types) > 1 else types

    _, basis = effective_size(frame)
    bases = sorted({b for b in basis.unique() if b not in (SIZE_BASIS_NONE,)})
    bases = bases[1:] if len(bases) > 1 else bases

    year = transaction_year(frame)
    year_center = float(np.nanmedian(year)) if year.notna().any() else 2015.0

    subtype_counts = (
        frame["subtype"].astype("string").str.strip().value_counts()
        if "subtype" in frame.columns else pd.Series(dtype=int)
    )
    slope_subtypes = [
        name for name in SUBTYPE_OWN_SLOPE
        if int(subtype_counts.get(name, 0)) >= SUBTYPE_MIN_ROWS
    ]

    land_price = _num(frame, "public_land_price")
    in_country = frame["country"].astype("string").str.strip() == land_price_country
    known = land_price.notna() & (land_price > 0) & in_country
    land_center = float(np.log(land_price[known]).mean()) if known.any() else 0.0
    # Only informative when the country's own rows disagree about having a value.
    missing_in_country = bool((in_country & ~(land_price.notna() & (land_price > 0))).any())
    land_flag_used = bool(known.any() and missing_in_country)

    spec = PooledPriceSpec(
        countries=countries,
        interact_countries=interact,
        reference_country=reference,
        types=types,
        bases=bases,
        year_center=year_center,
        columns=[],
        land_price_country=land_price_country,
        land_price_log_center=land_center,
        land_price_flag_used=land_flag_used,
        slope_subtypes=slope_subtypes,
    )
    design = build_design(frame, spec)
    # Freeze the columns that actually carry information. A constant column is
    # not identified and would otherwise reappear at inference with a different
    # value -- e.g. the 공시지가 "has a value" flag, which is now 1 for every
    # Korean row and therefore collinear with the Korea dummy.
    keep = [c for c in design.columns if design[c].notna().any() and design[c].std(skipna=True) > 0]
    spec.columns = keep
    return spec


def usable_mask(frame: pd.DataFrame) -> pd.Series:
    """Rows the pooled model can be trained on: positive price, a country, a
    transaction year, and a size on a basis other than land area."""
    size, basis = effective_size(frame)
    price = _num(frame, "price")
    country = frame["country"].astype("string").str.strip() if "country" in frame.columns else None
    ok = (price > 0) & size.notna() & (size > 0) & (basis != SIZE_BASIS_NONE)
    # A land-only purchase has no building to size: the price paid for the ground,
    # whether because the building is coming down or because the tenant owns it. Those
    # rows are kept -- the builder's model prices them as k * land -- so the size
    # requirement is waived for them, and only for them (see
    # ComparableTransaction.land_only_basis). A row with an unrecorded size is still
    # dropped: zero and unknown are different claims. (This mask does not know which
    # countries carry a land term; builders_model.builders_eligible then drops a
    # land-only row in a country without one, where it would be fitted as a price of 1.)
    if "land_only_basis" in frame.columns:
        land_only = frame["land_only_basis"].astype("string").str.strip()
        ok |= (price > 0) & land_only.notna() & (land_only != "")
    # A land area is required too: without it the builder's model has no k*land term
    # to fit and the row can only be priced on its building, which measured worse
    # than not having the row at all. Rows are dropped rather than carried with a
    # zeroed land term -- they come back automatically once land_area is recorded.
    #
    # A 구분소유 row (is_strata=1 with an owned floor area) prices on the land it owns
    # (builders_model.areas()), so that is the land that must be recorded. The whole
    # site's land_area can be blank: 하이트진로 서초사옥's 대지 is shared with 더샵서초.
    land = _num(frame, "land_area")
    owned = _num(frame, "owned_gross_floor_area")
    strata = (_num(frame, "is_strata") == 1) & owned.notna() & (owned > 0)
    ok &= land.where(~strata, _num(frame, "owned_land_area")) > 0
    ok &= transaction_year(frame).notna()
    if country is not None:
        ok &= country.notna() & (country != "")
    return ok.fillna(False)
