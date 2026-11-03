"""Builder's model: the land + structure price model, fitted one country at a time.

    price = k(x) * land_area + m(z) * building_area
    k(x) = max(0, x'theta)  -- market land value per sqm; LINEAR, see build_matrices
    m(z) = exp(z'phi)       -- building value per sqm (per unit for UNITS-basis rows)

Fitted by minimising ``mean((log(pred) - log(price))**2)`` -- relative error, not
absolute. That choice is the whole ballgame and is not a preference: least squares
on KRW levels lets the largest assets dominate a fit that is scored on relative
error, and the same functional form then LOSES to a flat multiple (24.9% vs 16.1%
MdAPE, measured 2026-09-05 on gas stations). Note this is therefore NOT ordinary
least squares -- the model is nonlinear in the parameters. The exponents stay
linear, so every coefficient is still readable.

Name
----
This is the "builder's model" of the property-price-index literature: value is land area
times a land price plus floor area times a structure price (Diewert, de Haan & Hendriks 2011,
Dutch houses; Diewert & Shimizu, Tokyo office sales and office-REIT appraisals); in Korean,
토지·건물 분해 모형. It is estimated by nonlinear least squares on log price, as above. Until 2026-10-12 it was called the additive
price model (`additive_price_model`, `AdditivePriceSpec`), the "pooled OLS" model and
`--model linear`; older notes, and the bundles saved before then, still use those names.

Why land + building rather than the log-linear hedonic it replaces
------------------------------------------------------------------
A log-linear model is multiplicative: ``price = C * size^beta``. It cannot
represent "value = land + building" when the mix between the two varies, and in
this pool it varies enormously -- implied FAR runs from 0.5 (Retail) to 7.7
(Office) at the median. Measured 2026-09-06 on the 468 rows carrying both areas,
5-fold x 4 seeds:

    builder's     MdAPE 27.4%   MAPE 52%   >200%: 60/1872
    log-linear    MdAPE 31.4%   MAPE 52%   >200%: 67/1872

with roughly HALF the parameters. By type the land + building form wins Retail
(20.5% vs 33.4%), Lodging (34.9% vs 44.4%) and Office (24.1% vs 27.3%), ties
Residential, and loses Industrial (38.6% vs 32.8%).

The k coefficient validates externally
--------------------------------------
Fitted on the whole pool, Korean petrol stations come out at k = 3,476,126 KRW/sqm
against a median 개별공시지가 of 2,622,347 -- a ratio of **1.33**, which is the same
공시지가 -> market conversion (1.27-1.33x) that the purpose-built gas land model
(`scripts/modeling/train_gas_land_model.py`) found independently, on a different
sample under a different fit. Two unrelated fits landing on the same structural
parameter is the strongest evidence that k means what it claims to mean.

Known limit: outside Korea the LEVEL of k is not identified
------------------------------------------------------------
Fitted land share of value, 2026-09-07: Korea 0.59, Japan 0.22, France 0.21,
**United States 0.09**. Korea holds because 개별공시지가 pins k per parcel from
outside the transaction; no other country in the pool has such a series wired up,
and without one the optimiser walks k down toward its floor and prices almost
everything off the building. A US CBD office at FAR 10 currently comes out with land
at 1% of value, which is not a defensible unit land price.

This is not a feature-engineering problem. Under residual land value, land value =
FAR x (building value per sqm - construction cost), which is itself a building-area
term, so ONE transaction price cannot split land from building -- see the
DENSITY_COLUMNS note on why linear FAR is exactly collinear. log(FAR) in k fixes the
SHAPE (US k now spans 11x across density bands instead of 2.5x, and its fold-to-fold
stability improved from CV 0.36 to 0.20) but cannot fix the LEVEL. Only an exogenous
land price can, the way Korea's does.

Open, and the highest-value next step: a US anchor. Per-parcel county assessor land
assessments are the right shape but scatter badly (the top 20 US cities cover only
45% of our US comps); a metro-level land price index would pin the level without the
within-metro resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace as dataclass_replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from app.model import pooled_price_features as ppf
# Imported, never redefined -- docs/DISTANCE_PROXY_CLASSIFICATION.md requires the
# training and inference sides to band on identical edges.
from app.model.proximity import (
    EXPRESSWAY_PROXIMITY_TIER_EDGES_KM,
    RAIL_PROXIMITY_TIER_EDGES_KM,
    SUPPLY_DEMAND_TIER_NEUTRAL,
)

# Multiple starting land shares, because the loss is not convex and a single start
# collapses k to ~0 for every country -- which is what the first prototype did,
# producing a "land does not matter" reading that was an optimiser artifact, not a
# result. Each start seeds the country intercepts from that country's own median
# price per sqm, split between land and building by this share.
#
# THREE IS NOT ENOUGH, and the measurement says why. Mapped 2026-09-11: every share from
# 0.05 to 0.95 in steps of 0.05, fitted on its own, across six row orders of one frame.
# Whether a start reaches the good basin has NO relationship to its value. Of the 114
# cells, 9 land within 3% of the global best and not one share manages it in every order;
# adjacent starts differ wildly (as-written order: 0.15 gives +5.5%, 0.20 gives +2.5%,
# 0.25 gives +37.0%). The landscape is not smooth in the starting point.
#
# So the grid is a lottery and only the NUMBER of tickets matters, not where they sit.
# One start reaches within 10% of the best about 20% of the time (23 of 114), so N starts
# succeed with probability 1 - 0.8^N: 49% at N=3, 87% at N=9, 98.6% at N=19. That matches
# what a denser grid actually buys -- with 19 the worst row order came out 2.5% above the
# best instead of 26.1%, the live US row count stopped moving (52 in every order) and the
# US MdAPE spread fell from 8.4 points to 1.5.
#
# Widened to 19 on 2026-09-11, on the user's decision, at 7.8x the fit time (a retrain
# goes from about two minutes to about fifteen). The grid is uniform only because that is
# the readable way to write nineteen numbers -- since placement does not matter, any
# nineteen would serve. If the count is ever revisited, pick it from the confidence
# wanted: 1 - 0.8^N, so 21 for 99% at the 10% bar and 56 for 99% at the 3% bar.
INIT_LAND_SHARES: Tuple[float, ...] = (
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
)

MAX_EXPONENT = 40.0  # clip before exp() so a wild step cannot overflow to inf

# Partial pooling on the year slopes: the fit is penalised by
# TIME_SHRINKAGE * sum((gamma_c - gamma_bar)^2), gamma_bar being the row-weighted mean.
#
# OFF (0.0). It exists only for the "every country gets its own slope" variant, which
# was built, measured and reverted on 2026-09-07; the shipped design instead uses a
# pooled base slope plus a per-country slope for countries clearing
# ppf.INTERACT_MIN_ROWS. Turning this on without also switching make_spec back to
# all-country slopes would penalise the pooled base term, which is not a country.
#
# Fitting all eleven slopes FREELY is what this exists to stop. The UK's three rows are
# all dated 2025, so its slope is mathematically unidentified, and the optimiser parked
# it at gamma = -36.55, i.e. -97.4%/yr; France (13 rows) came out at +46.7%/yr,
# Singapore (8) +26.8%, Netherlands (3) +25.5%. CV MAPE at lambda = 0 is 300%.
#
# The value is NOT chosen by CV alone -- swept over 0 to 0.05, CV MdAPE stays flat at
# 30.7-31.5%, which is inside the noise. It is chosen on whether the slopes are
# believable market drifts while still telling the countries apart, which is the part
# that is not noise:
#
#   lambda   Korea    US    Japan   France     UK      CV MAPE   holdout
#   0.000    +5.9%  +5.8%  -12.2%  +46.7%  -97.4%       300%      27.1%
#   0.002    +7.0%  +5.9%   +0.6%  +18.2%   +6.1%        60%      28.8%
#   0.010    +6.7%  +6.4%   +4.8%   +9.8%   +5.9%        65%      26.7%
#   0.050    +6.8%  +6.6%   +6.4%   +7.5%   +6.7%        67%      28.0%
#
# At 0.002 France is still +18.2%/yr; at 0.05 Japan collapses onto Korea and the whole
# point of per-country slopes is gone. 0.01 keeps France defensible and Japan distinct.
TIME_SHRINKAGE = 0.0

# Countries whose published land-price series is used to anchor k: Korea's
# 개별공시지가 and Japan's 地価公示.
#
# Japan was tried and REJECTED earlier on 2026-09-07 -- with 30 anchored rows its land
# share stayed at 0.00 -- and the diagnosis then was the asset mix. That diagnosis was
# wrong. The blocker was the free intercept sitting in k alongside the anchor: with
# both present the optimiser can satisfy the fit from the intercept and leave the
# anchor coefficient anywhere, which is also what made Korea's `a` unreadable (see the
# note in build_matrices). Drop the intercept for anchored countries and Japan
# identifies immediately -- k goes from ONE nationwide constant to 38 distinct values,
# Japan's own MdAPE 28.1% -> 26.3%, pooled MdAPE 25.7% -> 24.8%, MAPE 49% -> 47%.
#
# Korea's multiple also lands where the independent gas land model puts it once Japan
# is in: a = 1.291 against that model's 1.27-1.33. Japan's own a = 0.839 is lower,
# which fits how the two series are built -- 地価公示 samples standard sites and a comp
# inherits its NEAREST one, so the number is noisier and less parcel-specific than
# 개별공시지가.
LAND_PRICE_ANCHOR_COUNTRIES: Tuple[str, ...] = ("Republic of Korea", "Japan")

# Whether a fit anchors those countries' land term to their published land price at all. OFF by default since
# 2026-10-13 (user's decision): with the published price in k, k is that price times a multiple, every location
# effect on land value sits inside the price, and none of them can be read off the model. Off, Korea and Japan
# build k the way the US does -- an intercept plus the location terms (expressway, rail x population, lot size,
# CBD, population). Measured that day on the Korean model, in-sample: MdAPE 15.5% -> 24.3%, MSLE 0.074 -> 0.199,
# the price of reading location off the land term. The anchored form stays one switch away --
# make_spec(..., land_price_anchor=True), which train_price_model exposes as --land-price-anchor -- and a bundle
# records which countries it anchored (land_price_countries), so prediction follows the form it was trained in.
LAND_PRICE_ANCHOR = False

# 용도지역 in an UNANCHORED land term (user's decisions 2026-10-13, Korea only). What may be built on a parcel
# is a legal fact about it and moves its price; with 공시지가 off it was the largest thing the location terms
# missed (decomposing log 공시지가: adjusted R^2 0.749 -> 0.833 adding zoning to the five location terms;
# location alone priced 일반상업 land at x0.48 and 준주거 at x1.89 of the 공시지가 basis).
#
# It enters by the zone's CLASS (ZONE_CLASS), not its own name: one level per class against ZONE_REFERENCE,
# k_<country>__zone_<class>, and per class its own slope on each ZONE_SLOPE_TERMS location term,
# k_<country>__zone_<class>__x_<term>, all in currency per sqm. Measured that day, Korea, 367 rows,
# in-sample, seed 42:
#
#                                                      k columns   MSLE     MdAPE
#   no zone                                                 6     0.2006   23.8%
#   one level per zone (the first form, 23adca7af)         19     0.1778   23.2%
#   one level per class, no slopes                         10     0.1877   25.0%
#   class levels + class slopes on four terms incl. IC     26     0.1738   22.4%
#   class levels + class slopes, IC slope shared (this)    22     0.1741   22.3%
#
# Within a class the zones differ mostly by WHERE they sit: give each class its own location slopes and the
# per-zone levels stop paying for themselves. The per-zone form also fitted its two one-row zones exactly
# (개발제한구역 and 생산관리지역, each a REIT's own gas station), handing those assets their own sale price
# back. The expressway term keeps ONE slope for every class: a class slope on it turned 공업's net IC
# effect negative -- industrial land cheaper near an IC -- for no gain in fit.
#
# Not for an anchored country: the published price already carries its zone. A row of a ZONE_IN_K country
# with no zone, or a zone whose class the training rows never had (농림지역, so far), gets no land price
# (NaN) rather than the reference level.
ZONE_IN_K_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)
ZONE_COLUMN = "land_use_zone"
# 국토계획법 제36조's classes: 도시지역's 주거·상업·공업·녹지, then 관리·농림·자연환경보전. 개발제한구역 is a
# 용도구역 (제38조), not a 용도지역, but 토지특성 data puts it in the zone slot; it joins 녹지 here.
ZONE_CLASS: Dict[str, str] = {
    "제1종전용주거지역": "주거", "제2종전용주거지역": "주거",
    "제1종일반주거지역": "주거", "제2종일반주거지역": "주거", "제3종일반주거지역": "주거", "준주거지역": "주거",
    "중심상업지역": "상업", "일반상업지역": "상업", "근린상업지역": "상업", "유통상업지역": "상업",
    "전용공업지역": "공업", "일반공업지역": "공업", "준공업지역": "공업",
    "보전녹지지역": "녹지", "생산녹지지역": "녹지", "자연녹지지역": "녹지", "개발제한구역": "녹지",
    "보전관리지역": "관리", "생산관리지역": "관리", "계획관리지역": "관리",
    "농림지역": "농림", "자연환경보전지역": "자연환경보전",
}
ZONE_REFERENCE: Dict[str, str] = {"Republic of Korea": "주거"}
ZONE_SLOPE_TERMS: Tuple[str, ...] = ("rail_prox_x_pop", "log_lot_area", "log_pop", "rail_access")

# ...and only when there are enough anchored rows to estimate the coefficient.
LAND_PRICE_MIN_ROWS = 20

# How the two banded distance proxies enter k.
#
#   "onehot"  -- one dummy per band, farthest band omitted as the reference. Costs
#                len(edges) params per proxy but lets the tier-0-to-1 step differ
#                from the tier-3-to-4 step, which matters because k is LINEAR in its
#                parameters here (an ordinal forces those steps equal) and the
#                역세권 premium is threshold-shaped, not linear in band number.
#   "ordinal" -- one column carrying the tier index, the encoding the cap-rate model
#                uses. Cheapest (2 params) and monotone by construction.
#   "rawlog"  -- log1p(km), the pre-2026-09-07 state. Kept only so the comparison can
#                be re-run; docs/DISTANCE_PROXY_CLASSIFICATION.md rules it out for
#                production because the 2,644 km tail dominates the column.
#   "none"    -- omit both distance proxies from k entirely. The null arm: if the
#                other three cannot beat it, the proxies are not earning their
#                parameters and the encoding question is moot.
#
# Rerun scripts/modeling/compare_location_encoding.py after the proxy data changes.
#
# "none" is the user's call (2026-09-07), and the measurements back it: the four arms
# scored 33.5 / 34.6 / 33.6 / 34.1% CV MdAPE, and permuting the two distance columns
# across rows -- destroying the row-to-value link while keeping the marginals -- scored
# 33.4%, i.e. better than the real values and bracketing every arm. The distances do
# carry a large BETWEEN-city effect (r = -0.37 against residual log price/sqm, and US
# tier-1/2 sites trade at 1.70x type-mean vs 0.81x for the farthest band), but
# `city_tier` already carries it: the two correlate at +0.64 in Korea and +0.87 in the
# US. WITHIN a city, where the 역세권 premium actually lives, our pool shows nothing
# (r = +0.04, p = 0.46; Seoul alone n=86, r = -0.12, p = 0.26) -- plausibly because the
# comps are office/industrial/retail rather than apartments.
#
# The cost is real and worth stating: outside Korea and Japan the distances were k's
# only SITE-level input, so under "none" k is constant within a city (US k drops from
# 43 distinct values to 12). That is a coarser unit land price, accepted because the
# extra resolution was not validated -- and because the US k scale is wrong anyway
# ($72-139/sqm), which no encoding fixes. An exogenous US land-price anchor does.
#   "expressway"-- expressway bands one-hot, rail omitted entirely. What k actually
#                uses. Rail is dead weight here: 70 of the 87 AEI-matched US rows sit
#                in its farthest band, so its five dummies buy four all-zero columns,
#                and including it left 112 of 153 US rows at k=0 against 45 without.
#                Expressway spreads 18/25/22/7/11/4 across its six bands and AEI
#                tracks it monotonically -- $827/sqm inside 300 m down to $135 at
#                5-10 km, spearman -0.378 (p=0.0003).
#
#                One-hot rather than ordinal because the effect is a STEP, not a
#                slope: fitted, band 0 is +176/sqm and bands 1-4 are -98 to +11. k is
#                max(0, linear), so an ordinal forces equal steps and averages that
#                away -- measured, it leaves 65 of 153 US rows at k=0 against 42.
#                Note city_tier goes the other way and stays ORDINAL in k (its fitted
#                one-hot values, +1,009/+495/-196/-279/-322/-318, ARE nearly equal
#                steps, so the dummies only add noise). The encoding follows the shape
#                of each effect, not a rule about which matrix it sits in.
#
# Two road-class arms (2026-09-18). "expressway" bands dist_to_nearest_expressway_km,
# which searches OSM motorway and falls back to trunk only past 10 km and at 100 km/h+.
# These two read the raw per-class columns instead (docs/DISTANCE_PROXY_CLASSIFICATION.md,
# "Raw motorway and trunk distances") on the same edges, rail still omitted:
#   "motorway_or_trunk"  -- the nearer of motorway and trunk, no speed bar, one band set
#                           (expw_t*): same parameter count as "expressway".
#   "motorway_and_trunk" -- motorway (mway_t*) and trunk (trunk_t*) as two band sets, so
#                           each class gets its own premium; five more k columns per
#                           unanchored country.
# Measured 2026-09-18, one in-sample fit per arm (FIT_ROW_ORDER_SEED 42, 689 rows, 203 US;
# only US k carries these bands). BIC is over the fit loss, leaving out the one UK row that
# prices at the floor in every arm:
#   arm                  params  US MdAPE  all MdAPE  dBIC
#   expressway              70    29.84     25.64       0
#   motorway_or_trunk       70    29.01     26.21     -1.8
#   motorway_and_trunk      75    28.56     26.03    +30.4
# The two-set arm's extra columns don't pay for themselves. The nearer-class arm moves 30 US
# rows' bands and is within 2 BIC of today's rule; its non-US shifts (Belgium -2.5, UK +0.7,
# Japan +0.4) come through shared m coefficients, not through any road term.
#
#   "expressway_exp" -- ONE column, exp(-km / expw_decay_km) of dist_to_nearest_expressway_km,
#                       a missing distance reading as no premium. What k uses since 2026-09-19
#                       (user's decision). Re-measured after fit()'s scaling fix, one in-sample fit
#                       per arm at seed 42, dBIC against the banded "expressway" encoding: linear km
#                       -25.2, exp(-km/1) -25.1, exp(-km/3) -24.7, 1/(km+0.1) -24.0, exp(-km/0.3)
#                       -23.5, i.e. every one-column form ties within the ~3-point noise between
#                       near-identical specs, and all beat the five band dummies. The tie goes to the
#                       exponential because the literature (text-verified) describes a convex decay
#                       from interchanges over roughly 0.5-1 km (Seo et al. 2019, Transportation;
#                       Cervero & Susantono 1999, RURDS; Murakami & He 2018, JTG) and none reports a
#                       gradient linear in km. A linear term would also keep lowering k for US rows
#                       out to 40-70 km. Distance to the nearest interchange, measured the same way,
#                       did no better: for US comps it is nearly the same variable (spearman 0.92).
LOCATION_ENCODINGS: Tuple[str, ...] = (
    "onehot", "ordinal", "rawlog", "none", "expressway", "motorway_or_trunk", "motorway_and_trunk",
    "expressway_exp")
ROAD_CLASS_ENCODINGS: Tuple[str, ...] = ("motorway_or_trunk", "motorway_and_trunk")
LOCATION_ENCODING = "expressway_exp"
EXPRESSWAY_DECAY_KM = 1.0

# EXPERIMENTAL (added 2026-09-13, being measured before the user decides) -- whether the
# expressway bands should differ by asset type.
#
#   "off" -- the shipped form: one set of band columns per unanchored land-term country,
#            shared by every type, so a US office and a US warehouse in the same band get
#            the same land-price step.
#   "k"   -- the same bands split by type inside k. A (country, type, band) cell gets its
#            own column once it holds EXPRESSWAY_TYPE_MIN_CELL rows and its type holds
#            EXPRESSWAY_TYPE_MIN_ROWS rows with a known distance. Every other row keeps
#            the pooled band column, so a thin cell shrinks to the shared step instead of
#            dropping to the reference. The reference stays the farthest band plus unknown
#            distance, common to all types, because k has no type intercept to absorb a
#            per-type one. Only the US moves: Korea and Japan are anchored and get no
#            location terms in k.
#   "m"   -- type x band one-hots in the building exponent, every country, k untouched.
#            The only route by which a type-specific access effect reaches Korean or
#            Japanese rows. m carries a type intercept, so each type's reference is its own
#            farthest band holding EXPRESSWAY_TYPE_MIN_CELL rows of known distance. With a
#            common reference, a type that never reaches the farthest band (Korean logistics
#            has no row beyond 10 km) would have dummies summing to its own intercept,
#            identified only by its handful of unknown-distance rows.
#
# MEASURED 2026-09-13, OUT-OF-FOLD rather than in-sample, because both arms add about twenty
# parameters and an in-sample score favours the bigger model. 5 folds x 20 seeds, row order
# shuffled per seed, identical splits across arms, 560 rows. Mean MdAPE over seeds for "off";
# for the arms, the change in points and how many of the 20 seeds beat "off":
#
#                      off      "k"            "m"         seed sd of the k / m change
#   all               23.93   -0.04  (9)     +0.99  (2)       0.80 / 0.80
#   US                34.41   +0.47  (8)     +5.31  (1)       1.77 / 3.40
#   US Industrial     51.96   -0.88 (10)     +9.15  (7)      10.76 / 14.42
#   US Office         22.10   +0.15 (10)     +1.72  (8)
#   US Residential    50.30   +1.21  (7)    +14.30  (0)
#   US Lodging        28.06   -0.71 (12)     +1.48  (9)
#   US Retail         49.86   -0.14  (9)     +8.00  (2)
#   KR                16.98   +0.32  (5)     +0.46  (8)       0.86 / 1.14
#   KR Industrial     14.90   +0.41  (6)     +1.00  (8)       1.12 / 2.03
#   KR Office         18.08   +0.36  (7)     +1.80  (3)
#   KR Retail         16.22   +0.27 (10)     -0.11 (12)
#   JP                28.69   +0.10  (9)     +1.54  (6)       1.84 / 2.91
#
# "k" is noise. Nothing moves by as much as its own seed-to-seed spread, and every seed count
# sits between 5 and 12 of 20. The US type cells are too thin to fit: 18 of them over the 147
# rows with a known band, several holding 3 to 5 rows, and US Industrial alone swings 10pp
# between seeds. "m" is harmful. In the US it prices access twice, once in k's bands and again
# in m's, on a land term that is already not identified (+5.31, 1 seed of 20 better). Nor does
# it rescue the case it was added for: Korean logistics, the one place a type-specific access
# premium had a reason to show and k cannot reach, gets worse by a point (8 of 20, seed
# p=0.04). The m dummies pool across countries, so some of the US damage leaks into the
# Korean coefficients; an m arm gated to anchored countries only was not run.
EXPRESSWAY_BY_TYPE = "off"
EXPRESSWAY_BY_TYPE_MODES: Tuple[str, ...] = ("off", "k", "m")
EXPRESSWAY_TYPE_MIN_CELL = 3
EXPRESSWAY_TYPE_MIN_ROWS = 15

# Density inside k, as log1p(FAR).
#
# Density is the first-order driver of a unit land price, and until 2026-09-07 k had
# no term for it at all: the US fit put the land share at 0.05 and k median at $72/sqm
# because one k per (country, is_cbd, city_tier) cell cannot span the 150x range the
# raw comps show between low- and high-density sites.
#
# It has to be log(FAR), not FAR. LINEAR FAR is exactly collinear with the building
# term -- k*land with k = theta*FAR is theta*size, measured corr = +1.0000 -- and that
# is economic, not technical: under residual land value, land value = FAR x (building
# value per sqm - construction cost), which IS a building-area term, so one transaction
# price cannot split land from building. log(FAR)*land measures corr = -0.21 against
# size, i.e. nearly orthogonal, and captures the departure from that pure proportionality.
#
# Measured on 400 training rows: US k stability across folds improved from CV 0.36 to
# 0.20, the fitted k gradient across density bands went from 2.5x to 11x, CV MdAPE
# 33.6% -> 33.3%. It does NOT fix the LEVEL -- US land share only reaches 0.09 and k at
# FAR<0.3 is ~$76/sqm against comps paying ~$400 -- which needs an exogenous US land
# price anchor, the way 개별공시지가 anchors Korea.
#
# Consequence worth knowing: k now depends on the subject's own building area, so it
# reads as "the unit land price of a site built out this far", not a vacant-land price.
#
# OFF since 2026-09-24 (user's decision). With it on, the permitted-density block
# (log_far_permitted, log_height_permitted, density_unknown, far_over_max) took the whole
# location gradient and the continuous location terms collapsed: US log_pop went from
# +5,466 before the 2026-09-23 land comps to -33 after them, and expw_exp to +4. Off, they
# come back (in-sample on the 235 US rows: log_pop +104, expw_exp +204, k=0 rows 7 -> 1).
# The cost was measured and accepted: on the 206 improved US rows MSLE 0.275 -> 0.336, and
# the land-only rows lose most (9 NYC sites 1.45 -> 4.91, the 5 suburban land deals 0.54 ->
# 2.35), since a permitted FAR is what separates a Manhattan site from a suburban one. The
# permitted density is also costly to keep up -- one ordinance per jurisdiction, several
# behind bot walls. zoning_max_far / zoning_max_height stay collected in the database; turning
# this back on needs no new data. Only the US was affected: Korea and Japan are anchored (no
# location terms in k) and the UK, France and Belgium carry a flat unit land price and no
# location terms in k (LAND_TERM_INTERCEPT_ONLY_COUNTRIES).
DENSITY_COLUMNS: Tuple[str, ...] = ("far",)
DENSITY_IN_K = False

# Two proxies for the permitted density, in the land term of every UNANCHORED land-term country (the
# US: Korea and Japan are anchored and the UK, France and Belgium carry only a flat land price). Added 2026-09-24
# on the user's decision, after DENSITY_IN_K went off: both are on file for every row, need no
# ordinance reading, and follow the permitted FAR where it is known (Spearman on the 90 US rows with
# one: rail distance -0.81, and -0.66 / -0.75 within and outside New York; lot size -0.61).
#
# * rail_log1p_km -- log1p of the distance to the nearest urban rail stop, CAPPED at
#   RAIL_LOG_CAP_KM. The cap is what makes it usable: a site with no urban rail within 50 km is
#   recorded with the distance to the nearest station anywhere (270 km for Indianapolis, 2,644 for
#   Karratha), which is "no rail", not a distance. Uncapped, that tail pulled 23 US rows' k to 0 and
#   suburban retail to MdAPE 62.5%. MSLE on the 206 improved US rows by cap (in-sample, one fit
#   each): none 0.312, 50 km 0.302, 30 km 0.310, 10 km 0.307, 7 km 0.301, 5 km 0.291, 3 km 0.281,
#   2 km 0.275, 1 km 0.282 (1 km also fits the 5 suburban land deals to 0.15 on a -13,878 slope,
#   which reads as overfitting). At 2 km the column is in effect "within walking reach of urban
#   rail", with about 4,500 USD/sqm of land between a station and 2 km out. 2 km was the user's
#   pick; it is chosen on in-sample fit over nine caps, not a documented band, and 2 km against 3 km
#   is within noise. Frozen on the spec (rail_log_cap_km), so a saved model keeps reading it the same
#   way.
# * log_lot_area -- log of the parcel area: a large parcel trades at a lower price per sqm, and the
#   large parcels are the low-density ones.
#
# Against the shipped density-off model the pair (2 km cap) took the 206 improved rows 0.336 ->
# 0.275, MdAPE 32.6% -> 26.8% -- the same MSLE the permitted density gave (0.275), with no ordinance
# read. It is better on retail (MdAPE 27.1% against 41.9%) and the 9 New York land sites (1.03
# against 1.45), worse on CBD offices (18.6% against 14.8%) and the 5 suburban land deals (1.40
# against 0.54). The continuous location terms give way to it: log_pop +104 -> -19, expw_exp +204 ->
# -29.
#
# A missing rail distance is NOT filled: the column stays NaN, so the prediction is non-finite and
# the pricing engine returns no builder's-model price for that asset (the same rule as a missing land area),
# and fit() refuses a training frame that has one. log_lot_area needs no such rule: a row without
# land has no k*land term to feed.
#
# OFF for new fits since 2026-09-29: RAIL_X_POP_IN_K below replaced it. A bundle that names
# rail_log1p_km keeps building it (_spec_has_k_column), so older pkls score as before.
RAIL_LOG_IN_K = False
RAIL_LOG_CAP_KM = 2.0

# The rail premium scaled by how many people live around the site (user's decision 2026-09-29):
#
#     rail_prox_x_pop = (log1p(cap) - log1p(min(rail_km, cap))) * population_1km / RAIL_POP_SCALE
#
# i.e. 0 at RAIL_LOG_CAP_KM or farther, largest at a station, and proportional to the 1km population.
# rail_log1p_km gave every urban rail stop the same land-price gradient, and that gradient was set by
# New York's subway: 4,046 USD/sqm of land per log-km, so a Charlotte garden-apartment site 0.9 km from
# a LYNX light-rail stop came out at 1,876 USD/sqm of land (county assessment: 72) and Montclaire
# Estates at 11.8x its deed price. Residuals by group, 207 improved US rows, in-sample, retrained model:
# New York +0.15, outside New York within 2 km of rail -0.13 (56 rows: offices -0.18, industrial -0.19,
# lodging -0.15), outside New York beyond 2 km -0.01. Swapping the column for this one (same parameter
# count) moved them to +0.11 / -0.03 / -0.02, and the 207 rows' MSLE 0.282 -> 0.254 (residential
# 0.582 -> 0.427, the rest 0.196 -> 0.204); keeping rail_log1p_km alongside it fitted that column at
# -128, i.e. nothing. What it costs: industrial sites in dense places near rail read more valuable
# (73 Wortman Ave, Brooklyn 9% -> 104% APE; Amazon LAX 43% -> 75%).
#
# A missing rail distance OR a missing population keeps the column NaN, for the same reason as
# rail_log1p_km above: no builder's-model price rather than a site read as "no rail" or "nobody here".
# RAIL_POP_SCALE only sets the coefficient's units, and is frozen on the spec with the cap.
#
# OFF (user's decision 2026-09-29, after the retrain): switching it on flipped the US Residential size
# slope (sz_Residential -0.071 -> +0.282; the minimum-wage term alone moves it to +0.028), and a REIT asset
# 20x the largest residential training building then extrapolates on it -- Spring Creek Towers (556,137
# sqm, 5,881 units) went $2.23B -> $10.26B against a ~$1.86B recapitalisation. Held until Spring Creek's
# affordability restriction and a size guard are settled. Turn on together with RAIL_LOG_IN_K = False.
#
# ON since later on 2026-09-29 (user's decision), once RESIDENTIAL_DENSITY_COUNTRIES had replaced the
# residential size slope that Spring Creek extrapolated on. Re-measured then, US building rows,
# in-sample, one fit, against the shipped model (density on, RevPAR off): MSLE 0.286 -> 0.271
# (residential 0.512 -> 0.394, the rest 0.221 -> 0.236), MdAPE 29.6% -> 30.2%, MAPE 48.1% -> 44.4%.
# REIT assets: Spring Creek $2.89B -> $3.12B (appraisal $2.54B), Illini Tower $130M -> $102M,
# Chauncey Square $51M -> $46M, Academy Houston $122M -> $105M; the rest within 2%.
RAIL_X_POP_IN_K = True
RAIL_POP_SCALE = 10000.0
RAIL_X_POP_COLUMN = "rail_prox_x_pop"

# Labor-market access by urban rail, in the land term of these countries (user's decision 2026-10-16, after the
# prime-CBD land saturation analysis): residents reachable by rail weighted by exp(-minutes / tau),
#
#     rail_access = sum_j P_j * exp(-t_j / tau)   (people; the k column is rail_access / RAIL_ACCESS_SCALE)
#
# t_j = walk to an open station (the repo's 4 km/h on straight-line distance) + network minutes on the graph as
# it ran at the row's date; P_j = 주민등록 residents within 1 km of station j at the latest year-end before the date.
# See investor_tools/rail_access_kr.py and rail_network_kr.py for the network and the rules. tau is LEARNED in
# fit() (one log-tau parameter after the decay rates, bounded RAIL_ACCESS_TAU_BOUNDS) and frozen on the spec
# (rail_access_tau); the zone classes take their own slope on the column (ZONE_SLOPE_TERMS).
#
# Measured 2026-10-16, Korea, seed 42, in-sample, 438 rows, against the shipped layout (MSLE 0.1380): residents
# within 45 min 0.1092, gravity at tau 20 min 0.1083, gravity with tau learned 0.1063 (tau 13.55 min; the profile
# over tau agrees). Office 0.161 -> 0.123, Retail 0.131 -> 0.087, Gas 0.138 -> 0.087, Residential 0.098 -> 0.046.
# What it does not fix: the within-district prime gradient (강남 offices still +0.31 in log), and land-only rows
# (0.275 -> 0.372, all of it one 16.5 sqm 충무로4가 parcel whose tiny lot the lot-size term extrapolates).
#
# Values: computed from the rail/population downloads wherever they are (rail_access_kr.available()), so a moved
# coordinate or a new valuation month never reads a stale stored value. On a machine without them, a row's stored
# `rail_access` is used when its `rail_access_tau` equals the spec's tau and its `rail_access_month` is the row's own
# month (what `manage.py fill_rail_access` writes after training); otherwise NaN -- the row gets no builder's-model
# price, as for a missing rail distance. The site itself never prices with the bundle (models/*.pkl is not
# deployed); its asset values are price_estimates.json, built on this machine.
RAIL_ACCESS_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)
RAIL_ACCESS_COLUMN = "rail_access"
RAIL_ACCESS_SCALE = 1e6
RAIL_ACCESS_TAU0 = 20.0
RAIL_ACCESS_TAU_BOUNDS = (3.0, 120.0)
RAIL_ACCESS_TAU_TOL = 1e-6


def rail_access_values(frame: pd.DataFrame, tau: float) -> pd.Series:
    """People reachable (see RAIL_ACCESS_COUNTRIES) for each row at decay `tau`; NaN where it cannot be had."""
    from app.model import rail_access_kr

    out = pd.Series(np.nan, index=frame.index, dtype=float)
    if rail_access_kr.available():
        keys = rail_access_kr.frame_keys(frame)
        have = [n for n, k in enumerate(keys) if k is not None]
        if have:
            vals = rail_access_kr.get(log=lambda *a, **k: None).access([keys[n] for n in have], float(tau))
            out[frame.index[have]] = vals
        return out
    if {"rail_access", "rail_access_tau", "rail_access_month"} <= set(frame.columns):
        own = pd.to_numeric(frame["rail_access"], errors="coerce")
        own_tau = pd.to_numeric(frame["rail_access_tau"], errors="coerce")
        months = pd.Series(rail_access_kr.frame_months(frame), index=frame.index, dtype="object")
        same_month = frame["rail_access_month"].astype("string").eq(months.astype("string")).fillna(False).astype(bool)
        ok = own.notna() & (own_tau - float(tau)).abs().le(RAIL_ACCESS_TAU_TOL) & same_month
        out[ok] = own[ok]
    return out

# Residential price scaled by the local minimum wage (user's decision 2026-09-29): a whole-price multiplier
# exp(gamma * (log(min_wage) - center) * residential_share), the same slot as is_strata_residential. The
# wage is the one in force at the site on MIN_WAGE_AS_OF -- max(federal, state or state-set region, city or
# county ordinance), decided by the coordinate (us_minimum_wage.py) -- and it is the SAME date for every row,
# training and valuation alike: a regional level, not a time series. Read at the transaction date instead,
# it rises every year and ate the time slope (US 3.1%/yr -> 0.7%/yr in the 2026-09-29 test).
#
# Why residential only: the gap it closes is residential. Against the model's residuals, rows in $7.25
# states read -0.48 and rows in $15+ states +0.43 for Residential (46 rows), and nothing for everything
# else (slope 0.002/$, t 0.2 over 154 rows); given one shared coefficient the non-residential rows got
# WORSE (MSLE 0.196 -> 0.205). A multifamily building's value is rent x units / cap rate, and the wage
# floor stands in for the local rent level the model otherwise has no way to see -- 1968 Class C
# apartments in Macon, GA sold for $25k a unit and priced at four times that.
#
# Measured 2026-09-29 alongside RAIL_X_POP_IN_K, 207 improved US rows, in-sample, one fit: MSLE 0.282 ->
# 0.214 (residential 0.582 -> 0.267, the rest 0.196 -> 0.199), MdAPE 26.7% -> 25.8%, MAPE 47.9% -> 38.2%;
# non-residential MdAPE 22.5% -> 24.8% (the shared coefficients move). gamma 1.06 -- a $17 state against a
# $7.25 one is x2.5 for a residential building, all else equal. A wage the lookup cannot decide leaves the
# column NaN for a residential row, so that asset gets no builder's-model price; a non-residential row reads 0
# and is never looked up.
#
# OFF (user's decision 2026-09-29) together with RAIL_X_POP_IN_K: on its own it still takes Spring Creek
# Towers (NYC, $17 against a $11.92 centre -> x1.46) from $2.23B to $5.42B. The lookup and its reference
# files stay in place; () here means make_spec adds no column and old bundles are untouched.
#
# Re-tested later on 2026-09-29 on the density model (RESIDENTIAL_DENSITY_COUNTRIES) and still OFF (user's
# decision): residential MSLE 0.512 -> 0.345 in-sample, but gamma 1.26, Spring Creek $2.89B -> $4.96B and
# Chauncey Square (West Lafayette, IN; sold for $67.2M in 2026) $51M -> $32M on the $7.25 floor (x0.63).
# 26 of the 55 residential training rows sit at $7.25, so the term mostly splits federal-floor states from
# the rest.
MIN_WAGE_RESIDENTIAL_COUNTRIES: Tuple[str, ...] = ()
MIN_WAGE_RESIDENTIAL_COUNTRIES_WHEN_ON: Tuple[str, ...] = ("United States",)

# Residential building form: log(units per hectare of land) in m on residential rows, IN PLACE OF the
# Residential size term (user's decision 2026-09-29). A per-area price has to tell a 2-storey garden
# complex from a tower, and total floor area cannot: Spring Creek Towers (556,137 sqm over 46 buildings,
# 20x the largest residential training building) extrapolated on the size slope, and the slope's sign
# flipped between specifications (-0.07 now, +0.28 with RAIL_X_POP_IN_K), which is what took it to
# $10.3B. Units per hectare is on every residential row that has a building (46/46 US) and on every REIT
# asset, needs no collection, and Spring Creek (104 u/ha) sits inside the training range (16-2,315, median
# 65): a garden complex reads ~30, a Manhattan tower over 1,000. Building counts (per-building size) and
# floor counts were tried first; counts could not be collected for 17 of 27 rows, and floor count's
# "unknown" category absorbed the cheap rows that happened to lack it (-0.98) and then marked down every
# asset without one.
#
# Measured 2026-09-29, 207 improved US rows, in-sample, one fit, current terms otherwise: MSLE 0.282 ->
# 0.261, MdAPE 26.7% -> 24.7%, MAPE 47.9% -> 45.7%; residential MdAPE 44.9% -> 38.9%, non-residential
# 22.5% -> 23.5%. Coefficient +0.29 (denser = more per sqm). Spring Creek $2.23B -> $2.67B against a
# $2.54B appraisal (Situs AMC, 2025-09); Illini Tower $74M -> $131M, Chauncey Square $41M -> $51M.
# A residential building with no unit count gets no builder's-model price (NaN), the rail rule.
RESIDENTIAL_DENSITY_COUNTRIES: Tuple[str, ...] = ("United States",)
RESIDENTIAL_DENSITY_COLUMN = "res_log_density"
RESIDENTIAL_DENSITY_REPLACES_SIZE = True
MIN_WAGE_RESIDENTIAL_COLUMN = "min_wage_residential"
MIN_WAGE_AS_OF = "2026-09-28"
LOT_SIZE_IN_K = True
# Carry a flag for a building that already exceeds its permitted FAR (see
# far_over_max). Only ever 1 where zoning_max_far has been collected.
GRANDFATHER_FLAG = True
# Which density leads in k. "permitted_first" is the intended end state -- the
# permitted maximum is exogenous and is what land is bid on -- but it is only honest
# once zoning_max_far is collected for a country's whole pool: with partial coverage
# one coefficient ends up describing permitted maxima on some rows and realized ratios
# on others. "realized_first" keeps the realized ratio wherever it exists and uses the
# permitted maximum only where none can be computed.
#
# Measured 2026-09-08, in-sample MdAPE, with 34 of 163 US rows carrying zoning_max_far
# (New York only, from PLUTO):
#
#                     all     US   US w/ max_far(34)   US w/o(129)
#   realized_first   26.2%  34.0%          40.2%          33.3%
#   permitted_first  26.3%  35.5%          36.1%          34.4%
#
# Permitted-first is 4.1pp BETTER exactly where the data exists, and 1.1pp worse where
# it does not -- with partial coverage one coefficient describes permitted maxima on
# some rows and realized ratios on others. The aggregate cost today (OOF MdAPE 27.5%
# -> 28.1%) is therefore a coverage artifact, not a verdict on the measure, and it goes
# away as zoning_max_far is collected for the rest of the US pool. That collection is
# the open work item: 129 rows across ~90 municipalities, whose FAR tables live in each
# city's ordinance rather than in its ArcGIS layer (the layer returns the district code,
# the number has to be looked up per city). Some jurisdictions do not regulate by FAR at
# all -- Houston has no zoning -- and those must stay NULL rather than take a fallback.
#
# The grandfathering flag is what makes permitted-first safe on built stock. On the same
# covered rows, adding it moves them 41.2% -> 36.1%, and most of that lands on the rows
# it does NOT flag (63.5% -> 59.3%): it stops 17 over-built parcels from dragging the
# density coefficient that every other row shares.
DENSITY_SOURCE = "permitted_first"
# Give the permitted maximum and the realized ratio SEPARATE k coefficients rather
# than sharing one. See the block in _location_block for why; the short version is that
# they are different measurements, and sharing a slope is what makes partial coverage
# of zoning_max_far actively harmful instead of merely incomplete.
DENSITY_SPLIT_BY_SOURCE = True
# Whether the realized-ratio half of that split earns its k column at all. It is the
# endogenous half -- see far_over_max on why only a binary is safe to take from the
# subject's own building -- so it is OFF (user's decision, 2026-09-08). Measured
# in-sample MdAPE, with far_unknown carrying the rows that then have no density at all:
#
#                        all     US   US-covered   US-uncovered   land-only(10)
#   realized in         25.5%  31.7%     26.5%        32.6%           46.0%
#   realized out+flag   25.3%  30.1%     24.8%        33.4%           34.6%
#
# Better nearly everywhere, and 11.4pp better on the land-only rows. An earlier reading
# had this the other way round (land-only 58.1%) and was wrong: it dropped the column
# WITHOUT the indicator, so every row lacking a permitted FAR entered k as log1p(0) --
# read by the fit as a parcel with no density rather than one never measured.
#
# Two things follow from taking it out. Nothing fabricated reaches k any more: the
# country x type median far_series falls back to no longer touches the land term, which
# matters most for the 37 US rows sized in UNITS (a room count is not a density, so they
# never had a realized ratio to begin with). And the mixed measurement basis stops
# mattering -- of 163 US rows effective_size draws on GBA for 59, NRA for 39, GFA for
# only 20 and GLA for 8, and NRA excludes common area, so those rows understated the
# ratio in a way the permitted maximum never does.
#
# The cost is 0.5pp of cross-validated MdAPE (26.7% -> 27.2%) and 0.8pp on the US rows
# with no permitted FAR yet -- which is exactly what collecting zoning_max_far for the
# rest of the pool buys back. MAPE (49%) and the >200% tail (40) are unchanged.
DENSITY_REALIZED_IN_K = False
# Carry the zoning-permitted HEIGHT alongside the permitted FAR (see the block in
# _location_block). Only meaningful while DENSITY_REALIZED_IN_K is False.
HEIGHT_IN_K = True

# Whether "the ordinance sets no ceiling" gets its own column, apart from "nobody has
# looked yet". The two are opposite facts about a parcel -- Houston and unincorporated
# Harris County have no zoning at all, Southfield's B-3 reads "Unlimited, provided yard
# requirements are satisfied" -- and 17 US comps holding 2.1 million sqm of land sit in
# the first group, so it is not a rounding error. zoning_density_unlimited records it in
# the database either way, and the collector reports those rows as verified rather than
# unmatched; this flag only decides whether the MODEL is told.
#
# It is False because the measurement says so, not because the distinction is wrong.
# Only 11 of the 17 survive into the 522-row training set, and every way of telling the
# model made it worse (in-sample MdAPE, same rows, US column is the one to read):
#
#     folded into density_unknown (this setting)   all 26.0%   US 33.5%
#     its own density_unlimited indicator          all 26.1%   US 35.7%
#     sentinel zoning_max_far = 1.0                all 25.8%   US 35.2%
#     sentinel zoning_max_far = 2.0                all 26.2%   US 34.5%
#     sentinel zoning_max_far = 3.0                all 26.3%   US 36.9%
#     sentinel zoning_max_far = 5.0                all 26.3%   US 37.0%
#     sentinel zoning_max_far = 10.0               all 26.0%   US 37.4%
#
# The indicator's fitted coefficient came out NEGATIVE (-124), which is the tell: the US
# land term had no intercept then, so a row with no FAR and no height had nothing positive
# to load on and k clipped to zero whatever the label said. Splitting the indicator could
# not fix that -- it spent a parameter to relabel rows pinned at the floor either way.
#
# Re-measured 2026-09-11, 544 rows, 17 unlimited, 5-fold x 3 seeds, crossed with the US
# intercept that the diagnosis above pointed at:
#
#   US intercept   unlimited column     all     US   unlimited rows
#   no             folded (this)      26.7%  40.5%        43.1%
#   no             its own            27.1%  40.7%        37.7%
#   YES            folded (this)      25.2%  37.4%        25.1%
#   YES            its own            25.7%  37.7%        31.2%
#
# So the diagnosis was right and the fix was the intercept, not the column. Once the level
# has somewhere to sit, the separate indicator is no longer standing in for it and goes
# back to costing more than it buys, on all three cuts. Sentinel FAR values for these rows
# remain far worse than either (US 39.4-41.6%, and the unlimited rows themselves blow out
# to 101-432%): the 17 span Houston industrial land and uptown Charlotte, and no single
# sentinel serves both.
#
# Revisit if a US land-price anchor ever lands, which would change what k can express.
DENSITY_UNLIMITED_IN_K = False

# Whether is_cbd and city_tier ALSO enter m (the building term). They are always in k.
#
# The case for False is that a location premium is a LAND value: construction cost
# barely moves with location, and a building is close to depreciated replacement cost.
# The case against having them in both is mechanical -- m is exp(z'phi), unbounded
# below, while k is max(0, x'theta) with a floor at zero, so when the same regressor
# sits on both sides the optimiser can park the whole location effect in m and walk k
# into its floor. That is what the US land term did.
LOCATION_IN_M = True

# city_tier gives way to the number of people living within 1 km of the asset in its own year:
# population_1km, official small-area counts spread evenly over each unit and shared out by the area
# a 1 km circle covers (investor_tools/population_radius.py, filled by `manage.py fill_population_1km`).
# The user's design and decision, 2026-09-14.
#
# It enters as centred log population, in the places city_tier held: in m as one slope per country
# (POPULATION_SLOPE_BY_COUNTRY, below -- it was one shared coefficient until 2026-09-20), and in k for
# the unanchored land-term country, which is the US. A row whose population is unknown -- one refused for a partial
# count, or a Belgian year whose Statbel file is not saved -- keeps city_tier in m. In k a population
# country has no tier column left, so such a row sits at the centre there and the term adds nothing.
#
# Korea and Japan joined 2026-09-15 (user's decision), once fill_population_1km covered both: Korea via
# 통계청 SGIS 행정동 (403 of 456 comps, all 389 REIT assets, both mortgage comps), Japan via e-Stat's 250m
# census mesh (63 of 67 comps, its one REIT asset with coordinates). This reaches ONLY m for them -- k
# is unaffected either way. Their land term stays anchored to published land prices
# (LAND_PRICE_ANCHOR_COUNTRIES), and build_matrices drops every location term from k for an anchored
# country regardless of whether that term is city_tier or log_pop (the anchor already prices the
# parcel; see build_matrices's own note on why both at once zeroed out). So POPULATION_TIER_COUNTRIES
# empty does not give Korea or Japan a k location term they lacked before -- it only retires city_tier
# from their m block, the same swap the other four countries already had.
#
# Measured 2026-09-14 on the pooled dataset, in-sample MdAPE, mean of three row-order seeds with the
# range in brackets, Belgium held on city_tier:
#
#                               outside KR/JP (223)     United States (188)
#   city_tier                     32.2 (31.7-32.5)        30.1 (29.2-31.0)
#   tier split, KR/JP vs rest     31.7                    30.6
#   population within 1 km        31.4 (31.0-31.7)        28.3 (28.1-28.5)
#   population within 3 km        33.3                    30.3
#   population within 5 km        34.1                    32.3
#   population within 10 km       32.5                    30.4
#
# The split row is the control. Replacing the tier outside Korea and Japan also un-pools its
# coefficient, and un-pooling alone moves the US the wrong way, so the US gain is the population's.
# 1 km is the only radius that beat city_tier, and it did under all three seeds. France (18 rows) and
# the UK (10) are too thin to read either way: France improved at 3-5 km and lost at 1 km, the UK
# lost at every radius. m's coefficient held at 0.14 across seeds, so twice the people is about 10%
# more building value per sqm.
POPULATION_IN_PLACE_OF_TIER = True
POPULATION_COLUMN = "population_1km"
POPULATION_TIER_COUNTRIES = ()          # empty: every supported country now swaps population in (see above)

# Each population country gets its OWN log_pop slope in m, not one slope shared by all of them.
# The user's call, 2026-09-20, after measuring it. The shared slope is rejected: fitted per country
# (698 rows, on a pooled dataset rebuilt AFTER the 2026-09-19 UK/FR/BE population fill -- the
# data/datasets parquet on disk that day predated the fill) the slopes are
#
#   Korea -0.04 (se 0.04)   Japan +0.13 (0.04)   US +0.02 (0.04)
#   UK    +0.40 (0.12)      France +0.34 (0.05)  Belgium +0.08 (0.08)
#
# and "all six equal" fails a 1 km cluster-robust Wald test, chi2(5) = 51.2, p < 0.0001; so does the
# coarser split by land term ({KR, JP, US} vs {UK, FR, BE}, p = 0.0005), and so does each group's own
# equality (KR = JP = US p = 0.006, UK = FR = BE p = 0.007). A likely reason, not a proven one: a
# country with a land term carries much of its location in k (Korea and Japan through the published
# land-price anchor, the US through k's own log_pop), so its m slope is small -- Korea and the US are
# near zero, Japan is not (+0.13) -- while UK/FR/BE carry only a flat land price (no location term in
# k, and none at all before 2026-09-25), so population is their only continuous location term
# (is_cbd and city_tier stay in m for every country). Belgium, at +0.08, does
# not follow that pattern. One shared slope (0.159) was a compromise between these, and it made Korea
# and the US fit worse when the UK/FR/BE cells were filled in.
#
#                              shared slope   per country   shared + 4 density-quintile dummies
#   MSLE, all 698 rows            0.2624         0.2350         0.2474
#   MdAPE, all rows               26.9%          25.1%          26.7%
#   MSLE, US/UK/FR/BE             0.3815         0.3480         0.3584
#   MdAPE, US/UK/FR/BE            36.2%          31.1%          33.5%
#
# In-sample, one 19-start fit per arm at seed 42, each arm also polished from the others' optima. The
# per-country MdAPE moves by about 0.1 point between fits that reach the same loss. Every country's MSLE
# improved or tied; Belgium's MdAPE alone got worse (25.8% -> 28.9%), and its slope rests on 31 rows. It
# costs five parameters. There is deliberately NO minimum row count per country, as for k's location
# terms (build_matrices, "no row threshold"): a country with a single counted row would get a slope fitted
# to that one row, which only a retrain on thinner data could produce.
# Frozen on the spec (population_slope_by_country) so a bundle trained with the shared slope keeps
# scoring exactly the way it was trained: an absent key means shared. models/price_model.pkl predates
# this and keeps the shared slope until it is retrained -- rebuild the pooled dataset first
# (`manage.py build_pooled_price_dataset`), because the parquet on disk predates the fill.
# k is unchanged: only the US carries a log_pop there (Korea and Japan are anchored, UK/FR/BE have no
# land term).
POPULATION_SLOPE_BY_COUNTRY = True

# Korea's own log_pop slope splits further, by property type, into Office / Industrial / Rest --
# each row's TYPE SHARE of log_pop (the same area-weighted split the t_<type> building terms use
# for a Mixed row), not a one-hot. The user's question, 2026-09-22: with is_cbd already splitting
# office from non-office per country (CBD_OFFICE_SPLIT), could log_pop be masking a similar
# type-specific effect behind one pooled near-zero coefficient?
#
# Measured in-sample, one fit per arm at seed 42, on the pooled dataset (Korea 303 rows: Office 59,
# Industrial 84, Retail 135, Lodging 16, Mixed 9):
#
#                              shared (1 col)   Office/Retail/Industrial/Other (4 col)   Office/Industrial/Rest (3 col)
#   Korea MdAPE                   16.41%                  16.68%                              16.80%
#   Korea MAPE                    23.39%                  n/a (not measured)                  22.93%
#   Korea MSLE                    0.1027                  0.1043                              0.1037
#
# MdAPE (median) is flat to slightly worse under either split; MAPE (mean) improves under the
# 3-column split in EVERY subgroup (Office, Industrial, Rest, and Korea overall) -- a few large
# outlier errors shrink while the typical row moves a little the other way, the classic
# mean-vs-median split of a tail-risk trade rather than a clean win either way.
#
# What tipped the decision toward keeping it: the Office (+0.10) and Industrial (-0.03) coefficients
# came out essentially IDENTICAL between the 4-column and 3-column arms, where the 4-column arm's
# "Other" (Lodging+Mixed, 25 rows) bucket was the unstable one. That stability, not the MdAPE/MAPE
# trade, is the evidence: a real building-value story (office space is worth more where more people
# are, logistics wants cheap low-density land) rather than an artifact of how the rest is bucketed.
# The country-level log_pop coefficient this replaces had been sitting near zero (-0.01) for Korea
# specifically because it was averaging a positive office effect against a negative industrial one.
#
# User's call, 2026-09-22 ("도입하자"): adopt the 3-column split (Office/Industrial/Rest) for Korea
# only. Not measured for any other population country -- POPULATION_TYPE_SPLIT_COUNTRIES stays
# scoped to exactly what was tested.
POPULATION_TYPE_SPLIT_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)
POPULATION_TYPE_SPLIT_TYPES: Tuple[str, ...] = ("Office", "Industrial")

# Each country gets its OWN is_cbd coefficient in m, not one shared by all six. The user's call,
# 2026-09-21, made together with narrowing is_cbd to each country's top-tier business districts
# (docs/LOCATION_PROXY_CLASSIFICATION.md: Seoul's three districts plus 판교 are the Korean bar;
# a regional downtown is 0). The two decisions belong together, because the labels decided the test:
#
#   old labels (every city's own downtown = 1): one shared coefficient 0.34; split per country,
#     "all six equal" survives a 1 km cluster-robust Wald test, chi2(5) = 3.16, p = 0.67.
#   new labels: shared coefficient 0.77 -- the regional downtowns had been diluting it -- and split
#     per country the test fails, chi2(5) = 18.2, p = 0.003, measured with is_cbd out of the US land
#     term (the user then chose to keep it there; see the measured form below).
#
# Measured on the form shipped here, on the pooled dataset rebuilt after the relabel (685 scored
# rows, in-sample, one 19-start fit per arm at seed 42; the old-label shared form scored 0.2185):
#
#                        shared is_cbd     per country
#   MSLE, all rows           0.2055           0.1955
#   MdAPE, all rows          23.2%            22.4%
#   MSLE KR / US / JP    .107 / .274 / .152  .104 / .258 / .150
#   MSLE UK / FR / BE    .381 / .471 / .231  .365 / .422 / .228
#
# Every country's MSLE improves. Per-country coefficients (1 km cluster-robust se, CBD training rows):
# KR 0.63 (0.14, 52), US -0.14 (0.20, 32), JP 1.00 (0.18, 2), UK 1.00 (0.26, 15), FR 1.39 (0.48, 4),
# BE 0.27 (0.22, 10); "all six equal" chi2(5) = 27.8, p < 0.0001. The US premium lives in its land term
# instead (k's is_cbd +20,663 USD per sqm of land in this fit), so the US m coefficient reads as ~0.
#
# is_cbd stays in the US land term as well (the user's decision, 2026-09-21, against dropping it).
# There is deliberately no minimum row count per country, as for the population slopes: Japan carries
# 2 CBD training rows and France 3 under the new labels, so their coefficients are fitted to those
# rows. Frozen on the spec (cbd_slope_by_country) so a bundle trained with the shared column keeps
# scoring exactly the way it was trained: an absent key means shared.
CBD_SLOPE_BY_COUNTRY = True

# Each country's is_cbd splits into an OFFICE and a NON-OFFICE coefficient in m: the row's Office
# share loads is_cbd_office_<country>, the rest is_cbd_other_<country> (a Mixed row splits by area, as
# every type term in m). The user's call, 2026-09-22, asking whether one CBD premium for every type
# was right. It was not: the Korean premium belongs to offices alone, and one column had been handing
# it to CBD hotels and shops as well (5 CBD hotels over-predicted by +0.37 in log). Measured on the
# rebuilt dataset, in-sample, one 19-start fit per arm at seed 42:
#
#                                      params   MSLE     MdAPE
#   one CBD column per country            82    0.1955   22.4%
#   office-only (non-office gets none)    82    0.1986   22.1%
#   + one shared CBD x office term        83    0.1951   23.1%   (term +0.46, se 0.20)
#   office / non-office per country       88    0.1933   22.2%
#
# "office = non-office in every country" fails a 1 km cluster-robust Wald test, chi2(6) = 23.5,
# p = 0.0006. Office-only loses because the UK, France and Japan price a CBD premium into their
# hotels and flats too; one shared interaction cannot carry that, since the direction differs by
# country (office / non-office: KR 0.81 / -0.27, UK 1.10 / 0.67, US 0.01 / -0.42 with the US premium
# in its land term). Korea's 11 non-office CBD rows go from +0.27 to +0.01 median log residual, its
# CBD hotels from +0.37 to +0.03.
#
# The non-office cells are thin outside Korea, the US and the UK: Japan holds 1 row, France 2, and
# Belgium only the non-office share of 2 Mixed rows (its coefficient's se was 6.0, i.e. not
# identified). As for the population slopes there is deliberately no minimum row count. Frozen on the
# spec (cbd_office_split): an absent key means one CBD column per country.
CBD_OFFICE_SPLIT = True

# Whether the temperature-controlled SHARE of the building enters m. It belongs in m and
# not in k: cold storage is a property of what is built, not of the ground, and m is
# exp(z'phi) so the coefficient reads directly as a multiple on the per-sqm building price.
#
# Measured 2026-09-11 across six row orders, medians:
#
#                            all     KR     US   Industrial   cold>0
#   without                24.83  18.78  35.44       25.18    27.49
#   with (this)            23.38  18.07  34.49       20.79    14.76
#   with + unknown flag    23.54  17.96  34.73       20.90    14.93
#
# One column, and it buys more than the entire US zoning collection did. The fitted phi is
# 0.805, stable at 0.780-0.809 across orders, which says a fully temperature-controlled
# building carries exp(0.805) = 2.24x the per-sqm building price of a dry one -- squarely
# inside the 2-3x construction-cost premium the industry quotes. That is the same kind of
# external check as Korean k landing on 1.33 x 개별공시지가.
#
# A NULL IS READ AS ZERO, deliberately, and the third arm above is why: adding an
# unknown flag alongside is worse on every cut. That matches compare_models, which has
# always held that a missing temp_control means "not temperature-controlled" rather than
# "unknown".
#
# That convention was then CHECKED rather than left as an assumption. The 29 US Industrial
# rows carrying a null were surveyed by hand on 2026-09-12 and 28 of them came back dry;
# one, an R&D/flex property in Tampa, is still open. So the model was not hiding a
# cold-storage asset behind a null, and the reading survives its own risk. Note this cost
# nothing in accuracy and bought nothing either -- a confirmed 0 and a null are the same
# number here. What it bought is elsewhere: temp_control is a MICE target in the
# cap-rate pipeline, where a null is not read as zero but imputed from the row's other
# features, so those 28 rows were being handed a fabricated cold share there.
TEMP_CONTROL_IN_M = True

# Whether a hotel's RevPAR enters m. Lodging only: on every other type both columns below
# are 0 and the term vanishes, the same shape temp_control uses for Industrial.
#
# RevPAR rather than ADR or occupancy. Measured 2026-09-12 on the 25 US Lodging rows
# priced per room, against a baseline of what the model already had (subtype, is_cbd,
# city_tier, year):
#
#                                 R2    adj R2
#   baseline                     0.277   -0.020
#   + log RevPAR                 0.927    0.891
#   + log ADR                    0.919    0.879
#   + log ADR + log occupancy    0.930    0.888
#   + log occupancy              0.287   -0.069
#
# Occupancy on its own is worth nothing -- it correlates +0.09 with the per-room price --
# and adding it on top of ADR buys nothing that a second parameter pays for. RevPAR is the
# product of the two and wins outright with one column. It is also the quantity the
# economics runs through: value per room = RevPAR x 365 x margin / cap rate, so in logs
# the coefficient should sit near 1, and the unconstrained fit above put it at 1.15.
#
# The slope is SHARED between the rows priced per room and the 12 US rows priced per sqm,
# where log m is log RevPAR minus log(sqm per room) rather than log RevPAR. That extra
# term varies across assets and would need its own column; 37 rows cannot pay for one.
#
# OFF since 2026-09-29 (user's decision), in every country. The fit above is real, but the
# term only ever described comps: no REIT hotel has a published RevPAR, so every asset this
# model exists to price sat on the revpar_unknown branch, and that branch was fitted on the
# few comp hotels that also lacked one. Measured in-sample on the shipped frame with the
# term removed (the service tiers below then fire on every Lodging row):
#
#                           on       off
#   US Lodging MSLE        0.097    0.228
#   US Lodging MdAPE       18.5%    31.0%
#   US MdAPE               26.2%    30.5%
#   Japan MdAPE            24.2%    27.1%
#   Korea                  unchanged (MSLE 0.078, MdAPE 15.8%)
#
# The six Korean REIT hotels moved -0.3% to -5.4% (신라스테이 마포 1,854억 -> 1,754억,
# L7 홍대 2,902억 -> 2,758억). So the comps fit worse and the assets barely move; the user
# took that trade over a term the assets can never feed. A bundle fitted while it was on
# still names log_revpar / revpar_unknown in m_columns and keeps building them
# (_spec_has_m_column).
REVPAR_IN_M = False

# The type whose RevPAR is read. A single name, not a tuple: no other type has the column.
REVPAR_TYPE = "Lodging"

# Whether a hotel's SERVICE TIER enters m as one-hot columns. Separate from the generic
# SUBTYPE_OWN_SLOPE machinery in pooled_price_features, which grants a slope only to
# "Automotive" and only past 30 rows -- the largest Lodging tier is under that.
#
# The tiers are the CMBS filings' own "Detailed Property Type" / "Property Type - Subtype"
# label: Full Service, Select Service, Limited Service, Extended Stay. Until 2026-09-12,
# 17 US rows instead carried the placeholder "Hotel", which repeats the top-level type and
# says nothing; they were re-read off their own loan charts and retagged.
#
# The LARGEST tier is the reference and gets no column, so a row whose subtype is missing
# or unrecognised at inference prices as the most common kind of hotel rather than the
# rarest. t_Lodging carries that reference level.
#
# ON, but ONLY on rows with no RevPAR -- see LODGING_SUBTYPE_ONLY_WHEN_REVPAR_UNKNOWN.
# With REVPAR_IN_M off no row has a usable RevPAR (spec.revpar_log_centers is empty), so
# the tiers fire on every Lodging row. The table below was measured while RevPAR was on.
# Same-frame contrast over six row orders, medians, on the frame whose placeholder
# subtypes had already been retagged, so this isolates the tier columns alone:
#
#                      all      US   Lodging   Lodging +RevPAR   Lodging -RevPAR
#   off               22.53   31.02    28.02             24.11             42.78
#   tier everywhere   22.61   30.86    29.54             26.32             37.00
#   tier where no RevPAR
#                     21.93   30.88    24.93             23.66             25.57
#
# Read the last two columns together and the whole story is there. Firing the tier on
# every Lodging row COSTS 2.2 points on the rows that already have a RevPAR, because it
# re-states what RevPAR says and the two fight over the same variance; it still helps the
# rows without one. Firing it only where RevPAR is missing keeps the help (-17.2 points
# there) and drops the harm, and the pooled number improves too.
LODGING_SUBTYPE_IN_M = True

# A tier needs this many training rows to earn a column; below it the rows fold into the
# reference rather than buying a parameter almost nothing constrains.
LODGING_SUBTYPE_MIN_ROWS = 3

# When True (and LODGING_SUBTYPE_IN_M is on), the tier columns fire ONLY on Lodging rows
# that have no RevPAR. The idea being tested: RevPAR already says what the tier says, so
# the tier is redundant where RevPAR exists and is the only quality signal where it does
# not. Interacting the two is how you buy the second without paying for the first.
LODGING_SUBTYPE_ONLY_WHEN_REVPAR_UNKNOWN = True

# EXPERIMENTAL (added 2026-09-13, being measured before the user decides) -- subtypes that get
# their own building-term intercept although they fall short of the SUBTYPE_MIN_ROWS bar that
# pooled_price_features sets for its own subtype slopes.
#
# The case it exists for is the data centre. It is typed Industrial, so it prices on the
# logistics building coefficient, but a data centre's price follows its power and cooling
# capacity rather than its floor area. The five in the frame trade at 3,260 to 14,944 USD per
# sqm of rentable area in the US (60 Hudson at the top) and 5,005 GBP per sqm of GFA in the UK,
# and on the shipped model their log residual sits a median +1.06 above the rest of their
# country and type. The cap-rate model already carries a data-centre dummy
# (type_Industrial_DataCenter); this model did not.
#
# Appended to spec.slope_subtypes, so each becomes an st_ term like st_Automotive, nested under its
# main type (SUBTYPE_PARENT_TYPE), and rides the existing serialisation. With DATA_CENTER_OWN_TYPE
# on, "Data Center" is skipped because t_Data Center already is that term.
# pooled_price_features.SUBTYPE_OWN_SLOPE is left alone on purpose: the log-linear arm reads it too.
#
# MEASURED 2026-09-13, out-of-fold, 5 folds x 20 seeds, on the same frame and splits as
# EXPRESSWAY_BY_TYPE (the shipped model's predictions were refitted for one seed and matched
# exactly). ("Data Center",) against (). Mean MdAPE over seeds, change in points, seeds better:
#
#                          n     off    change    wins
#   all                  560   23.93    -0.19    11/20
#   data centres           5   69.73    -8.14    16/20
#   Industrial, not DC   133   20.07    +1.08     5/20
#   US                   179   34.41    -0.68    15/20
#   UK                    10   39.11    +6.65     3/20
#   KR Industrial         76   14.90    +1.21     2/20
#   JP                    56   28.69    -0.76    15/20
#
# Left off. It helps three of the five data centres and hurts the other two: 60 Hudson 66% ->
# 26%, the two State Farm sites 81% -> 64% and 70% -> 29%, but The Chess Building 34% -> 99%
# (one pooled premium, fitted mostly on US rows, lands on a UK row that had no land term then) and
# the unnamed US site 222% -> 366% (already overpriced through its 129,459 sqm of land, and the
# premium stacks on top). The fitted multiplier is x2.80 on the building value. It also costs
# rows it never touches. Korea has no data centre in the frame, yet Korean dry logistics
# predictions fall a median 2.4%, where the shipped model already sits 12% below the actual
# price; cold storage does not move, and appraisal and transaction rows shift alike. The only
# link between the term and those rows is the coefficients every country shares, and
# re-levelling US Industrial (predictions down about 9%) moves them. Five rows cannot pay for
# a shared shift of that size.
#
# ON since 2026-09-13 by the user's decision, for "Data Center", nested under the Industrial share
# (SUBTYPE_PARENT_TYPE). The measurement above predates that: it scored an exact-match term on
# five single-use data centres and was left off then. DATA_CENTER_OWN_TYPE records the comparison
# against giving data centres their own type.
#
# "Parking" is deliberately NOT here (user's decision 2026-09-15). A parking building or stake bought
# with the main asset is a Parking use of a Mixed row ("Office + Parking"), and subtype_taxonomy
# weights that area as Industrial, so it prices at the Industrial share without a term of its own.
# A nested st_Parking term was tried on the 4 such rows and the standard fit did not settle: once it
# drove st_Automotive to -68, once it stopped at a higher loss than the model without the term. The
# 4 rows are 2 observations in effect -- 745/819 are one Brussels building (appraisal and sale) at a
# 5% parking share, and the two Korean ones (818, 1084) are both 구분소유, so the term overlapped
# is_strata -- and every other comp keeps its parking inside its 연면적, priced at its own type's rate,
# so nothing else informs a parking price. Tried again through the garage rows, which vary their parking
# share across every Korean office: see PARKING_SUBTYPE_TERM.
# Korean big-format retail joined 2026-09-20 (the user's call). Retail's own m level is set by the 103 petrol
# stations that dominate the type, and the department stores, hypermarkets and outlet malls priced against it
# came out 23% over-predicted as a block. Each format gets its own level, nested under Retail like Automotive:
#
#                          rows   level vs the rest of Retail   z
#   Hypermarket (마트)        6            -69%                -4.3
#   Department Store         8            -55%                -2.3
#   Outlet (아울렛)           6            -46%                -2.4
#
# In-sample on 698 rows at seed 42, each arm also polished from the others' optima: MSLE 0.2336 -> 0.2293, Korea
# 0.1287 -> 0.1197, and the block's mean residual -0.233 -> -0.074. Two other candidates measured the same way did
# nothing: a Korea-only OFFICE time slope (-0.195/yr, z -1.4) and splitting Retail's size term so petrol stations
# keep their own (z -1.0 / +0.2). What DOES move with this term, without any office term, is the rest of Korea --
# capital-region offices -0.162 -> -0.120 and logistics +0.024 -> +0.005 -- which is what you would expect if the
# over-predicted retail block had been dragging Korea's building-term intercept down.
#
# Read the coefficients with care. A level dummy on the very rows that show the misfit improves the in-sample
# fit almost by construction; "are the three different from EACH OTHER" was only chi2(2) = 4.7, p = 0.094, so one
# combined 대형 리테일 term (1 df instead of 3, -56%, z -3.3) fitted almost as well (MSLE 0.2297). The user chose
# the three.
#
# LATER THE SAME DAY the whole retail subtype vocabulary moved to 대규모점포, the five statutory categories of
# 유통산업발전법 시행령 별표1, applied to Korean and non-Korean rows alike on a building-area gate of 3,000 sqm
# (the user's decision; the statute itself measures 매장면적 excluding 용역의 제공장소, so the gate is
# over-inclusive). Tokens are the English equivalents: 대형마트 Hypermarket, 전문점 Specialty Store,
# 백화점 Department Store, 쇼핑센터 Shopping Centre, 복합쇼핑몰 Complex Shopping Mall. Three consequences here:
#
#   - 아울렛 has no statutory category and the user filed it under 쇼핑센터, so all six outlet rows became
#     Shopping Centre and "Outlet" has no rows left. It is dropped from the tuple below rather than left as a
#     token the row floor would silently discard.
#   - Hypermarket is Korean again, and the round trip is worth recording. Under 대규모점포 the token briefly
#     spanned KR/UK/US on 9 rows, because 대형마트 is a definition rather than a country and two US warehouse
#     clubs (BJ's) and a UK Morrisons meet it. Hours later the user moved the pool to PER-COUNTRY standards --
#     Korea 대규모점포, US ICSC U.S., Japan/Australia ICSC Asia-Pacific, UK/France/Belgium ICSC Europe -- and
#     none of the three foreign standards has a class for a single-tenant store, so those three rows took the
#     shared use value Grocery/Convenience Store instead. The token is back to the Korean 대형마트 rows.
#     Measured while it was pooled: one shared coefficient across the two markets went 0.28x -> 0.79x and cost
#     0.6pp of MdAPE, so the per-country split is what the data wanted anyway.
#   - 롯데마트 대구율하점 (comp 1095) left this term on 2026-09-21: its registered 업태 is 쇼핑센터, its
#     층별개요 carries 백화점 10,810 + 대형점 8,218 + 소매시장 27,398 + 영화관 6,614, and ReitAsset idx12
#     calls it 롯데아울렛 & 롯데마트. It was the largest of the six by floor area, so the coefficient moved.
#   - Department Store still fires on Korean rows only in the FITTED frame. comp 1221 Macy's Downtown Brooklyn
#     carries the token but sits outside the frame: it is is_strata with an owned floor area and no
#     owned_land_area, which builders_eligible drops. Filling that would make the coefficient cross-country.
#
# Shopping Centre (10 rows) and Specialty Store (1) are deliberately NOT in the tuple. Nothing has measured them,
# and every retail CLASSIFICATION term tested on 2026-09-20 failed: a US mall format term (format explains 5% of
# the US retail spread, F = 0.21, p = 0.886), NCREIF Mall/Street/Strip design dummies (inside the placebo spread
# -- two of four shuffled partitions fitted as well or better), and a design x log-size interaction (0.0002 pool
# MSLE for 2 parameters). Add one only on its own measurement.
EXTRA_OWN_SUBTYPES: Tuple[str, ...] = ("Data Center", "Department Store", "Hypermarket")
EXTRA_OWN_SUBTYPE_MIN_ROWS = 3

# Subtypes given their own level although a single building carries them -- exempt from
# EXTRA_OWN_SUBTYPE_MIN_ROWS by the user's decision, one at a time.
#
# "Water Treatment Center" (2026-09-26). SK하이닉스 수처리센터 (이천) is the only one: comp 680, the
# 2023-09 sale at 1조 1,203억, and comp 586, its 2025-06 appraisal at 1조 1,859억. Priced as plain
# Korean Industrial the shipped model put those rows at 3,173억 and 3,793억 (-72% / -68%): the land is
# rural 이천 (공시지가 ~40만원/sqm) and the building rate a logistics rate, while the price is set by
# SK하이닉스's lease on a purpose-built plant -- 764만원/sqm against a Korean industrial median of 212만.
# The term is therefore fitted on that one building and reproduces its own price. It teaches the model
# nothing about water-treatment plants in general; what it buys is (a) a realistic value for the
# REIT asset on the 투자자산 tab, whose per-asset LTV read 201% without it, and (b) the two rows no
# longer pulling the other Korean Industrial coefficients toward them.
SINGLE_BUILDING_OWN_SUBTYPES: Tuple[str, ...] = ("Water Treatment Center",)

# Subtypes given their own level in ONE country's model only, from a single row up (user's decision
# 2026-09-27: "한국 가격 모델에도 Multifamily 랑, 코리빙 서브타입 반영해"). Each is an st_ term nested
# under Residential (SUBTYPE_PARENT_TYPE). Scoping works because every country fits its own model: the
# term is added only when THAT country's frame carries the subtype, so the 44 US Multifamily rows gain
# nothing from this entry.
#
# NOT IDENTIFIED on the frame it was switched on for, and the user chose it knowing that. Korea's
# Residential rows were 5 Co-living and 1 Multifamily (더샵 부평, comp 1796), and 부평 is also the only
# row the rent-restriction term (RENT_RESTRICTION_COLUMN) touches. So t_Residential = st_Co-living +
# st_Multifamily on those rows, and st_Multifamily moves with gamma_rent: the fitted values cannot change,
# and how the apartment level and the 공공지원 discount split is wherever L-BFGS stops. A Korean
# Multifamily asset carries that split through the gap between its valuation date's share of the
# 의무임대 and the comp's. The terms become estimates as unrestricted Korean apartment comps join.
# They did the same day: 11 non-공공지원 rental comps (1802-1812, 오피스텔·도생 buildings and two REIT
# assets) now fix the Multifamily level, and the Korean rent term is off (RENT_RESTRICTION_OFF_COUNTRIES).
#
# "Self Storage" in the US model (user's decision 2026-09-30: "별도 서브타입으로 모델에 반영해줘"), nested
# under Retail through investor_tools.subtype_taxonomy (moved from Industrial the same day: "self storage는
# 앞으로 리테일로 바꾸자"). One row carries it (comp 1661, SoCal Self Storage Hollywood), so like Water
# Treatment Center the term reproduces that row and stops it pulling the other Retail coefficients; it says
# nothing yet about self storage in general.
COUNTRY_OWN_SUBTYPES: Dict[str, Tuple[str, ...]] = {"Republic of Korea": ("Multifamily", "Co-living"),
                                                    "United States": ("Self Storage",)}
COUNTRY_OWN_SUBTYPE_MIN_ROWS = 1

# EXPERIMENTAL (added 2026-09-13, being measured before the user decides) -- Korean scale terms
# by asset type.
#
# Out-of-fold residuals on the shipped model split by type in opposite directions once cut by
# an exogenous size measure, while 공시지가 per sqm shows no trend in any type:
#
#   Korean offices     floor area            larger -> underpriced   spearman +0.31, p=0.02
#   Korean logistics   official land value   larger -> overpriced    spearman -0.27, p=0.02
#
# The office pattern follows floor area, so it is a building-term effect: KR_SIZE_IN_M_TYPES
# puts centred log building size in m for those Korean types. The logistics pattern follows land
# value but not 공시지가 per sqm, i.e. parcel size -- the discount a very large parcel takes per
# sqm. KR_LAND_SIZE_IN_K_TYPES makes the 공시지가 multiple depend on it for those types:
# k = 공시지가 x (a + b x (log land - centre)), linear in the parameters like the rest of k and
# with no intercept added, so `a` stays the multiple at a typical parcel and every other type
# keeps exactly the multiple it has now. Both centres are frozen on the spec. A type needs
# KR_SCALE_MIN_ROWS Korean rows to get either term.
#
# Both patterns were found by looking at residuals, so the measurement also runs the version
# nobody chose from them: both terms on all three large Korean types.
#
# MEASURED 2026-09-13, out-of-fold, 5 folds x 20 seeds, the same frame and splits as
# EXPRESSWAY_BY_TYPE (shipped predictions refitted for one seed and matched exactly). Change in
# MdAPE points against the shipped model, and how many of the 20 seeds beat it:
#
#                          n    off   Office size in m   Industrial parcel in k   all three, both
#   all                  560  23.93   -0.12 (10)         -0.40 (15)               +0.58  (4)
#   KR                   290  16.98   +0.51  (5)         +0.14  (6)               +0.51  (7)
#   KR Office             58  18.08   +2.06  (1)         +0.09  (9)               +2.00  (2)
#     smaller half        28  19.64   +1.30  (6)         +0.09 (13)               +2.56  (4)
#     larger half         28  16.17   +1.71  (5)         -0.26 (13)               +1.83  (5)
#   KR Industrial         76  14.90   +0.77  (6)         +0.56  (6)               +0.84  (6)
#     smaller-land half   38  15.69   +0.50  (8)         +0.14  (9)               -0.98 (11)
#     larger-land half    38  14.56   +0.80  (7)         +0.51  (9)               +2.27  (4)
#   KR Retail            133  16.22   -0.05 (13)         -0.26 (12)               -0.54 (16)
#   US                   179  34.41   -0.47 (11)         -0.39 (12)               +1.18  (2)
#   JP                    56  28.69   -0.38 (14)         -0.04 (11)               +1.47  (6)
#
# All left off: neither pattern survives being fitted. The office size term makes Korean offices
# worse by two points in 19 of 20 seeds, in the larger half it was meant to fix as much as in the
# smaller (full-frame elasticity +0.36). The parcel-size multiple fits a slope of about -0.01,
# which is nothing, leaves the large-parcel logistics it was meant to fix worse, and its pooled
# -0.40 comes from US and Korean retail rows it never touches: an extra parameter moving the
# optimiser, not an effect. The version chosen without looking is worse almost everywhere.
# Both patterns came from splitting out-of-fold residuals on this same data, and a residual
# correlation that a refit does not reproduce is exactly what that kind of screen cannot rule out.
KR_SIZE_IN_M_TYPES: Tuple[str, ...] = ()
KR_LAND_SIZE_IN_K_TYPES: Tuple[str, ...] = ()
KR_SCALE_COUNTRY = "Republic of Korea"
KR_SCALE_MIN_ROWS = 20

# Building size elasticity by main type, every country. ON by the user's decision 2026-09-18.
#
# m*size alone is linear in size: a building twice the size is worth exactly twice as much.
# Each main type with SIZE_IN_M_MIN_ROWS area-basis rows gets share x (log size - centre) in m,
# so its building value goes as size^(1 + beta). The type share scales the column like every
# other type-specific term (a Mixed row takes its floor-area split), the centre is the
# share-weighted mean log size frozen on the spec, and UNITS rows (keys, doors) and land-only
# rows carry 0. Size is what areas() returns, so a 구분소유 row reads its owned floor area.
# This supersedes KR_SIZE_IN_M_TYPES, which stays empty so no row carries both.
#
# Measured in-sample, one fit, row-order seed 42, 647 rows: Industrial -0.08, Lodging -0.23,
# Office +0.16, Residential -0.20, Retail -0.05; one pooled beta across all types fit +0.015,
# the types cancelling. Lodging's is not pinned: -0.32 without the largest row, -0.10 without
# the 4 smallest and 4 largest.
#
# THE FORM IS KNOWN TO BE WRONG and was kept on the user's decision, with the nonlinearity left
# for when the pool is larger. A free per-sqm level per size bin (6 bins for the big types, 3 for
# Lodging/Residential) is not a line: Industrial and Lodging are a step, the smallest bin dearer
# and flat above it; Office rises to about 30,000 sqm and then flattens; Residential is cheaper
# only in its largest bin; Retail is unreadable because the petrol-station bin's building term
# collapses (priced on land alone). Lodging's size also tracks its service tier -- 9 of the 11
# smallest are Limited Service, 16 of the 24 largest Full Service. Any step or knot chosen from
# those bins would be fitted and judged on the same data.
SIZE_IN_M_BY_TYPE = True
SIZE_IN_M_MIN_ROWS = 20

# Per-type exceptions to SIZE_IN_M_MIN_ROWS (user's decision 2026-09-29). Since the per-country split
# Korea's Lodging falls just short of 20 area-basis rows (15.6 share-weighted: parking floors read as
# Industrial), so it lost its size term. Measured in-sample, Korea, 368 rows, one fit: Korea MSLE
# 0.0782 -> 0.0763, MdAPE 15.83% -> 15.39%; the 20 Korean Lodging rows 0.0642 -> 0.0332, MdAPE 18.8% ->
# 11.1%. sz_Lodging -0.52, and the service tiers widen with it (Full Service +0.47 -> +1.84, Select
# +0.39 -> +0.98) -- size and tier move together here, as they did pooled. It holds its sign when rows
# are dropped: -0.51 without the three Seoul trophy sales, -0.32 without the 4 smallest and 4 largest.
# 연면적 per key was tried alongside and added nothing (0.001 once the slope is in). Only Korea
# reaches 15 today; the other countries' Lodging rows are mostly priced per key.
SIZE_IN_M_MIN_ROWS_BY_TYPE: Dict[str, float] = {"Lodging": 15.0}

# One building-rate level per AREA BASIS. ON by the user's decision 2026-09-20.
#
# effective_size coalesces five columns into one `size` (pooled_price_features.AREA_COLUMNS:
# GFA -> GBA -> GLA -> NRA -> NLA) and returns which one it took. Until now m priced all five at
# the same rate, so the same building recorded as 10,000 sqm GFA and as 8,000 sqm NRA read as two
# different per-sqm rates and the 25% gap went into the residual. The retired log-linear arm had
# exactly this term (pooled_price_features.py:316, `b_{basis}` one-hots, now with no caller); the
# builder's model never carried one -- `git log -S` finds no b_GFA / BASIS_IN_M anywhere in history,
# so this is a gap, not a decision that was made and reversed.
#
# Measured in-sample, one fit, row-order seed 42, 697 rows: pool MSLE 0.2310 -> 0.2294 and MdAPE
# 23.9% -> 23.1% for 4 parameters. Korea does not move (0.1195 -> 0.1197) because 296 of its 303
# rows are GFA, the reference. Fitted levels against GFA: GBA 1.08x, GLA 1.06x, NRA 1.01x, NLA 1.33x.
#
# READ THOSE LEVELS AS A COMPOSITION CONTROL, NOT A LOSS FACTOR. Three measurements say the column
# is not cleanly reading the measurement convention its name implies:
#
#   1. They are not monotone. The definitions nest (GFA >= GBA > GLA > NRA > NLA), so the rate must
#      rise as the area gets tighter. GBA 1.08 above NRA 1.01 is backwards, and a real GFA->NRA loss
#      factor of 15-20% would put NRA near 1.2.
#   2. The gap flips sign by country. Mean log residual GFA minus GBA under the previous model:
#      Belgium -0.330, United States -0.319, France +0.134, Japan +0.255. A measurement convention
#      has one sign everywhere.
#   3. There was almost no basis-level bias left to remove: GFA -0.015, GBA +0.021, GLA -0.004,
#      NRA -0.010 against within-basis sd of 0.39-0.66. The effect was already in the model wearing
#      a country's name -- c_<country> absorbs each country's modal basis, and Korea never mixes.
#
# The labels themselves are only partly trustworthy. 44 of 697 rows fill two area columns and 14 of
# those hold the identical number (NRA/GBA is exactly 1.000 on 9 of 11), i.e. the same figure copied
# twice; only gross_floor_area has a source-term check and it is advisory, never stored, never
# blocking. Where the columns do differ they differ a lot: GLA/GFA runs 0.635 to 1.006.
#
# b_GLA in particular is NOT a loss factor. ICSC's GLA excludes anchor-owned boxes, 50-70% of a
# regional mall -- an ownership cut, not core and circulation. A US mall recorded at collateral GLA
# and a Korean 연면적 are different quantities in a way one level cannot reconcile.
#
# The exact form is also known to be approximate: SIZE_IN_M_BY_TYPE makes the building term go as
# size^(1 + beta_T), so the coefficient that would exactly absorb a constant loss factor f depends
# on the row's type, not on f alone. RICS assigns the basis BY USE (offices NIA, department stores
# GIA) for the same reason. Per-type levels are the shape that follows from that; they were not
# taken because the per-(country, type, basis) cells are too thin to fit.
SIZE_BASIS_LEVEL_IN_M = True

# GFA is the reference and gets no column: it is the largest basis (376 of 697 rows), it is what
# Korea and Japan record almost exclusively, and it is the widest area definition, so every other
# level reads as "this basis measures less building than 연면적 does, per unit of price".
SIZE_BASIS_REFERENCE = "GFA"

# A basis needs this many training rows to earn a level; below it the rows fold into the reference.
# UNITS never gets one (is_units already carries it, and is collinear with the u_<country> set) and
# neither does NONE (those rows are land-only with size 0, so m multiplies zero and the coefficient
# would be free).
SIZE_BASIS_MIN_ROWS = 3

# Added 2026-09-13 -- encode a Mixed
# row's type as the floor-area shares of its uses instead of one Mixed dummy.
#
# The cap-rate model and the pricing engine already encode Mixed this way, through
# investor_tools.subtype_taxonomy.compute_type_dummies: each use named in the subtype
# ("Office + Data Center") lights up its parent type by area share, taken from
# data/reference/mixed_use_area_splits.json by name or address, or split equally when the
# asset has no entry. This model one-hot encoded the label instead, so L7 강남타워 (hotel
# 0.70, office 0.30) and a Korean retail-office building shared a single Mixed coefficient.
#
# With the switch on, a Mixed row loads t_<parent> with its shares; the reference type, the
# first label alphabetically (Industrial), takes whatever the listed shares leave, so 60
# Hudson at data centre 0.905 / office 0.095 reads as mostly Industrial. t_Mixed stays only
# if some Mixed row names no use the taxonomy knows. Subtype and other type-specific terms take
# the same shares (SUBTYPE_PARENT_TYPE). The pricing engine passes name and address so an asset
# prices on the same shares it would have trained on.
#
# MEASURED 2026-09-13 with data centres still inside Industrial and before the type-specific terms
# were nested (L7 강남타워 carried no revpar_unknown then), out-of-fold, 5 folds x 20 seeds,
# 564 rows: pooled +0.13 points (11 of 20 seeds better), i.e. no change, while 8 of the 10 Mixed
# rows improved on their own median error -- all five Korean retail-office rows, L7 강남타워
# 16.2% -> 9.3%, Marignan and 131-01 39th Avenue. The two that worsened were the carrier hotels,
# 60 Hudson 53.4% -> 64.6% and One Wilshire 40.1% -> 50.9%, because their data-centre share landed
# on the Industrial reference, which is the logistics level; that is why DATA_CENTER_OWN_TYPE
# exists. On by the user's decision: Mixed is a placeholder label, not a type, and a Mixed row is
# always spread across the sectors it contains.
MIXED_AREA_WEIGHTED = True

# Every row's type shares by the floor area each use takes, not by its one label (user's decision
# 2026-10-15: "학습할 때는 유형별로 면적 비율대로 인코딩해야"). The areas are the register's 층별개요 per use
# (USE_AREA_COLUMNS, collect_building_register --uses): an office tower's podium shops are Retail, its 오피스텔
# floors Residential. The garage and common space are in no use (the garage enters through parking_area at its
# share of 연면적, PARKING_AS_INDUSTRIAL_SHARE) and other_area (clinics, schools, ...) leaves the denominator,
# so the named uses split the row. A row keeps its label's share where the areas are absent -- the register
# did not place the site -- and always for 구분소유 (the register describes the whole building, the floors
# bought are the label's use), petrol stations and land-only rows (the label says it all) and data centres
# (their own type and terms). Before this a label was 100% one type: of the Korean Office rows the register
# covers, the median is 94% office and the mean 83% office / 14% retail, and 종로타워 alone, labelled Mixed
# from the same register, had its retail priced apart. Frozen per bundle (spec.use_area_shares).
#
# Measured 2026-10-15 on Korea, one in-sample fit at seed 42, on the 438 transactions, all on the same rebuilt
# data (garage areas filled, 종로타워's unsourced 2018 renovation cleared and its label Office): label shares
# 0.1353, these shares 0.1409 (Office rows 0.1476 -> 0.1612, Lodging 0.1674 -> 0.1921 -- a hotel's restaurants
# and banquet floors and an office's podium cafés take the Retail rate the department stores and marts set);
# with a non-Retail building's retail floors read as its own use instead, 0.1357. The user chose these
# shares as registered all the same (2026-10-15): the encoding states what the building is, and a rate that
# fits podium retail is for the model to learn, not for the encoding to hide.
USE_AREA_SHARES = True
USE_AREA_COLUMNS: Dict[str, str] = {
    "Office": "office_area", "Retail": "retail_area", "Lodging": "lodging_area",
    "Residential": "residential_area", "Industrial": "industrial_area",
}

# Whether data centres get their own main type. OFF: they stay an Industrial subtype, the raw
# convention (investor_tools/subtype_taxonomy and the REIT asset display), and price on the
# Industrial share plus the nested st_Data Center term (EXTRA_OWN_SUBTYPES, SUBTYPE_PARENT_TYPE).
# With this on, a row whose type or subtype names a data centre loads its own t_Data Center
# column instead of the Industrial reference, and a Mixed row's data-centre share moves out of
# Industrial into the same column. The flag is frozen on the spec so inference encodes the way
# training did.
#
# MEASURED 2026-09-13, both structures nested per SUBTYPE_PARENT_TYPE, 20 row orders x 5 folds on
# 564 rows. Median absolute percentage error, own type vs Industrial subtype, and how many of the
# 20 orders own type won:
#
#                                  fit on all rows            held out
#   all                    564     21.90 vs  22.72  19/20     23.84 vs  24.40  15/20
#   KR Industrial, not DC   76     16.20 vs  18.27  20/20     16.48 vs  18.08  17/20
#   분당 IDC                 3    107.08 vs 102.48   5/20    128.40 vs 130.84  13/20
#   DC outside Korea         6     38.77 vs  37.27   5/20     49.21 vs  46.18   6/20
#   US                     180     31.06 vs  31.35  15/20     33.99 vs  33.01   5/20
#
# The structures differ in one place: inside Industrial the three 분당 IDC deals enter the Korean
# Industrial 건폐율 term, and that coefficient flips from +0.58 to -0.09. The data-centre
# coefficient itself barely moves, 0.71 against 0.69. Off by the user's decision with these
# numbers in hand: data centres stay an Industrial subtype, with the carrier-hotel term nested
# under it (CARRIER_HOTEL_FLAG_IN_M).
DATA_CENTER_OWN_TYPE = False
DATA_CENTER_TYPE = "Data Center"

# Subtype terms nest inside their main type (user decision 2026-09-13). For each main type a row
# carries share x (type coefficient + the coefficients of the subtypes it names), i.e.
# is_industrial x (is_logistics x b_logistics + is_datacenter x b_datacenter + ...). The share is 1
# on a single-use row's own type and the floor-area split on a Mixed row (MIXED_AREA_WEIGHTED), so
# 60 Hudson, whose floor area is 0.905 data centre, carries 0.905 of the data-centre term:
# t_Data Center with DATA_CENTER_OWN_TYPE, or st_Data Center under the Industrial share without
# it. A subtype named on a row of another main type contributes nothing, so 라포르테블랑서현
# 제2주차장 (Industrial / Automotive) takes no gas-station term. The other type-specific terms
# follow the same rule: the Lodging RevPAR and tier columns scale with the Lodging share, so L7
# 강남타워 (hotel 0.704, no RevPAR) carries 0.704 of revpar_unknown, and bcr_Industrial scales
# with the Industrial share.
#
# The taxonomy has no parent for Automotive, the gas-station subtype, so it is stated here. Other
# names fall back to investor_tools.subtype_taxonomy; a subtype with no known parent is not scaled.
SUBTYPE_PARENT_TYPE: Dict[str, str] = {"Automotive": "Retail", DATA_CENTER_TYPE: "Industrial",
                                       "Department Store": "Retail", "Hypermarket": "Retail", "Outlet": "Retail",
                                       "Water Treatment Center": "Industrial",
                                       "Multifamily": "Residential", "Co-living": "Residential"}

# Carrier-hotel term, read from CARRIER_HOTEL_COLUMN (ComparableTransaction.is_carrier_hotel,
# migration 0109). ON by the user's decision 2026-09-13. It nests under the data-centre subtype the
# way that subtype nests under Industrial: share of the parent type x has a data-centre use x flag,
# so 60 Hudson carries 0.905 of it and a flagged row with no data-centre use carries nothing. A
# null flag means nobody checked and reads as 0. Two buildings carry it (60 Hudson, One Wilshire),
# and it was not measured on its own: the run that would have was stopped once the user settled
# the structure. Data-centre tier is deliberately not in the model. Every tier on record is 3, so
# it cannot vary, and the user chose to leave it out for now.
CARRIER_HOTEL_FLAG_IN_M = True
CARRIER_HOTEL_COLUMN = "is_carrier_hotel"

# Data-centre market segment in m, read from DATA_CENTER_SEGMENT_COLUMN
# (ComparableTransaction.data_center_segment, migration 0118): who actually uses the building --
# hyperscale (a cloud/platform company taking 4 MW or more), wholesale (anyone else on data halls
# or MW blocks) or retail (many customers on racks/cages; carrier hotels are retail). ON by the
# user's decision 2026-09-18.
#
# The three are one-hots that REPLACE st_Data Center, nested exactly where it was: share of the
# parent type x has a data-centre use x segment. A data-centre row whose segment was never
# established keeps st_Data Center instead (make_spec keeps that column only while such rows
# exist), so "not checked" prices at the old undifferentiated data-centre level rather than
# silently losing the data-centre premium altogether.
#
# MEASURED 2026-09-17, out-of-fold, 5 folds x 5 row orders on 593 rows, against the shipped
# model, with dc_master_lease measured on top (MASTER_LEASE_FLAG_IN_M). Change in MdAPE points
# and how many of the 5 orders beat the shipped model:
#
#                            n      off   segments    + master lease
#   all                    593    28.30   +0.09 (2)   +0.18 (2)
#   data centres (bldg)     18    49.95   +2.46 (2)   -6.11 (4)
#   Industrial, not DC     136    27.02   -1.31 (5)   -1.64 (5)
#   US                     196    35.12   +1.06 (1)   +0.72 (2)
#   KR                     304    21.42   -0.99 (5)   -1.05 (5)
#
# Read it as: the pool does not move, Korea and non-DC Industrial improve in every order (the
# three 분당 IDC rows stop dragging the Korean Industrial coefficients), and among the data
# centres the segments alone are worse until the master-lease flag is added. The fitted building
# multipliers over the logistics reference are hyperscale x4.0, wholesale x2.1, retail x1.7, with
# carrier hotel x2.5 on top of retail. The known cost is Vadata-Ashburn, an AWS powered shell
# that is one of only three hyperscale buildings in the frame: hold it out and the hyperscale
# coefficient is fitted on the other two, and its own error goes from 142% to 342%. The user
# turned both on with these numbers in hand; revisit when the hyperscale count grows.
DATA_CENTER_SEGMENT_IN_M = True
DATA_CENTER_SEGMENT_COLUMN = "data_center_segment"
DATA_CENTER_SEGMENTS: Tuple[str, ...] = ("hyperscale", "wholesale", "retail")
DATA_CENTER_SEGMENT_MIN_ROWS = 1

# Operator master lease, read from MASTER_LEASE_COLUMN
# (ComparableTransaction.is_operator_master_lease, migration 0118): the whole building is let to
# one company that resells the space and power to other users (Hostway at 분당 IDC, LG CNS at
# 하남 데이터센터 with Kakao as the real user, Equinix at 2020 Fifth Avenue). It is NOT the same
# fact as single tenancy, which top_tenant_area_share already carries: it says the tenant is not
# the end user. ON by the user's decision 2026-09-18, measured in the table above. Nested like
# the carrier-hotel term, and a null flag reads as 0.
MASTER_LEASE_FLAG_IN_M = True
MASTER_LEASE_COLUMN = "is_operator_master_lease"

# EXPERIMENTAL (added 2026-09-18, not yet measured) -- build-to-suit vs. speculative
# development on a Logistics-subtype row, read from BTS_COLUMN
# (ComparableTransaction.is_bts, migration 0117). Supersedes an earlier same-slot attempt,
# is_smart_logistics (PAS/AS-RS/robotic-sortation presence), abandoned the same day: the
# evidence kept turning out to describe the CURRENT TENANT's own operating equipment
# (e.g. 시화MTV: "쿠팡과 LF 모두 자동화 설비에... CAPEX 투자"), which is not a property of
# the building -- it leaves with the tenant at 명도. BTS-ness has no such problem: it is a
# fact about how and for whom the building was originally developed, fixed at construction,
# independent of who occupies it now or what they later install.
#
# Nested under the Logistics subtype exactly where is_smart_logistics was (user's decision
# 2026-09-18, unchanged by the swap): share of the parent type (Industrial) x has a
# Logistics use x flag. "Logistics" already resolves to Industrial through
# subtype_taxonomy's plain token map, no SUBTYPE_PARENT_TYPE entry needed.
#
# Sign is NOT assumed: a BTS asset could carry a premium (built to a sophisticated
# tenant's own spec -- clear height, power, dock configuration) or a discount (concentrated
# single-tenant risk, weaker second-generation-space liquidity if that tenant leaves) --
# ordinary commercial-real-estate priors point in both directions, so this is left for the
# fitted coefficient to reveal rather than assumed here.
#
# A null flag means nobody checked and reads as 0, the same convention every other flag
# column here uses. OFF until measured.
BTS_SUBTYPE = "Logistics"
BTS_FLAG_IN_M = False
BTS_COLUMN = "is_bts"

# Whether leasing vacancy enters m. OFF, measured 2026-09-12 and not worth it.
#
# The column is 74% populated but it does not mean one thing across the pool. On 26 of the
# 40 Lodging rows that carry a value it holds 1 - underwritten HOTEL occupancy, written
# that way between 2026-07 and 2026-09-12 because no occupancy column existed; those rows'
# own calculation_notes say so. So Lodging sits outside the feature entirely -- the hotel
# side is already in the exponent through RevPAR.
#
# Two encodings were tried against the leasing types. Same-frame contrast, six row orders,
# medians:
#
#                  all   has vac   Office   Retail   Industrial   Residential   Lodging
#   off          22.09     21.13    21.24    16.17        20.64         39.48     23.92
#   level        22.38     21.72    22.47    18.71        22.00         38.65     25.02
#   log(1-vac)   22.12     21.43    22.07    16.20        22.16         37.77     23.71
#
# The level form is the wrong shape and the numbers say so: value scales with OCCUPIED
# area, so log(m) wants log(1 - vacancy) with a coefficient near 1, and a level term only
# approximates that for small vacancies. Switching to the log form recovers most of the
# damage -- Retail goes from +2.55 to +0.03 -- but the feature still does not pay: pooled
# is flat at +0.03, Office is +0.82 and Industrial +1.52.
#
# The one consistent gain is RESIDENTIAL, better in both forms (-0.84 level, -1.72 log) off
# the worst baseline in the pool at 39.5%. That is 38 rows with a value, so it is a lead
# rather than a result; gating the feature to Residential is untested.
VACANCY_IN_M = False

# Keep vacancy off Lodging rows, where it is mostly the hotel-occupancy proxy above.
VACANCY_EXCLUDE_LODGING = True

# "level" enters vacancy itself, "log_occupied" enters log(1 - vacancy). The second is the
# economically right shape: value scales with OCCUPIED area, so log(m) should carry
# log(1 - vacancy) with a coefficient near 1, and a level term only approximates that for
# small vacancies. Seven fully-vacant rows make the log infinite, so it is floored.
VACANCY_FORM = "level"
VACANCY_FLOOR = 0.05

# OFF, measured 2026-09-17 and not worth it YET -- whether the country's 10y government bond
# yield enters the TIME factor. See GOVT_BOND_COUNTRY_DEMEAN below for the full measurement:
# every specification tried (joining or replacing the per-country slopes, pooled-mean or
# per-country-demeaned) fit a POSITIVE coefficient, the wrong sign for a discount rate, so this
# stays off pending the real-yield (nominal - inflation) version that comment proposes.
#
# The time factor, not m, on purpose. A discount-rate move rescales the whole price, land
# and building alike; k carries no time term of its own, and exp(t'gamma) multiplies
# k*land + m*size as a whole, so it is the only place that treats both consistently.
#
# "linear" puts the yield itself in the exponent, exp(-beta*rf), a constant semi-elasticity.
# "log_spread" puts -log(rf + GOVT_BOND_SPREAD) there, which is the shape the economics
# gives: value = NOI / (rf + spread), so the same 100bp hurts far more from 0.5% than from
# 4.5%. Plain log(rf) is unusable -- France and Belgium carry negative yields here and
# Japan sits at zero -- hence the additive spread standing in for the unobserved one.
GOVT_BOND_IN_TIME = False
GOVT_BOND_FORM = "linear"
GOVT_BOND_SPREAD = 0.03

# Whether the yield REPLACES the per-country year slopes instead of joining them. They are
# near-collinear by construction: the 2014-2026 trend those slopes fit is mostly the rate
# cycle, so kept together the slope absorbs the rate.
GOVT_BOND_REPLACES_YEAR = False

# MEASURED 2026-09-17, in-sample, four row orders (42/7/123/2024), one fit each -- both
# GOVT_BOND_IN_TIME arms (joining and REPLACES_YEAR) came out WRONG-SIGNED: beta_rf10 landed
# +4.7 to +7.3 in every seed, i.e. exp(+beta*rf) -- price RISING with the yield -- when cap-rate
# theory (value = NOI / (rf + spread)) says it should fall. The pooled MdAPE did improve
# (REPLACES_YEAR beat the shipped model in all four row orders), so the fit is real, just
# pointing at the wrong mechanism: govt_bond_center above centers the yield ONCE over the
# WHOLE POOL, so each country's own average yield LEVEL is still sitting in the design column
# after centering -- Korea averages roughly 3% over the sample, Japan roughly 1%, the US
# roughly 2.5% -- and a shared coefficient fit on that column partly answers "which countries
# happen to have both higher yields and higher prices for unrelated reasons" rather than "what
# happens to a country's OWN price when ITS OWN yield moves". The within-country correlations
# expose exactly this split: log(price) ~ yield is -0.186 in Korea (295 rows, the theoretically
# correct sign) but the pooled fit still came out positive once the per-country slopes were
# removed under REPLACES_YEAR.
#
# RE-MEASURED 2026-09-17 with this flag on -- the fix above did NOT work. Same four row
# orders, both GOVT_BOND_IN_TIME arms: beta_rf10 stayed positive in all eight fits, if
# anything LARGER than the pooled-mean version (+6.2 to +9.1 under REPLACES_YEAR, vs +4.7 to
# +7.3 pooled) and, under joins, far LESS stable across row orders (+0.65 to +7.8) than
# REPLACES_YEAR's own already-shaky spread -- a red flag for identification on its own. So the
# cross-country pooling story above was not the (whole) explanation: Korea's raw bivariate
# log(price)~yield correlation is negative, but that is a two-variable number with location,
# size, type and appraisal-vs-sale all left uncontrolled: once the rest of the model's terms
# are fit, the RESIDUAL relationship this coefficient actually measures is free to carry a
# different sign than the raw correlation, country-demeaned or not, and evidently does.
#
# Leading suspect now: nominal yield is very likely the wrong variable for a REAL asset. Cap-
# rate theory prices a real asset off a REAL discount rate; 2022-2024 saw nominal yields AND
# inflation rise together, so the real (yield - inflation) move could easily have been small or
# reversed while the nominal move was large -- which would make a NOMINAL yield term pick up
# whatever nominal/inflation-driven price appreciation coincided with the hiking cycle instead
# of the discount-rate effect it was meant to isolate. CPI series are already cached for the
# cap-rate model's own risk-free/inflation lookups (reit_pricing_engine._load_cpi_lookup) --
# a real-yield version costs no new data collection, only a different transform of what is
# already fetched, and is untried.
#
# Until something re-measures sign-correct, GOVT_BOND_IN_TIME stays off no matter which of
# these sub-flags is set -- an improved MdAPE on the wrong sign is not a result, because it
# would extrapolate backwards the day a country's rate cycle turns.
GOVT_BOND_COUNTRY_DEMEAN = False

# Note for whenever this ships: the pricing engine's one-row frame carries country and a
# reference date but no yield, so the lookup has to be wired there too or every REIT asset
# silently prices at the reference yield.
GOVT_BOND_COLUMN = "govt_bond_10y_yield"

# EXPERIMENTAL (added 2026-09-17, not yet measured) -- whether supply_demand_tier enters
# the TIME factor rather than m.
#
# The time factor, not m, on the same reasoning GOVT_BOND_IN_TIME already states: this is
# a market-cycle / cap-rate-compression signal (docs/MARKET_SUPPLY_DEMAND_CLASSIFICATION.md
# -- tighter than normal compresses the rate, looser expands it), not a hedonic property of
# the building the way temp_control or RevPAR are. A cap-rate move rescales land and
# building alike, and exp(t'gamma) is the one place that already treats both consistently;
# putting it in m instead would let a tight market reprice the building term only, leaving
# the land term untouched, which has no economic basis.
#
# ONE shared coefficient across every country/city/type, not one per cell -- the same
# simplification is_appraisal and is_strata already make. The COLUMN keeps full
# (country, city_key, type, year) resolution (attach_supply_demand_tier, keyed off the
# canonical SupplyDemandTierReference lookup create_training_dataset and the live pricing
# engine already share), only the fitted SENSITIVITY beta is pooled. Splitting beta by
# country, the way the year slopes are, is future work if a pooled beta measures well
# first -- see EXPRESSWAY_BY_TYPE's "m" arm for why an ungated split is a real risk (a
# thin country's coefficient leaking into the others) rather than a free upgrade.
#
# NaN (unresearched cell) reads as SUPPLY_DEMAND_TIER_NEUTRAL, i.e. (tier - center) = 0,
# i.e. exp(0) = 1 -- an unresearched row gets no time-factor adjustment, the same
# no-opinion convention the cap-rate model already uses for this column.
#
# OFF until measured. Note for whenever this ships: the pricing engine's one-row frame
# needs supply_demand_tier resolved the same way (supply_demand_tier_for, the row's own
# valuation-year cell) or every REIT asset silently prices at the neutral tier -- the same
# gap GOVT_BOND_COLUMN's note above flags for the yield.
SUPPLY_DEMAND_TIER_IN_TIME = False
SUPPLY_DEMAND_TIER_COLUMN = "supply_demand_tier"

# EXPERIMENTAL (added 2026-09-18, not yet measured) -- ease_of_development (one of the
# four CBRE/Caliber dimensions that derive city_tier -- see
# docs/LOCATION_PROXY_CLASSIFICATION.md) as a SECOND time-column, run alongside or in
# place of supply_demand_tier for a direct comparison.
#
# This is a WEAKER economic fit than supply_demand_tier's own case for sitting here.
# supply_demand_tier is explicitly a dated, YEAR-VARYING cap-rate-compression signal --
# the same kind of thing GOVT_BOND_IN_TIME already argues belongs in the time factor,
# not m, because it rescales land and building together for a reason that has nothing to
# do with either's physical characteristics. ease_of_development is the opposite kind of
# variable: a STRUCTURAL, slow-moving city attribute (docs/LOCATION_PROXY_CLASSIFICATION.md
# says city_tier itself "barely moves year to year") that in every other respect already
# lives in _location_block alongside city_tier/population_1km, entering k always and m
# under LOCATION_IN_M. Putting it in the time factor instead answers a narrower, more
# artificial question -- "does this row's OWN cell (Difficult/Moderate/Easier), rescaling
# price the same multiplicative way a market-cycle or interest-rate term would, carry
# information beyond what city_tier/population_1km already contribute in the location
# block" -- rather than the more natural "does a location's development difficulty explain
# unit land or building value." Kept here, in the same slot as supply_demand_tier and not
# in the location block, specifically because the user's ask was a same-slot comparison
# (with vs. without vs. supply_demand_tier replaced by it) -- a fair three-way test needs
# both terms to compete for the same coefficient, not sit in structurally different places
# where "which one wins" would not be answerable.
#
# NaN (no CityTierReference row, or the field unset) reads as
# EASE_OF_DEVELOPMENT_NEUTRAL, i.e. (code - center) = 0, i.e. exp(0) = 1 -- no adjustment,
# the same no-opinion convention supply_demand_tier uses.
EASE_OF_DEVELOPMENT_IN_TIME = False
EASE_OF_DEVELOPMENT_COLUMN = "ease_of_development"
# Difficult=1, Moderate=2, Easier=3 (attach_ease_of_development's own coding); centred on
# Moderate, the middle category, mirroring supply_demand_tier's neutral-at-the-midpoint
# convention rather than an empirical mean.
EASE_OF_DEVELOPMENT_NEUTRAL = 2.0

# Rent regulation (user's decision 2026-09-27): a 공공지원민간임대주택 is let at a regulated first rent
# (시세 95% 이하), to eligible tenants, with rises capped at 5%/yr, and cannot be sold until its
# 의무임대 ends -- so it prices below the same building unencumbered. 더샵 부평센트럴시티 is the case:
# its 2017 purchase was 74% of the market appraisal made the same month, and the model with no such
# term priced its 2025 appraisal at 1.42x. A WHOLE-PRICE multiplier like is_appraisal, because the
# restriction cuts the income of land and building together while 공시지가, which the land term rests
# on, knows nothing of it:
#
#     price *= exp(gamma * s),   s = min(years of 의무임대 left at the row's date, H) / H
#
# s falls to 0 as the obligation runs out -- what a DCF of the capped rents says: the discount is the
# present value of the rents forgone before the building can be let and sold at market, and it
# vanishes once it can. H = RENT_RESTRICTION_HORIZON_YEARS, the current statutory 의무임대 (10 years).
#
# Only RENT_RESTRICTION_KINDS count. 장기일반민간임대주택 is NOT one (user's decision, same day): its
# first rent is set at market and the 5% cap rarely binds -- 디어스 판교, registered 민간임대주택 per its
# 등기부, prices at 0.98x its appraisal with no term. The column is added per country only when the
# frame holds both restricted and unrestricted rows (like is_appraisal), so a country with none fits
# exactly as before. The pricing engine's own frame does not carry the ReitAsset columns (ORM-only,
# like data_center_segment); the display estimates read them (asset_price_estimates).
RENT_RESTRICTION_KINDS = ("public_support",)
RENT_RESTRICTION_HORIZON_YEARS = 10.0
RENT_RESTRICTION_COLUMN = "rent_restricted"

# Countries whose rows never carry the term (user's decision 2026-09-27, the same day it was added).
# Korea is off because the discount was measured directly and is close to nothing: 더샵 부평's 공공지원
# block, appraised at 7.64M 원/전용㎡ on 2025-12-31, sits 2.7% below the 조합원 units of the same
# complex traded 2025-07..2026-03 (RTMS, mix-weighted 7.85M; -2.4% to -3.5% across windows), i.e.
# gamma ~ -0.06 -- about the 1% of value that 95%-of-시세 rents for 4.5 more years are worth. And the
# term rests on that one row: once single 조합원 units joined the pool the new Residential size slope
# was extrapolated from a 123㎡ unit to the 475,459㎡ block, and gamma absorbed the gap at +0.8 (a 43%
# PREMIUM for 공공지원), the opposite of the measurement. The columns stay recorded on the rows.
RENT_RESTRICTION_OFF_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)

# 구분소유 scale term split by use (user's decision 2026-09-27). An apartment is owned by the unit as a
# matter of course, so a unit carries little of the discount that buying a few floors of an office tower
# does (no control of the building, one owner among many). One pooled is_strata mixed the two once the
# 더샵 부평 조합원 units (1813-1821) joined 10 non-residential Korean strata rows. MEASURED the same day,
# in-sample, Korea, 872-row pool: is_strata -0.190 -> Residential -0.053 / other -0.238; Korea MdAPE
# 15.85% -> 15.79%, MAPE 21.02% -> 20.97%, the 359 rows that predate the units 16.29% -> 15.87%; other
# countries unchanged. A row is split by its Residential floor-area share (Mixed rows carry both).
# Bundles saved before this carry "is_strata", which build_time_matrix still reads.
STRATA_BY_RESIDENTIAL = True
STRATA_RESIDENTIAL_COLUMN = "is_strata_residential"
STRATA_OTHER_COLUMN = "is_strata_other"

# 구분소유 discount on the LAND in an anchored country (user's decision 2026-10-13). What a strata owner
# lacks is control of the land, not the use of its floors: the 대지권 cannot be sold apart from the unit
# (집합건물법 제20조) and a rebuild needs 4/5 of the owners and of the votes (제47조), so the smaller the
# share it owns, the less of the land's value it can realise. A non-residential strata row's 공시지가
# multiple is therefore a + b x (1 - owned share) -- column lp_strata_<country> -- in place of the
# whole-price is_strata_other, which cut a building-heavy office floor as hard as a land-heavy shop floor
# and cut an outlet owned 80-95% as hard as three shop units. See strata_unowned_share for the share.
# MEASURED 2026-10-13, Korea, in-sample, seed 42, one parameter either way: MSLE 0.0715 -> 0.0693, the
# 10 non-residential strata rows 0.426 -> 0.336, b = -0.969 (a 50% owner's 대지권 at 0.88x 공시지가
# against 1.37x for a whole parcel). A 4/5 step in place of the proportional form scored 0.0696 / 0.339,
# sat 2001아울렛 분당점 (0.797) on the wrong side of it, and would need the owner head-count the law also
# counts, which the data does not carry. The 라포르테블랑서현 parking floors stay over-priced either way
# (-1.46 -> -1.44): their building alone prices above the deal, a parking-use problem, not a land one.
# An unanchored country keeps is_strata_other (its k has no 공시지가 to scale); residential strata
# (apartment units) keep is_strata_residential. Korea only (STRATA_LAND_COUNTRIES): Japan's law has the
# same shape (区分所有法 第22条, 第62条) but its pool holds ONE non-residential strata row (653), whose
# coefficient is that row's own fit in either form -- and the land form came out the wrong way round
# (+1.71, a premium for the share not owned), so Japan keeps its whole-price is_strata_other.
#
# With the land term NOT anchored (LAND_PRICE_ANCHOR off, the default since 2026-10-13) there is no published
# price to scale, so the same discount multiplies the location-built unit land price instead:
# k x (1 + c x (1 - owned share)), c fitted per country (strata_factor; user's decision 2026-10-13). The
# multiplier is floored at 0, so no value of c can make a land price negative.
STRATA_LAND_TERM = True
STRATA_LAND_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)
STRATA_LAND_COLUMN_PREFIX = "lp_strata_"


def strata_unowned_share(frame: pd.DataFrame, spec: "BuildersModelSpec") -> pd.Series:
    """1 - owned share on a non-residential 구분소유 row, 0 on every other row (STRATA_LAND_TERM).

    Owned share is owned_gross_floor_area / gross_floor_area -- votes follow 전유면적 -- else
    owned_land_area / land_area; a strata row recording neither counts as wholly owned. A Mixed row is
    weighted by its non-residential share, the same split is_strata_other uses.
    """
    strata = (_num(frame, "is_strata") == 1).astype(float)
    shares = _type_shares(frame, _effective_type(frame, spec.data_center_own_type), spec)
    residential = shares["Residential"] if "Residential" in shares.columns else 0.0
    gfa, owned = _num(frame, "gross_floor_area"), _num(frame, "owned_gross_floor_area")
    land, owned_land = _num(frame, "land_area"), _num(frame, "owned_land_area")
    share = (owned / gfa).where((gfa > 0) & (owned > 0))
    share = share.fillna((owned_land / land).where((land > 0) & (owned_land > 0)))
    return strata * (1.0 - residential) * (1.0 - share.fillna(1.0).clip(0.0, 1.0))


def strata_factor_design(frame: pd.DataFrame, spec: "BuildersModelSpec") -> np.ndarray:
    """(rows x spec.strata_factor_countries): each column the share not owned on that country's rows, 0 elsewhere."""
    if not spec.strata_factor_countries:
        return np.zeros((len(frame), 0))
    unowned = strata_unowned_share(frame, spec).to_numpy(dtype=float)
    country = (frame["country"].astype("string").str.strip() if "country" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
    return np.column_stack([unowned * (country == c).fillna(False).to_numpy(dtype=float)
                            for c in spec.strata_factor_countries])


def strata_land_multiplier(frame: pd.DataFrame, spec: "BuildersModelSpec") -> np.ndarray:
    """Per row, what an unanchored country's unit land price is multiplied by: 1 + c x (1 - owned share) on its
    non-residential strata rows (STRATA_LAND_TERM), floored at 0; exactly 1 on every other row."""
    if not spec.strata_factor_countries:
        return np.ones(len(frame))
    c = np.asarray([float(spec.strata_factor.get(name, 0.0)) for name in spec.strata_factor_countries])
    return np.maximum(1.0 + strata_factor_design(frame, spec) @ c, 0.0)


def rent_restriction_share(frame: pd.DataFrame) -> pd.Series:
    """s in [0, 1] per row: the share of RENT_RESTRICTION_HORIZON_YEARS of regulated renting left
    at the row's own date (contract_date, else closing_date, else `date` -- a REIT asset's valuation
    date). 0 for any other kind, a missing end date, a missing row date, an obligation already over,
    or a row of a RENT_RESTRICTION_OFF_COUNTRIES country."""
    kind = frame["rent_restriction"].astype("string").str.strip() if "rent_restriction" in frame.columns         else pd.Series(pd.NA, index=frame.index, dtype="string")
    end = pd.to_datetime(frame["rent_restriction_end"], errors="coerce", format="mixed")         if "rent_restriction_end" in frame.columns else pd.Series(pd.NaT, index=frame.index)
    when = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    for column in ("contract_date", "closing_date", "date"):
        if column in frame.columns:
            when = when.fillna(pd.to_datetime(frame[column], errors="coerce", format="mixed"))
    years_left = (end - when).dt.days / 365.25
    share = (years_left / RENT_RESTRICTION_HORIZON_YEARS).clip(lower=0.0, upper=1.0)
    counted = kind.isin(RENT_RESTRICTION_KINDS).fillna(False)
    if "country" in frame.columns:
        counted &= ~frame["country"].astype("string").str.strip().isin(RENT_RESTRICTION_OFF_COUNTRIES).fillna(False)
    return share.where(counted, 0.0).fillna(0.0).astype(float)


def lending_appraisal_flag(frame: pd.DataFrame) -> pd.Series:
    """1.0 on an appraisal row whose lending_purpose is 1, else 0 (a missing column or value counts as 0).
    See LENDING_APPRAISAL_COUNTRIES."""
    appraisal = _num(frame, "appraisal").fillna(0.0).eq(1)
    lending = _num(frame, "lending_purpose").fillna(0.0).eq(1)
    return (appraisal & lending).astype(float)

# Added 2026-09-18, replacing the "flat" fallback TIME_COUNTRY_MIN_ROWS shipped with the
# same day: a country below that row threshold gets no FREE yx_<country> slope (make_spec
# still refuses to let 9-18 rows buy an unconstrained fit -- see the France +44%/yr
# incident documented there), but "no adjustment at all" was rejected as the fallback in
# turn, on the same logic pooling into one "rest of world" slope already failed by
# (+26.1%/yr, TIME_COUNTRY_MIN_ROWS's own comment): a market that is too thin to fit is
# not a market with zero drift either. This is the middle path -- a HARD-CODED annual
# rate, sourced externally rather than fit from the country's own (too few) rows, so the
# number reflects the actual national market instead of either an overfit slope or a
# silent assumption of no price movement at all.
#
# Nominal, nationwide, long-run annualized commercial real-estate price growth, each
# independently researched and adversarially verified against a real published index
# (2026-09-18):
#
# - France 2.0%: Banque de France's national Commercial Property Price Indicator
#   (offices/shops/warehouses, whole country), disseminated via the BIS (dataflow
#   BIS:WS_CPP) -- a genuinely commercial, national, transaction-based series. Raw CAGR
#   over its full history (2010 Q1-2021 Q2, the series was discontinued after that) is
#   2.17%/yr; shaded down to 2.0% using MSCI France's separately-reported 2022-2024
#   capital-return prints (-1.47%, ~-10 to -12%, weak recovery) to acknowledge the real
#   post-series correction the BIS index does not capture.
# - United Kingdom 2.8%: MSCI/IPD UK Annual Property Index, All Property, Capital
#   Growth sub-index (income excluded, matching a price/capital-value rate). CAGR from
#   the published index level, Dec 1980 (=100) to Oct 2015 (259.99), a 35-year span
#   crossing multiple full UK property cycles. Cross-checked against MSCI's own
#   decade-average total-return figures through the 2020s net of a typical ~5-6%/yr
#   income yield, landing in the same ~2.7-2.9%/yr band.
# - Belgium 2.5%: NOT Belgium's own data. Every national commercial-property series
#   was checked and confirmed absent for Belgium -- it is missing from the BIS
#   commercial-property country inventory, a direct ECB RESC SDMX query returns zero
#   series for REF_AREA=BE under any dimension, Eurostat's experimental commercial
#   indicator doesn't cover it, and MSCI does compile a Belgium Annual Property Index
#   but its return figures are subscription-only. The only verifiable FREE Belgian
#   series is the national RESIDENTIAL price index (BIS/Statbel, FRED QBEN628BIS,
#   1970-2025), whose CAGR is 5.4%/yr -- but residential and commercial capital growth
#   are different quantities, and 5.4% sits well above both verified commercial
#   neighbors above, consistent with residential structurally outrunning commercial
#   appreciation in mature Western European markets over the long run (the same pattern
#   the France/UK commercial numbers show against typical residential indices for those
#   countries). Given no commercial-specific number is obtainable at any price, the
#   user's explicit call (2026-09-18) was to anchor Belgium to its two verified,
#   comparable, mature-market commercial neighbors instead of its own mismatched
#   residential proxy: 2.5% is the midpoint of France (2.0%) and the UK (2.8%).
#
# Full method/period/evidence-url detail for all three: FIXED_TIME_RATES_SOURCES below.
#
# A rate here is used ONLY for a country make_spec has excluded from time_columns (below
# TIME_COUNTRY_MIN_ROWS) -- never on top of a learned slope, and never for a country that
# later grows past the threshold (make_spec drops it from fixed_time_rates the moment it
# gains its own yx_<country> column, so there is exactly one source of time-drift truth
# per country at any given row count). A country with no entry here AND below threshold
# still falls back to flat (gamma absent, exp(0)=1) -- the safe default this dict overrides
# only where the research above backs a specific number.
FIXED_TIME_RATES: Dict[str, float] = {
    "France": 0.020,
    "United Kingdom": 0.028,
    "Belgium": 0.025,
}
FIXED_TIME_RATES_SOURCES: Dict[str, str] = {
    "France": (
        "Banque de France national Commercial Property Price Indicator (offices/shops/"
        "warehouses, whole country) via BIS dataflow WS_CPP; CAGR 2.17%/yr over "
        "2010Q1-2021Q2 (index 100->127.27), shaded to 2.0% for the undocumented "
        "2022-2024 correction seen in MSCI France's capital-return prints. "
        "https://data.bis.org/topics/CPP"
    ),
    "United Kingdom": (
        "MSCI/IPD UK Annual Property Index, All Property, Capital Growth sub-index; "
        "CAGR 2.78%/yr over Dec1980-Oct2015 (index 100->259.99), cross-checked against "
        "decade-average total return net of income yield through the 2020s. "
        "https://www.msci.com/our-solutions/real-estate/performance-benchmarks"
    ),
    "Belgium": (
        "No commercial-specific Belgian series exists in BIS/ECB RESC/Eurostat, and "
        "MSCI's Belgium Annual Property Index return data is subscription-only -- "
        "confirmed absent by direct query, not merely unsearched. Belgium's only free "
        "series is a RESIDENTIAL index (BIS/Statbel via FRED QBEN628BIS, 1970-2025, "
        "CAGR 5.4%/yr), rejected as a commercial proxy for sitting well above both "
        "verified commercial neighbors. Rate used instead: midpoint of France (2.0%) "
        "and UK (2.8%), the user's explicit choice (2026-09-18) over both the "
        "residential number and a flat 0% fallback."
    ),
}

# Per-type time slopes (user's decision 2026-10-13). One country slope prices every type as if it
# rose with the whole market, so a type that rose more slowly is overpriced at a later valuation date.
# Korea showed it: the SK리츠 gas stations listed for sale in 2026 ask a median 1.21 times what the
# 2021 portfolio allocated to them, while the country slope (+5.3%/yr) put the same span at 1.30,
# and the listing multiplier absorbed the gap at 0.89. A country here adds `yxt_<country>__<group>`
# = centred year x group indicator (build_time_matrix), a deviation from its country slope for each
# group in TYPE_TIME_GROUPS (time_group: the type, gas stations apart from the rest of Retail) with
# TYPE_TIME_MIN_ROWS rows over TYPE_TIME_MIN_YEARS distinct years. Every other type keeps the country
# slope.
#
# Measured 2026-10-13 on Korea, one in-sample fit at seed 42, against the single slope on the same
# rows: MSLE 0.1752 -> 0.1715, MdAPE 22.9 -> 21.6%, listing multiplier 0.893 -> 1.055 (an asking
# premium again). Yearly slopes: Industrial +2.1%, Office +6.6%, Residential +8.2%, Retail +6.7%,
# gas stations +2.3%, the rest (Lodging, Mixed) +8.6%, against +5.4% for one slope. The first arm left
# Retail on the country slope with Lodging and Mixed, and that slope (+7.3%) raised department stores
# and marts 12%; Retail has its own since. The US measured MSLE 0.2626 -> 0.2509 but MdAPE 28.5 ->
# 29.2%, with Industrial at +0.2%/yr against its market, so it stays on one slope. A type whose rows
# sit in one or two years (Korean Residential: 16 of 26 dated 2025-26) is only weakly identified;
# the row and year floors are the guard, and more years of its deals are the remedy.
#
# Korea went back to ONE slope on 2026-10-15 (user's decision: "그냥 단일 시간 지수로 되돌아가"), with the growth
# decay below and its listings out of training, after a day of finer groupings (type by area share, land-only rows
# apart, Retail by size or land intensity, 용도지역 class) each needed a further fix. The cost, measured that day on
# the 438 transactions at seed 42, in-sample: MSLE 0.1379 against 0.1238 for the finest grouping and 0.1334 for the
# type slopes shipped 10-14; the gas stations, flat in their deals, take the country's +4.6%/yr (2019), so the REIT
# gas stations rise 13,428 -> 16,495억 and their six actual sales read +24~65% over (type slopes: +1~34%). One slope
# with gas apart measured 0.1359 with the gas stations intact. The yxt_ columns stay readable for older bundles.
#
# France went the other way on 2026-10-20 (user's decision, after 108 Paris-region office comps -- 91 of them
# Vitura semi-annual appraisals, 2019 to 2026 -- joined 76 mostly logistics rows): one France slope fell from +0.54 to
# -0.16 with the office appraisals' decline and dragged the Amazon last-mile centres down with it. Measured on the
# 184 trained rows at seed 42, in-sample, one fit each: MSLE 0.1633 -> 0.1421 (office 0.132 -> 0.124, logistics
# 0.269 -> 0.234), MdAPE 24.5 -> 20.9%. Caen + Perpignan €26.9M -> €39.0M against the disclosed €37.58M appraisal
# (-28% -> +4%); Crystal Park €502M -> €383M. Office and Industrial each get a slope, every other type keeps the
# country slope.
TYPE_TIME_SLOPE_COUNTRIES: Tuple[str, ...] = ("France",)
TYPE_TIME_GROUPS: Tuple[str, ...] = ("Industrial", "Office", "Residential", "Gas", "Retail")
TYPE_TIME_MIN_ROWS = 20
TYPE_TIME_MIN_YEARS = 3
TYPE_TIME_PREFIX = "yxt_"

# A Mixed row's type slopes by its floor-area split (user's decision 2026-10-15). With this on, a spec's yxt_
# columns read a Mixed row as the same area shares the building term reads (_type_shares, MIXED_AREA_WEIGHTED):
# an Office+Retail row is half on the Office slope and half on the Retail one instead of all on the country slope.
# Every other row keeps its own group (a gas station stays Gas). Frozen per bundle (spec.type_time_area_weighted),
# so a bundle written before reads Mixed rows by label as it trained.
#
# Measured 2026-10-15 on Korea, one in-sample fit at seed 42, listing rows out (LISTING_EXCLUDED_COUNTRIES), on the
# 438 transactions: MSLE 0.1317 -> 0.1310 with the growth decay below, 0.1324 -> 0.1312 without. Adding the cached
# 층별개요 floor areas for 48 more building rows fitted worse (0.1313), so the split stays the one the building term
# already uses. With the Mixed rows off it, the country slope is the Lodging rows' own (about +2%/yr against +5.5%).
TYPE_TIME_AREA_WEIGHTED = True

# Korea's Retail slope by how land-heavy the building is (user's decision 2026-10-15). Two parts, measured together.
#
# 1. LAND_ONLY_TIME_GROUP: a land-only row (a redevelopment purchase, no building) gets its own slope group,
#    yxt_<country>__Land, instead of its label's. It is there to keep those rows from setting another group's slope,
#    not to estimate a land index, so it is added whenever the country has land-only rows over TYPE_TIME_MIN_YEARS
#    years, whatever their number (Korea: 19, below the 20-row floor). Korea's +7.9%/yr Retail slope had come mostly
#    from early rows: one 177㎡ 광주 storefront sold in 2011, 2014 and 2016, and land-only lots typed Retail (16.5㎡
#    충무로 2012, 501㎡ 울산 2013).
# 2. RETAIL_INTENSITY_TIME_COUNTRIES: yxi_<country>__Retail = the slope's year x the row's retail floor share
#    x (log(land_area / gross_floor_area) - its mean over the country's building rows), so a retail part rises faster
#    the more of its building's value is land. The share is 1 on a Retail row, the area split on a Mixed row (an
#    Office+Retail tower's retail floors follow that tower's own land intensity), 0 otherwise; a gas station is not
#    Retail here. A retail part with no land or floor area is NaN -- no price.
#
# Why land intensity: small storefronts are about 70% land in the model and rose fast; department stores, marts
# and outlets are 15-45% land and all rose slowly alike. 2012's 의무휴업 binds marts, not department stores, so it
# does not fit that pattern. Measured 2026-10-15 on Korea, one in-sample fit at seed 42, on the 438 transactions,
# from the shipped f5eceb43f (0.1310): Land group alone 0.1275; with Retail's slope by log size 0.1251; by log
# land/GFA on Retail rows 0.1236, on the retail floor share 0.1238 (this). The same term shared by every type fitted
# 0.1272, so it stays Retail's. Retail's 2019 growth then runs about +3% at land/GFA 0.2, +10% at 0.5, +16% at 1.0;
# under about 0.12 it turns negative. REIT retail against stored appraisals moved +40% -> +5% (median |log| 0.355
# -> 0.138). The fast side rests on few rows -- chiefly that one storefront.
#
# Both switched OFF the same day with the type slopes (see TYPE_TIME_SLOPE_COUNTRIES). Two things had shown first:
# five REIT retail assets sit above the training retail land/GFA maximum (0.92) -- N-Square 1.38, four 코람코
# single-tenant buildings 1.13-1.88, large suburban sites -- and the term extrapolated them +47~75%; and log size in
# place of land intensity fitted marginally better (0.1235) without that.
LAND_ONLY_TIME_GROUP = False
LAND_TIME_GROUP = "Land"
RETAIL_INTENSITY_TIME_COUNTRIES: Tuple[str, ...] = ()
INTENSITY_TIME_PREFIX = "yxi_"

# A growth rate that decays (user's decision 2026-10-15): for a country here the slope columns (yx_, yxt_, yxz_, yxi_)
# carry (1 - exp(-rate x (year - year_center))) / rate / YEAR_SCALE in place of the centred year, so the yearly
# growth is g x exp(-rate x (year - year_center)) -- faster before the centre, slower after. One rate per country,
# shared by its groups, LEARNED by fit() with the other coefficients (bounded to TIME_DECAY_BOUND) and frozen in the
# bundle (spec.time_decay_rates); a bundle without one is a straight line.
#
# Measured 2026-10-15 on Korea, seed 42, in-sample. Profiled on a grid first: 0.05 was best for every grouping tried
# (type, type by area share, zone class, zone with gas apart), with or without the listing rows; on the 438
# transactions with listings out, type 0.1324 -> 0.1317, type by area share 0.1312 -> 0.1310. The 2026-09-26 test
# found no decay (a squared term of +0.012); it shows once the flat gas stations have their own slope. On the one
# slope Korea went back to the same day: straight 0.1390, 0.05 fixed 0.1379, learned 0.0529 with the same 0.1379
# (the slope +4.6%/yr in 2019, +3.2% in 2026); the user chose learned so the rate follows the rows as they change.
TIME_DECAY_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)
TIME_DECAY_BOUND = 0.5

# Countries whose LISTING rows (asking prices, see is_listing in build_time_matrix) stay out of training
# (user's decision 2026-10-15: "매물은 실제 데이터가 아니니까"). builders_eligible drops them. Korea's 37 listings
# are all gas stations; left out, the 438 transactions fitted better (type slopes 0.1334 -> 0.1324), the REIT gas
# stations' six actual sales moved by at most three points, and the model prices those listings at a median 1/1.22 of
# their asking price -- about the asking premium the listing multiplier had held (x1.28).
LISTING_EXCLUDED_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)

# A lender's appraisal as its own quantity (user's decision 2026-10-19): `is_lending_appraisal` = 1 on an appraisal
# row whose lending_purpose is 1 -- a CMBS or bank valuation, or the one a refinancing was sized on -- a whole-price
# multiplier on top of is_appraisal (build_time_matrix). Countries listed here get the column whenever their frame
# holds a lending appraisal, even when every appraisal in it is one: the user asked for the flag in both models
# regardless, and the UK's two appraisals (Samsung Europe HQ, CBRE 2025 and the lender's March 2023 value) are both
# lending, so there it only shares is_appraisal's level between the two columns (0.756 -> 0.378 + 0.378).
#
# MEASURED 2026-10-19, in-sample, one fit, after the Belgian and UK appraisal rows were checked one by one (North
# Galaxy KROLL 2025 and Samsung CBRE 2025 corrected to lending; Finance Tower BNP 2024-10-31 EUR 1,105M and Samsung
# March 2023 GBP 53.0M added): Belgium MSLE 0.1133 -> 0.1106 with is_lending_appraisal -0.298 and is_appraisal
# 0.130 -> 0.194 (three lending appraisals, five others); UK unchanged at 0.2641. A REIT asset prices as a sale (both
# flags 0), so Belgian asset values rise about 9%; read against its own lending appraisal North Galaxy goes from
# +62% to +40%. The US (127 lending appraisals to 13 others) and Korea (30 to 52) are not measured.
LENDING_APPRAISAL_COUNTRIES: Tuple[str, ...] = ("Belgium", "United Kingdom")
LENDING_APPRAISAL_COLUMN = "is_lending_appraisal"

# Time slopes by 용도지역 CLASS (2026-10-15, built and switched OFF the same day). A country here adds
# `yxz_<country>__<class>` = centred year x 1[the row's zone is of that ZONE_CLASS class] (build_time_matrix), a
# deviation from its country slope for each class other than its ZONE_REFERENCE with TYPE_TIME_MIN_ROWS rows over
# TYPE_TIME_MIN_YEARS distinct years. A row of the country with no zone, or a zone ZONE_CLASS does not name, is NaN
# there -- no price, the same rule the land term's zone columns follow.
#
# Why it was tried: Korea's Retail slope (+7.9%/yr) was set by a few early small-shop and land-only rows (one 177㎡
# 광주 storefront sold three times 2011-16, a 16.5㎡ 충무로 lot in 2012) and handed to every department store and
# mart, so the REIT retail assets sat a median +40% over their appraisals. By zone class they came to +21%
# (Korea, seed 42, in-sample). Why it is off: it fitted the 438 transactions worse (MSLE 0.1334 -> 0.1385), and
# the gas stations lost their own flat slope -- 90 of 157 sit in a 주거지역 and took its +6.2%/yr, which put the
# REIT gas stations +35% (13,113 -> 17,742억), their six actual sales +43~88% over, and the listing multiplier at
# x0.95. Gas on its own slope with the rest by zone fixed the gas stations but still fitted worse (0.1351).
ZONE_TIME_SLOPE_COUNTRIES: Tuple[str, ...] = ()
ZONE_TIME_PREFIX = "yxz_"

# Whether 건폐율 (building footprint over site area) enters m. ON for Industrial only.
#
# m, not k, and that is forced rather than chosen: Korea is an ANCHORED country, so its k is
# a * 개별공시지가 and carries no location or density term at all. The column exists only on
# Korean rows, so k could never see it.
#
# Same-frame contrast over six row orders, medians, one arm per type:
#
#                 all      KR      US   KR Ind   KR Office   KR Retail
#   none        22.09   17.10   30.71    17.14       18.33       15.19
#   Industrial  21.70   16.52   30.82    14.01       17.87       16.06
#   Office      22.89   17.92   30.90    16.51       18.52       16.92
#   Retail      21.91   16.77   31.30    16.10       18.39       13.67
#   all three   22.30   16.58   32.47    13.44       18.43       14.84
#
# Industrial pays: -3.13 points on its own rows, -0.39 pooled, and phi came out positive in
# all six orders (median +0.613). Note the SIGN is the opposite of the industrial trade
# press, which prizes LOW site coverage for yard and truck court -- Korean logistics is
# multi-storey on expensive land, the storey counts here run 1 to 12, and with k pinned to
# 공시지가 the land is already paid for, so what is left reads as development intensity.
#
# Office does not pay: phi +0.186, and every cut including its own gets worse.
#
# Retail looked like the biggest win of the three and is an artefact. 103 of the 133 Korean
# Retail rows are 주유소, whose median coverage is 0.30 against ordinary retail's 0.60 and
# whose median unit price is 9.7m KRW/sqm against 1.8m. One coefficient over both groups
# reads that gap as a coverage effect -- phi -4.44 -- while WITHIN the 88 petrol stations
# the correlation between coverage and unit price is -0.04. Holding 주유소 out of the gate
# (BCR_EXCLUDE_SUBTYPES) collapses it: the ordinary-retail gain falls from -27.72 points to
# -3.78, phi halves to -2.32, and every other cut turns worse. The column was being used as
# a second axis to separate petrol stations from shops, which st_Automotive alone had not
# fully done, and that will not reproduce out of sample.
BCR_IN_M = True

# Types that get their own 건폐율 coefficient. One per type, not one shared: Korean
# commercial-property studies put 건폐율 in the same hedonic equation as 용적률 and report
# its size and significance varying by submarket, and the industrial trade press values LOW
# site coverage (yard, truck court) while dense development is what a high ratio means for
# an office or a shop -- so the sign has no reason to be common across types.
BCR_TYPES: Tuple[str, ...] = ("Industrial",)

# Subtypes held out of the 건폐율 gate. 주유소 (Automotive) is the case this exists for:
# 103 of the 133 Korean Retail rows are petrol stations, and between them and ordinary
# retail 건폐율 runs the wrong way for the wrong reason -- median coverage 0.30 against
# 0.60 and median unit price 9.7m KRW/sqm against 1.8m. A single coefficient over both
# groups reads that gap as a coverage effect; within the 88 petrol stations the
# correlation between coverage and unit price is -0.04, i.e. nothing.
BCR_EXCLUDE_SUBTYPES: Tuple[str, ...] = ()

# EXPERIMENTAL (added 2026-09-12, being measured before the user decides) -- whether the
# building's parking enters m, and in which of two quite different readings.
#
# The data is free: the 건축HUB 건축물대장 responses already cached for 건폐율 and
# 승강기 carry the four parking fields (옥내/옥외 x 자주식/기계식, count AND area), so
# nothing new is fetched. 192 of the 290 Korean rows in the frame get a count, 146 a area.
#
# READING ONE, `intensity` -- stalls per 1000 sqm of floor area, as an amenity. Expect
# little: 부설주차장 설치기준 fixes the count per unit of 시설면적 by use, and log stall
# count regresses on log floor area at R^2 0.920 (adding type dummies takes it to 0.924).
# What is left correlates with the shipped model's log residual at -0.057 (p=0.43) pooled;
# the one near-significant cut, Office at -0.288 (p=0.053), falls to -0.140 (p=0.35) once
# completion_year, city_tier and is_cbd are controlled, and all three are already in m.
#
# READING TWO, `area_share` -- parking floor area over gross floor area, as DILUTION.
# 건축법 연면적 counts the parking decks (only 용적률 산정용 연면적 excludes them), and
# the register's 연면적 is the comp's gross_floor_area to the square metre (median ratio
# 1.00, IQR 1.00-1.00). So a quarter of what m prices on a Korean office -- median share
# 24.3%, against Retail 6.7% and Industrial 9.0% -- is floor nobody leases. Netting it out
# tightens the within-type spread of unit price by 3.4% on Office and 2.8% on Retail, and
# widens Industrial by 63% (a logistics yard is not a diluted office core). Regressing the
# Office residual on the share gives slope -1.07, which is what pure dilution predicts
# (log(1 - share) ~ -share), on n=31 at p=0.17 -- suggestive, not established.
#
# MEASURED 2026-09-12, one frozen frame, six row orders, medians, change in MdAPE points
# against the shipped model (negative = better; the parenthesis is how many of the six
# orders that arm won, which is the part that separates a result from optimiser noise):
#
#                       pooled        KR    KR Office  KR Off +주차  KR Off -주차  KR Retail  KR Ind
#   intensity in m      +0.09 (2)  +0.45 (1)  +0.66 (1)  -0.41 (3)  +0.66 (1)  +0.55 (2)  +0.51 (2)
#   area_share in m     -0.03 (3)  -0.20 (4)  +2.92 (0)  -0.52 (4)  +3.80 (0)  -0.50 (3)  -0.75 (4)
#   nets out of area    -0.09 (4)  -0.29 (4)  -0.53 (4)  -1.75 (4)  -3.31 (6)  +0.11 (1)  -1.23 (6)
#
# So: `intensity` loses on five of six orders on nearly every cut, which is what the
# correlation already said. `area_share` as a FITTED coefficient is worse still and its
# damage lands on the Office rows that have no parking figure (+3.80, 0 of 6) -- the gate
# fires on every Korean Office row but only 31 of 58 carry a value, so park_Office_unknown
# becomes a "we happen to hold register data for this one" indicator, the same failure the
# first bcr_unknown had. phi is unstable across orders too: -0.744 median, -2.51 to -0.36.
#
# PARKING_NETS_OUT_AREA is the one that does not lose. It is off pending the user's call,
# because the gain is Korea-only (pooled -0.09 is noise) and it buys that gain by letting
# 31 rows' area mean net-of-parking while the other 27 Korean offices, and every office
# elsewhere, stay gross -- an inconsistency the fit cannot see. Note where the gain lands:
# the untouched cuts move most and most consistently (KR Off -주차 6 of 6, KR Industrial
# 6 of 6), which is the RevPAR mechanism -- taking a known error out of the residual frees
# the shared Korean coefficients -- rather than any single row being repriced.
PARKING_IN_M = False

# Types that get their own parking coefficient. One per type for the same reason as
# BCR_TYPES: the sign has no reason to be common when the thing being measured is a core
# deck on an office and a truck yard on a warehouse.
PARKING_TYPES: Tuple[str, ...] = ("Office",)

# "area_share" (주차면적 / 연면적) or "intensity" (대수 / 1000 sqm of floor area, logged).
PARKING_FORM = "area_share"

# The zero-parameter form of reading two: instead of fitting a coefficient on the share,
# subtract the parking area from the building area the model prices, in areas(). Nothing is
# estimated, so there is nothing to overfit -- but it makes a Korean office's area mean
# something slightly different from a US one's, which the pooled fit cannot see.
# Mutually exclusive with PARKING_IN_M in the arms that were run; both can be on.
PARKING_NETS_OUT_AREA = False

# ON by the user's decision 2026-09-15 -- the parking floor inside 연면적 prices at the Industrial rate.
#
# 건축법 연면적 counts parking decks, so a quarter of a Korean office's gross_floor_area is a garage
# (median 21.7% over 57 of the 59 Korean training offices once collect_building_register --parking
# filled ComparableTransaction.parking_area). This moves that share, parking_area / gross_floor_area,
# out of the row's type columns into Industrial, the reference type: the same rule the "Office +
# Parking" bundles follow (subtype_taxonomy maps Parking to Industrial). The office rate is then fitted
# on office floor and the garage carries the Industrial rate, with no parameter of its own -- unlike
# PARKING_NETS_OUT_AREA, which prices the garage at zero.
#
# Only the t_ columns move. The type-specific terms (bcr_Industrial, RevPAR, service tiers, subtype
# terms) keep the row's own shares: a basement garage is not a logistics site. It applies on a GFA
# basis only (a net area already leaves the garage out), and skips a subtype naming Parking, whose
# sidecar weights already carry the bundled parking. A row with no parking_area stays whole. REIT assets
# carry it since 2026-09-29 (ReitAsset.parking_area, collect_building_register --assets --parking); before
# that the engine's frame had none and every asset priced whole.
PARKING_AS_INDUSTRIAL_SHARE = True
PARKING_AREA_SQM_COLUMN = "parking_area"
PARKING_SHARE_CAP = 0.8

# OFF pending the user's call (proposed by the user 2026-09-15) -- "Parking" as an Industrial subtype
# term, st_Parking.
#
# PARKING_AS_INDUSTRIAL_SHARE alone prices a garage at the Industrial reference rate, which the logistics
# comps set. st_Parking gives that floor its own rate: the column is the garage share on those rows plus
# the Industrial share of an "Office + Parking" bundle (nested under Industrial, SUBTYPE_PARENT_TYPE), so
# a garage's exponent reads Industrial + st_Parking. The 4 bundles alone did not identify it
# (EXTRA_OWN_SUBTYPES); with the garage rows it rests on every Korean office whose parking share
# varies. Counted over garage rows and bundles together against PARKING_SUBTYPE_MIN_ROWS.
#
# MEASURED 2026-09-15, standard fit on the 584-row frame: 61 rows carry the column, and the fit stopped
# at training MSLE 0.21846 against 0.21639 for the same model without it (st_Parking +0.73, is_strata
# 0.112 -> 0.074). The term is nested -- st_Parking = 0 reproduces the model without it -- so a higher
# loss means the optimiser missed its optimum, the failure the 4-bundle attempt showed. Left off rather
# than shipping an unsettled fit. A warm start from the fitted model without the term is the obvious next
# try, and that changes the fit procedure.
PARKING_SUBTYPE_TERM = False
PARKING_SUBTYPE_MIN_ROWS = 30

# Column names the two readings read. Neither is a database column yet -- the experiment
# joins them onto the frame from the register cache. If either ships, they become a
# collect_building_register field and a build_pooled_price_dataset column.
PARKING_AREA_COLUMN = "parking_area_share"
PARKING_INTENSITY_COLUMN = "parking_intensity"

# EXPERIMENTAL -- whether the storey count enters m, for every type.
#
# log, not the count: one floor to two is a different thing from twenty to twenty-one, and
# the exponent wants an elasticity. Level 0 appears on land-only rows and is read as
# missing rather than as log(0). Centred with an unknown flag, since 111 of 560 rows have
# no storey count and "no count" is not "single storey".
#
# It overlaps 건폐율 by construction -- coverage is roughly realized FAR over storeys -- and
# on the Korean Industrial rows that carry both, corr(bcr, log level) is +0.52. Whether
# either survives the other is the point of measuring them together.
LEVEL_IN_M = False

# Korean hotels: 지상층수 and building shape in m (user's decision 2026-09-29), each x the row's Lodging share:
#
#     lodg_log_level = log(지상층수) - centre
#     lodg_log_shape = log(연면적 / (건축면적 x 지상층수)) - centre
#
# The shape is how much of the envelope a footprint could stack the floor area actually fills. A slab
# reads about 1 (more with deep basements, which 연면적 counts); a wide podium of lobby, banquet and F&B
# under a slimmer room tower reads less (그랜드 하얏트 0.33). The idea is the user's: given floors and
# footprint, the model can tell room floors from amenity floors and price them apart. 연면적 is the whole
# building's (gross_floor_area, even for 구분소유), as are 건축면적 (building_area) and 지상층수 (level) --
# except where the owned scope is one whole 동 of a complex (owned_dong_level / owned_dong_building_area):
# 용산 그랜드머큐어 is A동 of 서울드래곤시티, 32층 on 1,533.58㎡ against its owned 45,375㎡ (0.92), where the
# complex read 185,440 / (8,811 x 40) = 0.53 and priced it 48% lower.
#
# Measured 2026-09-29, Korea, in-sample, one fit, the 12 Korean hotel building rows that had a 건축면적
# then, size slope kept in every arm (SIZE_IN_M_MIN_ROWS_BY_TYPE): hotel MSLE 0.0255 -> level 0.0215,
# shape 0.0144, both 0.0134; MdAPE 11.7% -> 8.0%, MAPE 12.7% -> 9.5%; Korea 0.0763 -> 0.0759. shape
# +1.66, level -0.37 in the joint fit: amenity floor area is worth less per sqm than room floors. Without
# 그랜드 하얏트 the shape coefficient is +1.36 and still halves the hotel MSLE, so it is not one row.
# The user chose both terms. Thin: 12 rows carry five hotel parameters.
#
# As shipped, on all 15 hotel building rows (스타즈호텔 명동 1·2호점's 건축면적 supplied by the user, since
# the register no longer holds 1호점), against the model before it: hotel MSLE 0.0307 -> 0.0229, MdAPE
# 10.1% -> 4.9%, MAPE 13.4% -> 10.2%; Korea 0.0763 -> 0.0761. shape +1.18, level +0.13 -- the level sign
# is not pinned (-0.37 on the 12 rows); the shape one is.
#
# A Korean hotel building with no 건축면적 or 지상층수 is NaN here -- no builder's-model price, and fit()
# refuses it (the rail rule). Land-only rows read 0. Other countries have no 건축면적 collected.
LODGING_SHAPE_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)
LODGING_SHAPE_MIN_ROWS = 10
LODGING_LEVEL_COLUMN = "lodg_log_level"
LODGING_SHAPE_COLUMN = "lodg_log_shape"

# EXPERIMENTAL (added 2026-09-10, being measured against the shipped model before
# the user decides whether to keep it) -- building age (in decades, same YEAR_SCALE
# convention as pooled_price_features.year_c) as a regressor in m.
#
# TWO separate ages, not one coalesced vintage (user instruction 2026-09-10, after
# measuring the coalesced form): `age` is always years since completion_year, and
# `age_reno` is years since renovation_year on the rows that have one. Keeping them
# apart lets the fit decide for itself how much a renovation offsets construction
# age, instead of that offset being asserted at 100% by overwriting the vintage --
# and it keeps `age` measuring the same thing on every row, which the coalesced
# version did not (there it silently meant "since renovation" on 131 rows and
# "since completion" on the rest).
#
# A negative age (transaction predates completion -- a VEFA/forward-funded deal) is
# not a depreciation state, so it is treated as unknown rather than clamped to 0,
# which would otherwise assert "brand new" for a case that is really "not yet built".
AGE_IN_M = True

# Age (years) at or above which "no renovation_year on file" stops meaning "never
# renovated" and starts meaning "nobody checked". Below it, an absent record is
# informative -- a 3-year-old building has not been renovated, and reno_offset=0 is a
# fact. Above it, absence is a coin flip: of the rows past 30 years, 64 carry a
# renovation record and 56 do not, so asserting 0 on the latter attenuates the age
# coefficient toward zero. The flag lets those rows carry their own level instead.
# None disables the flag entirely (the offset-only form).
RENO_UNKNOWN_AGE_YEARS = None

# Countries whose rows get a LAND term at all. Empty tuple = every country does.
#
# The land/building split is not a universal fact about real estate, it is an
# institution. Korea and Japan run official per-parcel land valuation (개별공시지가,
# 地価公示) and appraise land and building separately as a matter of course, so
# k*land + m*size asks their data a question it is built to answer. US commercial
# property is priced on NOI x cap rate or dollars per sq ft of building, and land is
# separately valued mainly for development sites -- so k walking to its floor there is
# the honest reply, not a bug to fix.
#
# Measured 2026-09-07 over 504 rows, 5-fold x 3 seeds:
#
#   land term for          params  MdAPE  MAPE  >200%   UK MdAPE   US MdAPE
#   every country              56  29.6%  100%     48       281%        42%
#   Korea + Japan              40  31.2%   50%     37        50%        44%
#   Korea only                 36  31.2%   48%     31        50%        42%
#
# The median gets 1.6pp worse and the TAIL halves. Two things drive that. The US is
# indifferent -- 42% either way, i.e. its four k parameters were buying nothing. The
# UK was actively harmed: ten rows carrying four private k coefficients blew out to
# 281% MdAPE, and simply not giving them a land term fixes it.
#
# Korea + Japan rather than Korea alone is the user's call (2026-09-07) and costs
# nothing measurable (identical MdAPE, MAPE 50% vs 48%): Japan is the other country
# with an official land price series, 地価公示 is already collected for 63 of its
# comps, and keeping its land term is what lets that anchor be switched on the day the
# Japanese low-FAR comp count supports it. Adding a country here needs the same test
# rerun -- the question is whether its market prices land separately, not whether we
# would like a number for it.
#
# The United States joins on 2026-09-08, and what changed is the data, not the opinion
# above. In that 09-07 test the US k bought nothing because the US pool contained no
# row shaped like price = k * land: every US comp was an improved property, so four k
# parameters were being asked to reveal a unit land price from buildings alone. Ten
# genuine US land sales now exist (ids 1406-1415) -- NYC development sites and vacant
# parcels taken from the City's own public record, ACRIS for price and both dates,
# PLUTO for lot area and zoning -- spanning 898 to 47,364 USD/sqm across four boroughs.
# That is the shape the term was missing. The US stays UNANCHORED (no national land
# price series exists; county assessments are ~3,000 separate regimes and California's
# are acquisition-based under Proposition 13), so its k is an intercept plus the
# location/density terms, per the unanchored branch below.
#
# Measured 2026-09-08 over the full 522-row pool (5-fold x 3 seeds, no holdout):
#
#   US land term    params  MdAPE  MAPE  >200%   KR multiple a   JP multiple a
#   on (this)           43  27.4%   60%     65           1.489           0.908
#   off                 35  29.9%   51%     41           1.279           0.904
#
# 2.5pp on the median. Note the earlier reading of this same pair looked 1pp the OTHER
# way, and that was an artifact: the dataset still carried a positional 80/20 split, so
# the two arms were not fitted on the same rows. Splitting was removed for this reason
# (build_pooled_price_dataset --test-size now defaults to 0).
#
# The open problem is the Korean anchor. Turning the US term on moves a from 1.279 --
# which matches gas_land_model's independent 1.27-1.33 -- to 1.489, outside it, while
# Japan barely moves (0.904 -> 0.908). The k columns are per-country, so the only path
# between them is the shared m block: the ten US land rows were previously unfittable
# (k=0 and size=0 puts them on the max(.., 1.0) floor with no gradient), and admitting
# them changes the building coefficients every country's residuals are measured against.
# The gain is real and so is that drift; do not read a as the 공시지가 multiple while it
# sits at 1.489 without re-checking it against the gas-land model.
#
# The United Kingdom, France and Belgium were tried on 2026-09-19 (the user asked for it) and
# taken out again the same day. They were tested as k = intercept + expressway + is_cbd +
# log_pop and as a reduced intercept + is_cbd, with paired fits over six row orders and 5-fold
# cross-validation over three to four seeds, each against the model without them:
#   * The UK's held-out MdAPE was worse in every seed under both forms (not statistically
#     firm: the seeds re-split the same 51 rows). The whole UK land term hangs on one row,
#     International Trading Estate (Southall, GBP 315M, land only): with that row in training a
#     flat land value (roughly GBP 215-345/sqm, depending on row order) is added to every UK
#     row, and with it held out the intercept goes negative, k clips to 0 and the model equals
#     the one without a land term. The is_cbd term works in reverse -- all 17 UK CBD rows (12 of
#     them London) get k = 0.
#   * France's land term was a CBD-only dummy (8 live rows, one number for all of them) and its
#     apparent gain is not the land term: a variant with France's k at 0 on every row shows the
#     same gain. Belgium gained nothing and one parking building was valued 1.93x.
#   * The 4-item form is not identified (coefficients change sign with the training rows), and the
#     pricing engine passes no expressway distance, so its expw_exp term reads 0 at inference.
#
# What the land term was wanted for was the Southall row. Without a land term the loss floors
# its base at 1.0 (max(k*L + m*B, 1.0)), pricing a GBP 315M row at GBP 1 -- an error of about
# 19.6 log units that only the UK time slope could absorb, and it supplied 6.9 of the UK's
# +12.75%/yr. builders_eligible now keeps a land-only row out of training in a country without
# a land term instead, which leaves the UK at +5.86%/yr. One row moves the shared coefficients
# too: Belgium's slope goes from +5.4 to +4.4%/yr and Japan's by -0.2 (six row orders, both
# stable), Korea and the US do not move beyond order noise. UK held-out MdAPE is a little worse
# without the row and UK mean error better, neither firm.
#
# To add these countries back they need land-only comps of their own (Southall is the only one
# there) or a land price anchor, and the same paired rerun.
#
# They came back on 2026-09-25, on the user's instruction, in the smallest form that is identified:
# ONE unit land price per country -- k is the country intercept and nothing else
# (LAND_TERM_INTERCEPT_ONLY_COUNTRIES). The 09-19 objections were not answered by more data: land-only
# comps are still UK 1 (Southall), France 0, Belgium 0. What changed is the pool (the 2026-09-24
# collection added large-plot logistics and retail comps, so land/building varies within a type) and
# the form (one parameter to place, not four to six). Measured 2026-09-25, seed 42, one fit per arm,
# in-sample MSLE, no land term -> flat k:
#     Belgium 0.188 -> 0.117 (k EUR 283/sqm)     France 0.256 -> 0.231 (k EUR 203/sqm)
#     UK      0.270 -> 0.323 (k GBP 449/sqm); without Southall 0.270 -> 0.270 (k GBP 62/sqm, land share 2%)
#   * Belgium's and France's k sit inside external land-price ranges (Belgian industrial land EUR
#     60-340/sqm by region, French logistics land EUR 30-150+ near cities) and carry 72% / 59% of an
#     industrial row's value. The building rate falls with it: Belgium's Industrial m goes EUR 1,046 ->
#     273/sqm, BELOW a new-build cost, so part of what k carries there is the capitalised-income premium
#     of a large plot rather than land as such; France's goes 1,110 -> 428, tolerable for depreciated
#     stock (new-build EUR 400-650).
#   * The UK is the country the term was wanted for and still does not identify: with Southall admitted
#     (builders_eligible does that for any land-term country) k is GBP 449 and the fit is WORSE; without
#     it k is GBP 62 and changes nothing. It is in on the user's instruction, not on the measurement.
#   * The full form (intercept + expressway + rail + lot size + is_cbd + log_pop, six parameters) fits
#     0.068 / 0.161 / 0.226 but its coefficients cannot be read (Belgium's k is live on 6 of 39 rows with
#     coefficients of +-10^5..10^6, the UK's expressway term reaches -3.2e7), which is why only the
#     intercept ships. The engine already passes land_area, so the flat form needs no new input.
# The row-order stability of these single fits has NOT been checked (the US land term once moved with
# the order); see us-land-term-not-identified-row-order in the project memory.
LAND_TERM_COUNTRIES: Tuple[str, ...] = ("Republic of Korea", "Japan", "United States",
                                        "United Kingdom", "France", "Belgium")

# Land-term countries whose k is ONE flat unit land price: the country intercept only, none of the
# location / density / expressway / rail / lot-size columns an unanchored country otherwise gets (the
# US). Frozen on the spec at fit time (land_term_intercept_only_countries). See the block above for the
# 2026-09-25 measurement and for why the six-parameter form was not shipped.
LAND_TERM_INTERCEPT_ONLY_COUNTRIES: Tuple[str, ...] = ("United Kingdom", "France", "Belgium")

# Countries whose k is the LOCATION TERMS ALONE -- no intercept.
#
# The argument for the setting is real and still applies to an ANCHORED country: an
# intercept is a flat currency-per-sqm charged on every parcel, and put next to the
# location terms it absorbs the level and leaves the coefficients that carry WHERE the
# land is explaining only the remainder. For Korea the measured damage was an effective
# 공시지가 multiple of 4.49 at the 10th percentile against 0.98 at the 90th.
#
# The US was in this tuple on that argument by analogy, never on a measurement of the US
# itself. Measured 2026-09-11 on 544 rows with 127 of 163 US rows carrying a zoning
# reading, 5-fold x 3 seeds:
#
#   US land term         all     US   unlimited rows (17)
#   no intercept       26.7%  40.5%          43.1%
#   INTERCEPT          25.2%  37.4%          25.1%
#
# The coefficients say why, and they say it more loudly than the MdAPE. Without an
# intercept BOTH location coefficients fit with the WRONG SIGN -- is_cbd -413 and
# city_tier +192, on a tier scale where 1 is the best city (US median price 170m at
# tier 1 against 690k at tier 4). With one they come back: is_cbd +464, city_tier -871.
# The absorption this tuple exists to prevent was running in reverse. With nothing to
# carry the level, the location terms were carrying it, and they took the signs that
# fitted the level rather than the location.
#
# What it costs: the density slope compresses (log_far_permitted 5,621 -> 3,501) and the
# k gradient across permitted-FAR bands narrows with it (median k at FAR>=3 falls from
# 13,164 to 8,929). Fewer US rows clear the zero floor, 79 -> 55, because the other
# coefficients go more negative than the +1,405 intercept adds back. And the intercept
# does NOT fix the level problem named in the module docstring: the FAR<0.5 band still
# sits at k=0 in both arms.
#
# The Korean anchor does not drift here, which was the recorded worry when the US land
# term was first turned on: a moves 1.551 -> 1.545.
LAND_TERM_NO_INTERCEPT_COUNTRIES: Tuple[str, ...] = ()

# Every value of ComparableTransaction.land_only_basis is admitted to training in a country
# that carries a land term (LAND_TERM_COUNTRIES; builders_eligible) -- all
# of them price as k * land, which is the most informative shape there is for
# identifying a unit land price. Only the ones listed here also get their OWN k
# coefficient, i.e. are held to trade at a different level from ordinary land.
#
# "ground_lease" does: both 底地 rows come out at 0.34 and 0.47 of the fitted k, a
# consistent ~60% discount, which is what a long 事業用定期借地権 running with the land
# should do. Two rows is thin, so more Japanese 底地 comps would firm this up.
#
# "redevelopment" does NOT, and the measurement is why (2026-09-08). Against
# 개별공시지가 -- the one yardstick both groups share -- ordinary Korean deals trade at
# a median 2.36x and redevelopment sites at 1.99x. They are not dearer; if anything
# they are cheaper, presumably because demolition cost and planning risk eat the
# highest-and-best-use premium. Fitted freely the coefficient went to exactly 0.00.
# The eight rows stay in training for their k * land shape; what they do not get is a
# premium that is not there. Their observed/fitted ratio also spans 0.47-2.19, a
# spread more rows will not shrink: a 16 sqm sliver in 중구 and a Pangyo Alphadom
# block are both "redevelopment" and have nothing else in common.
# "residential_index" tags the synthetic AEI rows. Its coefficient is what absorbs the
# residential-to-commercial land gap -- on our own low-FAR US comps the ratio of
# price-per-sqm-of-land to the AEI figure runs about 2.4-3.5x -- so the US land term
# itself is not biased down to residential levels.
LAND_ONLY_BASES: Tuple[str, ...] = ("redevelopment", "ground_lease", "residential_index")
LAND_ONLY_BASES_WITH_OWN_K: Tuple[str, ...] = ("ground_lease", "residential_index")

# Countries whose REDEVELOPMENT rows get their own 공시지가 multiple on top of the shared one:
# k = (a + a_redev) x 공시지가 on a site bought to be torn down, a x 공시지가 everywhere else.
# The user's decision 2026-09-23, Korea only.
#
# A redevelopment purchase pays for the land at its highest and best use, and 개별공시지가 is
# assessed on the current use, so one multiple for both kinds of site does not fit either. The
# 16 Korean redevelopment rows (한강관광호텔, 해운대그랜드호텔, 밀레니엄 힐튼, 쉐라톤 팔래스,
# 르메르디앙, 이마트 가양, the AWS 인천 parcels, ...) sat 40-45% under their prices on the shared
# multiple while pulling it up for every other Korean row. Measured on the Korea model, seed 42,
# one fit per arm (324 rows, in-sample):
#
#                                     all MSLE  redevelopment MSLE  shared a  Full Service (m)
#   shipped (land only, one a)          0.0985        0.304           1.521        +0.43
#   demolition flag in m, old GFA kept  0.0915        0.239           1.419        +2.08
#   additive KRW/sqm redevelopment k    0.0922        0.215           1.415        +0.44
#   this: own 공시지가 multiple          0.0894        0.166           1.336        +0.45
#
# The demolition-flag form (the user's first idea) fitted its flag at +0.013 -- a building about
# to be demolished valued like a standing one -- and pushed the Full Service level to x8, because
# five of the seven Korean full-service hotel rows are demolished ones. This form keeps the
# redevelopment premium in k, where it belongs: a_redev came out +0.888, so a redevelopment site
# trades at ~2.22x 공시지가 against ~1.34x for a site with a building staying on it. The shared
# multiple falling 1.521 -> 1.336 moves the land share of every Korean valuation, which the user
# accepted. At inference nothing changes directly: the engine's one-row frame carries no
# land_only_basis, so a REIT asset never takes a_redev.
REDEVELOPMENT_LP_MULTIPLE_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)

# The same premium for a country priced WITHOUT its published land price (LAND_PRICE_ANCHOR off, the
# default since 2026-10-13). The multiple above scales 공시지가, so it only switches on for an anchored
# country, and the switch to the default mode dropped it: Korea's 19 redevelopment rows then sat a median
# 49% under their prices and made a quarter of its squared error. Here such a row takes one whole-price
# multiplier, REDEVELOPMENT_COLUMN in the time block (build_time_matrix). A land-only row is priced
# T x k x land, so that is exactly a multiple on its land value. The user's decision 2026-10-14.
#
# Measured on Korea, one in-sample fit at seed 42 per arm: MSLE 0.1775 -> 0.1361, MdAPE 23.4 -> 19.7%;
# redevelopment rows' median bias -49% -> -7%; the 373 rows with a building 22.3 -> 19.1%. The multiple
# came out x4.0, far above the anchored ~x1.7, because the location land term now reads a built lot's
# land low (intercept 1.07M -> 0.26M KRW/sqm, the CBD term 12.65M -> 2.11M) and the building term takes
# up the rest. REIT assets carry no land_only_basis and never take the multiple, but that shift moves
# them: gas stations -17.6% (five SK sale checks +20~62% -> +1~33% over price, 양천 -35% -> -48%), retail
# +12.8%, offices +2.7%. Against recorded appraisals offices went +16% -> +27%, retail +81% -> +88%,
# industrial -13% -> -16%. Data-centre sites flipped to over-predicted (하남 -6% -> +205%): one multiple
# serves prime hotel sites and industrial-zone ones alike.
REDEVELOPMENT_MULTIPLE_COUNTRIES: Tuple[str, ...] = ("Republic of Korea",)
REDEVELOPMENT_COLUMN = "is_redevelopment"

# The multiple above, split by zone (user's decision 2026-10-14): a redevelopment site in a 상업지역 takes
# REDEVELOPMENT_COMMERCIAL_COLUMN, every other one REDEVELOPMENT_OTHER_COLUMN, so the hotel and store sites bought
# for their highest and best use stop sharing one multiple with data-centre and industrial-zone land. Measured on
# Korea at seed 42 with the 24 office appraisal rows in: x6.63 commercial / x3.40 other against one x4.04; MSLE
# 0.1384 -> 0.1360 and MdAPE 21.2 -> 21.0% on the original rows, the commercial redevelopment rows' MdAPE 34.5 ->
# 12.9%. Against dated recorded appraisals REIT assets moved the other way (median |log| 0.320 -> 0.357, retail
# +37.8% -> +40.4%); the user took it with that in hand. make_spec emits the split; a bundle written before it
# still carries REDEVELOPMENT_COLUMN, which build_time_matrix keeps pricing.
REDEVELOPMENT_COMMERCIAL_COLUMN = "redev_commercial"
REDEVELOPMENT_OTHER_COLUMN = "redev_other"


@dataclass
class BuildersModelSpec:
    """Column layout and fitted parameters for the builder's model."""

    countries: List[str] = field(default_factory=list)
    types: List[str] = field(default_factory=list)
    slope_subtypes: List[str] = field(default_factory=list)
    k_columns: List[str] = field(default_factory=list)
    m_columns: List[str] = field(default_factory=list)
    theta: List[float] = field(default_factory=list)
    phi: List[float] = field(default_factory=list)
    # Countries with an exogenous published land-price series to anchor k, and the
    # mean log price used to center each. A LIST, not one country: Korea
    # (개별공시지가, VWorld) came first and Japan (地価公示, 国土数値情報 L01) second.
    # The anchor is the whole point -- without one the optimiser has nothing pinning
    # k and pushes the land term to zero, which is what every unanchored country in
    # the pool still does.
    land_price_countries: List[str] = field(default_factory=list)
    # Anchored countries whose redevelopment rows carry their own 공시지가 multiple (lp_redev_<country>).
    # Frozen at fit time -- see REDEVELOPMENT_LP_MULTIPLE_COUNTRIES. Absent from an older bundle = [].
    redevelopment_lp_countries: List[str] = field(default_factory=list)
    # Anchored countries whose non-residential strata rows take their discount on the land
    # (lp_strata_<country>, STRATA_LAND_TERM). Absent from an older bundle = [], which keeps that
    # bundle's whole-price is_strata_other.
    strata_land_countries: List[str] = field(default_factory=list)
    # Unanchored land-term countries whose non-residential strata rows multiply k by 1 + c x (1 - owned share)
    # (STRATA_LAND_TERM), and the fitted c of each. Absent from an older bundle = [] / {}.
    strata_factor_countries: List[str] = field(default_factory=list)
    strata_factor: Dict[str, float] = field(default_factory=dict)
    # ZONE_IN_K_COUNTRIES: per country, the levels that got a k column (the reference excluded) and the
    # reference itself, frozen at fit time. Absent from an older bundle = {} (no zone columns).
    zone_levels: Dict[str, List[str]] = field(default_factory=dict)
    zone_reference: Dict[str, str] = field(default_factory=dict)
    # ...and the class each 용도지역 maps to (ZONE_CLASS) and the location terms whose slope differs by class
    # (ZONE_SLOPE_TERMS), frozen with them. Absent from a bundle written before the classes (2026-10-13) = {}:
    # its levels name the zones themselves and carry no slopes, which is how it was trained.
    zone_class_map: Dict[str, Dict[str, str]] = field(default_factory=dict)
    zone_slope_terms: Dict[str, List[str]] = field(default_factory=dict)
    land_price_log_centers: Dict[str, float] = field(default_factory=dict)
    # Mean log RevPAR per CURRENCY over the training Lodging rows, frozen here at fit
    # time for the same reason far_fallbacks is: inference sees one asset and has no
    # group to take a mean from, so without this the two sides would center the column
    # differently and m would silently disagree between them.
    #
    # Per currency because RevPAR is stored in the asset's own currency, like price. A
    # raw log would be a currency reading before it was a quality reading -- a Korean
    # hotel entering at log(200,000) = 12.2 against a US one's log(150) = 5.0 -- and the
    # per-country intercept in Xm cannot absorb that, because it is shared with every
    # other type in the country. Centering per currency is what makes ONE shared
    # coefficient legitimate across the pool.
    revpar_log_centers: Dict[str, float] = field(default_factory=dict)
    # Mean of the TRANSFORMED 10y yield over the training rows, frozen at fit time so the
    # two sides centre it identically -- same reason far_fallbacks is frozen. A row with no
    # yield then contributes 0, i.e. sits at the reference rate, which is the convention the
    # year term already uses for a row with no date. Used only when
    # govt_bond_country_centers is empty -- see GOVT_BOND_COUNTRY_DEMEAN.
    govt_bond_center: float = 0.0
    # Per-country mean of the TRANSFORMED yield, frozen at fit time, for
    # GOVT_BOND_COUNTRY_DEMEAN -- same reason revpar_log_centers centers per currency instead
    # of once over the pool: a country's own average yield LEVEL must not stand in for that
    # country's own average price level, so only the within-country deviation reaches the
    # shared coefficient. Empty when the flag is off (govt_bond_center is used instead), or
    # for a country with no usable yield at fit time -- that country's rows then fall back to
    # 0 (fillna at apply time), the same abstain-when-unmapped convention revpar_log_centers
    # already uses for an uncentered currency.
    govt_bond_country_centers: Dict[str, float] = field(default_factory=dict)
    # False when every training Lodging row had a usable RevPAR, in which case the
    # unknown flag would be an all-zero column -- a free parameter nothing in the loss
    # constrains, which would then price every unmeasured hotel at inference. With the
    # flag gone those rows sit at the centered value of 0, i.e. an ordinary hotel.
    revpar_unknown_column: bool = True
    # Mean 건폐율 over the training rows the column fires on, frozen at fit time, and the
    # countries the feature fires in at all -- those that actually carry the column. Frozen
    # rather than hardcoded to Korea: without the restriction the unknown flag lights up on
    # every non-Korean Industrial row and becomes a Korea-versus-rest indicator instead of
    # a missingness one.
    # Mean 건폐율 per TYPE over the training rows that carry one, and the "type|country"
    # cells the feature fires in at all -- those that actually carry the column. Frozen
    # rather than hardcoded: without the country restriction the unknown flag lights up on
    # every row of a country that never collected 건폐율 and becomes a Korea-versus-rest
    # indicator instead of a missingness one.
    bcr_centers: Dict[str, float] = field(default_factory=dict)
    bcr_cells: List[str] = field(default_factory=list)
    parking_centers: Dict[str, float] = field(default_factory=dict)
    parking_cells: List[str] = field(default_factory=list)
    expw_by_type: str = "off"
    expw_type_cells: List[str] = field(default_factory=list)
    expw_pool_cells: List[str] = field(default_factory=list)
    kr_size_centers: Dict[str, float] = field(default_factory=dict)
    kr_land_centers: Dict[str, float] = field(default_factory=dict)
    # See SIZE_IN_M_BY_TYPE: main type -> share-weighted mean log size. Empty = no size terms.
    size_centers: Dict[str, float] = field(default_factory=dict)
    mixed_area_weighted: bool = False
    data_center_own_type: bool = False
    carrier_hotel_flag: bool = False
    bts_flag: bool = False
    # Data-centre segments that get their own one-hot in m, frozen at fit time so inference
    # encodes the way training did -- see DATA_CENTER_SEGMENT_IN_M.
    data_center_segments: List[str] = field(default_factory=list)
    master_lease_flag: bool = False
    # PARKING_AS_INDUSTRIAL_SHARE, frozen so a bundle keeps encoding the way it trained. Absent = off.
    parking_industrial_share: bool = False
    # Mean log(storeys) over the training rows that have one, frozen at fit time.
    level_log_center: float = 0.0
    # Countries whose rows take centred log population in place of city_tier, and the mean log
    # population over their training rows, both frozen at fit time -- see POPULATION_IN_PLACE_OF_TIER.
    # Frozen for the far_fallbacks reason: inference sees one asset and has no pool to centre it on.
    population_countries: List[str] = field(default_factory=list)
    population_log_center: float = 0.0
    # True: m carries one log_pop_<country> slope per population country. False: the single shared
    # `log_pop` column. Frozen so a bundle keeps scoring the way it trained -- see
    # POPULATION_SLOPE_BY_COUNTRY. Absent from an older bundle = False = the shared slope.
    population_slope_by_country: bool = False
    # Countries whose per-country log_pop slope further splits by property type -- each type in
    # population_type_split_types gets its own column (that type's SHARE of the row times log_pop),
    # everything else shares one "Rest" column -- instead of one slope for the whole country.
    # Frozen at fit time so a bundle keeps scoring the way it trained -- see
    # POPULATION_TYPE_SPLIT_COUNTRIES. Absent from an older bundle = empty = no split.
    population_type_split_countries: List[str] = field(default_factory=list)
    population_type_split_types: List[str] = field(default_factory=list)
    # True: m carries one is_cbd_<country> column per country. False: the single shared `is_cbd`.
    # Frozen so a bundle keeps scoring the way it trained -- see CBD_SLOPE_BY_COUNTRY. Absent from
    # an older bundle = False = the shared coefficient.
    cbd_slope_by_country: bool = False
    # True: each country's is_cbd splits into an office and a non-office column -- see CBD_OFFICE_SPLIT.
    # Absent from an older bundle = False = one column per country.
    cbd_office_split: bool = False
    # Lodging service tiers that get their own one-hot column in m, frozen at fit time.
    # The reference tier is deliberately ABSENT from this list -- see LODGING_SUBTYPE_IN_M.
    lodging_subtypes: List[str] = field(default_factory=list)
    # Area bases that get their own building-rate level in m, frozen at fit time. The reference
    # basis (SIZE_BASIS_REFERENCE) is deliberately ABSENT, as are UNITS and NONE -- see
    # SIZE_BASIS_LEVEL_IN_M. Absent from an older bundle = empty = one rate for every basis.
    size_bases: List[str] = field(default_factory=list)
    # Retired 2026-09-07: k's location/density coefficients are now fully interacted
    # with country, with no row threshold. Kept on the dataclass so bundles written
    # while the gate existed still load.
    location_countries: List[str] = field(default_factory=list)
    # Frozen onto the spec at make_spec time, not read from the module constant at
    # inference: same drift rule the tier edges follow. A saved model keeps banding
    # the way it was trained even if LOCATION_ENCODING is changed later.
    location_encoding: str = LOCATION_ENCODING
    # Decay length of the "expressway_exp" encoding, frozen for the same reason.
    expw_decay_km: float = EXPRESSWAY_DECAY_KM
    # Cap on the rail distance inside rail_log1p_km (see RAIL_LOG_IN_K), frozen for the same reason.
    rail_log_cap_km: float = RAIL_LOG_CAP_KM
    # Population divisor inside rail_prox_x_pop (RAIL_X_POP_IN_K), frozen with the cap.
    rail_pop_scale: float = RAIL_POP_SCALE
    # Countries that carry a land term. None = all of them (LAND_TERM_COUNTRIES empty). A list is
    # taken literally, and an EMPTY list means no country does: a per-country model of the UK has
    # [] here, and reading that as "all" is what silently gave single-country UK/France/Belgium
    # fits a land term on 2026-09-23. Bundles written before that fix stored [] for "all"; see
    # from_dict for how they are told apart.
    land_term_countries: Optional[List[str]] = None
    # Of those, the ones whose k is location terms only -- no intercept column.
    land_term_no_intercept_countries: List[str] = field(default_factory=list)
    # ...and the ones whose k is the country intercept ONLY -- no location, density, expressway, rail or
    # lot-size column (LAND_TERM_INTERCEPT_ONLY_COUNTRIES). Absent from a bundle written before
    # 2026-09-25 = [], which is exactly how those bundles were fitted.
    land_term_intercept_only_countries: List[str] = field(default_factory=list)
    # Land-term countries that carry the zoning-density columns in k (log_far_permitted,
    # log_height_permitted, density_unknown, far_over_max). Only a country with at least one row
    # carrying a zoning reading gets them: where every row reads "unknown" (the UK, France and
    # Belgium when a land term was tried for them, 2026-09-19), log_far_permitted,
    # log_height_permitted and far_over_max are all zero and density_unknown is a constant 1 --
    # four free parameters, one of them exactly collinear with the country intercept. None = every
    # land-term country (bundles written before this field existed). make_spec always sets a list,
    # and an EMPTY list is a real answer -- no country in the training frame carries a zoning
    # reading, so no country gets the density columns. With the shipped LAND_TERM_COUNTRIES this
    # changes nothing: Korea and Japan are anchored (no density columns) and the US has readings.
    density_countries: Optional[List[str]] = None
    # Land-only bases present in the training frame, each with its own k coefficient.
    land_only_bases: List[str] = field(default_factory=list)
    # "<country>|<basis>" pairs that actually OCCUR. Emitting a basis column for every
    # land-term country produced all-zero columns wherever that country has no such
    # rows -- e.g. k_United States__ground_lease with zero US 底地 deals -- and an
    # all-zero column is a free parameter: nothing in the loss constrains it.
    land_only_country_bases: List[str] = field(default_factory=list)
    # Fallback FAR per "country|type", plus a pool-wide default, frozen at fit time.
    # Training can take a group median off the frame; inference sees ONE asset and has
    # no group to take a median from, so without these the two sides would fill a
    # missing FAR differently and k would silently disagree between them. Same reason
    # pooled_price_features exists at all.
    far_fallbacks: Dict[str, float] = field(default_factory=dict)
    far_default: float = 1.0
    # Every multiplier that scales the WHOLE price: price = exp(t'gamma) * (k*land +
    # m*size). Three things live here -- the per-country year slopes, the
    # appraised-vs-transacted indicator and the 구분소유 one. All scale land and building together, so
    # neither belongs inside k or m, and keeping them out leaves k readable as a unit
    # land price at the reference year on a transacted basis.
    #
    # The field name is "time_columns" for one reason only: it was serialised into
    # bundles before the appraisal term existed, and renaming it would strand them.
    time_columns: List[str] = field(default_factory=list)
    gamma: List[float] = field(default_factory=list)
    year_center: float = 2020.0
    # The residential minimum-wage term (MIN_WAGE_RESIDENTIAL_COUNTRIES): which countries' rows carry it, the
    # date every row's wage is read at, and the mean log wage it is centred on -- all frozen at fit time so a
    # valuation reads the same wage table the training rows did. Absent from an older bundle = no term.
    min_wage_countries: List[str] = field(default_factory=list)
    min_wage_as_of: Optional[str] = None
    min_wage_log_center: float = 0.0
    # Residential density term (RESIDENTIAL_DENSITY_COUNTRIES): its countries and the mean log units per
    # hectare it is centred on, frozen at fit time. Absent from an older bundle = no term.
    res_density_countries: List[str] = field(default_factory=list)
    res_density_center: float = 0.0
    # Hotel 지상층수 / shape terms (LODGING_SHAPE_COUNTRIES): countries and centres, frozen at fit time.
    # Absent from an older bundle = no term.
    lodging_shape_countries: List[str] = field(default_factory=list)
    lodging_level_center: float = 0.0
    lodging_shape_center: float = 0.0
    # Countries below TIME_COUNTRY_MIN_ROWS get a HARD-CODED annual rate here instead of
    # a learned yx_<country> slope -- see FIXED_TIME_RATES. Never overlaps time_columns:
    # make_spec only puts a country in one or the other.
    fixed_time_rates: Dict[str, float] = field(default_factory=dict)
    # TYPE_TIME_AREA_WEIGHTED and the decay rates fit() learned (TIME_DECAY_COUNTRIES). Absent from an older bundle = a Mixed
    # row's type slopes by label, and straight-line slopes.
    type_time_area_weighted: bool = False
    time_decay_rates: Dict[str, float] = field(default_factory=dict)
    # RAIL_ACCESS_COUNTRIES' decay tau (minutes) fit() learned. Absent from an older bundle = no rail_access column.
    rail_access_tau: Dict[str, float] = field(default_factory=dict)
    # LAND_ONLY_TIME_GROUP and RETAIL_INTENSITY_TIME_COUNTRIES' centre (mean log land / floor area per country),
    # frozen at fit time. Absent from an older bundle = land-only rows in their label's group, no intensity term.
    land_only_time_group: bool = False
    retail_intensity_centers: Dict[str, float] = field(default_factory=dict)
    # USE_AREA_SHARES, frozen at fit time. Absent from an older bundle = shares by label (and Mixed split).
    use_area_shares: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "countries": list(self.countries),
            "types": list(self.types),
            "slope_subtypes": list(self.slope_subtypes),
            "k_columns": list(self.k_columns),
            "m_columns": list(self.m_columns),
            "theta": [float(v) for v in self.theta],
            "phi": [float(v) for v in self.phi],
            "land_price_countries": list(self.land_price_countries),
            "redevelopment_lp_countries": list(self.redevelopment_lp_countries),
            "strata_land_countries": list(self.strata_land_countries),
            "strata_factor_countries": list(self.strata_factor_countries),
            "strata_factor": {str(k): float(v) for k, v in self.strata_factor.items()},
            "zone_levels": {str(k): [str(z) for z in v] for k, v in self.zone_levels.items()},
            "zone_reference": {str(k): str(v) for k, v in self.zone_reference.items()},
            "zone_class_map": {str(k): {str(z): str(c) for z, c in v.items()} for k, v in self.zone_class_map.items()},
            "zone_slope_terms": {str(k): [str(t) for t in v] for k, v in self.zone_slope_terms.items()},
            "land_price_log_centers": {k: float(v) for k, v in self.land_price_log_centers.items()},
            "revpar_log_centers": {k: float(v) for k, v in self.revpar_log_centers.items()},
            "govt_bond_center": float(self.govt_bond_center),
            "govt_bond_country_centers": {k: float(v) for k, v in self.govt_bond_country_centers.items()},
            "revpar_unknown_column": bool(self.revpar_unknown_column),
            "bcr_centers": {k: float(v) for k, v in self.bcr_centers.items()},
            "bcr_cells": list(self.bcr_cells),
            "parking_centers": {k: float(v) for k, v in self.parking_centers.items()},
            "parking_cells": list(self.parking_cells),
            "expw_by_type": str(self.expw_by_type),
            "expw_type_cells": list(self.expw_type_cells),
            "expw_pool_cells": list(self.expw_pool_cells),
            "kr_size_centers": {k: float(v) for k, v in self.kr_size_centers.items()},
            "kr_land_centers": {k: float(v) for k, v in self.kr_land_centers.items()},
            "size_centers": {k: float(v) for k, v in self.size_centers.items()},
            "mixed_area_weighted": bool(self.mixed_area_weighted),
            "data_center_own_type": bool(self.data_center_own_type),
            "carrier_hotel_flag": bool(self.carrier_hotel_flag),
            "bts_flag": bool(self.bts_flag),
            "data_center_segments": list(self.data_center_segments),
            "master_lease_flag": bool(self.master_lease_flag),
            "parking_industrial_share": bool(self.parking_industrial_share),
            "level_log_center": float(self.level_log_center),
            "population_countries": list(self.population_countries),
            "population_log_center": float(self.population_log_center),
            "population_slope_by_country": bool(self.population_slope_by_country),
            "population_type_split_countries": list(self.population_type_split_countries),
            "population_type_split_types": list(self.population_type_split_types),
            "cbd_slope_by_country": bool(self.cbd_slope_by_country),
            "cbd_office_split": bool(self.cbd_office_split),
            "lodging_subtypes": list(self.lodging_subtypes),
            "size_bases": list(self.size_bases),
            "location_countries": list(self.location_countries),
            "location_encoding": str(self.location_encoding),
            "expw_decay_km": float(self.expw_decay_km),
            "rail_log_cap_km": float(self.rail_log_cap_km),
            "rail_pop_scale": float(self.rail_pop_scale),
            "land_term_countries": (None if self.land_term_countries is None
                                    else list(self.land_term_countries)),
            # Marks the None-vs-[] reading above; its absence means a legacy bundle.
            "land_term_countries_literal": True,
            "land_term_no_intercept_countries": list(self.land_term_no_intercept_countries),
            "land_term_intercept_only_countries": list(self.land_term_intercept_only_countries),
            "density_countries": (None if self.density_countries is None
                                  else list(self.density_countries)),
            "land_only_bases": list(self.land_only_bases),
            "land_only_country_bases": list(self.land_only_country_bases),
            "far_fallbacks": {k: float(v) for k, v in self.far_fallbacks.items()},
            "far_default": float(self.far_default),
            "time_columns": list(self.time_columns),
            "gamma": [float(v) for v in self.gamma],
            "year_center": float(self.year_center),
            "fixed_time_rates": {k: float(v) for k, v in self.fixed_time_rates.items()},
            "type_time_area_weighted": bool(self.type_time_area_weighted),
            "time_decay_rates": {k: float(v) for k, v in self.time_decay_rates.items()},
            "rail_access_tau": {k: float(v) for k, v in self.rail_access_tau.items()},
            "land_only_time_group": bool(self.land_only_time_group),
            "use_area_shares": bool(self.use_area_shares),
            "retail_intensity_centers": {k: float(v) for k, v in self.retail_intensity_centers.items()},
            "min_wage_countries": list(self.min_wage_countries),
            "min_wage_as_of": self.min_wage_as_of,
            "min_wage_log_center": float(self.min_wage_log_center),
            "res_density_countries": list(self.res_density_countries),
            "res_density_center": float(self.res_density_center),
            "lodging_shape_countries": list(self.lodging_shape_countries),
            "lodging_level_center": float(self.lodging_level_center),
            "lodging_shape_center": float(self.lodging_shape_center),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "BuildersModelSpec":
        return cls(
            countries=list(payload.get("countries") or []),
            types=list(payload.get("types") or []),
            slope_subtypes=list(payload.get("slope_subtypes") or []),
            k_columns=list(payload.get("k_columns") or []),
            m_columns=list(payload.get("m_columns") or []),
            theta=list(payload.get("theta") or []),
            phi=list(payload.get("phi") or []),
            land_price_countries=list(payload.get("land_price_countries") or []),
            # A bundle written before 2026-09-23 has no key: no redevelopment multiple.
            redevelopment_lp_countries=list(payload.get("redevelopment_lp_countries") or []),
            strata_land_countries=list(payload.get("strata_land_countries") or []),
            strata_factor_countries=list(payload.get("strata_factor_countries") or []),
            strata_factor={str(k): float(v) for k, v in (payload.get("strata_factor") or {}).items()},
            zone_levels={str(k): [str(z) for z in v] for k, v in (payload.get("zone_levels") or {}).items()},
            zone_reference={str(k): str(v) for k, v in (payload.get("zone_reference") or {}).items()},
            zone_class_map={str(k): {str(z): str(c) for z, c in v.items()}
                            for k, v in (payload.get("zone_class_map") or {}).items()},
            zone_slope_terms={str(k): [str(t) for t in v] for k, v in (payload.get("zone_slope_terms") or {}).items()},
            land_price_log_centers={k: float(v) for k, v in (payload.get("land_price_log_centers") or {}).items()},
            # A bundle written before RevPAR existed has no centers, and _common_block
            # then reads every Lodging row as unknown -- which is exactly how those
            # bundles behaved, since they had no RevPAR column at all.
            revpar_log_centers={k: float(v) for k, v in (payload.get("revpar_log_centers") or {}).items()},
            govt_bond_center=float(payload.get("govt_bond_center") or 0.0),
            govt_bond_country_centers={k: float(v) for k, v
                                        in (payload.get("govt_bond_country_centers") or {}).items()},
            revpar_unknown_column=bool(payload.get("revpar_unknown_column", True)),
            bcr_centers={k: float(v) for k, v in (payload.get("bcr_centers") or {}).items()},
            bcr_cells=list(payload.get("bcr_cells") or []),
            parking_centers={k: float(v) for k, v
                             in (payload.get("parking_centers") or {}).items()},
            parking_cells=list(payload.get("parking_cells") or []),
            expw_by_type=str(payload.get("expw_by_type") or "off"),
            expw_type_cells=list(payload.get("expw_type_cells") or []),
            expw_pool_cells=list(payload.get("expw_pool_cells") or []),
            kr_size_centers={k: float(v) for k, v in (payload.get("kr_size_centers") or {}).items()},
            kr_land_centers={k: float(v) for k, v in (payload.get("kr_land_centers") or {}).items()},
            size_centers={k: float(v) for k, v in (payload.get("size_centers") or {}).items()},
            mixed_area_weighted=bool(payload.get("mixed_area_weighted") or False),
            data_center_own_type=bool(payload.get("data_center_own_type") or False),
            carrier_hotel_flag=bool(payload.get("carrier_hotel_flag") or False),
            bts_flag=bool(payload.get("bts_flag") or False),
            data_center_segments=list(payload.get("data_center_segments") or []),
            master_lease_flag=bool(payload.get("master_lease_flag") or False),
            parking_industrial_share=bool(payload.get("parking_industrial_share") or False),
            level_log_center=float(payload.get("level_log_center") or 0.0),
            # A bundle written before population replaced city_tier has neither key, so every row
            # keeps city_tier -- which is how that bundle was trained.
            population_countries=list(payload.get("population_countries") or []),
            population_log_center=float(payload.get("population_log_center") or 0.0),
            # A bundle written before the slope went per country has no key: one shared slope.
            population_slope_by_country=bool(payload.get("population_slope_by_country") or False),
            # A bundle written before the type split has no key: no country splits by type.
            population_type_split_countries=list(payload.get("population_type_split_countries") or []),
            population_type_split_types=list(payload.get("population_type_split_types") or []),
            # A bundle written before is_cbd went per country has no key: one shared coefficient.
            cbd_slope_by_country=bool(payload.get("cbd_slope_by_country") or False),
            # A bundle written before the office split has no key: one CBD column per country.
            cbd_office_split=bool(payload.get("cbd_office_split") or False),
            lodging_subtypes=list(payload.get("lodging_subtypes") or []),
            size_bases=list(payload.get("size_bases") or []),
            location_countries=list(payload.get("location_countries") or []),
            # Bundles written before the encoding was recorded were all trained with
            # the distance proxies banded one-hot.
            location_encoding=str(payload.get("location_encoding") or "onehot"),
            expw_decay_km=float(payload.get("expw_decay_km") or EXPRESSWAY_DECAY_KM),
            rail_log_cap_km=float(payload.get("rail_log_cap_km") or RAIL_LOG_CAP_KM),
            rail_pop_scale=float(payload.get("rail_pop_scale") or RAIL_POP_SCALE),
            # A legacy bundle (no _literal key) stored [] for "every country".
            land_term_countries=(
                (None if payload.get("land_term_countries") is None
                 else list(payload["land_term_countries"]))
                if payload.get("land_term_countries_literal")
                else (list(payload.get("land_term_countries") or []) or None)),
            land_term_no_intercept_countries=list(
                payload.get("land_term_no_intercept_countries") or []),
            land_term_intercept_only_countries=list(
                payload.get("land_term_intercept_only_countries") or []),
            density_countries=(None if payload.get("density_countries") is None
                               else list(payload["density_countries"])),
            land_only_bases=list(payload.get("land_only_bases") or []),
            land_only_country_bases=list(payload.get("land_only_country_bases") or []),
            far_fallbacks={k: float(v) for k, v in (payload.get("far_fallbacks") or {}).items()},
            far_default=float(payload.get("far_default") or 1.0),
            # Bundles written before the time index existed have no columns, which
            # build_time_matrix turns into a constant factor of 1 -- i.e. they keep
            # behaving exactly as they did.
            time_columns=list(payload.get("time_columns") or []),
            gamma=[float(v) for v in (payload.get("gamma") or [])],
            year_center=float(payload.get("year_center") or 2020.0),
            # A bundle written before fixed rates existed has none, i.e. every country
            # that was below TIME_COUNTRY_MIN_ROWS stays flat -- how it was trained.
            fixed_time_rates={k: float(v) for k, v in (payload.get("fixed_time_rates") or {}).items()},
            # A bundle written before 2026-10-15 has neither key: label slopes, straight lines.
            type_time_area_weighted=bool(payload.get("type_time_area_weighted") or False),
            time_decay_rates={k: float(v) for k, v in (payload.get("time_decay_rates") or {}).items()},
            # A bundle written before 2026-10-16 has no rail access term.
            rail_access_tau={k: float(v) for k, v in (payload.get("rail_access_tau") or {}).items()},
            land_only_time_group=bool(payload.get("land_only_time_group") or False),
            use_area_shares=bool(payload.get("use_area_shares") or False),
            retail_intensity_centers={k: float(v) for k, v in (payload.get("retail_intensity_centers") or {}).items()},
            # A bundle written before the minimum-wage term has none of these keys, and no such column.
            min_wage_countries=list(payload.get("min_wage_countries") or []),
            min_wage_as_of=payload.get("min_wage_as_of"),
            min_wage_log_center=float(payload.get("min_wage_log_center") or 0.0),
            # A bundle written before the density term has neither key, and no such column.
            res_density_countries=list(payload.get("res_density_countries") or []),
            res_density_center=float(payload.get("res_density_center") or 0.0),
            lodging_shape_countries=list(payload.get("lodging_shape_countries") or []),
            lodging_level_center=float(payload.get("lodging_level_center") or 0.0),
            lodging_shape_center=float(payload.get("lodging_shape_center") or 0.0),
        )


def _num(frame: pd.DataFrame, col: str) -> pd.Series:
    if col not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[col], errors="coerce")


def _flag(frame: pd.DataFrame, col: str) -> pd.Series:
    """A nullable boolean column as a plain True/False mask, with null read as False.

    The column arrives from parquet as object or as pandas' nullable boolean depending
    on whether any row is null, and a null here means "not established" rather than
    "false", so it must not propagate into the arithmetic that follows.
    """
    if col not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    return frame[col].fillna(False).astype(bool)


def land_only_mask(frame: pd.DataFrame) -> pd.Series:
    """Rows whose price bought land and no building (see LAND_ONLY_BASES)."""
    if "land_only_basis" not in frame.columns:
        return pd.Series(False, index=frame.index)
    basis = frame["land_only_basis"].astype("string").str.strip().str.lower()
    return basis.isin(LAND_ONLY_BASES).fillna(False)


def redevelopment_flag(frame: pd.DataFrame, country: pd.Series) -> pd.Series:
    """1.0 on a redevelopment row of a REDEVELOPMENT_MULTIPLE_COUNTRIES country, else 0 -- absent land_only_basis
    included, which is every REIT asset."""
    basis = (frame["land_only_basis"].astype("string").str.strip().str.lower()
             if "land_only_basis" in frame.columns else pd.Series(pd.NA, index=frame.index, dtype="string"))
    return (country.isin(list(REDEVELOPMENT_MULTIPLE_COUNTRIES)) & basis.eq("redevelopment")).fillna(False).astype(float)


def commercial_zone(frame: pd.DataFrame) -> pd.Series:
    """1.0 where the row's 용도지역 is a 상업지역 (중심·일반·근린·유통), else 0 -- see REDEVELOPMENT_COMMERCIAL_COLUMN."""
    zone = (frame[ZONE_COLUMN].astype("string") if ZONE_COLUMN in frame.columns
            else pd.Series(pd.NA, index=frame.index, dtype="string"))
    return zone.str.contains("상업", regex=False).fillna(False).astype(float)


def is_density_column(name: str) -> bool:
    """Whether a location-block column is one of the zoning-density terms (see BuildersModelSpec.density_countries)."""
    return name.startswith(("log_far", "log_height", "density_")) or name == "far_over_max"


def _spec_has_k_column(spec: Optional["BuildersModelSpec"], name: str) -> bool:
    """Whether a fitted spec names a location column in some country's k (k_<country>__<name>)."""
    if spec is None:
        return False
    return any(c.endswith(f"__{name}") for c in spec.k_columns)


def _spec_has_m_column(spec: Optional["BuildersModelSpec"], name: str) -> bool:
    """Whether a fitted spec names a building-term column (m_columns carry plain names)."""
    return spec is not None and name in spec.m_columns


def _spec_uses_density(spec: Optional["BuildersModelSpec"]) -> bool:
    """Whether a fitted spec carries density columns in k -- true of any bundle fitted while DENSITY_IN_K was on."""
    if spec is None:
        return False
    return any("__" in c and is_density_column(c.split("__", 1)[1]) for c in spec.k_columns)


def _density_countries(frame: pd.DataFrame, countries: List[str]) -> List[str]:
    """Countries with at least one row carrying a zoning reading (FAR, height, or 'no ceiling').

    A country with none has no information for the density block to carry: every density
    column is zero or a constant, so those coefficients are free parameters and one of them is
    collinear with the country's k intercept.
    """
    has = ((_num(frame, "zoning_max_far") > 0) | (_num(frame, "zoning_max_height") > 0)
           | _flag(frame, "zoning_density_unlimited")).fillna(False)
    have = set(frame.loc[has, "country"].astype("string").str.strip().dropna())
    return [c for c in countries if c in have]


def _parking_share(frame: pd.DataFrame) -> pd.Series:
    """주차면적 / 연면적, 0에서 0.8 사이. 0은 실제 값(주차장 없음)이므로 결측과 구분한다."""
    return _num(frame, PARKING_AREA_COLUMN).clip(0.0, 0.8)


def _parking_value(frame: pd.DataFrame) -> pd.Series:
    """PARKING_FORM이 고른 읽기 하나. 결측은 NaN으로 남겨 두고 게이트가 플래그로 받는다."""
    if PARKING_FORM == "intensity":
        # 연면적 1000㎡당 대수, 로그. 0대는 로그가 없으니 결측으로 본다 -- 대장에 주차가
        # 0으로 오는 행은 '주차장이 없다'와 '이 행에 안 적혔다'가 구분되지 않는다.
        v = _num(frame, PARKING_INTENSITY_COLUMN)
        return np.log(v.where(v > 0))
    return _parking_share(frame)


def _parking_industrial_share(frame: pd.DataFrame, basis: pd.Series, sub: pd.Series) -> pd.Series:
    """parking_area / gross_floor_area where PARKING_AS_INDUSTRIAL_SHARE applies, else 0."""
    parking = _num(frame, PARKING_AREA_SQM_COLUMN)
    gfa = _num(frame, "gross_floor_area")
    share = (parking / gfa.where(gfa > 0)).clip(0.0, PARKING_SHARE_CAP)
    gate = (basis == "GFA").fillna(False) & ~(_subtype_has(sub, "Parking") > 0)
    return share.where(gate).fillna(0.0)


def _road_band(dist: pd.Series) -> pd.Series:
    """Expressway-edge band per row, 0 nearest. Unknown distance reads as the farthest band,
    the convention _location_block uses."""
    edges = np.asarray(EXPRESSWAY_PROXIMITY_TIER_EDGES_KM, dtype=float)
    band = pd.Series(np.searchsorted(edges, dist.to_numpy(dtype=float), side="right"),
                     index=dist.index, dtype=float).where(dist.notna())
    return band.fillna(float(len(edges))).astype(int)


def _expw_band(frame: pd.DataFrame) -> pd.Series:
    return _road_band(_num(frame, "dist_to_nearest_expressway_km"))


def strata_owned_mask(frame: pd.DataFrame) -> pd.Series:
    """구분소유 rows (is_strata=1) that record the owned floor area their price bought."""
    owned = _num(frame, "owned_gross_floor_area")
    return (_num(frame, "is_strata") == 1) & owned.notna() & (owned > 0)


def areas(frame: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """(land_area, building_size, basis).

    Land is 0 where unknown rather than dropped: 18% of the pool has no land_area,
    and a zero simply switches that row to "priced on the building alone", which
    the has_land flag in the m exponent then lets the fit account for. Dropping
    them instead would throw away a sixth of the training data.
    """
    land = _num(frame, "land_area").fillna(0.0).clip(lower=0.0)
    size, basis = ppf.effective_size(frame)
    size = size.fillna(0.0).clip(lower=0.0)

    # 구분소유 (user's decision 2026-09-15): the price bought the owned floors and their 대지권,
    # not the building, so the row prices on owned_gross_floor_area and owned_land_area while
    # gross_floor_area / land_area stay the whole building for everything that reads scale. A
    # strata row with no owned land prices on no land -- which leaves it ineligible
    # (builders_eligible) rather than borrowing the whole site's land.
    strata = strata_owned_mask(frame)
    if bool(strata.any()):
        land = land.where(~strata, _num(frame, "owned_land_area").fillna(0.0).clip(lower=0.0))
        size = size.where(~strata, _num(frame, "owned_gross_floor_area"))
        basis = basis.where(~strata, "GFA")

    # A land-only purchase bought the ground; the building either was demolished or
    # belongs to the tenant, so it contributed nothing to the price. Zeroing the size
    # here rather than in the database keeps the recorded floor area intact --
    # 해운대그랜드호텔 really did have 102,317 sqm -- while stopping that area from
    # dragging the building coefficient down. The row then reads as price = k * land,
    # the single most informative shape there is for identifying a unit land price.
    size = size.where(~land_only_mask(frame), 0.0)

    if PARKING_NETS_OUT_AREA:
        # 건축법 연면적은 주차 데크를 포함한다(용적률 산정용 연면적에서만 빠진다). 그래서
        # gross_floor_area 안에는 임대 불가능한 바닥이 들어 있고, 한국 오피스는 그 비중이
        # 중앙값 24.3%다. 계수를 하나 더 세우는 대신 분모에서 빼 버리는 형태 -- 추정할
        # 파라미터가 없다. 값이 없는 행은 그대로 두므로 순연면적과 연면적이 한 프레임에
        # 섞이고, 그 대가로 유형 더미가 평균 차이를 흡수한다.
        typ = (frame["type"].astype("string").str.strip()
               if "type" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
        share = _parking_share(frame)
        # 비중의 분모가 대장 연면적이므로 size가 연면적으로 잡힌 행에서만 뺀다. NLA로
        # 잡힌 행에서 빼면 이미 빠진 것을 두 번 빼는 셈이고, UNITS 행은 애초에 ㎡가 아니다.
        gate = (typ.isin(list(PARKING_TYPES)).fillna(False)
                & share.notna() & (basis == "GFA"))
        size = size.where(~gate, size * (1.0 - share.fillna(0.0)))

    return land, size, basis


def _area_log_size(size: pd.Series, basis: pd.Series) -> pd.Series:
    """log building size on area-basis rows; NaN on UNITS and zero-size (land-only) rows."""
    return np.log(size.where((size > 0) & (basis != ppf.SIZE_BASIS_UNITS)))


def _effective_type(frame: pd.DataFrame, own_dc: bool) -> pd.Series:
    """The type label this model encodes by. With own_dc, a non-Mixed row whose type or subtype
    names a data centre reads as DATA_CENTER_TYPE rather than its raw Industrial label."""
    typ = (frame["type"].astype("string").str.strip() if "type" in frame.columns
           else pd.Series(pd.NA, index=frame.index, dtype="string"))
    if not own_dc:
        return typ
    from app.model.subtype_taxonomy import has_datacenter

    sub = frame["subtype"] if "subtype" in frame.columns else pd.Series(None, index=frame.index)
    is_dc = pd.Series(
        [str(t).strip().lower() != "mixed" and (has_datacenter(s) or has_datacenter(t))
         for t, s in zip(typ.fillna(""), sub)],
        index=frame.index)
    return typ.mask(is_dc, DATA_CENTER_TYPE)


def _mixed_type_weights(frame: pd.DataFrame, own_dc: bool) -> pd.DataFrame:
    """Share of each model type for the given Mixed rows. The floor-area shares come from the
    same taxonomy the cap-rate model and the pricing engine use; with own_dc, the part of the
    Industrial share that belongs to a data-centre component moves to its own type. A row whose
    subtype names no known use comes back all NaN."""
    from app.model import subtype_taxonomy as taxonomy

    parents = list(taxonomy.PARENT_TYPES)
    columns = parents + ([DATA_CENTER_TYPE] if own_dc else [])
    records = []
    for _, row in frame.iterrows():
        dummies = taxonomy.compute_type_dummies(
            row.get("type"), row.get("subtype"), name=row.get("name"), address=row.get("address"))
        shares = {p: float(dummies.get(f"type_{p}", 0.0)) for p in parents}
        if own_dc and shares["Industrial"] > 0:
            tokens = [t for t in str(row.get("subtype") or "").split("+")
                      if taxonomy._token_parent(t) == "Industrial"]
            dc_tokens = [t for t in tokens if taxonomy.has_datacenter(t)]
            if dc_tokens:
                moved = shares["Industrial"] * len(dc_tokens) / len(tokens)
                shares["Industrial"] -= moved
                shares[DATA_CENTER_TYPE] = moved
        total = sum(shares.values())
        records.append({c: (shares.get(c, 0.0) if total > 0 else np.nan) for c in columns})
    return pd.DataFrame(records, index=frame.index, columns=columns)


def _subtype_parent(name: str, own_dc: bool) -> Optional[str]:
    """The main type a subtype term nests under. See SUBTYPE_PARENT_TYPE."""
    if name == DATA_CENTER_TYPE and own_dc:
        return DATA_CENTER_TYPE
    if name in SUBTYPE_PARENT_TYPE:
        return SUBTYPE_PARENT_TYPE[name]
    from app.model import subtype_taxonomy as taxonomy

    return taxonomy._token_parent(name)


def _dc_segment(frame: pd.DataFrame) -> pd.Series:
    """DATA_CENTER_SEGMENT_COLUMN as a trimmed lower-case string; NA where not recorded."""
    if DATA_CENTER_SEGMENT_COLUMN not in frame.columns:
        return pd.Series(pd.NA, index=frame.index, dtype="string")
    seg = frame[DATA_CENTER_SEGMENT_COLUMN].astype("string").str.strip().str.lower()
    return seg.replace("", pd.NA)


def _subtype_has(sub: pd.Series, name: str) -> pd.Series:
    """1.0 where one of the subtype's "+"-separated uses is `name`, any data-centre spelling counting
    as a data centre. A single-use label matches as it did exactly; "Office + Data Center" now has
    a data centre in it."""
    from app.model import subtype_taxonomy as taxonomy

    want = name.strip().lower()
    dc = taxonomy.has_datacenter(name)

    def hit(value) -> float:
        if value is None or pd.isna(value):
            return 0.0
        tokens = [t.strip() for t in str(value).split("+") if t.strip()]
        return float(any((taxonomy.has_datacenter(t) if dc else t.lower() == want) for t in tokens))

    return pd.Series([hit(v) for v in sub], index=sub.index, dtype=float)


def _type_shares(frame: pd.DataFrame, typ: pd.Series, spec: BuildersModelSpec) -> pd.DataFrame:
    """Each row's share of every main type the building terms read, the reference type included: 1 on
    a single-use row's own type, the floor-area split on a Mixed row when the spec spreads Mixed
    (MIXED_AREA_WEIGHTED). A Mixed row that names no use the taxonomy knows keeps its share on Mixed."""
    weights = None
    if spec.mixed_area_weighted:
        is_mixed = (typ == "Mixed").fillna(False).astype(bool)
        if bool(is_mixed.any()):
            weights = _mixed_type_weights(frame.loc[is_mixed], spec.data_center_own_type)
            weights = weights.loc[weights.notna().any(axis=1)]
    parents = {_subtype_parent(n, spec.data_center_own_type) for n in spec.slope_subtypes}
    names = ({str(t) for t in typ.dropna().unique()} | set(spec.types) | set(BCR_TYPES)
             | set(SUBTYPE_PARENT_TYPE.values()) | {p for p in parents if p}
             | {REVPAR_TYPE, DATA_CENTER_TYPE})
    if weights is not None:
        names |= set(weights.columns)
    if spec.use_area_shares:
        names |= set(USE_AREA_COLUMNS)
    out = pd.DataFrame({n: (typ == n).fillna(False).astype(float) for n in sorted(names)},
                       index=frame.index)
    if weights is not None and len(weights):
        for n in out.columns:
            out.loc[weights.index, n] = weights[n].fillna(0.0) if n in weights.columns else 0.0
    if spec.use_area_shares:
        # See USE_AREA_SHARES: a row the register placed takes its uses' floor-area shares.
        areas = pd.DataFrame({n: _num(frame, col) for n, col in USE_AREA_COLUMNS.items()}, index=frame.index)
        total = areas.sum(axis=1, min_count=1)
        sub = (frame["subtype"].astype("string") if "subtype" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
        keep_label = ((_num(frame, "is_strata") == 1)
                      | ((typ == "Retail") & sub.str.contains("Automotive", regex=False)).fillna(False)
                      | land_only_mask(frame)
                      | (typ == DATA_CENTER_TYPE).fillna(False)
                      | (_subtype_has(sub, DATA_CENTER_TYPE) > 0))
        use = (total > 0).fillna(False) & ~keep_label.fillna(False).astype(bool)
        if bool(use.any()):
            shares = areas.loc[use].fillna(0.0).div(total[use], axis=0)
            out.loc[use, :] = 0.0
            for n in shares.columns:
                out.loc[use, n] = shares[n]
    return out


def _population_terms(frame: pd.DataFrame, spec: BuildersModelSpec) -> Tuple[pd.Series, pd.Series]:
    """(centred log population, rows that carry one) -- see POPULATION_IN_PLACE_OF_TIER.

    A row carries one when its country is one of the spec's population countries and its count is
    known. Zero people is a count: it is floored at one person before the log, so an empty square
    kilometre sits at log(1) = 0 rather than at minus infinity.
    """
    if not spec.population_countries:
        return pd.Series(0.0, index=frame.index), pd.Series(False, index=frame.index)
    country = (frame["country"].astype("string").str.strip()
               if "country" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
    pop = _num(frame, POPULATION_COLUMN)
    uses = (country.isin(list(spec.population_countries)).fillna(False).astype(bool)
            & pop.notna() & (pop >= 0))
    value = np.log(pop.where(uses).clip(lower=1.0)) - spec.population_log_center
    return value.where(uses, 0.0).astype(float), uses


def population_column_name(country: str) -> str:
    """m's per-country population slope column, next to c_/u_/yx_<country>."""
    return f"log_pop_{country}"


def cbd_column_name(country: str, part: Optional[str] = None) -> str:
    """m's per-country is_cbd column -- see CBD_SLOPE_BY_COUNTRY. `part` is "office" or "other"
    under CBD_OFFICE_SPLIT."""
    return f"is_cbd_{country}" if part is None else f"is_cbd_{part}_{country}"


def population_type_column_name(country: str, type_or_rest: str) -> str:
    """m's per-(country, type) population slope column -- see POPULATION_TYPE_SPLIT_COUNTRIES.
    `type_or_rest` is one of spec.population_type_split_types, or "Rest" for every other type."""
    return f"{population_column_name(country)}_{type_or_rest}"


def _population_columns_in_m(frame: pd.DataFrame, spec: BuildersModelSpec) -> Dict[str, pd.Series]:
    """m's population column(s): the one shared `log_pop`, or -- under
    POPULATION_SLOPE_BY_COUNTRY -- one column per population country holding that country's own
    rows and 0 everywhere else, so each country carries its own slope. A row with no count reads 0
    (the centre) either way.

    A country in POPULATION_TYPE_SPLIT_COUNTRIES further splits its own column: each type in
    population_type_split_types gets that type's SHARE of the row (_type_shares, the same
    area-weighted split the t_<type> building terms use for a Mixed row) times log_pop, and every
    other type shares one "Rest" column -- see population_type_column_name and
    POPULATION_TYPE_SPLIT_COUNTRIES for why (Office and Industrial measured with opposite signs,
    2026-09-22)."""
    value = _population_terms(frame, spec)[0]
    if not spec.population_slope_by_country:
        return {"log_pop": value}
    country = (frame["country"].astype("string").str.strip()
               if "country" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
    split_countries = set(spec.population_type_split_countries)
    out: Dict[str, pd.Series] = {}
    typ, shares = None, None
    if split_countries:
        typ = _effective_type(frame, spec.data_center_own_type)
        shares = _type_shares(frame, typ, spec)
    for c in spec.population_countries:
        col = value.where((country == c).fillna(False).astype(bool), 0.0)
        if c not in split_countries:
            out[population_column_name(c)] = col
            continue
        rest = pd.Series(1.0, index=frame.index)
        for t in spec.population_type_split_types:
            share = shares[t] if t in shares.columns else pd.Series(0.0, index=frame.index)
            out[population_type_column_name(c, t)] = col * share
            rest = rest - share
        out[population_type_column_name(c, "Rest")] = col * rest.clip(lower=0.0)
    return out


def _common_block(frame: pd.DataFrame, spec: BuildersModelSpec) -> pd.DataFrame:
    land, size, basis = areas(frame)
    typ = _effective_type(frame, spec.data_center_own_type)
    sub = frame["subtype"].astype("string").str.strip() if "subtype" in frame.columns else pd.Series(pd.NA, index=frame.index, dtype="string")
    out = pd.DataFrame(index=frame.index)
    # See SUBTYPE_PARENT_TYPE: every type-specific term in this block is scaled by its type's share.
    shares = _type_shares(frame, typ, spec)
    for name in spec.types:
        out[f"t_{name}"] = shares[name]
    if spec.parking_industrial_share:
        # See PARKING_AS_INDUSTRIAL_SHARE: the garage's share of the floor area leaves every type column
        # for Industrial. Only the t_ columns move; `shares` stays as it is for the type-specific terms.
        parked = _parking_industrial_share(frame, basis, sub)
        for name in spec.types:
            out[f"t_{name}"] = out[f"t_{name}"] * (1.0 - parked)
        if "Industrial" in spec.types:
            out["t_Industrial"] = out["t_Industrial"] + parked
    for name in spec.slope_subtypes:
        parent = _subtype_parent(name, spec.data_center_own_type)
        out[f"st_{name}"] = _subtype_has(sub, name) * (shares[parent] if parent else 1.0)
        if name == "Parking" and spec.parking_industrial_share:
            # See PARKING_SUBTYPE_TERM: a garage inside an office's 연면적 carries the term at its share.
            out["st_Parking"] = out["st_Parking"] + _parking_industrial_share(frame, basis, sub)
    if spec.data_center_segments:
        # See DATA_CENTER_SEGMENT_IN_M: one-hots in place of st_Data Center, nested where it was.
        dc_parent = _subtype_parent(DATA_CENTER_TYPE, spec.data_center_own_type)
        dc_nest = _subtype_has(sub, DATA_CENTER_TYPE) * shares[dc_parent]
        seg = _dc_segment(frame)
        for name in spec.data_center_segments:
            out[f"dcseg_{name}"] = (seg == name).fillna(False).astype(float) * dc_nest
        if f"st_{DATA_CENTER_TYPE}" in out.columns:
            # The subtype term survives only for rows whose segment was never established.
            out[f"st_{DATA_CENTER_TYPE}"] = out[f"st_{DATA_CENTER_TYPE}"] * seg.isna().astype(float)
    if spec.carrier_hotel_flag:
        # See CARRIER_HOTEL_FLAG_IN_M.
        dc_parent = _subtype_parent(DATA_CENTER_TYPE, spec.data_center_own_type)
        out["carrier_hotel"] = (_flag(frame, CARRIER_HOTEL_COLUMN).astype(float)
                                * _subtype_has(sub, DATA_CENTER_TYPE) * shares[dc_parent])
    if spec.master_lease_flag:
        # See MASTER_LEASE_FLAG_IN_M: nested like the carrier-hotel term.
        ml_parent = _subtype_parent(DATA_CENTER_TYPE, spec.data_center_own_type)
        out["dc_master_lease"] = (_flag(frame, MASTER_LEASE_COLUMN).astype(float)
                                  * _subtype_has(sub, DATA_CENTER_TYPE) * shares[ml_parent])
    if spec.bts_flag:
        # See BTS_FLAG_IN_M.
        bts_parent = _subtype_parent(BTS_SUBTYPE, spec.data_center_own_type)
        out["bts"] = (_flag(frame, BTS_COLUMN).astype(float)
                     * _subtype_has(sub, BTS_SUBTYPE) * shares[bts_parent])
    if LOCATION_IN_M:
        cbd = _num(frame, "is_cbd").fillna(ppf.IS_CBD_DEFAULT)
        if spec.cbd_slope_by_country:
            # See CBD_SLOPE_BY_COUNTRY: each country's rows load their own column, 0 elsewhere.
            ctry_c = (frame["country"].astype("string").str.strip()
                      if "country" in frame.columns
                      else pd.Series(pd.NA, index=frame.index, dtype="string"))
            office = (shares["Office"] if "Office" in shares.columns
                      else pd.Series(0.0, index=frame.index))
            for name in spec.countries:
                own = cbd.where((ctry_c == name).fillna(False).astype(bool), 0.0)
                if spec.cbd_office_split:
                    # See CBD_OFFICE_SPLIT: the row's Office share carries the office premium, the rest
                    # the other one -- a Mixed row splits by area, as every type term in this block does.
                    out[cbd_column_name(name, "office")] = own * office
                    out[cbd_column_name(name, "other")] = own * (1.0 - office)
                else:
                    out[cbd_column_name(name)] = own
        else:
            out["is_cbd"] = cbd
        out["city_tier"] = _num(frame, "city_tier").fillna(ppf.CITY_TIER_DEFAULT)
        if spec.population_countries:
            # See POPULATION_IN_PLACE_OF_TIER: a row with a population carries it instead of its tier.
            # log_pop itself joins at the end of the block.
            _, uses_population = _population_terms(frame, spec)
            out["city_tier"] = out["city_tier"].where(~uses_population, 0.0)
    # UNITS rows measure keys/doors, not sqm, so m for them is a per-unit value.
    # The flag lets one parameter carry that change of unit.
    out["is_units"] = (basis == ppf.SIZE_BASIS_UNITS).astype(float)
    # One level per area basis, reference absent. See SIZE_BASIS_LEVEL_IN_M.
    for basis_name in spec.size_bases:
        out[f"b_{basis_name}"] = (basis == basis_name).astype(float)
    out["has_land"] = (land > 0).astype(float)
    if TEMP_CONTROL_IN_M:
        # Share of the building that is temperature-controlled, 0 to 1. See the switch.
        out["temp_control"] = _num(frame, "temp_control").fillna(0.0).clip(0.0, 1.0)
    if REVPAR_IN_M or _spec_has_m_column(spec, "log_revpar"):
        # Centred log RevPAR plus an unknown flag -- the age/age_unknown convention. A 0
        # contributes nothing to the exponent and the flag carries the level difference,
        # rather than a missing RevPAR asserting "this hotel takes one currency unit per
        # available room per night". Gated on Lodging so the flag reads as "a hotel nobody
        # has measured" and not "an office block", and scaled by the Lodging share, so a
        # hotel-office building carries it for its hotel part (SUBTYPE_PARENT_TYPE).
        #
        # Note what this means at inference: the pricing engine's one-row frame carries no
        # revpar column, so every REIT hotel prices on the unknown branch. The feature
        # earns its keep there by taking hotel quality OUT of the residual the other
        # coefficients are fitted against, not by moving any single asset's answer.
        revpar = _num(frame, "revpar")
        currency = (frame["currency"].astype("string").str.strip().str.upper()
                    if "currency" in frame.columns
                    else pd.Series(pd.NA, index=frame.index, dtype="string"))
        centre = currency.map(spec.revpar_log_centers).astype("float64")
        lodging_share = shares[REVPAR_TYPE]
        is_lodging = lodging_share > 0
        has = revpar.notna() & (revpar > 0) & centre.notna() & is_lodging
        out["log_revpar"] = ((np.log(revpar.where(has)) - centre) * lodging_share).fillna(0.0)
        if spec.revpar_unknown_column:
            out["revpar_unknown"] = (is_lodging & ~has).astype(float) * lodging_share
    if LEVEL_IN_M:
        lv = _num(frame, "level")
        lv = lv.where(lv >= 1.0)
        out["log_level"] = (np.log(lv) - spec.level_log_center).fillna(0.0)
        out["level_unknown"] = lv.isna().astype(float)

    if BCR_IN_M:
        bcr = _num(frame, "building_coverage_ratio").clip(0.0, 1.0)
        ctry = (frame["country"].astype("string").str.strip()
                if "country" in frame.columns
                else pd.Series(pd.NA, index=frame.index, dtype="string"))
        excluded = (sub.isin(list(BCR_EXCLUDE_SUBTYPES)).fillna(False) if BCR_EXCLUDE_SUBTYPES
                    else pd.Series(False, index=frame.index))
        for name in BCR_TYPES:
            # The type's own country cells, so a Mixed row with a share of this type is gated the
            # way a single-use row of it would be, and carries the term at that share.
            share = shares[name]
            cell = (name + "|" + ctry).isin(list(spec.bcr_cells)).fillna(False)
            gate = cell & (share > 0) & ~excluded
            tag = name.replace(" ", "_")
            centre = float(spec.bcr_centers.get(name, 0.0))
            out[f"bcr_{tag}"] = ((bcr - centre) * share).where(gate & bcr.notna()).fillna(0.0)
            out[f"bcr_{tag}_unknown"] = (gate & bcr.isna()).astype(float) * share

    if PARKING_IN_M:
        pv = _parking_value(frame)
        ctry = (frame["country"].astype("string").str.strip()
                if "country" in frame.columns
                else pd.Series(pd.NA, index=frame.index, dtype="string"))
        cell = typ.astype("string") + "|" + ctry
        fires = cell.isin(list(spec.parking_cells)).fillna(False)
        for name in PARKING_TYPES:
            gate = fires & (typ == name)
            tag = name.replace(" ", "_")
            centre = float(spec.parking_centers.get(name, 0.0))
            out[f"park_{tag}"] = (pv - centre).where(gate & pv.notna()).fillna(0.0)
            out[f"park_{tag}_unknown"] = (gate & pv.isna()).astype(float)

    if spec.kr_size_centers:
        # See KR_SIZE_IN_M_TYPES.
        ctry_s = (frame["country"].astype("string").str.strip().fillna("").astype(str)
                  if "country" in frame.columns else pd.Series("", index=frame.index))
        typ_s = typ.fillna("").astype(str)
        logsize = np.log(size.where((size > 0) & (basis != ppf.SIZE_BASIS_UNITS)))
        for name, centre in spec.kr_size_centers.items():
            gate = (ctry_s == KR_SCALE_COUNTRY) & (typ_s == name)
            out[f"krsize_{name.replace(' ', '_')}"] = (logsize - centre).where(gate).fillna(0.0)

    if spec.size_centers:
        # See SIZE_IN_M_BY_TYPE.
        area_log = _area_log_size(size, basis)
        for name, centre in spec.size_centers.items():
            share = shares[name] if name in shares.columns else 0.0
            out[f"sz_{name.replace(' ', '_')}"] = (share * (area_log - centre)).fillna(0.0)

    if spec.expw_by_type == "m" and spec.expw_type_cells:
        # See EXPRESSWAY_BY_TYPE. The type's own reference band carries no column.
        band_m = _expw_band(frame)
        typ_m = typ.fillna("").astype(str)
        for cell in spec.expw_type_cells:
            tname, b = cell.split("|")
            out[f"expw_{tname.replace(' ', '_')}_t{b}"] = (
                (typ_m == tname) & (band_m == int(b))).astype(float)

    if VACANCY_IN_M:
        # 0 is a real value here (fully leased), so a null cannot be folded into it the way
        # temp_control's is -- the flag carries the level difference instead, as age does.
        vac = _num(frame, "vacancy").clip(0.0, 1.0)
        vgate = pd.Series(True, index=frame.index)
        if VACANCY_EXCLUDE_LODGING:
            vgate = typ != REVPAR_TYPE
        if VACANCY_FORM == "log_occupied":
            value = np.log(np.maximum(1.0 - vac, VACANCY_FLOOR))
        else:
            value = vac
        out["vacancy"] = value.where(vgate & vac.notna()).fillna(0.0)
        out["vacancy_unknown"] = (vgate & vac.isna()).astype(float)

    if LODGING_SUBTYPE_IN_M:
        gate = shares[REVPAR_TYPE] > 0
        if LODGING_SUBTYPE_ONLY_WHEN_REVPAR_UNKNOWN:
            rp = _num(frame, "revpar")
            ccy2 = (frame["currency"].astype("string").str.strip().str.upper()
                    if "currency" in frame.columns
                    else pd.Series(pd.NA, index=frame.index, dtype="string"))
            known = (rp.notna() & (rp > 0)
                     & ccy2.map(spec.revpar_log_centers).astype("float64").notna())
            gate = gate & ~known
        for name in spec.lodging_subtypes:
            hit = gate & (_subtype_has(sub, name) > 0)
            out[f"lst_{name.replace(' ', '_')}"] = hit.astype(float) * shares[REVPAR_TYPE]
    if AGE_IN_M:
        completion = _num(frame, "completion_year")
        age = ppf.transaction_year(frame) - completion
        age = age.where(age.notna() & (age >= 0))
        # age is entered centered-at-zero-for-unknown, same convention as the
        # 개별공시지가 term in build_matrices: 0 for an unknown vintage contributes
        # nothing to the exponent, and the companion flag carries the level difference
        # instead of asserting "brand new".
        out["age"] = (age / ppf.YEAR_SCALE).fillna(0.0)
        out["age_unknown"] = age.isna().astype(float)
        # The renovation enters as the number of years it rolls the age clock BACK,
        # not as a second age. A second age needs its own unknown-flag, and that flag
        # is 0 on exactly the 95 renovated rows -- every one of them an old building
        # (median 29 years from completion to renovation) -- so it reads as "this is an
        # old building" and re-measures what `age` already measures. The offset has no
        # such flag: a building that was never renovated has an offset of ZERO, which
        # is a real quantity rather than a missing one, so all 544 rows carry the same
        # variable on the same scale. Its coefficient is then directly readable against
        # `age`'s -- equal and opposite means a renovation fully resets the clock, zero
        # means it buys nothing.
        renovation = _num(frame, "renovation_year")
        offset = renovation - completion
        offset = offset.where(offset.notna() & (offset > 0) & age.notna(), 0.0)
        out["reno_offset"] = offset / ppf.YEAR_SCALE
        if RENO_UNKNOWN_AGE_YEARS is not None:
            out["reno_unknown"] = (
                (age >= RENO_UNKNOWN_AGE_YEARS) & renovation.isna()
            ).fillna(False).astype(float)
    if LOCATION_IN_M and spec.population_countries:
        for name, column in _population_columns_in_m(frame, spec).items():
            out[name] = column
    return out


def _realized_and_permitted_far(frame: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """(realized floor-area ratio, statutory permitted maximum) -- either may be NaN."""
    land, size, basis = areas(frame)
    realized = (size / land.where(land > 0)).replace([np.inf, -np.inf], np.nan)
    realized = realized.where((basis != ppf.SIZE_BASIS_UNITS) & (size > 0) & (realized > 0))
    zoning = _num(frame, "zoning_max_far")
    return realized, zoning.where(zoning > 0)


def far_over_max(frame: pd.DataFrame) -> pd.Series:
    """1 where the standing building already exceeds today's permitted maximum.

    Such a parcel carries development rights a new building could not obtain -- New
    York is full of them, because the 1961 Zoning Resolution left the existing stock
    grandfathered and the bonus/air-rights machinery has been adding to it since (40
    Wall Street stands at FAR 30.9 against a permitted 15.0, One Vanderbilt at 38.1).
    Those excess rights attach to the LAND, not to the building -- that is precisely
    what makes them transferable as TDR -- so the land is worth more than its permitted
    maximum says, and k needs to know.

    Deliberately BINARY. The obvious alternative, the size of the overage, is a
    function of the subject's own floor area, and k * land with k carrying size/land
    is theta * size -- exactly the m * size term. A 0/1 flag carries the fact without
    the magnitude, so it stays independent of the building term.
    """
    realized, zoning = _realized_and_permitted_far(frame)
    return ((realized > zoning) & realized.notna() & zoning.notna()).astype(float)


def far_series(frame: pd.DataFrame, spec: Optional["BuildersModelSpec"] = None) -> pd.Series:
    """Realized floor-area ratio, with the spec's frozen fallbacks for missing rows.

    UNITS-basis rows are deliberately NOT given a FAR: their size is a count of keys
    or doors, so size/land is a ratio of a count to an area, not a density. They take
    the country x type fallback like any other row that cannot be measured.
    """
    realized, zoning = _realized_and_permitted_far(frame)
    # The PERMITTED maximum leads and the realized ratio only fills in behind it.
    # k prices the ground, and what the ground is worth is what may be built on it,
    # not what an owner happened to build: the realized ratio is endogenous, it is
    # undefined for a parcel that traded as land (areas() zeroes that row's size, so
    # it was being fitted with a country x type MEDIAN -- a fabricated density in the
    # very coefficient those rows exist to identify), and being size/land it drags the
    # subject's own building area into a term that multiplies land. The permitted
    # maximum has none of those properties. Collected from PLUTO for the New York
    # comps; elsewhere the realized ratio, then the fallback chain, still stand in.
    far = (zoning.fillna(realized) if DENSITY_SOURCE == "permitted_first"
           else realized.fillna(zoning))

    country = frame["country"].astype("string").str.strip() if "country" in frame.columns else pd.Series(pd.NA, index=frame.index, dtype="string")
    typ = frame["type"].astype("string").str.strip() if "type" in frame.columns else pd.Series(pd.NA, index=frame.index, dtype="string")
    keys = country.fillna("") + "|" + typ.fillna("")
    if spec is not None and spec.far_fallbacks:
        fallback = keys.map(spec.far_fallbacks).astype("float64")
        return far.fillna(fallback).fillna(spec.far_default).clip(lower=0.0)
    # No spec yet (make_spec is deriving the fallbacks right now): use the frame's own
    # group medians. Every fitted spec then carries those values, so inference never
    # has to reproduce this branch.
    cell = far.groupby(keys).transform("median")
    return far.fillna(cell).fillna(far.median()).fillna(1.0).clip(lower=0.0)


def _location_block(frame: pd.DataFrame, encoding: Optional[str] = None,
                    spec: Optional["BuildersModelSpec"] = None) -> pd.DataFrame:
    """Location quality terms for the LAND price.

    These were missing from k entirely until 2026-09-06, which is why every US
    office in the same (type, is_cbd, city_tier) cell came out with an identical
    unit land price of $41.06/sqm: k had no way to tell Times Square from a
    suburban park. Transit and road access are exactly what a unit land price is
    supposed to move, so they belong here rather than only in the building term.
    Distances enter **banded**, not as raw km, per docs/DISTANCE_PROXY_CLASSIFICATION.md:
    the raw column is canonical for storage but is dropped from every feature matrix
    in favour of ``rail_proximity_tier`` / ``expressway_proximity_tier``. The reason
    bites here specifically -- 188 of our rows sit 30 km+ from any station and the
    tail reaches 2,644 km (Karratha, Anchorage, Perth), because "no urban rail within
    50 km" is answered with the distance to the nearest station anywhere. Under
    log1p(km) that tail is a live regressor spanning ~8 log units; banded, every one
    of them is simply the farthest tier, which is the actual fact being recorded.

    How the bands enter is set by ``encoding`` and is a measured choice, not a
    stylistic one -- see LOCATION_ENCODING.
    """
    encoding = encoding or LOCATION_ENCODING
    if encoding not in LOCATION_ENCODINGS:
        raise ValueError(f"unknown location encoding {encoding!r}; expected one of {LOCATION_ENCODINGS}")
    out = pd.DataFrame(index=frame.index)
    if encoding in ROAD_CLASS_ENCODINGS:
        mway = _num(frame, "dist_to_nearest_motorway_km")
        trunk = _num(frame, "dist_to_nearest_trunk_km")
        road_sets = ([("expw", np.fmin(mway, trunk))] if encoding == "motorway_or_trunk"
                     else [("mway", mway), ("trunk", trunk)])
        for prefix, dist in road_sets:
            band = _road_band(dist)
            for b in range(len(EXPRESSWAY_PROXIMITY_TIER_EDGES_KM)):
                out[f"{prefix}_t{b}"] = (band == b).astype(float)
    if encoding == "expressway_exp":
        decay = spec.expw_decay_km if spec is not None else EXPRESSWAY_DECAY_KM
        out["expw_exp"] = np.exp(-_num(frame, "dist_to_nearest_expressway_km") / decay).fillna(0.0)
    # Density proxies (RAIL_LOG_IN_K / LOT_SIZE_IN_K). Built for a new fit when the switch is on, and
    # for any bundle that names them, whatever the switch says now.
    if RAIL_LOG_IN_K or _spec_has_k_column(spec, "rail_log1p_km"):
        cap = spec.rail_log_cap_km if spec is not None else RAIL_LOG_CAP_KM
        # NaN stays NaN on purpose: see RAIL_LOG_IN_K.
        out["rail_log1p_km"] = np.log1p(_num(frame, "dist_to_nearest_rail_km").clip(lower=0.0, upper=cap))
    if RAIL_X_POP_IN_K or _spec_has_k_column(spec, RAIL_X_POP_COLUMN):
        cap = spec.rail_log_cap_km if spec is not None else RAIL_LOG_CAP_KM
        scale = spec.rail_pop_scale if spec is not None else RAIL_POP_SCALE
        proximity = np.log1p(cap) - np.log1p(_num(frame, "dist_to_nearest_rail_km").clip(lower=0.0, upper=cap))
        # NaN stays NaN when either input is missing: see RAIL_X_POP_IN_K.
        out[RAIL_X_POP_COLUMN] = proximity * _num(frame, "population_1km") / scale
    if LOT_SIZE_IN_K or _spec_has_k_column(spec, "log_lot_area"):
        lot, _, _ = areas(frame)
        out["log_lot_area"] = np.log(lot.where(lot > 0)).fillna(0.0)
    rail = _num(frame, "dist_to_nearest_rail_km")
    expw = _num(frame, "dist_to_nearest_expressway_km")
    for prefix, dist, edges in (
        ("rail", rail, RAIL_PROXIMITY_TIER_EDGES_KM),
        ("expw", expw, EXPRESSWAY_PROXIMITY_TIER_EDGES_KM),
    ):
        tier = pd.Series(
            np.searchsorted(np.asarray(edges, dtype=float), dist.to_numpy(dtype=float), side="right"),
            index=frame.index, dtype=float,
        ).where(dist.notna())
        # Missing distance -> the farthest band, i.e. the omitted reference, so an
        # unknown location gets no location premium rather than an imputed one.
        tier = tier.fillna(len(edges))
        if encoding in ("none", "expressway_exp") or encoding in ROAD_CLASS_ENCODINGS:
            continue
        if encoding == "expressway":
            if prefix != "expw":
                continue
            for band in range(len(edges)):
                out[f"{prefix}_t{band}"] = (tier == band).astype(float)
            continue
        if encoding == "onehot":
            for band in range(len(edges)):  # len(edges) itself is the reference
                out[f"{prefix}_t{band}"] = (tier == band).astype(float)
        elif encoding == "ordinal":
            out[f"{prefix}_tier"] = tier
        else:  # "rawlog"
            out[f"log_{prefix}"] = np.log1p(dist).fillna(
                float(np.log1p(dist).median()) if dist.notna().any() else 0.0)

    # Local built density: how much building stands per sqm of ground AROUND this
    # site (investor_tools/osm_built_density.py). Permitted density is the first-order
    # determinant of a unit land price -- our US comps trade at $400/sqm of land at
    # FAR<0.3 and $60,000/sqm above FAR 3, a 150x range -- but the subject's OWN FAR
    # cannot go in k: k*land with k = theta*(size/land) is theta*size, exactly
    # collinear with the m*size term. The NEIGHBOURHOOD's density is not, because it
    # never reads the subject's building area, and the gap between the two (a site
    # under-built for its block) is exactly the part worth fitting.
    #
    # log1p because the effect of the first storey is not the twentieth, and because
    # the raw measure spans 0.02 (rural Napa) to 8.2 (Lower Manhattan).
    #
    # DENSITY_IN_K decides what a NEW fit gets. A bundle fitted while it was on still names the
    # density columns in its k_columns, and inference must build them for it: otherwise the
    # reindex in build_matrices fills them with 0 and the bundle prices every site as if its
    # permitted FAR were 1 -- silently, with no error (measured when the switch went off on
    # 2026-09-24: the previous US bundle's MSLE on its own rows went 0.32 -> 0.75).
    if DENSITY_IN_K or _spec_uses_density(spec):
        for column in DENSITY_COLUMNS:
            values = far_series(frame, spec) if column == "far" else _num(frame, column).fillna(0.0)
            values = np.log1p(pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=0.0))
            if column == "far" and DENSITY_SPLIT_BY_SOURCE:
                # One column per DEFINITION of density, not one column for both. A
                # permitted maximum and a realized ratio are different measurements of
                # different things, and while zoning_max_far is collected for part of
                # the pool a single coefficient has to describe whichever the row
                # happened to get -- which is what makes partial coverage cost
                # accuracy rather than merely fail to add any. Splitting lets each
                # definition keep its own slope; every row loads exactly one column,
                # the other being log1p(0) = 0, so nothing is fabricated and coverage
                # can grow one city at a time without disturbing the rows already fitted.
                _, zoning = _realized_and_permitted_far(frame)
                has = zoning.notna()
                out["log_far_permitted"] = values.where(has, 0.0)
                if DENSITY_REALIZED_IN_K:
                    out["log_far_realized"] = values.where(~has, 0.0)
                else:
                    # Two measurements of permitted density, one indicator between them.
                    #
                    # Most US jurisdictions publish a permitted HEIGHT rather than a
                    # permitted FAR -- of those checked so far, Charlotte, Indianapolis,
                    # Detroit, Knoxville, Novi and Fort Worth all regulate by height and
                    # state no FAR at all -- so height reaches parcels that FAR never
                    # will. It is exogenous in the same way and, like FAR, never reads
                    # the subject's own floor area.
                    #
                    # The indicator is deliberately ONE column, not one per measurement.
                    # A jurisdiction publishes FAR or height, rarely both, so separate
                    # far_unknown and height_unknown flags would be near-complements --
                    # summing to a constant across almost every row, which is collinear
                    # and leaves neither coefficient identified. A single
                    # density_unknown, true only when NEITHER measure exists, keeps the
                    # three states ("measured by FAR", "measured by height", "not
                    # measured") distinct and independent.
                    has_any = has
                    if HEIGHT_IN_K:
                        height = _num(frame, "zoning_max_height")
                        has_height = height.notna() & (height > 0)
                        out["log_height_permitted"] = np.log1p(
                            height.where(has_height).fillna(0.0).clip(lower=0.0))
                        has_any = has | has_height
                    # A parcel whose ordinance sets NO ceiling is a third state, not a
                    # kind of unknown -- see DENSITY_UNLIMITED_IN_K for why it is folded
                    # in here anyway, and what each alternative measured.
                    if DENSITY_UNLIMITED_IN_K:
                        unlimited = _flag(frame, "zoning_density_unlimited")
                        out["density_unlimited"] = (unlimited & ~has_any).astype(float)
                        out["density_unknown"] = (~has_any & ~unlimited).astype(float)
                    else:
                        out["density_unknown"] = (~has_any).astype(float)
            else:
                out[f"log_{column}"] = values
        if GRANDFATHER_FLAG:
            out["far_over_max"] = far_over_max(frame)

    out["is_cbd"] = _num(frame, "is_cbd").fillna(ppf.IS_CBD_DEFAULT)
    out["city_tier"] = _num(frame, "city_tier").fillna(ppf.CITY_TIER_DEFAULT)
    if spec is not None and spec.population_countries:
        # See POPULATION_IN_PLACE_OF_TIER. build_matrices gives a population country this column and
        # no city_tier, and every other country the reverse.
        out["log_pop"] = _population_terms(frame, spec)[0]
    if spec is not None and spec.rail_access_tau:
        # See RAIL_ACCESS_COUNTRIES. Each country's rows at its own tau; another country's rows read 0.
        country = (frame["country"].astype("string").str.strip() if "country" in frame.columns
                   else pd.Series(pd.NA, index=frame.index, dtype="string"))
        col = pd.Series(0.0, index=frame.index)
        for name, tau in spec.rail_access_tau.items():
            rows = (country == name).fillna(False).astype(bool)
            if bool(rows.any()):
                col[rows] = rail_access_values(frame.loc[rows], float(tau)) / RAIL_ACCESS_SCALE
        out[RAIL_ACCESS_COLUMN] = col
    return out


def build_matrices(frame: pd.DataFrame, spec: BuildersModelSpec) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Design matrices for k (LINEAR) and m (log-linear).

    k is linear in its parameters -- ``k = max(0, x'theta)`` -- not exp(x'theta).
    Two reasons, both measured 2026-09-06:

    * **Stability.** Under exp() a single coefficient excursion is exponentiated,
      and CV MAPE came out at 2,041,828% against the linear form's 80% on the same
      design. A land price cannot blow up by orders of magnitude from one step.
    * **Interpretation.** Each coefficient reads directly as "this much currency
      per sqm of land", and the Korean anchor becomes ``a * 개별공시지가`` so ``a``
      IS the 공시지가 -> market multiple that the gas land model estimates at
      1.27-1.33. Under exp() that term was a log-elasticity instead.

    m stays exp(z'phi): it spans orders of magnitude across currencies and must be
    strictly positive, and it has no anchor to keep a linear version in range.
    """
    country = frame["country"].astype("string").str.strip() if "country" in frame.columns else pd.Series(pd.NA, index=frame.index, dtype="string")
    common = _common_block(frame, spec)
    loc = _location_block(frame, spec.location_encoding, spec)

    cty = pd.DataFrame(index=frame.index)
    for name in spec.countries:
        cty[f"c_{name}"] = (country == name).astype(float)

    # k: every country gets its own intercept AND its own location/density
    # coefficients -- full interaction, no row threshold. A gated version was tried
    # (2026-09-07) and removed on the user's instruction: the whole point of a
    # per-country unit land price is that each country's own coefficients are its
    # own, and a thin country sharing a pooled block gets someone else's. (The density
    # columns alone are gated, by data presence not row count: see density_countries.)
    #
    # A country outside spec.land_term_countries gets NO k columns at all, so its rows
    # price on m*size alone -- see LAND_TERM_COUNTRIES for why that can be the honest
    # answer rather than a failure.
    land_term = (list(spec.countries) if spec.land_term_countries is None
                 else [c for c in spec.countries if c in set(spec.land_term_countries)])
    blocks = {}
    for name in land_term:
        # An ANCHORED country gets no free intercept: k is a * 공시지가 and nothing
        # else, so `a` is exactly the 공시지가 -> market multiple that the gas land
        # model independently puts at 1.27-1.33. With an intercept alongside it, `a`
        # is not that multiple at all -- measured 2026-09-08, an intercept of
        # 1,278,062 KRW/sqm on top of a = 0.934 made the EFFECTIVE multiple 4.49 at
        # the 10th percentile of 공시지가 and 0.98 at the 90th, because a constant
        # added to a per-parcel value dominates wherever that value is small.
        # An unanchored country keeps its intercept unless it is listed in
        # LAND_TERM_NO_INTERCEPT_COUNTRIES, where the location terms are the whole of k.
        if (name in set(spec.land_price_countries)
                or name in set(spec.land_term_no_intercept_countries)):
            continue
        blocks[f"k_{name}"] = cty[f"c_{name}"]
    # Location and density terms go to UNANCHORED countries only. For an anchored one
    # the published land price IS the location measurement -- 개별공시지가 and 地価公示
    # are set parcel by parcel precisely to capture where the land is and what may be
    # built on it -- so is_cbd / city_tier / log(FAR) on top of it is the same fact
    # counted twice. The fit agrees: with both present all eight of those coefficients
    # came out at exactly 0.
    split_expw = spec.expw_by_type == "k" and spec.location_encoding == "expressway"
    population_countries = set(spec.population_countries)
    density_countries = set(spec.density_countries or ())
    # A flat-land-price country keeps the intercept above and NONE of the location columns below
    # (LAND_TERM_INTERCEPT_ONLY_COUNTRIES): its k is one number, so the coefficient reads directly as
    # "currency per sqm of land in this country".
    intercept_only = set(spec.land_term_intercept_only_countries)
    for col in loc.columns:
        for name in land_term:
            if name in set(spec.land_price_countries) or name in intercept_only:
                continue
            if split_expw and col.startswith("expw_t"):
                continue
            # A population country swaps its tier column for log_pop (POPULATION_IN_PLACE_OF_TIER). Any
            # other country's log_pop column would be all zero: a free parameter nothing constrains.
            if (col == "city_tier" and name in population_countries) or (
                    col == "log_pop" and name not in population_countries):
                continue
            # A country with no zoning reading anywhere gets no density columns -- see
            # BuildersModelSpec.density_countries. None = every land-term country (legacy bundle).
            if (spec.density_countries is not None and is_density_column(col)
                    and name not in density_countries):
                continue
            if col in ("rail_log1p_km", RAIL_X_POP_COLUMN):
                # Its NaN is kept (RAIL_LOG_IN_K / RAIL_X_POP_IN_K), so another country's row must read
                # 0 outright: 0 * NaN would hand that row the NaN too.
                blocks[f"k_{name}__{col}"] = loc[col].where(cty[f"c_{name}"] == 1.0, 0.0)
                continue
            blocks[f"k_{name}__{col}"] = cty[f"c_{name}"] * loc[col]
    if split_expw:
        # See EXPRESSWAY_BY_TYPE. Each row loads at most one band column: its own
        # (type, band) cell if the spec froze one, else the pooled band column.
        typ_k = (frame["type"].astype("string").str.strip().fillna("").astype(str)
                 if "type" in frame.columns else pd.Series("", index=frame.index))
        band_k = _expw_band(frame)
        for name in land_term:
            if name in set(spec.land_price_countries) or name in intercept_only:
                continue
            in_c = cty[f"c_{name}"]
            own = pd.Series(0.0, index=frame.index)
            for cell in spec.expw_type_cells:
                cname, tname, b = cell.split("|")
                if cname != name:
                    continue
                hit = in_c * ((typ_k == tname) & (band_k == int(b))).astype(float)
                blocks[f"k_{name}__expw_{tname.replace(' ', '_')}_t{b}"] = hit
                own = own + hit
            for cell in spec.expw_pool_cells:
                cname, b = cell.split("|")
                if cname != name:
                    continue
                blocks[f"k_{name}__expw_t{b}"] = (
                    in_c * (band_k == int(b)).astype(float) * (1.0 - own.clip(0.0, 1.0)))
    # A k coefficient for each land-only basis that earns one (LAND_ONLY_BASES_WITH_OWN_K).
    # Without it the ground-lease discount would land on the country intercept that
    # every ordinary row also uses. Additive, in currency per sqm: k is linear, so a
    # multiplicative discount is not expressible here.
    lob = frame["land_only_basis"].astype("string").str.strip().str.lower()         if "land_only_basis" in frame.columns else pd.Series(pd.NA, index=frame.index, dtype="string")
    for label in spec.land_only_bases:
        if label not in LAND_ONLY_BASES_WITH_OWN_K:
            continue
        flag = (lob == label).astype(float)
        for name in land_term:
            if spec.land_only_country_bases and f"{name}|{label}" not in set(spec.land_only_country_bases):
                continue
            blocks[f"k_{name}__{label}"] = cty[f"c_{name}"] * flag
    # A 底地 discount is NOT redundant with the anchor: the published land price values
    # the ground unencumbered, and the whole point of a 事業用定期借地権 is that it runs
    # with the land. So this one stays even for anchored countries.
    # See ZONE_IN_K_COUNTRIES: one column per zone class the training rows carried, against the reference class,
    # and per class one column for each slope term. A row of that country with no zone, or a class training never
    # saw, is NaN in each -- no land price. A bundle with no class map names the zones themselves (the first form).
    if spec.zone_levels:
        zone = (frame[ZONE_COLUMN].astype("string").str.strip() if ZONE_COLUMN in frame.columns
                else pd.Series(pd.NA, index=frame.index, dtype="string"))
        for name, levels in spec.zone_levels.items():
            if name not in land_term:
                continue
            in_c = (country == name).fillna(False).astype(bool)
            class_map = spec.zone_class_map.get(name)
            level_of = zone.map(class_map).astype("string") if class_map else zone
            known = level_of.isin(list(levels) + [spec.zone_reference.get(name, "")]).fillna(False).astype(bool)
            for level in levels:
                hit = (level_of == level).fillna(False).astype(float)
                col = hit.where(known | ~in_c, np.nan).where(in_c, 0.0)
                blocks[f"k_{name}__zone_{level}"] = col
                for term in spec.zone_slope_terms.get(name, []):
                    base = blocks.get(f"k_{name}__{term}")
                    if base is None:
                        continue
                    # The term only where the row is of this class: a missing rail distance on another class's
                    # row stays out of this column (that row's own rail column already carries the NaN).
                    blocks[f"k_{name}__zone_{level}__x_{term}"] = col * base.where(col != 0, 1.0)
    Xk = pd.DataFrame(blocks, index=frame.index)

    # 개별공시지가 enters LEVEL (not log), so its coefficient is the market multiple.
    lp = _num(frame, "public_land_price")
    has_lp = (lp.notna() & (lp > 0)).astype(float)
    for name in spec.land_price_countries:
        in_country = (country == name).astype(float)
        Xk[f"lp_{name}"] = lp.fillna(0.0) * in_country * has_lp
        Xk[f"lpflag_{name}"] = has_lp * in_country
    if spec.redevelopment_lp_countries:
        # See REDEVELOPMENT_LP_MULTIPLE_COUNTRIES: a redevelopment row's 공시지가 takes a second multiple.
        redev = (lob == "redevelopment").fillna(False).astype(float)
        for name in spec.redevelopment_lp_countries:
            Xk[f"lp_redev_{name}"] = (lp.fillna(0.0) * (country == name).fillna(False).astype(float)
                                      * has_lp * redev)
    if spec.strata_land_countries:
        # See STRATA_LAND_TERM: a non-residential 구분소유 row's 공시지가 multiple falls with the share of the
        # building it does not own.
        unowned = strata_unowned_share(frame, spec)
        for name in spec.strata_land_countries:
            Xk[f"{STRATA_LAND_COLUMN_PREFIX}{name}"] = (
                lp.fillna(0.0) * (country == name).fillna(False).astype(float) * has_lp * unowned)
    if spec.kr_land_centers:
        # See KR_LAND_SIZE_IN_K_TYPES: k = 공시지가 x (a + b x (log land - centre)) on these rows.
        land_k, _, _ = areas(frame)
        typ_kk = (frame["type"].astype("string").str.strip().fillna("").astype(str)
                  if "type" in frame.columns else pd.Series("", index=frame.index))
        in_kr = (country == KR_SCALE_COUNTRY).fillna(False).astype(float)
        logland = np.log(land_k.where(land_k > 0))
        for name, centre in spec.kr_land_centers.items():
            gate = (typ_kk == name).astype(float) * in_kr * has_lp
            Xk[f"kr_lpsize_{name.replace(' ', '_')}"] = (
                lp.fillna(0.0) * gate * (logland - centre).fillna(0.0))

    Xm = pd.concat([cty, common], axis=1)
    # The per-country UNITS intercept REPLACES the per-sqm one for those rows
    # rather than shifting it. Adding was the obvious first try and it explodes:
    # when a fold leaves a country with no UNITS rows to train on, its UNITS
    # coefficient stays at zero and m becomes the country's PER-SQM price applied
    # to a count of keys -- 4.2m KRW per hotel key, or a trillion won for a
    # 240-key building. Replacing means an unidentified UNITS intercept degrades to
    # exp(0) = 1 currency unit per key, i.e. the row prices on land alone, which is
    # wrong but bounded.
    is_units = common["is_units"]
    for name in spec.countries:
        Xm[f"c_{name}"] = cty[f"c_{name}"] * (1.0 - is_units)
        Xm[f"u_{name}"] = cty[f"c_{name}"] * is_units
    if spec.res_density_countries:
        Xm[RESIDENTIAL_DENSITY_COLUMN] = residential_density_term(frame, spec)
    if spec.lodging_shape_countries:
        Xm[LODGING_LEVEL_COLUMN], Xm[LODGING_SHAPE_COLUMN] = lodging_shape_terms(frame, spec)

    if spec.k_columns:
        Xk = Xk.reindex(columns=spec.k_columns, fill_value=0.0)
    if spec.m_columns:
        Xm = Xm.reindex(columns=spec.m_columns, fill_value=0.0)
    # Every k gap reads 0 except the rail columns, which must stay missing (RAIL_LOG_IN_K /
    # RAIL_X_POP_IN_K): 0 in rail_log1p_km would mean "at a station", and 0 in rail_prox_x_pop "no rail
    # nearby" -- either one a claim about the site that nobody measured.
    # The zone columns stay missing too (ZONE_IN_K_COUNTRIES): 0 in all of them would price the row at the
    # reference class, a claim about the parcel nobody looked up.
    # And rail access (RAIL_ACCESS_COUNTRIES): 0 there would mean nobody reachable by rail.
    Xk = Xk.astype("float64")
    Xk = Xk.fillna({c: 0.0 for c in Xk.columns
                    if not (c.endswith("__rail_log1p_km") or c.endswith(f"__{RAIL_X_POP_COLUMN}")
                            or c.endswith(f"__{RAIL_ACCESS_COLUMN}") or "__zone_" in c)})
    # Same for the residential density: a residential building with no unit count is NaN there
    # (RESIDENTIAL_DENSITY_COUNTRIES), not a site of average density. And for the hotel terms: a Korean
    # hotel with no 건축면적 or 지상층수 is not an average-shaped one (LODGING_SHAPE_COUNTRIES).
    Xm = Xm.astype("float64")
    keep_nan = {RESIDENTIAL_DENSITY_COLUMN, LODGING_LEVEL_COLUMN, LODGING_SHAPE_COLUMN}
    return Xk, Xm.fillna({c: 0.0 for c in Xm.columns if c not in keep_nan})


def lodging_shape_terms(frame: pd.DataFrame, spec: BuildersModelSpec) -> Tuple[pd.Series, pd.Series]:
    """(log 지상층수 - centre, log(연면적 / (건축면적 x 지상층수)) - centre), each x Lodging share; see
    LODGING_SHAPE_COUNTRIES.

    0 outside the spec's countries, on rows with no Lodging share and on rows with no building. NaN on a
    hotel building there with no 건축면적, 지상층수 or 연면적.
    """
    level_out = pd.Series(0.0, index=frame.index)
    shape_out = pd.Series(0.0, index=frame.index)
    shares = _type_shares(frame, _effective_type(frame, spec.data_center_own_type), spec)
    lodging = shares["Lodging"] if "Lodging" in shares.columns else pd.Series(0.0, index=frame.index)
    country = (frame["country"].astype("string").str.strip() if "country" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
    _, size, _ = areas(frame)
    need = (country.isin(spec.lodging_shape_countries).fillna(False) & (lodging > 0) & (size > 0)).to_numpy(dtype=bool)
    if need.any():
        log_level, log_shape = _lodging_logs(frame)
        level_out.loc[need] = ((log_level - spec.lodging_level_center) * lodging)[need]
        shape_out.loc[need] = ((log_shape - spec.lodging_shape_center) * lodging)[need]
    return level_out, shape_out


def _lodging_logs(frame: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """(log 지상층수, log 연면적 / (건축면적 x 지상층수)), NaN where any of the three is missing.

    All three describe one building: the whole building's level / building_area / gross_floor_area,
    except on a 구분소유 row whose owned scope is one whole 동 (owned_dong_level and
    owned_dong_building_area both set), which is read on that 동 against its owned 연면적.
    """
    level = _num(frame, "level")
    footprint = _num(frame, "building_area")
    gfa = _num(frame, "gross_floor_area")
    dong_level = _num(frame, "owned_dong_level")
    dong_footprint = _num(frame, "owned_dong_building_area")
    on_dong = (strata_owned_mask(frame) & (dong_level >= 1) & (dong_footprint > 0)).fillna(False)
    level = level.where(~on_dong, dong_level).where(lambda s: s >= 1)
    footprint = footprint.where(~on_dong, dong_footprint).where(lambda s: s > 0)
    gfa = gfa.where(~on_dong, _num(frame, "owned_gross_floor_area")).where(lambda s: s > 0)
    return np.log(level), np.log(gfa / (footprint * level))


def residential_density_term(frame: pd.DataFrame, spec: BuildersModelSpec) -> pd.Series:
    """(log units per hectare of land - center) x residential share; see RESIDENTIAL_DENSITY_COUNTRIES.

    0 on every row outside the spec's density countries, on rows with no residential share and on rows
    with no building (a land-only sale has no m term to feed). NaN on a residential building with no unit
    count or no land area.
    """
    out = pd.Series(0.0, index=frame.index)
    shares = _type_shares(frame, _effective_type(frame, spec.data_center_own_type), spec)
    residential = shares["Residential"] if "Residential" in shares.columns else pd.Series(0.0, index=frame.index)
    country = (frame["country"].astype("string").str.strip() if "country" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
    land, size, _ = areas(frame)
    need = (country.isin(spec.res_density_countries).fillna(False) & (residential > 0) & (size > 0)).to_numpy(dtype=bool)
    if need.any():
        units = _num(frame, "units")
        density = np.log((units / (land / 10000.0)).where((units > 0) & (land > 0)))
        out.loc[need] = ((density - spec.res_density_center) * residential)[need]
    return out


# How the land term is kept non-negative. "relu" is max(0, x'theta); "softplus" is the
# smooth version, s * log(1 + exp(x'theta / s)).
#
# The clip has a dead zone and the dead zone is large here. Where x'theta < 0 the
# derivative of k with respect to every theta is exactly zero, so those rows tell the
# optimiser nothing about the land term at all. Measured 2026-09-11 on the committed
# model: 111 of 163 US rows sit at k = 0, and across six row orders of the SAME frame
# the count of live US rows ranged 52 to 112, with 60 rows changing side purely with the
# summation order. A term fitted on a membership that unstable is not identified.
#
# K_SOFTPLUS_SCALE is in CURRENCY UNITS per sqm and is deliberately global: the three
# anchored/unanchored currencies differ by two to three orders of magnitude (Korean k
# runs ~4,000,000 KRW/sqm, US ~12,000 USD/sqm), so a scale chosen to soften the US hinge
# leaves Korea and Japan essentially linear.
#
# SOFTPLUS WAS TESTED AND DOES NOT HELP. Do not retry it without a new reason. Measured
# 2026-09-11 across six row orders at three scales, against the relu baseline:
#
#   link              all    US    US spread   log_far range    live US   flipping rows
#   relu            25.06  36.38      8.44pp     641..6,075     52..112              60
#   softplus s=200  25.14  36.56      2.67pp     119..4,663     55..134              96
#   softplus s=1000 24.94  36.20      9.06pp     170..5,630     79..163              84
#   softplus s=3000 25.46  38.63      7.68pp     185..9,155     96..163              76
#
# Accuracy is unchanged and the coefficient spread does not shrink; the count of rows
# changing side actually rises, because softening the hinge puts MORE rows near it. The
# dead zone was the wrong diagnosis. What the instability actually is: the fits are not
# equally good. Scoring every order's fitted parameters on one fixed frame gives MSLE
# 0.2228 at best and 0.2808 at worst, 26% apart -- the optimiser is landing in worse
# basins, not choosing among ties, and the cure is in the multi-start (see INIT_LAND_SHARES).
K_LINK = "relu"
K_SOFTPLUS_SCALE = 0.0


def _k_from(Xk: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """k >= 0. Clipped because a negative unit land price is not a thing; the clip also
    stops the optimiser buying fit with negative land."""
    raw = Xk @ np.asarray(theta)
    if K_LINK != "softplus" or K_SOFTPLUS_SCALE <= 0:
        return np.maximum(raw, 0.0)
    scale = float(K_SOFTPLUS_SCALE)
    out = scale * np.logaddexp(0.0, raw / scale)
    # A row whose k design is identically zero has NO land term by construction rather
    # than by fitting -- France, the UK and Belgium carry no k columns at all, so their
    # x'theta is exactly 0 for every parameter vector. softplus(0) = s*log 2 would hand
    # them a flat land price they were never given a coefficient for.
    return np.where(raw == 0.0, 0.0, out)


def _m_from(Xm: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return np.exp(np.clip(Xm @ np.asarray(phi), -MAX_EXPONENT, MAX_EXPONENT))


def govt_bond_term(frame: pd.DataFrame) -> pd.Series:
    """The 10y yield as it enters the exponent, before centring. NaN where unavailable."""
    rf = _num(frame, GOVT_BOND_COLUMN)
    if GOVT_BOND_FORM == "log_spread":
        return -np.log(np.maximum(rf + GOVT_BOND_SPREAD, 1e-4))
    return rf


def time_group(frame: pd.DataFrame) -> pd.Series:
    """The group whose time slope a row follows (TYPE_TIME_GROUPS): its type, except that a gas station
    (Retail / Automotive) is "Gas", apart from the rest of Retail."""
    typ = (frame["type"].astype("string").str.strip() if "type" in frame.columns
           else pd.Series(pd.NA, index=frame.index, dtype="string"))
    sub = (frame["subtype"].astype("string") if "subtype" in frame.columns
           else pd.Series(pd.NA, index=frame.index, dtype="string"))
    gas = ((typ == "Retail") & sub.str.contains("Automotive", regex=False)).fillna(False).astype(bool)
    return typ.where(~gas, "Gas")


def _bent_year(offset: np.ndarray, rate: float) -> np.ndarray:
    """(1 - exp(-rate x offset)) / rate / YEAR_SCALE -- the slope's year under TIME_DECAY_COUNTRIES; the straight
    offset / YEAR_SCALE at rate 0."""
    offset = np.asarray(offset, dtype=float)
    if abs(rate) < 1e-12:
        return offset / ppf.YEAR_SCALE
    return -np.expm1(-rate * offset) / rate / ppf.YEAR_SCALE


def _time_groups(frame: pd.DataFrame, land_only_own: bool) -> pd.Series:
    """time_group, with a land-only row in LAND_TIME_GROUP when land_only_own (LAND_ONLY_TIME_GROUP)."""
    groups = time_group(frame)
    if land_only_own:
        groups = groups.where(~land_only_mask(frame).to_numpy(), LAND_TIME_GROUP)
    return groups


def _log_land_intensity(frame: pd.DataFrame) -> pd.Series:
    """log(land_area / gross_floor_area) -- the whole building's -- NaN unless both are positive."""
    land, floor = _num(frame, "land_area"), _num(frame, "gross_floor_area")
    return np.log((land / floor).where((land > 0) & (floor > 0)))


def _retail_floor_share(frame: pd.DataFrame, spec: "BuildersModelSpec", groups: pd.Series) -> pd.Series:
    """Share of a row's floor area that is Retail, for RETAIL_INTENSITY_TIME_COUNTRIES: 1 on a Retail row (a gas
    station is not one), the area split on a Mixed row, 0 otherwise -- and 0 on a land-only row."""
    share = (groups == "Retail").fillna(False).astype(float)
    effective = _effective_type(frame, spec.data_center_own_type)
    is_mixed = (effective == "Mixed").fillna(False).astype(bool)
    if bool(is_mixed.any()):
        shares = _type_shares(frame, effective, spec)
        if "Retail" in shares.columns:
            share = share.where(~is_mixed, shares["Retail"])
    return share.where(~land_only_mask(frame).to_numpy(), 0.0)


def build_time_matrix(frame: pd.DataFrame, spec: BuildersModelSpec) -> pd.DataFrame:
    """Market-level time terms: a pooled linear year plus a per-country slope.

    Year enters as a plain centred NUMBER, not dummies or a spline. Measured on the
    log-linear arm: after everything else, the residual year profile is close to
    linear (R^2 0.211-0.294 for the curvature), plain linear wins outright on the
    dense 2017+ rows (32.0% vs 32.1%), and -- decisive for us -- a valuation dated
    past the last trained year would zero every year dummy and silently price at the
    base year, whereas a linear term extrapolates.

    Per-country slopes because the drift is country-specific: against the pre-index
    residuals, corr(year, log residual) was -0.342 in Korea (p<0.0001) and -0.315 in
    the US (p=0.0001) but -0.077 in Japan (n=42, not significant) -- three different
    markets, and Japan's two flat decades are not Korea's. EVERY country gets its own,
    with no pooled base term: a slope shared across unrelated markets is not a market
    index for any of them, and it is the countries with the FEWEST rows that end up
    wearing it.

    A spec with no time_columns yields an empty matrix, which build_time_factor
    turns into a factor of exactly 1 -- how every bundle written before 2026-09-07
    keeps behaving.
    """
    out = pd.DataFrame(index=frame.index)
    if not spec.time_columns:
        return out
    year = ppf.transaction_year(frame)
    # A row with no date sits at the reference year rather than being dropped or
    # extrapolated: the time factor for it is exactly 1.
    centred = ((year - spec.year_center) / ppf.YEAR_SCALE).fillna(0.0)
    country = frame["country"].astype("string").str.strip() if "country" in frame.columns else pd.Series(pd.NA, index=frame.index, dtype="string")
    groups = (_time_groups(frame, spec.land_only_time_group)
              if any(c.startswith((TYPE_TIME_PREFIX, INTENSITY_TIME_PREFIX)) for c in spec.time_columns) else None)
    zone = (frame[ZONE_COLUMN].astype("string").str.strip() if ZONE_COLUMN in frame.columns
            else pd.Series(pd.NA, index=frame.index, dtype="string"))
    # See TIME_DECAY_COUNTRIES: a decay country's slope columns carry the bent year in place of the straight one.
    slope_x = centred
    for name, rate in spec.time_decay_rates.items():
        if rate:
            bent = pd.Series(_bent_year((year - spec.year_center).fillna(0.0).to_numpy(dtype=float), rate),
                             index=frame.index)
            slope_x = slope_x.where(~(country == name).fillna(False).astype(bool), bent)
    # See TYPE_TIME_AREA_WEIGHTED: a Mixed row's type groups by its floor-area split.
    mixed_shares = None
    if groups is not None and spec.type_time_area_weighted:
        effective = _effective_type(frame, spec.data_center_own_type)
        is_mixed = (effective == "Mixed").fillna(False).astype(bool)
        if spec.land_only_time_group:  # a land-only Mixed row is Land's
            is_mixed = is_mixed & ~land_only_mask(frame).to_numpy()
        if bool(is_mixed.any()):
            mixed_shares = (_type_shares(frame, effective, spec), is_mixed)
    for column in spec.time_columns:
        if column.startswith(TYPE_TIME_PREFIX):
            # "yxt_<country>__<group>": the group's deviation from its country slope (TYPE_TIME_SLOPE_COUNTRIES).
            name, _, group = column[len(TYPE_TIME_PREFIX):].rpartition("__")
            in_c = (country == name).fillna(False).astype(bool)
            hit = (in_c & (groups == group)).fillna(False).astype(float)
            if mixed_shares is not None:
                shares, is_mixed = mixed_shares
                share = shares[group] if group in shares.columns else 0.0  # no Mixed row is a gas station
                hit = hit.where(~(in_c & is_mixed), share)
            out[column] = slope_x * hit
        elif column.startswith(INTENSITY_TIME_PREFIX):
            # "yxi_<country>__Retail" (RETAIL_INTENSITY_TIME_COUNTRIES): the retail floor share's slope, bent by the
            # building's log land / floor area against the frozen centre. A retail part with no intensity is NaN.
            name = column[len(INTENSITY_TIME_PREFIX):].rpartition("__")[0]
            in_c = (country == name).fillna(False).astype(bool)
            share = _retail_floor_share(frame, spec, groups).where(in_c, 0.0)
            deviation = _log_land_intensity(frame) - spec.retail_intensity_centers.get(name, np.nan)
            out[column] = (slope_x * share * deviation).where(share > 0, 0.0)
        elif column.startswith(ZONE_TIME_PREFIX):
            # "yxz_<country>__<class>": the zone class's deviation from its country slope (ZONE_TIME_SLOPE_COUNTRIES).
            # A row of that country whose zone has no class is NaN -- no price -- rather than the reference slope.
            name, _, zone_class = column[len(ZONE_TIME_PREFIX):].rpartition("__")
            in_c = (country == name).fillna(False).astype(bool)
            row_class = zone.map(spec.zone_class_map.get(name) or ZONE_CLASS)
            hit = (row_class == zone_class).fillna(False).astype(float)
            out[column] = (slope_x * hit).where(~(in_c & row_class.isna()), np.nan).where(in_c, 0.0)
        elif column == "is_appraisal":
            # An appraisal is a different QUANTITY from a sale, not a noisy sale: on
            # the 45 assets we hold both for, the appraisal is a median 5.6% higher
            # (Japan +7.4%, Korea +5.2%). One coefficient, not one per country --
            # those two are close, and the per-TYPE spread that does look real
            # (Industrial +2.1% vs Residential +11.2%) rests on 9-19 assets each.
            #
            # Absent column -> 0, i.e. a transacted price. That is the right default
            # for the pricing engine: valuing a REIT asset should answer "what would
            # this sell for", not "what would an appraiser write down".
            out[column] = _num(frame, "appraisal").fillna(0.0).clip(0.0, 1.0)
        elif column == LENDING_APPRAISAL_COLUMN:
            # See LENDING_APPRAISAL_COUNTRIES. Absent columns -> 0, a sale, which is how a REIT asset prices.
            in_c = country.isin(LENDING_APPRAISAL_COUNTRIES).fillna(False).astype(float)
            out[column] = lending_appraisal_flag(frame) * in_c
        elif column == "is_strata":
            # 구분소유 (user's decision 2026-09-15): a unit in a building, priced on its owned scope
            # (areas()). One whole-price multiplier like is_appraisal, since the 대지권 goes with the
            # floors. Absent -> 0, a whole building.
            out[column] = (_num(frame, "is_strata") == 1).astype(float)
        elif column in (STRATA_RESIDENTIAL_COLUMN, STRATA_OTHER_COLUMN):
            # See STRATA_BY_RESIDENTIAL: the same flag, split by the row's Residential share.
            strata = (_num(frame, "is_strata") == 1).astype(float)
            shares = _type_shares(frame, _effective_type(frame, spec.data_center_own_type), spec)
            residential = shares["Residential"] if "Residential" in shares.columns else 0.0
            out[column] = strata * (residential if column == STRATA_RESIDENTIAL_COLUMN else 1.0 - residential)
        elif column == RENT_RESTRICTION_COLUMN:
            # See RENT_RESTRICTION_KINDS: the share of the 의무임대 horizon still to run.
            out[column] = rent_restriction_share(frame)
        elif column == REDEVELOPMENT_COLUMN:
            # See REDEVELOPMENT_MULTIPLE_COUNTRIES. Absent land_only_basis -> 0, which is every REIT asset.
            out[column] = redevelopment_flag(frame, country)
        elif column in (REDEVELOPMENT_COMMERCIAL_COLUMN, REDEVELOPMENT_OTHER_COLUMN):
            # See REDEVELOPMENT_COMMERCIAL_COLUMN: the same flag, split on whether the site sits in a 상업지역.
            commercial = commercial_zone(frame)
            out[column] = redevelopment_flag(frame, country) * (
                commercial if column == REDEVELOPMENT_COMMERCIAL_COLUMN else 1.0 - commercial)
        elif column == "is_listing":
            # An asking price off a for-sale listing (user's decision 2026-09-17, UK/France/
            # Belgium only). Like an appraisal, a different QUANTITY from a sale: sellers ask
            # above what buyers pay, and not by a fixed amount -- CoStar measured the UK
            # investment discount to asking at ~15% in H1 2023 and ~7% in H2 2024. One
            # coefficient per country model, fitted like is_appraisal. The US joined 2026-09-23
            # with mostly LAND listings; those alone cannot pin it (a large multiplier times a
            # near-zero suburban k fits them as well), so its US value rests on the improved
            # listings collected alongside them. Korea joined 2026-10-13 with single gas-station
            # sale listings, recorded only where the seller's notice says what the price covers,
            # and left training 2026-10-15 (LISTING_EXCLUDED_COUNTRIES), so its spec has no column.
            #
            # Absent column -> 0, a transacted price, which is what valuing a REIT asset asks.
            out[column] = (_num(frame, "listing") == 1).astype(float)
        elif column == MIN_WAGE_RESIDENTIAL_COLUMN:
            out[column] = min_wage_residential_term(frame, spec)
        elif column == "rf10":
            # Centred, and 0 where the yield is unknown -- the same convention the year
            # term uses for a row with no date, which then sits at the reference year.
            # Per-country when GOVT_BOND_COUNTRY_DEMEAN measured that way (see the flag); a
            # country absent from govt_bond_country_centers -- unmapped at inference, or too
            # thin to get one at fit time -- falls back to 0 via the same fillna, not to the
            # pooled mean, so it never silently mixes the two centering conventions.
            centre = (country.map(spec.govt_bond_country_centers).astype("float64")
                      if spec.govt_bond_country_centers else spec.govt_bond_center)
            out[column] = (govt_bond_term(frame) - centre).fillna(0.0)
        elif column == "sdt":
            # Centred on the neutral 3.0, not a fitted mean -- see SUPPLY_DEMAND_TIER_IN_TIME.
            # A row whose cell is unresearched reads NaN here and 0 after fillna, i.e. no
            # time-factor adjustment, the same convention the cap-rate model uses.
            out[column] = (_num(frame, SUPPLY_DEMAND_TIER_COLUMN) - SUPPLY_DEMAND_TIER_NEUTRAL).fillna(0.0)
        elif column == "eod":
            # See EASE_OF_DEVELOPMENT_IN_TIME. Centred on Moderate (2); a row with no
            # CityTierReference match reads NaN -> 0 -> exp(0) = 1, no adjustment.
            out[column] = (_num(frame, EASE_OF_DEVELOPMENT_COLUMN) - EASE_OF_DEVELOPMENT_NEUTRAL).fillna(0.0)
        elif column == "year_c":  # legacy bundles carried a pooled base slope
            out[column] = centred
        else:  # "yx_<country>"
            out[column] = slope_x * (country == column[3:]).astype(float)
    return out


def min_wage_residential_term(frame: pd.DataFrame, spec: BuildersModelSpec) -> pd.Series:
    """(log wage - center) x residential share for the spec's minimum-wage countries; see MIN_WAGE_RESIDENTIAL_COUNTRIES.

    Only rows that carry a residential share are looked up. A residential row whose wage cannot be decided
    stays NaN (no builder's-model price); every other row is exactly 0.
    """
    from app.model import us_minimum_wage

    out = pd.Series(0.0, index=frame.index)
    if not spec.min_wage_countries:
        return out
    shares = _type_shares(frame, _effective_type(frame, spec.data_center_own_type), spec)
    residential = shares["Residential"] if "Residential" in shares.columns else pd.Series(0.0, index=frame.index)
    country = (frame["country"].astype("string").str.strip() if "country" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
    need = (country.isin(spec.min_wage_countries).fillna(False) & (residential > 0)).to_numpy(dtype=bool)
    if need.any():
        rows = frame.loc[need]
        wage = us_minimum_wage.effective_rates(rows, spec.min_wage_as_of)
        out.loc[need] = (np.log(wage) - spec.min_wage_log_center).to_numpy() * residential[need].to_numpy()
    return out


def fixed_time_drift(frame: pd.DataFrame, spec: BuildersModelSpec) -> np.ndarray:
    """Log-space contribution of FIXED (non-learned) per-country annual rates.

    See FIXED_TIME_RATES. This is a time-factor term exactly like the learned
    time_columns @ gamma one -- additive in log space, multiplicative on price -- the
    only difference is its coefficient came from an external index rather than the
    optimizer, because make_spec only populates spec.fixed_time_rates for a country it
    has already excluded from time_columns for having too few rows to fit its own slope.
    fit() folds this into the same drift vector the learned term uses, and
    build_time_factor folds it into the same exp(...) multiplier -- one country never
    carries both.
    """
    if not spec.fixed_time_rates:
        return np.zeros(len(frame))
    year = ppf.transaction_year(frame)
    delta_years = (year - spec.year_center).fillna(0.0).to_numpy(dtype=float)
    country = (frame["country"].astype("string").str.strip()
               if "country" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
    drift = np.zeros(len(frame))
    for c, rate in spec.fixed_time_rates.items():
        mask = (country == c).to_numpy()
        if mask.any():
            drift[mask] = np.log1p(rate) * delta_years[mask]
    return drift


def build_time_factor(frame: pd.DataFrame, spec: BuildersModelSpec) -> np.ndarray:
    Xt = build_time_matrix(frame, spec)
    learned = (Xt.values @ np.asarray(spec.gamma, dtype=float)
               if Xt.shape[1] and spec.gamma else np.zeros(len(frame)))
    drift = learned + fixed_time_drift(frame, spec)
    return np.exp(np.clip(drift, -MAX_EXPONENT, MAX_EXPONENT))


def predict(frame: pd.DataFrame, spec: BuildersModelSpec) -> np.ndarray:
    """Predicted price in the asset's own local currency."""
    Xk, Xm = build_matrices(frame, spec)
    land, size, _ = areas(frame)
    k = _k_from(Xk.values, spec.theta) * strata_land_multiplier(frame, spec)
    m = _m_from(Xm.values, spec.phi)
    return build_time_factor(frame, spec) * (k * land.values + m * size.values)


def unit_prices(frame: pd.DataFrame, spec: BuildersModelSpec) -> pd.DataFrame:
    """Per-row fitted k and m, and the share of value the land term carries.

    k is the model's estimate of MARKET land value per sqm -- the quantity the
    Korean rows anchor to 개별공시지가 x ~1.33.
    """
    Xk, Xm = build_matrices(frame, spec)
    land, size, _ = areas(frame)
    k = _k_from(Xk.values, spec.theta) * strata_land_multiplier(frame, spec)
    m = _m_from(Xm.values, spec.phi)
    # k and m are the reference-year levels; the time factor scales both equally, so
    # it cancels out of land_share and is left off the reported unit prices.
    land_value = k * land.values
    total = land_value + m * size.values
    return pd.DataFrame(
        {
            "k_unit_land_price": k,
            "m_unit_building_price": m,
            "land_value": land_value,
            "land_share": np.where(total > 0, land_value / np.maximum(total, 1e-9), np.nan),
        },
        index=frame.index,
    )


def predict_components(frame: pd.DataFrame, spec: BuildersModelSpec) -> pd.DataFrame:
    """``predict()`` split into its land and building terms, local currency.

    Unlike ``unit_prices`` the time factor is applied to both terms, so
    ``land_value + building_value`` equals ``predict()`` row for row. This is a
    display split only: nothing on the NAV path reads it.
    """
    Xk, Xm = build_matrices(frame, spec)
    land, size, _ = areas(frame)
    k = _k_from(Xk.values, spec.theta) * strata_land_multiplier(frame, spec)
    m = _m_from(Xm.values, spec.phi)
    tf = build_time_factor(frame, spec)
    land_value = tf * k * land.values
    building_value = tf * m * size.values
    return pd.DataFrame(
        {
            "land_value": land_value,
            "building_value": building_value,
            "total": land_value + building_value,
        },
        index=frame.index,
    )


def make_spec(frame: pd.DataFrame, land_price_anchor: Optional[bool] = None) -> BuildersModelSpec:
    """Derive the column layout from a training frame (parameters not yet fitted).

    ``land_price_anchor`` anchors LAND_PRICE_ANCHOR_COUNTRIES' land term to their published land price; None
    takes LAND_PRICE_ANCHOR (off by default -- see there)."""
    anchor = LAND_PRICE_ANCHOR if land_price_anchor is None else bool(land_price_anchor)
    country = frame["country"].astype("string").str.strip()
    counts = country.value_counts()
    countries = [str(c) for c in counts.index if pd.notna(c)]
    own_dc = bool(DATA_CENTER_OWN_TYPE)
    typ = _effective_type(frame, own_dc)
    # Drop one type: with a full country dummy set and no intercept, a full type set as well
    # would be collinear. Industrial stays the reference when present, so giving data centres
    # their own type adds a column instead of moving the baseline every other type is read against.
    labels_all = sorted({str(t) for t in typ.dropna().unique()})
    reference_type = "Industrial" if "Industrial" in labels_all else (labels_all[0] if labels_all else None)
    types = [t for t in labels_all if t != reference_type]
    # See MIXED_AREA_WEIGHTED. With it on, a Mixed row is carried by its parent types' shares,
    # so t_Mixed survives only if some Mixed row names no use the taxonomy knows, and a parent
    # that appears only inside Mixed rows still needs a column of its own.
    mixed_weighted = bool(MIXED_AREA_WEIGHTED)
    if mixed_weighted:
        reference = reference_type
        is_mixed = (typ == "Mixed").fillna(False).astype(bool)
        if bool(is_mixed.any()):
            weights = _mixed_type_weights(frame.loc[is_mixed], own_dc)
            if bool(weights.notna().any(axis=1).all()):
                types = [t for t in types if t != "Mixed"]
            for parent in weights.columns:
                if bool((weights[parent].fillna(0.0) > 0).any()) and parent != reference and parent not in types:
                    types.append(parent)
            types = sorted(types)
    sub = frame["subtype"].astype("string").str.strip() if "subtype" in frame.columns else pd.Series(dtype="string")
    sub_counts = sub.value_counts()
    slope_subtypes = [n for n in ppf.SUBTYPE_OWN_SLOPE if int(sub_counts.get(n, 0)) >= ppf.SUBTYPE_MIN_ROWS]
    slope_subtypes += [n for n in EXTRA_OWN_SUBTYPES
                       if n not in slope_subtypes and int(sub_counts.get(n, 0)) >= EXTRA_OWN_SUBTYPE_MIN_ROWS
                       and not (own_dc and n == DATA_CENTER_TYPE)]
    slope_subtypes += [n for n in SINGLE_BUILDING_OWN_SUBTYPES
                       if n not in slope_subtypes and int(sub_counts.get(n, 0)) >= 1]
    for owner, names in (COUNTRY_OWN_SUBTYPES.items() if "subtype" in frame.columns else ()):
        # See COUNTRY_OWN_SUBTYPES: counted on the owning country's rows alone.
        owner_counts = sub[(country == owner).fillna(False).values].value_counts()
        slope_subtypes += [n for n in names
                           if n not in slope_subtypes and int(owner_counts.get(n, 0)) >= COUNTRY_OWN_SUBTYPE_MIN_ROWS]
    if PARKING_SUBTYPE_TERM and PARKING_AS_INDUSTRIAL_SHARE and "Parking" not in slope_subtypes:
        # See PARKING_SUBTYPE_TERM.
        _, _, basis_p = areas(frame)
        sub_p = (frame["subtype"].astype("string").str.strip() if "subtype" in frame.columns
                 else pd.Series(pd.NA, index=frame.index, dtype="string"))
        carries = (_parking_industrial_share(frame, basis_p, sub_p) > 0) | (_subtype_has(sub_p, "Parking") > 0)
        if int(carries.sum()) >= PARKING_SUBTYPE_MIN_ROWS:
            slope_subtypes.append("Parking")

    # See DATA_CENTER_SEGMENT_IN_M. A segment with no row of its own would be an all-zero column,
    # and st_Data Center is kept only while some data-centre row has no segment recorded.
    dc_segments: List[str] = []
    if DATA_CENTER_SEGMENT_IN_M and "subtype" in frame.columns:
        is_dc = _subtype_has(sub, DATA_CENTER_TYPE) > 0
        seg_all = _dc_segment(frame)
        seg_counts = seg_all.where(is_dc).value_counts()
        dc_segments = [s for s in DATA_CENTER_SEGMENTS
                       if int(seg_counts.get(s, 0)) >= DATA_CENTER_SEGMENT_MIN_ROWS]
        if dc_segments and DATA_CENTER_TYPE in slope_subtypes:
            # Only a row with a BUILDING can inform a building-term coefficient: the term rides on
            # m x size, so a land-only data centre leaves it unidentified at exactly 0.
            _, size_dc, _ = areas(frame)
            if int((is_dc & seg_all.isna() & (size_dc > 0)).sum()) == 0:
                slope_subtypes.remove(DATA_CENTER_TYPE)

    lp = _num(frame, "public_land_price")
    has_lp = lp.notna() & (lp > 0)
    anchored, centers = [], {}
    for name in countries:
        if not anchor or name not in LAND_PRICE_ANCHOR_COUNTRIES:
            continue
        rows = has_lp & (country == name)
        if int(rows.sum()) >= LAND_PRICE_MIN_ROWS:
            anchored.append(name)
            centers[name] = float(np.log(lp[rows]).mean())

    # Mean log RevPAR per currency over the Lodging rows that have one, plus whether any
    # Lodging row lacks one. Both frozen onto the spec -- see the field docstrings.
    revpar_centers: Dict[str, float] = {}
    revpar_unknown = True
    if REVPAR_IN_M:
        revpar = _num(frame, "revpar")
        ccy = (frame["currency"].astype("string").str.strip().str.upper()
               if "currency" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
        lodging = typ == REVPAR_TYPE
        usable = lodging & revpar.notna() & (revpar > 0) & ccy.notna()
        if bool(usable.any()):
            revpar_centers = {
                str(code): float(np.log(revpar[usable][ccy[usable] == code]).mean())
                for code in sorted(set(ccy[usable].dropna()))
            }
        covered = usable & ccy.isin(list(revpar_centers))
        revpar_unknown = bool((lodging & ~covered).any())

    # Lodging service tiers, largest first; the largest is the reference and is dropped.
    lodging_tiers: List[str] = []
    if LODGING_SUBTYPE_IN_M:
        tier_rows = typ == REVPAR_TYPE
        if LODGING_SUBTYPE_ONLY_WHEN_REVPAR_UNKNOWN:
            # Count over the rows the columns will actually fire on. Otherwise a tier
            # whose every row carries a RevPAR (Extended Stay, all four of them) earns a
            # column that is zero everywhere -- a free parameter nothing constrains.
            rp0 = _num(frame, "revpar")
            ccy0 = (frame["currency"].astype("string").str.strip().str.upper()
                    if "currency" in frame.columns
                    else pd.Series(pd.NA, index=frame.index, dtype="string"))
            tier_rows = tier_rows & ~(rp0.notna() & (rp0 > 0) & ccy0.map(revpar_centers).notna())
        tier_counts = sub[tier_rows].value_counts()
        eligible = [str(k) for k, v in tier_counts.items()
                    if pd.notna(k) and int(v) >= LODGING_SUBTYPE_MIN_ROWS]
        lodging_tiers = sorted(eligible[1:])

    # See SIZE_BASIS_LEVEL_IN_M. Counted on the basis areas() actually returns, so a 구분소유 row
    # (whose basis it rewrites to GFA) and a land-only row (size 0, basis NONE) are counted as the
    # model will read them, not as the raw columns suggest.
    size_bases: List[str] = []
    if SIZE_BASIS_LEVEL_IN_M:
        _, _, basis_b = areas(frame)
        excluded = {SIZE_BASIS_REFERENCE, ppf.SIZE_BASIS_UNITS, ppf.SIZE_BASIS_NONE}
        counts_b = basis_b.value_counts()
        size_bases = sorted(str(k) for k, v in counts_b.items()
                            if str(k) not in excluded and int(v) >= SIZE_BASIS_MIN_ROWS)

    # See POPULATION_IN_PLACE_OF_TIER. Only a country with at least one counted row becomes a
    # population country, so one whose source is not wired in yet stays on city_tier as a whole.
    population_countries: List[str] = []
    population_center = 0.0
    if POPULATION_IN_PLACE_OF_TIER:
        pop = _num(frame, POPULATION_COLUMN)
        has_pop = (pop.notna() & (pop >= 0)
                   & ~country.isin(list(POPULATION_TIER_COUNTRIES)).fillna(False).astype(bool))
        if bool(has_pop.any()):
            population_countries = sorted({str(c) for c in country[has_pop].dropna().unique()})
            population_center = float(np.log(pop[has_pop].clip(lower=1.0)).mean())

    level_center = 0.0
    if LEVEL_IN_M:
        lv = _num(frame, "level")
        lv = lv.where(lv >= 1.0)
        if bool(lv.notna().any()):
            level_center = float(np.log(lv.dropna()).mean())

    bcr_centers, bcr_cells = {}, []
    if BCR_IN_M:
        b = _num(frame, "building_coverage_ratio").clip(0.0, 1.0)
        keep = ~sub.isin(list(BCR_EXCLUDE_SUBTYPES)).fillna(False) if BCR_EXCLUDE_SUBTYPES             else pd.Series(True, index=frame.index)
        for name in BCR_TYPES:
            have = (typ == name) & b.notna() & keep
            if not bool(have.any()):
                continue
            bcr_centers[name] = float(b[have].mean())
            bcr_cells.extend(f"{name}|{c}" for c in sorted(
                {str(x) for x in country[have].dropna().unique()}))

    parking_centers, parking_cells = {}, []
    if PARKING_IN_M:
        pv = _parking_value(frame)
        for name in PARKING_TYPES:
            have = (typ == name) & pv.notna()
            if not bool(have.any()):
                continue
            parking_centers[name] = float(pv[have].mean())
            parking_cells.extend(f"{name}|{c}" for c in sorted(
                {str(x) for x in country[have].dropna().unique()}))

    if EXPRESSWAY_BY_TYPE not in EXPRESSWAY_BY_TYPE_MODES:
        raise ValueError(f"unknown EXPRESSWAY_BY_TYPE {EXPRESSWAY_BY_TYPE!r}")
    if EXPRESSWAY_BY_TYPE != "off" and LOCATION_ENCODING != "expressway":
        raise ValueError(f"EXPRESSWAY_BY_TYPE={EXPRESSWAY_BY_TYPE!r} splits the expressway column's bands and "
                         f"cannot combine with LOCATION_ENCODING={LOCATION_ENCODING!r}")
    expw_type_cells: List[str] = []
    expw_pool_cells: List[str] = []
    if EXPRESSWAY_BY_TYPE != "off":
        band = _expw_band(frame)
        known = _num(frame, "dist_to_nearest_expressway_km").notna()
        typ_b = typ.fillna("").astype(str)
        n_bands = len(EXPRESSWAY_PROXIMITY_TIER_EDGES_KM)
        if EXPRESSWAY_BY_TYPE == "k":
            # Cells for every unanchored country; build_matrices only reads the ones whose
            # country has a land term, so cells for the rest are inert.
            for cname in countries:
                if cname in set(anchored):
                    continue
                in_c = (country == cname).fillna(False).astype(bool)
                own = pd.Series(False, index=frame.index)
                for tname in sorted(set(typ_b[in_c]) - {""}):
                    is_t = in_c & (typ_b == tname)
                    if int((is_t & known).sum()) < EXPRESSWAY_TYPE_MIN_ROWS:
                        continue
                    for b in range(n_bands):
                        cell = is_t & known & (band == b)
                        if int(cell.sum()) >= EXPRESSWAY_TYPE_MIN_CELL:
                            expw_type_cells.append(f"{cname}|{tname}|{b}")
                            own = own | cell
                # The shipped form gives every populated band a column however thin, so
                # the pooled remainder does too.
                for b in range(n_bands):
                    if int((in_c & known & (band == b) & (~own)).sum()) > 0:
                        expw_pool_cells.append(f"{cname}|{b}")
        else:
            for tname in sorted(set(typ_b) - {""}):
                is_t = typ_b == tname
                if int((is_t & known).sum()) < EXPRESSWAY_TYPE_MIN_ROWS:
                    continue
                full = [b for b in range(n_bands + 1)
                        if int((is_t & known & (band == b)).sum()) >= EXPRESSWAY_TYPE_MIN_CELL]
                if len(full) < 2:
                    continue
                ref = max(full)
                expw_type_cells.extend(f"{tname}|{b}" for b in full if b != ref)

    kr_size_centers: Dict[str, float] = {}
    kr_land_centers: Dict[str, float] = {}
    if KR_SIZE_IN_M_TYPES or KR_LAND_SIZE_IN_K_TYPES:
        land_s, size_s, basis_s = areas(frame)
        in_kr = (country == KR_SCALE_COUNTRY).fillna(False).astype(bool)
        typ_s = typ.fillna("").astype(str)
        for name in KR_SIZE_IN_M_TYPES:
            have = in_kr & (typ_s == name) & (size_s > 0) & (basis_s != ppf.SIZE_BASIS_UNITS)
            if int(have.sum()) >= KR_SCALE_MIN_ROWS:
                kr_size_centers[name] = float(np.log(size_s[have]).mean())
        if KR_SCALE_COUNTRY in set(anchored):
            lp_s = _num(frame, "public_land_price")
            for name in KR_LAND_SIZE_IN_K_TYPES:
                have = in_kr & (typ_s == name) & (land_s > 0) & lp_s.notna() & (lp_s > 0)
                if int(have.sum()) >= KR_SCALE_MIN_ROWS:
                    kr_land_centers[name] = float(np.log(land_s[have]).mean())

    raw_far = far_series(frame)
    keys = (frame["country"].astype("string").str.strip().fillna("") + "|"
            + frame["type"].astype("string").str.strip().fillna(""))
    fallbacks = {str(k): float(v) for k, v in raw_far.groupby(keys).median().items() if pd.notna(v)}

    year = ppf.transaction_year(frame)
    # One slope per country, and NO pooled base term.
    #
    # The base term was the problem it looked like a solution to. "year_c" fired on
    # every row, so it was fitted mostly by Korea, the US and Japan -- who then bought
    # their way out of it with negative deltas (-1.72, -1.62, -4.36) -- and whatever
    # residual was left over, +26.1%/yr, became the drift for France, Belgium and the
    # UK, who contributed 29 of the 375 rows. That number described no market: it moved
    # from +19.5% to +21.4% to +26.1% purely as other countries were dropped, and the
    # countries wearing it had out-of-fold MdAPE of 78.5% (France) and 69.4% (UK).
    #
    # These are slopes on a CENTRED year, so there is no reference country to omit --
    # at year_center every country's time factor is exp(0) = 1 regardless.
    #
    # TIME_COUNTRY_MIN_ROWS (added 2026-09-18): a country needs this many rows to earn
    # its OWN free yx_ slope; below it, the country gets none at all, i.e. a fixed,
    # reasonable number -- flat (gamma=0, time factor exp(0)=1) -- rather than an
    # unconstrained fit. This is the exact gate location_countries already uses two
    # blocks below (ppf.INTERACT_MIN_ROWS) for the SAME reason, just never applied here.
    #
    # Found live in the currently shipped models/price_model.pkl (trained before this
    # gate existed): France, 18 rows, came out at gamma=3.654 on a /10-year centred
    # column -- exp(3.654/10)-1 = +44%/year, compounding to +3762% over the fitted
    # decade. That is not a measurement of the French market; it is exactly the failure
    # this file's own TIME_SHRINKAGE section already documented and dated (France at
    # +46.7%/yr, UK at -97.4%/yr, on comparably thin counts) -- it was simply never
    # closed off for the individual yx_ columns, only worked around via a soft L2 penalty
    # that was itself left OFF (TIME_SHRINKAGE=0.0) because it still left France at
    # +18.2%/yr even at a setting (0.002) that was otherwise usable.
    #
    # A shared POOLED fallback slope for the countries below threshold was deliberately
    # NOT used here, for the same reason the paragraph immediately above already found by
    # measurement: pooling Belgium/France/UK into one "rest of world" slope drifted to
    # +26.1%/yr, dominated by whichever handful of thin-country rows happened to be in
    # the frame, and described no real market. Flat is the only fallback that cannot be
    # wrong in that specific way -- it asserts nothing about a trend the data cannot
    # support, the same abstain-rather-than-guess principle
    # docs/MARKET_SUPPLY_DEMAND_CLASSIFICATION.md uses for NULL.
    #
    # A country below threshold is not silently mispriced by this: it still gets its own
    # full k intercept/location terms if it clears ppf.INTERACT_MIN_ROWS there too (a
    # separate, independent gate) and its own m intercept unconditionally (see the k/m
    # blocks below) -- only the YEAR-DEPENDENT correction is switched off until enough
    # rows exist to fit one that means something.
    TIME_COUNTRY_MIN_ROWS = 30
    time_countries = [c for c in countries if int(counts.get(c, 0)) >= TIME_COUNTRY_MIN_ROWS]
    time_columns = [] if (GOVT_BOND_IN_TIME and GOVT_BOND_REPLACES_YEAR) else [f"yx_{c}" for c in time_countries]
    # FIXED_TIME_RATES only fires for a country make_spec has ALREADY excluded from
    # time_columns above -- the moment a country earns enough rows for its own learned
    # yx_ slope, it drops out of this dict on the next make_spec call, so the two
    # mechanisms can never both apply to the same country at once. Also gated off
    # entirely under GOVT_BOND_REPLACES_YEAR, the one regime where the whole per-country
    # time-drift concept is replaced by the yield term instead.
    fixed_time_rates = ({} if (GOVT_BOND_IN_TIME and GOVT_BOND_REPLACES_YEAR) else
                        {c: r for c, r in FIXED_TIME_RATES.items()
                         if c in countries and c not in time_countries})
    govt_bond_center = 0.0
    govt_bond_country_centers: Dict[str, float] = {}
    if GOVT_BOND_IN_TIME:
        term = govt_bond_term(frame)
        if bool(term.notna().any()):
            if GOVT_BOND_COUNTRY_DEMEAN:
                # Per-country mean, not one pooled mean -- see GOVT_BOND_COUNTRY_DEMEAN.
                # `country` is this function's own top-level column (make_spec, above).
                have = term.notna() & country.notna()
                govt_bond_country_centers = {
                    str(name): float(term[have][country[have] == name].mean())
                    for name in sorted(set(country[have]))
                }
            else:
                govt_bond_center = float(term.mean())
            time_columns.append("rf10")
    # Only worth a parameter when the frame holds both bases; an all-appraisal or
    # all-transaction pool would make it collinear with the intercepts.
    appraisal = _num(frame, "appraisal").fillna(0.0)
    if 0 < float(appraisal.sum()) < len(frame):
        time_columns.append("is_appraisal")
    # A lender's appraisal on top of that, in LENDING_APPRAISAL_COUNTRIES (see there).
    lending_rows = (lending_appraisal_flag(frame) * country.isin(LENDING_APPRAISAL_COUNTRIES).fillna(False).astype(float))
    if float(lending_rows.sum()) > 0:
        time_columns.append(LENDING_APPRAISAL_COLUMN)
    # Same rule for the 구分소유 indicator (build_time_matrix).
    # One per use since 2026-09-27 -- see STRATA_BY_RESIDENTIAL.
    strata = (_num(frame, "is_strata") == 1)
    strata_land_countries: List[str] = []
    strata_factor_countries: List[str] = []
    if 0 < int(strata.sum()) < len(frame):
        if STRATA_BY_RESIDENTIAL:
            residential = (_effective_type(frame, own_dc) == "Residential").fillna(False).astype(bool)
            other = strata & ~residential
            if STRATA_LAND_TERM:
                # See STRATA_LAND_TERM: a country's non-residential strata rows take their discount on the
                # land -- on the published price when anchored, as a multiplier on k when not -- and
                # is_strata_other stays only for such rows outside one.
                in_country = {c: (country == c).fillna(False).astype(bool) for c in countries}
                strata_land_countries = [c for c in anchored if c in STRATA_LAND_COUNTRIES
                                         and bool((other & in_country[c] & has_lp).any())]
                land_term = (list(countries) if not LAND_TERM_COUNTRIES
                             else [c for c in countries if c in set(LAND_TERM_COUNTRIES)])
                strata_factor_countries = [c for c in land_term if c not in set(anchored)
                                           and c in STRATA_LAND_COUNTRIES and bool((other & in_country[c]).any())]
                for c in strata_land_countries + strata_factor_countries:
                    other = other & ~in_country[c]
            if bool((strata & residential).any()):
                time_columns.append(STRATA_RESIDENTIAL_COLUMN)
            if bool(other.any()):
                time_columns.append(STRATA_OTHER_COLUMN)
        else:
            time_columns.append("is_strata")
    # And for listing rows (build_time_matrix). A pool with no listings -- every pool before
    # the first one is collected -- fits exactly the model it fitted before this term existed.
    listing_rows = int((_num(frame, "listing") == 1).sum())
    if 0 < listing_rows < len(frame):
        time_columns.append("is_listing")
    # And for rent-regulated rows (RENT_RESTRICTION_KINDS): a country with none fits as before.
    restricted_rows = int((rent_restriction_share(frame) > 0).sum())
    if 0 < restricted_rows < len(frame):
        time_columns.append(RENT_RESTRICTION_COLUMN)
    # Only worth a parameter when at least one cell in the frame was actually researched --
    # an all-NaN column is all zeros after centring (build_time_matrix), which is collinear
    # with nothing but buys nothing either.
    if SUPPLY_DEMAND_TIER_IN_TIME and _num(frame, SUPPLY_DEMAND_TIER_COLUMN).notna().any():
        time_columns.append("sdt")
    if EASE_OF_DEVELOPMENT_IN_TIME and _num(frame, EASE_OF_DEVELOPMENT_COLUMN).notna().any():
        time_columns.append("eod")
    # See TYPE_TIME_SLOPE_COUNTRIES: a slope deviation for each type group whose rows are many enough and
    # spread over enough years, only where the country has a slope of its own to deviate from.
    group_all = _time_groups(frame, LAND_ONLY_TIME_GROUP)
    year_all = ppf.transaction_year(frame)
    for c in TYPE_TIME_SLOPE_COUNTRIES:
        if f"yx_{c}" not in time_columns:
            continue
        in_c = (country == c).fillna(False).astype(bool)
        for g in TYPE_TIME_GROUPS:
            rows = in_c & (group_all == g).fillna(False).astype(bool)
            if (int(rows.sum()) >= TYPE_TIME_MIN_ROWS
                    and int(year_all[rows].dropna().nunique()) >= TYPE_TIME_MIN_YEARS):
                time_columns.append(f"{TYPE_TIME_PREFIX}{c}__{g}")
    # See ZONE_TIME_SLOPE_COUNTRIES: the same by 용도지역 class, against the country's reference class, in
    # 국토계획법 order.
    zone_class_all = (frame[ZONE_COLUMN].astype("string").str.strip().map(ZONE_CLASS)
                      if ZONE_COLUMN in frame.columns else pd.Series(None, index=frame.index, dtype="object"))
    for c in ZONE_TIME_SLOPE_COUNTRIES:
        if f"yx_{c}" not in time_columns:
            continue
        in_c = (country == c).fillna(False).astype(bool)
        classes = zone_class_all[in_c].dropna()
        if classes.empty:
            continue
        reference = ZONE_REFERENCE.get(c) or str(classes.value_counts().index[0])
        for z in dict.fromkeys(ZONE_CLASS.values()):
            if z == reference:
                continue
            rows = in_c & (zone_class_all == z).fillna(False).astype(bool)
            if (int(rows.sum()) >= TYPE_TIME_MIN_ROWS
                    and int(year_all[rows].dropna().nunique()) >= TYPE_TIME_MIN_YEARS):
                time_columns.append(f"{ZONE_TIME_PREFIX}{c}__{z}")
    # See REDEVELOPMENT_MULTIPLE_COUNTRIES and REDEVELOPMENT_COMMERCIAL_COLUMN: only where the country is unanchored
    # (an anchored one takes a_redev on its 공시지가 instead), one column per zone class that holds a redevelopment
    # row of such a country to identify its multiple.
    unanchored = [c for c in REDEVELOPMENT_MULTIPLE_COUNTRIES if c not in set(anchored)]
    redevelopment = redevelopment_flag(frame, country.where(country.isin(unanchored))) > 0
    commercial = commercial_zone(frame) > 0
    if bool((redevelopment & commercial).any()):
        time_columns.append(REDEVELOPMENT_COMMERCIAL_COLUMN)
    if bool((redevelopment & ~commercial).any()):
        time_columns.append(REDEVELOPMENT_OTHER_COLUMN)

    # See ZONE_IN_K_COUNTRIES: the zone classes each unanchored land-term country's training rows carry, frozen
    # here with the class map and the slope terms.
    zone_levels: Dict[str, List[str]] = {}
    zone_reference: Dict[str, str] = {}
    zone_class_map: Dict[str, Dict[str, str]] = {}
    zone_slope_terms: Dict[str, List[str]] = {}
    zone_all = (frame[ZONE_COLUMN].astype("string").str.strip() if ZONE_COLUMN in frame.columns
                else pd.Series(pd.NA, index=frame.index, dtype="string"))
    land_term_all = (list(countries) if not LAND_TERM_COUNTRIES
                     else [c for c in countries if c in set(LAND_TERM_COUNTRIES)])
    for c in ZONE_IN_K_COUNTRIES:
        if (c not in land_term_all or c in set(anchored)
                or c in set(LAND_TERM_INTERCEPT_ONLY_COUNTRIES)):
            continue
        seen = zone_all[(country == c).fillna(False).astype(bool)].dropna()
        seen = seen[seen != ""]
        if seen.empty:
            continue
        # A zone name with no class would leave its rows with no land price and fail the fit somewhere less
        # obvious, so say which name it is here.
        unclassed = sorted(set(seen.astype(str)) - set(ZONE_CLASS))
        if unclassed:
            raise ValueError(f"{c} training rows carry 용도지역 with no class in ZONE_CLASS: {unclassed}")
        classes = seen.astype(str).map(ZONE_CLASS)
        reference = ZONE_REFERENCE.get(c) or str(classes.value_counts().index[0])
        zone_levels[c] = sorted(str(z) for z in classes.unique() if z != reference)
        zone_reference[c] = reference
        zone_class_map[c] = dict(ZONE_CLASS)
        zone_slope_terms[c] = list(ZONE_SLOPE_TERMS)

    # See LAND_ONLY_TIME_GROUP: a Land group for a type-slope country's land-only rows, whatever their number.
    land_only_all = land_only_mask(frame).to_numpy()
    for c in (TYPE_TIME_SLOPE_COUNTRIES if LAND_ONLY_TIME_GROUP else ()):
        rows = (country == c).fillna(False).to_numpy(dtype=bool) & land_only_all
        if (f"yx_{c}" in time_columns and rows.any()
                and int(year_all[rows].dropna().nunique()) >= TYPE_TIME_MIN_YEARS):
            time_columns.append(f"{TYPE_TIME_PREFIX}{c}__{LAND_TIME_GROUP}")
    # See RETAIL_INTENSITY_TIME_COUNTRIES: the centre is the mean log land / floor area over the country's building
    # rows; the term is added where retail floor rows carrying one are as many as a type group needs.
    retail_intensity_centers: Dict[str, float] = {}
    intensity_all = _log_land_intensity(frame)
    probe = BuildersModelSpec(mixed_area_weighted=mixed_weighted, data_center_own_type=own_dc)
    retail_share_all = _retail_floor_share(frame, probe, _time_groups(frame, LAND_ONLY_TIME_GROUP))
    for c in RETAIL_INTENSITY_TIME_COUNTRIES:
        in_c = (country == c).fillna(False).to_numpy(dtype=bool)
        building = in_c & ~land_only_all & intensity_all.notna().to_numpy()
        retail = building & (retail_share_all > 0).to_numpy()
        if (f"yx_{c}" in time_columns and int(retail.sum()) >= TYPE_TIME_MIN_ROWS
                and int(year_all[retail].dropna().nunique()) >= TYPE_TIME_MIN_YEARS):
            retail_intensity_centers[c] = float(intensity_all[building].mean())
            time_columns.append(f"{INTENSITY_TIME_PREFIX}{c}__Retail")

    spec = BuildersModelSpec(
        zone_levels=zone_levels, zone_reference=zone_reference,
        zone_class_map=zone_class_map, zone_slope_terms=zone_slope_terms,
        time_columns=time_columns,
        fixed_time_rates=fixed_time_rates,
        type_time_area_weighted=bool(TYPE_TIME_AREA_WEIGHTED),
        # Only for a country with a learned slope of its own to bend.
        # Start at a straight line; fit() learns the rate.
        time_decay_rates={c: 0.0 for c in TIME_DECAY_COUNTRIES if f"yx_{c}" in time_columns},
        land_only_time_group=bool(LAND_ONLY_TIME_GROUP),
        retail_intensity_centers=retail_intensity_centers,
        year_center=float(np.nanmedian(year)) if year.notna().any() else 2020.0,
        govt_bond_center=govt_bond_center,
        govt_bond_country_centers=govt_bond_country_centers,
        far_fallbacks=fallbacks,
        far_default=float(raw_far.median()) if raw_far.notna().any() else 1.0,
        countries=countries, types=types, slope_subtypes=slope_subtypes,
        land_price_countries=anchored, land_price_log_centers=centers,
        # Only where the frame actually holds a redevelopment row with a 공시지가 to identify it.
        redevelopment_lp_countries=[
            c for c in REDEVELOPMENT_LP_MULTIPLE_COUNTRIES if c in set(anchored) and bool(
                ((country == c).fillna(False)
                 & frame.get("land_only_basis", pd.Series(pd.NA, index=frame.index, dtype="object"))
                        .astype("string").str.strip().str.lower().eq("redevelopment").fillna(False)
                 & (_num(frame, "public_land_price") > 0).fillna(False)).any())],
        strata_land_countries=strata_land_countries,
        strata_factor_countries=strata_factor_countries,
        revpar_log_centers=revpar_centers, revpar_unknown_column=revpar_unknown,
        bcr_centers=bcr_centers, bcr_cells=sorted(bcr_cells),
        parking_centers=parking_centers, parking_cells=sorted(parking_cells),
        expw_by_type=EXPRESSWAY_BY_TYPE, expw_type_cells=expw_type_cells,
        expw_pool_cells=expw_pool_cells,
        kr_size_centers=kr_size_centers, kr_land_centers=kr_land_centers,
        mixed_area_weighted=mixed_weighted,
        use_area_shares=bool(USE_AREA_SHARES),
        data_center_own_type=own_dc,
        carrier_hotel_flag=bool(CARRIER_HOTEL_FLAG_IN_M),
        bts_flag=bool(BTS_FLAG_IN_M),
        data_center_segments=dc_segments,
        master_lease_flag=bool(MASTER_LEASE_FLAG_IN_M),
        parking_industrial_share=bool(PARKING_AS_INDUSTRIAL_SHARE),
        level_log_center=level_center,
        population_countries=population_countries,
        population_log_center=population_center,
        population_slope_by_country=bool(POPULATION_SLOPE_BY_COUNTRY and population_countries),
        population_type_split_countries=([c for c in POPULATION_TYPE_SPLIT_COUNTRIES if c in population_countries]
                                         if POPULATION_SLOPE_BY_COUNTRY else []),
        population_type_split_types=list(POPULATION_TYPE_SPLIT_TYPES),
        cbd_slope_by_country=bool(CBD_SLOPE_BY_COUNTRY and LOCATION_IN_M),
        cbd_office_split=bool(CBD_OFFICE_SPLIT and CBD_SLOPE_BY_COUNTRY and LOCATION_IN_M),
        lodging_subtypes=lodging_tiers,
        size_bases=size_bases,
        location_countries=[c for c in countries if int(counts.get(c, 0)) >= ppf.INTERACT_MIN_ROWS],
        location_encoding=LOCATION_ENCODING,
        expw_decay_km=EXPRESSWAY_DECAY_KM,
        rail_log_cap_km=RAIL_LOG_CAP_KM,
        rail_pop_scale=RAIL_POP_SCALE,
        land_term_countries=(None if not LAND_TERM_COUNTRIES
                             else [c for c in countries if c in set(LAND_TERM_COUNTRIES)]),
        land_term_no_intercept_countries=[c for c in countries
                                          if c in set(LAND_TERM_NO_INTERCEPT_COUNTRIES)],
        land_term_intercept_only_countries=[c for c in countries
                                            if c in set(LAND_TERM_INTERCEPT_ONLY_COUNTRIES)],
        density_countries=_density_countries(frame, countries),
        # Only bases actually present get a coefficient; an absent one would be an
        # all-zero column the optimiser could move for free.
        land_only_bases=[b for b in LAND_ONLY_BASES
                         if b in set(frame.get("land_only_basis", pd.Series(dtype="object"))
                                     .astype("string").str.strip().str.lower().dropna())],
        land_only_country_bases=sorted(
            {f"{c}|{b}" for c, b in zip(
                country,
                frame.get("land_only_basis", pd.Series(index=frame.index, dtype="object"))
                     .astype("string").str.strip().str.lower())
             if pd.notna(c) and isinstance(b, str) and b in set(LAND_ONLY_BASES)}),
    )
    if SIZE_IN_M_BY_TYPE:
        # See SIZE_IN_M_BY_TYPE. Set after the spec exists because the type shares read it.
        _, size_s, basis_s = areas(frame)
        area_log = _area_log_size(size_s, basis_s)
        has_size = area_log.notna()
        shares_s = _type_shares(frame, _effective_type(frame, spec.data_center_own_type), spec)
        for name in shares_s.columns:
            w = shares_s[name].where(has_size, 0.0)
            if float(w.sum()) >= SIZE_IN_M_MIN_ROWS_BY_TYPE.get(name, SIZE_IN_M_MIN_ROWS):
                spec.size_centers[name] = float((w * area_log.fillna(0.0)).sum() / w.sum())
    density_countries_here = [c for c in countries if c in set(RESIDENTIAL_DENSITY_COUNTRIES)]
    if density_countries_here:
        # See RESIDENTIAL_DENSITY_COUNTRIES: centred on the residential buildings that carry a density, and
        # only where there are enough of them to identify a slope.
        land_d, size_d, _ = areas(frame)
        shares_d = _type_shares(frame, _effective_type(frame, spec.data_center_own_type), spec)
        res_d = shares_d["Residential"] if "Residential" in shares_d.columns else pd.Series(0.0, index=frame.index)
        units_d = _num(frame, "units")
        dens = np.log((units_d / (land_d / 10000.0)).where((units_d > 0) & (land_d > 0)))
        rows_d = (country.isin(density_countries_here).fillna(False) & (res_d > 0) & (size_d > 0) & dens.notna())
        if int(rows_d.sum()) >= SIZE_IN_M_MIN_ROWS:
            spec.res_density_countries = density_countries_here
            spec.res_density_center = float(dens[rows_d].mean())
            if RESIDENTIAL_DENSITY_REPLACES_SIZE:
                spec.size_centers.pop("Residential", None)
    shape_countries_here = [c for c in countries if c in set(LODGING_SHAPE_COUNTRIES)]
    if shape_countries_here:
        # See LODGING_SHAPE_COUNTRIES: centred on the hotel buildings that carry all three readings,
        # Lodging-share weighted like the size centres.
        _, size_l, _ = areas(frame)
        shares_l = _type_shares(frame, _effective_type(frame, spec.data_center_own_type), spec)
        lod_l = shares_l["Lodging"] if "Lodging" in shares_l.columns else pd.Series(0.0, index=frame.index)
        log_level_l, log_shape_l = _lodging_logs(frame)
        w_l = lod_l.where(country.isin(shape_countries_here).fillna(False) & (size_l > 0)
                          & log_level_l.notna() & log_shape_l.notna(), 0.0)
        if float(w_l.sum()) >= LODGING_SHAPE_MIN_ROWS:
            spec.lodging_shape_countries = shape_countries_here
            spec.lodging_level_center = float((w_l * log_level_l.fillna(0.0)).sum() / w_l.sum())
            spec.lodging_shape_center = float((w_l * log_shape_l.fillna(0.0)).sum() / w_l.sum())
    if MIN_WAGE_RESIDENTIAL_COUNTRIES:
        # See MIN_WAGE_RESIDENTIAL_COUNTRIES. Set after the spec exists because the type shares read it, and
        # appended last among the whole-price terms. Worth a parameter only when the country's rows mix
        # residential and other uses (otherwise it is collinear with the residential level).
        mw_countries = [c for c in countries if c in set(MIN_WAGE_RESIDENTIAL_COUNTRIES)]
        if mw_countries:
            from app.model import us_minimum_wage

            in_c = country.isin(mw_countries).fillna(False).to_numpy(dtype=bool)
            shares_w = _type_shares(frame, _effective_type(frame, spec.data_center_own_type), spec)
            res_w = (shares_w["Residential"] if "Residential" in shares_w.columns
                     else pd.Series(0.0, index=frame.index)).to_numpy()
            n_res = int((res_w[in_c] > 0).sum())
            if 0 < n_res < int(in_c.sum()):
                wage = us_minimum_wage.effective_rates(frame.loc[in_c], MIN_WAGE_AS_OF)
                logs = np.log(wage[np.isfinite(wage)])
                spec.min_wage_countries = mw_countries
                spec.min_wage_as_of = MIN_WAGE_AS_OF
                spec.min_wage_log_center = float(logs.mean()) if len(logs) else 0.0
                spec.time_columns.append(MIN_WAGE_RESIDENTIAL_COLUMN)
    # See RAIL_ACCESS_COUNTRIES: an unanchored land-term country with at least one row that can carry the access (a
    # coordinate, or a stored value), as for POPULATION_IN_PLACE_OF_TIER; fit() learns tau from this start. A row of
    # that country without either is NaN there, and fit() refuses it.
    placed = (_num(frame, "latitude").notna() & _num(frame, "longitude").notna()) | _num(frame, RAIL_ACCESS_COLUMN).notna()
    rail_countries = [c for c in RAIL_ACCESS_COUNTRIES if c in set(countries) and c not in set(anchored)
                      and (spec.land_term_countries is None or c in set(spec.land_term_countries))
                      and c not in set(spec.land_term_intercept_only_countries)
                      and bool((placed & (country == c).fillna(False)).any())]
    if rail_countries:
        spec.rail_access_tau = {c: float(RAIL_ACCESS_TAU0) for c in rail_countries}
    Xk, Xm = build_matrices(frame, spec)
    spec.k_columns = list(Xk.columns)
    spec.m_columns = list(Xm.columns)
    return spec


# Row order for each start. L-BFGS-B's path depends on the order the rows sit in, not only on
# the starting point: summing the loss in a different order moves the gradient. On 2026-09-13
# all nineteen starts shared the frame's own order and stopped at a worse optimum, training
# MSLE 0.22100 with the gas-station building term st_Automotive at -60.8, which zeroes that
# building value, while one shuffled order of the same 577 rows reached 0.21385 with
# st_Automotive at -0.35. So each start now also takes its own row order: the first keeps the
# frame's order, the rest use seeded permutations, and the lowest loss still wins. The loss is
# a mean over rows, so values from different orders compare directly, and the fit time is
# unchanged. The seed keeps a retrain on the same data reproducible.
FIT_ROW_ORDER_SEED = 0

# Parameter scaling and a final polish (2026-09-18). L-BFGS-B takes finite-difference steps of the
# same size in every parameter and stops once a step cuts the loss by less than a relative ~2e-9.
# The k coefficients are prices per sqm of land (a US intercept in the thousands, a 공시지가
# multiple near 1), while m and the time terms are log units. So a k direction reads as flat and
# stays where it started: a new trunk-distance coefficient never left 0 although moving it
# lowered the loss. Each k parameter is therefore optimised in units of its own typical size
# (_param_scales), and the best of the starts is then polished with tight tolerances. Measured on
# the 689-row pool with the standard seed, old vs this: training loss 0.8327 -> 0.8148, in-sample
# MdAPE 26.41% -> 25.11%, fit 40s -> 50s. Coefficients that had never left their start now move
# (lpflag_Republic of Korea 0.4 -> 194,905 KRW/sqm, k_Japan__ground_lease 0.8 -> 151,968 JPY/sqm),
# and Japan's 공시지가 multiple falls from 1.01 to 0.60: the land/building split on its 56 rows is
# weakly determined.
POLISH_OPTIONS = {"maxiter": 50000, "maxfun": 500000, "ftol": 1e-14, "gtol": 1e-10}


def _param_scales(Xk: np.ndarray, L: np.ndarray, y: np.ndarray, n_params: int) -> np.ndarray:
    """Typical size of each parameter, for optimising in scaled units. A k column's coefficient
    is sized as a typical price per sqm of land over the column's typical value on the rows it
    touches; m and time parameters are log units and stay at 1."""
    scale = np.ones(n_params)
    price = np.exp(y)
    for j in range(Xk.shape[1]):
        col = Xk[:, j]
        on = (col != 0) & np.isfinite(col) & (L > 0)
        if not on.any():
            continue
        level = float(np.median(price[on] / L[on]))
        size = float(np.median(np.abs(col[on])))
        if np.isfinite(level) and level > 0 and np.isfinite(size) and size > 0:
            scale[j] = level / size
    return scale


def fit(frame: pd.DataFrame, spec: Optional[BuildersModelSpec] = None,
        init_shares: Tuple[float, ...] = INIT_LAND_SHARES) -> BuildersModelSpec:
    """Fit theta and phi under relative-error loss, returning the filled spec."""
    if spec is None:
        spec = make_spec(frame)
    Xk, Xm = build_matrices(frame, spec)
    # See TIME_DECAY_COUNTRIES: the time matrix is built straight and the loss bends a decay country's slope
    # columns by the rate it is trying.
    decay_countries = list(spec.time_decay_rates)
    Xt = build_time_matrix(frame, dataclass_replace(spec, time_decay_rates={}))
    land, size, _ = areas(frame)
    L, B = land.values, size.values
    y = np.log(pd.to_numeric(frame["price"], errors="coerce").astype(float).values)
    nk, nm = Xk.shape[1], Xm.shape[1]
    Xkv, Xmv, Xtv = Xk.values, Xm.values, Xt.values
    # STRATA_LAND_TERM in an unanchored country: k x (1 + c x (1 - owned share)), one c per country at the
    # end of the parameter vector, stored as spec.strata_factor.
    nt = Xt.shape[1]
    Uv = strata_factor_design(frame, spec)
    nc = Uv.shape[1]
    # A NaN in k is a row the land term cannot price (a missing rail distance -- see RAIL_LOG_IN_K).
    # Refuse it here rather than let the optimiser run on a NaN loss, which fails without saying why.
    bad = ~np.isfinite(Xkv)
    if bad.any():
        cols = [c for c, hit in zip(Xk.columns, bad.any(axis=0)) if hit]
        rows = frame.index[bad.any(axis=1)]
        ids = (frame.loc[rows, "id"].tolist() if "id" in frame.columns else list(rows))[:10]
        raise ValueError(f"land-term input missing on {len(rows)} training row(s) in {cols} (e.g. {ids}); "
                         "fill the location proxy (classify_location_proxies --mode stage) before training")
    # Same rule for a whole-price term: a residential row whose minimum wage could not be decided
    # (MIN_WAGE_RESIDENTIAL_COUNTRIES) is NaN there, and would fail the optimiser without saying why.
    bad_t = ~np.isfinite(Xt.values) if Xt.shape[1] else np.zeros((len(frame), 0), dtype=bool)
    if bad_t.any():
        cols = [c for c, hit in zip(Xt.columns, bad_t.any(axis=0)) if hit]
        rows = frame.index[bad_t.any(axis=1)]
        ids = (frame.loc[rows, "id"].tolist() if "id" in frame.columns else list(rows))[:10]
        raise ValueError(f"whole-price term input missing on {len(rows)} training row(s) in {cols} (e.g. {ids})")
    # And for the building term: a residential building with no unit count (RESIDENTIAL_DENSITY_COUNTRIES).
    bad_m = ~np.isfinite(Xmv)
    if bad_m.any():
        cols = [c for c, hit in zip(Xm.columns, bad_m.any(axis=0)) if hit]
        rows = frame.index[bad_m.any(axis=1)]
        ids = (frame.loc[rows, "id"].tolist() if "id" in frame.columns else list(rows))[:10]
        raise ValueError(f"building-term input missing on {len(rows)} training row(s) in {cols} (e.g. {ids})")
    country_idx = {name: i for i, name in enumerate(spec.countries)}
    m_index = {c: i for i, c in enumerate(Xm.columns)}
    k_index = {c: i for i, c in enumerate(Xk.columns)}
    country_vals = frame["country"].astype("string").str.strip()
    _, _, basis = areas(frame)
    units_row = (basis == ppf.SIZE_BASIS_UNITS).values

    # Each decay country's slope columns, split into an indicator (column / straight year) kept aside and a zero left
    # in the matrix; its rate is a parameter after the strata factors, starting at 0 (a straight line).
    nr = len(decay_countries)
    year_off = (ppf.transaction_year(frame) - spec.year_center).fillna(0.0).to_numpy(dtype=float)
    straight = year_off / ppf.YEAR_SCALE
    decay_cols, decay_ind = [], []
    if nr:
        Xtv = Xtv.copy()
        for name in decay_countries:
            prefixes = tuple(f"{p}{name}__" for p in (TYPE_TIME_PREFIX, ZONE_TIME_PREFIX, INTENSITY_TIME_PREFIX))
            cols = [j for j, col in enumerate(Xt.columns) if col == f"yx_{name}" or col.startswith(prefixes)]
            ind = np.divide(Xtv[:, cols], straight[:, None], out=np.zeros((len(straight), len(cols))),
                            where=straight[:, None] != 0)
            Xtv[:, cols] = 0.0
            decay_cols.append(cols)
            decay_ind.append(ind)

    # See RAIL_ACCESS_COUNTRIES: one log-tau per country after the decay rates. The access column and its zone-class
    # slopes are rebuilt from it at every evaluation (in the current row order); everything else in Xk is fixed.
    rail = []
    for name in [c for c in spec.rail_access_tau if f"k_{c}__{RAIL_ACCESS_COLUMN}" in k_index]:
        from app.model import rail_access_kr

        rows_c = (country_vals == name).fillna(False).to_numpy(dtype=bool)
        keys_c = rail_access_kr.frame_keys(frame.loc[rows_c])
        if any(k is None for k in keys_c):
            raise ValueError(f"{name} training rows without coordinates cannot carry rail access")
        evaluator = rail_access_kr.AccessEvaluator(rail_access_kr.get(log=lambda *a, **k: None), keys_c)
        j_acc = k_index[f"k_{name}__{RAIL_ACCESS_COLUMN}"]
        suffix = f"__x_{RAIL_ACCESS_COLUMN}"
        zones = [(k_index[c], k_index[c[:-len(suffix)]]) for c in Xk.columns
                 if c.startswith(f"k_{name}__zone_") and c.endswith(suffix)]
        rail.append((name, np.flatnonzero(rows_c), evaluator, j_acc, zones))
    na = len(rail)
    rail_memo: Dict[Tuple[int, float], np.ndarray] = {}
    row_perm = np.arange(len(frame))

    def rail_access_full(q, log_tau):
        key = (q, round(float(log_tau), 12))
        if key not in rail_memo:
            _, rows_q, ev, _, _ = rail[q]
            full = np.zeros(len(frame))
            full[rows_q] = ev(float(np.exp(log_tau))) / RAIL_ACCESS_SCALE
            rail_memo.clear()
            rail_memo[key] = full
        return rail_memo[key]

    # Row weights for the shrinkage target, in time_columns order.
    time_weights = np.array(
        [float((country_vals == c[3:]).sum()) if c.startswith("yx_") else 0.0
         for c in spec.time_columns], dtype=float)
    if time_weights.sum() <= 0:
        time_weights = np.ones(len(spec.time_columns), dtype=float)

    def loss(p):
        Xk_here = Xkv
        if na:
            Xk_here = Xkv.copy()
            for q, (_, _, _, j_acc, zones) in enumerate(rail):
                acc = rail_access_full(q, p[nk + nm + nt + nc + nr + q])[row_perm]
                Xk_here[:, j_acc] = acc
                for jz, jl in zones:
                    Xk_here[:, jz] = Xk_here[:, jl] * acc
        k = _k_from(Xk_here, p[:nk])
        if nc:
            k = k * np.maximum(1.0 + Uv @ p[nk + nm + nt:nk + nm + nt + nc], 0.0)
        m = _m_from(Xmv, p[nk:nk + nm])
        base = np.maximum(k * L + m * B, 1.0)
        if Xtv.shape[1]:
            # The time index is multiplicative, so in log space it is simply added --
            # no need to exponentiate and multiply back.
            gamma = p[nk + nm:nk + nm + nt]
            # fixed_drift (FIXED_TIME_RATES, see fixed_time_drift) is a CONSTANT, not part
            # of p -- it never enters the optimizer, only the loss it's scored against.
            raw = Xtv @ gamma
            for q in range(nr):
                raw = raw + (decay_ind[q] @ gamma[decay_cols[q]]) * _bent_year(year_off, p[nk + nm + nt + nc + q])
            drift = np.clip(raw, -MAX_EXPONENT, MAX_EXPONENT) + fixed_drift
            err = float(np.mean((np.log(base) + drift - y) ** 2))
            if TIME_SHRINKAGE <= 0:
                return err
            # Only meaningful when every column is a country slope. With a pooled base
            # term present, "year_c" is not a country and must not be pulled toward the
            # mean of the country deltas.
            bar = float(np.average(gamma, weights=time_weights))
            return err + TIME_SHRINKAGE * float(np.sum((gamma - bar) ** 2))
        return float(np.mean((np.log(base) + fixed_drift - y) ** 2))

    def start(share):
        # gamma starts at 0, i.e. a flat market, so the multi-start still explores
        # only the land/building split that it exists to explore.
        p = np.zeros(nk + nm + nt + nc + nr + na)
        p[nk + nm + nt + nc + nr:] = [np.log(spec.rail_access_tau[name]) for name, *_ in rail]
        for name, j in country_idx.items():
            rows = (country_vals == name).values
            if not rows.any():
                continue
            # Seed each exponent only from rows that actually carry that area.
            # Including land-less rows divides their whole price by ~1 and blows the
            # median up by orders of magnitude, seeding k so far off that L-BFGS
            # drives it to zero -- the "land does not matter" artifact this
            # multi-start exists to avoid.
            k_rows = rows & (L > 0)
            m_rows = rows & (B > 0) & ~units_row
            u_rows = rows & (B > 0) & units_row
            if k_rows.any() and f"k_{name}" in k_index:
                # k is LINEAR, so the intercept is seeded at the level itself.
                p[k_index[f"k_{name}"]] = float(np.median(np.exp(y[k_rows]) / L[k_rows]) * share)
            if m_rows.any() and f"c_{name}" in m_index:
                p[nk + m_index[f"c_{name}"]] = np.log(
                    max(np.median(np.exp(y[m_rows]) / B[m_rows]) * (1.0 - share), 1e-9))
            if u_rows.any() and f"u_{name}" in m_index:
                p[nk + m_index[f"u_{name}"]] = np.log(
                    max(np.median(np.exp(y[u_rows]) / B[u_rows]) * (1.0 - share), 1e-9))
        return p

    fixed_drift_full = fixed_time_drift(frame, spec)
    Xkv0, Xmv0, Xtv0, L0, B0, y0, Uv0 = Xkv, Xmv, Xtv, L, B, y, Uv
    country0, units0 = country_vals.reset_index(drop=True), units_row
    year_off0, decay_ind0 = year_off, decay_ind
    scale = _param_scales(Xkv0, L0, y0, nk + nm + nt + nc + nr + na)
    # Only a decay rate (TIME_DECAY_BOUND) and a rail-access log-tau (RAIL_ACCESS_TAU_BOUNDS) are bounded; both
    # have scale 1. Without either, no bounds at all -- the optimiser then runs exactly as before they existed.
    bounds = ([(None, None)] * (nk + nm + nt + nc) + [(-TIME_DECAY_BOUND, TIME_DECAY_BOUND)] * nr
              + [tuple(np.log(RAIL_ACCESS_TAU_BOUNDS))] * na) if (nr or na) else None

    def scaled(z):
        return loss(z * scale)

    rng = np.random.default_rng(FIT_ROW_ORDER_SEED)
    best, best_loss = None, np.inf
    for i, share in enumerate(init_shares):
        # See FIT_ROW_ORDER_SEED. loss() and start() read these names when called, so rebinding
        # them here hands both the permuted rows.
        perm = np.arange(len(y0)) if i == 0 else rng.permutation(len(y0))
        row_perm = perm
        Xkv, Xmv, Xtv, Uv = Xkv0[perm], Xmv0[perm], Xtv0[perm], Uv0[perm]
        L, B, y = L0[perm], B0[perm], y0[perm]
        fixed_drift = fixed_drift_full[perm]
        year_off, decay_ind = year_off0[perm], [ind[perm] for ind in decay_ind0]
        country_vals, units_row = country0.iloc[perm].reset_index(drop=True), units0[perm]
        res = minimize(scaled, start(share) / scale, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 6000, "maxfun": 60000})
        if res.fun < best_loss:
            best_loss, best = float(res.fun), res.x * scale
    # The loss is a mean over rows, so polishing in whatever order the last start left is the same
    # objective.
    res = minimize(scaled, best / scale, method="L-BFGS-B", bounds=bounds, options=POLISH_OPTIONS)
    if res.fun < best_loss:
        best_loss, best = float(res.fun), res.x * scale
    spec.theta = list(best[:nk])
    spec.phi = list(best[nk:nk + nm])
    spec.gamma = list(best[nk + nm:nk + nm + nt])
    spec.strata_factor = {c: float(v) for c, v in zip(spec.strata_factor_countries, best[nk + nm + nt:nk + nm + nt + nc])}
    spec.time_decay_rates = {c: float(v) for c, v in zip(decay_countries, best[nk + nm + nt + nc:])}
    for q, (name, *_) in enumerate(rail):
        spec.rail_access_tau[name] = float(np.exp(best[nk + nm + nt + nc + nr + q]))
    return spec


# One model PER COUNTRY since 2026-09-23 (user's decision), not one pooled across all six. The
# pooled fit shared 36 of its 68 m coefficients across countries (type levels, subtypes, size,
# age, area bases, ...), so giving one country a new term re-fitted everyone else's: adding a land
# term for the UK/France/Belgium moved the US in-sample MSLE 0.253 -> 0.277 with no US row
# changed. Fitted apart, every country improved in-sample (seed 42; all six 0.1989 -> 0.1611). The
# thin countries were chosen to stand alone too, with no guard on thin terms -- Belgium is 31
# rows against ~27 parameters and its non-office CBD coefficient sits on two Mixed rows.
# Each country's spec is an ordinary BuildersModelSpec whose `countries` holds that one country,
# so every c_<country> / yx_<country> / k_<country> column is simply that model's intercept.
PER_COUNTRY_MODEL_TYPE = "builders_model_per_country"
# The same bundle layout as written before the 2026-10-12 rename. Bundles on disk (the shipped
# price_model.pkl and every .bak beside it) still carry it, so it stays readable.
LEGACY_PER_COUNTRY_MODEL_TYPE = "per_country_additive"


def bundle_spec_payloads(bundle: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """country -> spec payload of a saved price-model bundle, for any layout.

    A per-country bundle carries `builders_model_specs` ({country: spec}); one written before the
    2026-10-12 rename carries the same map as `additive_price_specs`. A pooled bundle written before
    2026-09-23 carries one `additive_price_spec`, which serves every country it lists.
    """
    per = bundle.get("builders_model_specs") or bundle.get("additive_price_specs")
    if per:
        return dict(per)
    single = bundle.get("additive_price_spec")
    if single:
        return {name: single for name in (single.get("countries") or [])}
    return {}


def builders_eligible(frame: pd.DataFrame) -> pd.Series:
    """Rows the builder's model should actually be used for.

    Both conditions are about the equation being well posed, not about asset type:

    * ``land_area > 0`` -- with no land the model collapses to ``m * building``,
      which is strictly less than the log-linear hedonic has to work with, and it
      loses there (CV MdAPE 47.3% vs 45.2% on the 114 land-less rows).
    * size measured in **sqm**, not units -- ``k*land + m*units`` is dimensionally
      valid only once each country has its own per-unit intercept, and with 41
      UNITS rows spread over three countries those intercepts are not identified.
      Folds that leave a country without one degrade that row to a land-only
      valuation. Measured: 45.8% vs the log-linear's 45.5%, with a far worse tail
      (MAPE 177% vs 70%).

    The UNITS exclusion is a sample-size limit, not a structural one -- the
    per-country UNITS intercept is already built (see build_matrices), so when the
    Lodging/Residential comp count grows, relax this predicate and re-measure
    rather than rebuilding anything.

    A third condition applies to land-only rows (no building, see LAND_ONLY_BASES): they
    are eligible only in a country that carries a land term, because with no k they are
    fitted as a price of 1. It reads the module constant LAND_TERM_COUNTRIES, not a
    bundle's own spec; that is moot at inference, since the engine's one-row frame has no
    land_only_basis column and so is never land-only.

    A fourth is about the data, not the equation: a listing row (an asking price) of a
    LISTING_EXCLUDED_COUNTRIES country is left out. A fifth too: a RAIL_ACCESS_COUNTRIES row dated
    before the first published 주민등록 year-end (rail_access_kr.coverable).
    """
    land, size, basis = areas(frame)
    # UNITS rows ARE eligible: k*land + m*units is dimensionally sound because m is
    # a per-unit price for them (see the per-country UNITS intercept in
    # build_matrices).
    ok = (land > 0) & (size > 0) & (basis != ppf.SIZE_BASIS_NONE)
    # ...and so is a row with NO building at all, provided that is a fact rather than
    # a gap. A redevelopment purchase is exactly price = k * land, which identifies k
    # directly with nothing for the building term to trade against -- the shape the
    # unanchored countries are missing. A row with a merely UNRECORDED size stays out:
    # zero and unknown are not the same claim.
    #
    # ...but only in a country that carries a land term. A land-only row prices as k * land, so with
    # no k the loss floors its base at 1.0 (max(k*L + m*B, 1.0)) and the row is fitted as a price of 1:
    # an error of ~19.6 log units that only that country's time slope can absorb. That is what
    # International Trading Estate (Southall, GBP 315M) did to the UK: 6.9 of its +12.75%/yr. Until
    # 2026-09-25 that was the UK; it now carries a flat land term (LAND_TERM_COUNTRIES), so the row is
    # admitted again -- see the comment above LAND_TERM_COUNTRIES for what that did to the UK fit.
    ok |= (land > 0) & land_only_mask(frame) & _has_land_term(frame)
    # A listing (asking price) of a LISTING_EXCLUDED_COUNTRIES country stays out: not a transaction. The
    # engine's one-row frame has no listing column, so this never touches a valuation.
    if LISTING_EXCLUDED_COUNTRIES:
        country = (frame["country"].astype("string").str.strip() if "country" in frame.columns
                   else pd.Series(pd.NA, index=frame.index, dtype="string"))
        listed = (_num(frame, "listing") == 1) & country.isin(LISTING_EXCLUDED_COUNTRIES).fillna(False).astype(bool)
        ok &= ~listed
    # A row of a RAIL_ACCESS_COUNTRIES country dated before any published 주민등록 year-end (rail_access_kr.coverable)
    # has no rail access to price with, and is left out rather than read a later count (user's decision 2026-10-17).
    if RAIL_ACCESS_COUNTRIES and "country" in frame.columns:
        from app.model import rail_access_kr

        in_c = frame["country"].astype("string").str.strip().isin(RAIL_ACCESS_COUNTRIES).fillna(False).astype(bool)
        months = pd.Series(rail_access_kr.frame_months(frame), index=frame.index, dtype="object")
        dated_early = months.map(lambda m: m is not None and not rail_access_kr.coverable(m)).astype(bool)
        ok &= ~(in_c & dated_early)
    return ok


def _has_land_term(frame: pd.DataFrame) -> pd.Series:
    """Rows whose country carries a land term (LAND_TERM_COUNTRIES; an empty tuple means every country)."""
    if not LAND_TERM_COUNTRIES:
        return pd.Series(True, index=frame.index)
    country = (frame["country"].astype("string").str.strip() if "country" in frame.columns
               else pd.Series(pd.NA, index=frame.index, dtype="string"))
    return country.isin(LAND_TERM_COUNTRIES).fillna(False).astype(bool)


def usable_mask(frame: pd.DataFrame) -> pd.Series:
    """Rows the builder's model can train on: a positive price, a country, and at
    least one of land or building size."""
    land, size, _ = areas(frame)
    price = _num(frame, "price")
    country = frame["country"].astype("string").str.strip() if "country" in frame.columns else None
    ok = (price > 0) & ((land > 0) | (size > 0))
    if country is not None:
        ok &= country.notna() & (country != "")
    return ok.fillna(False)
