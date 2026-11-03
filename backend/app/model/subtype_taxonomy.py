"""Canonical property type/subtype -> model dummy encoding.

Single source of truth for turning a ``(type, subtype)`` pair into the model's
``type_*`` dummy columns. It is shared by:

  - training:  :func:`investor_tools.modeling.create_training_dataset.create_type_dummies`
  - inference: every ``type_*`` feature-builder in
    :mod:`investor_tools.pricing.reit_pricing_engine`

Keeping both sides on this one function is what prevents train/inference skew --
historically the same parsing was copy-pasted in ~6 places and drifted.

Two deliberate behaviours beyond a plain one-hot:

1. **Mixed assets are area-weighted.** A Mixed asset lights up MULTIPLE parent
   dummies, weighted by each use's floor-area share so they sum to 1
   (e.g. L7 강남타워: ``type_Office = 14/33``, ``type_Lodging = 19/33``). Weights
   come from the ``data/reference/mixed_use_area_splits.json`` sidecar, keyed by
   asset name/address; when an asset has no entry its components split equally
   (still summing to 1). Non-Mixed rows stay binary ``1.0``.

2. **Sub-sub dummies are regex flags.** ``type_Retail_DepartmentStore`` /
   ``type_Industrial_Logistics`` / ``type_Industrial_DataCenter`` are ``0/1``
   flags detected by regex ANYWHERE in the type/subtype text, so they fire inside
   a Mixed combo too (e.g. ``"Office + Department Store"``). Department Store used
   to be an exact-string match that could never fire inside a combo -- this
   module fixes that by treating it exactly like Logistics/Data Center.

Separately, :data:`LODGING_SERVICE_DUMMIES` / :func:`compute_lodging_service_dummies`
encode Lodging service tiers (Full / Select / Limited / Extended Stay) under the same
naming convention, but are **not** part of ``ALL_TYPE_DUMMIES`` and are consumed only
by the floor-area comparable matcher -- never by a trained model. See that function's
docstring for the reasoning.
"""

from __future__ import annotations

import json
import re
import threading

from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent / "data"

# The six canonical parent types. Dummies are named ``type_<Parent>``. Senior Housing
# added 2026-09-17 (user's decision): a care-operator business priced per-bed like a
# hotel, not an apartment -- matches how NCREIF's own Expanded NPI treats it as a peer
# top-level type, not a Residential subtype. Self-storage is a Retail subtype (see
# _TOKEN_TO_PARENT below) rather than a 7th parent -- the live DB carries only a handful
# of self-storage comps, too few rows for their own dummy to generalize.
PARENT_TYPES = ("Industrial", "Lodging", "Office", "Residential", "Retail", "Senior Housing")

# Sub-sub dummies: ``type_<Parent>_<Sub>``. Always 0/1, detected by regex.
SUBSUB_DUMMIES = (
    "type_Industrial_Logistics",
    "type_Industrial_DataCenter",
    "type_Retail_DepartmentStore",
)

PARENT_DUMMIES = tuple(f"type_{p}" for p in PARENT_TYPES)
ALL_TYPE_DUMMIES = PARENT_DUMMIES + SUBSUB_DUMMIES

# Lodging service tiers. Same ``type_<Parent>_<Sub>`` naming and regex-flag style as
# SUBSUB_DUMMIES, but DELIBERATELY NOT part of ALL_TYPE_DUMMIES -- see
# compute_lodging_service_dummies for why. Consumed only by the floor-area comparable
# matcher (REITPricingEngine._select_floor_area_comparables_by_country_mahalanobis);
# no ML model sees them.
LODGING_SERVICE_DUMMIES = (
    "type_Lodging_FullService",
    "type_Lodging_SelectService",
    "type_Lodging_LimitedService",
    "type_Lodging_ExtendedStay",
)

# Sidecar of per-asset floor-area weights for Mixed-use assets.
AREA_SPLITS_PATH = REFERENCE_DIR / "mixed_use_area_splits.json"

_LOGISTICS_RE = re.compile(r"\blogistics\b", re.I)
_DATACENTER_RE = re.compile(r"data\s*cent(?:er|re)|데이터\s*센터", re.I)
_DEPARTMENT_STORE_RE = re.compile(r"department\s*store|백화점", re.I)

# Lodging service tiers, in LODGING_SERVICE_DUMMIES order. Ordered dict so the
# first match wins -- the tiers are mutually exclusive in practice, but "Limited
# Service" must not also trip a looser pattern.
_LODGING_SERVICE_RES = (
    ("type_Lodging_FullService", re.compile(r"full\s*service", re.I)),
    ("type_Lodging_SelectService", re.compile(r"select\s*service", re.I)),
    ("type_Lodging_LimitedService", re.compile(r"limited\s*service", re.I)),
    ("type_Lodging_ExtendedStay", re.compile(r"extended\s*stay", re.I)),
)


def _clean(value) -> str:
    """Trim to a stripped string; treat ``None``/``"nan"`` as empty."""
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


# Subtypes the platform neither collects nor trains on (user's decision 2026-09-30: "어차피 우리는
# 리츠자산에 flex가 없으니 학습 데이터에서 flex 다 드롭시키고, 앞으로 comp researcher에서도 flex는
# 수집하지 말라고 해"). Flex is industrial space with a large office/showroom share (NAIOP puts it
# at 20%+ office), and no ReitAsset is flex, so nothing downstream is priced on it. Read by
# build_pooled_price_dataset (drops these rows from the price-model pool) and by
# cap_rate_collection_service (flags them at draft time and refuses them at apply time). Check
# ReitAsset holds none before adding another subtype here.
EXCLUDED_SUBTYPES = ("Flex",)


def has_excluded_subtype(value) -> bool:
    """True when a subtype names one of EXCLUDED_SUBTYPES as a whole word, case-insensitive:
    "Flex", "Flex/R&D" and "Industrial + Flex" all count, "Flexible Office" does not."""
    text = _clean(value)
    return any(re.search(rf"\b{re.escape(name)}\b", text, flags=re.IGNORECASE) for name in EXCLUDED_SUBTYPES)


def has_logistics(value) -> bool:
    text = _clean(value)
    return bool(text) and bool(_LOGISTICS_RE.search(text))


def has_datacenter(value) -> bool:
    text = _clean(value)
    return bool(text) and bool(_DATACENTER_RE.search(text))


def has_department_store(value) -> bool:
    text = _clean(value)
    return bool(text) and bool(_DEPARTMENT_STORE_RE.search(text))


# Token (one '+'-separated Mixed component, or a bare subtype tag) -> parent type.
# Case-insensitive. Mirrors create_type_dummies' original ``type_mapping`` plus
# the B안 addition of sub-sub tokens ("Department Store" -> Retail) so a Mixed
# combo that names the sub-category still lights up the parent dummy.
_TOKEN_TO_PARENT = {
    "office": "Office",
    "retail": "Retail",
    "retail trade": "Retail",
    "industrial": "Industrial",
    "industrials": "Industrial",
    "logistics": "Industrial",
    "data center": "Industrial",
    "data centre": "Industrial",
    "datacenter": "Industrial",
    "lodging": "Lodging",
    "residential": "Residential",
    # sub-sub tokens map to their parent so "Office + Department Store" works:
    "department store": "Retail",
    # A parking building or parking stake bought in the same deal as the main asset
    # (하이트진로 서초사옥 + 마티스 주차장, 분당스퀘어 + 비전월드 주차장). User's decision
    # 2026-09-15: "Parking" is an Industrial subtype, so "Office + Parking" weights its
    # parking area as Industrial. Deliberately NOT a SUBSUB dummy: ALL_TYPE_DUMMIES is
    # the trained cap-rate model's column list, and a new column would change it.
    "parking": "Industrial",
    # Self-storage is a Retail subtype (user's decision 2026-09-30: "self storage는 앞으로
    # 리테일로 바꾸자"; it was Industrial from 2026-09-17). It rents small units to
    # households and small businesses off a street-facing site, and in the US price model
    # comp 1661 fitted closer as Retail than as Industrial. Same not-a-SUBSUB-dummy
    # treatment as Parking above -- too few live comps to identify its own column.
    "self storage": "Retail",
    "senior housing": "Senior Housing",
}


def _token_parent(token: str):
    return _TOKEN_TO_PARENT.get(_clean(token).lower())


def _normalize_single_type(type_norm: str) -> str:
    """Map a non-Mixed raw type to one of PARENT_TYPES (or 'Unknown').

    Mirrors the historical create_type_dummies else-branch exactly (substring
    checks, in the same order).
    """
    if "Retail Trade" in type_norm or "Retail" in type_norm:
        return "Retail"
    if has_logistics(type_norm):
        return "Industrial"
    if has_datacenter(type_norm):
        return "Industrial"
    if "Industrial" in type_norm or "Industrials" in type_norm:
        return "Industrial"
    if type_norm in ("Office", "Lodging", "Residential", "Senior Housing"):
        return type_norm
    return "Unknown"


# ---------------------------------------------------------------------------
# Mixed-use area-split sidecar
# ---------------------------------------------------------------------------

_split_lock = threading.Lock()
_split_index = None  # normalized-key -> {parent: weight}


def _norm_key(value) -> str:
    return " ".join(_clean(value).lower().split())


def _load_split_index():
    """Load and cache the sidecar as ``{normalized name/address: {parent: weight}}``."""
    global _split_index
    if _split_index is not None:
        return _split_index
    with _split_lock:
        if _split_index is not None:
            return _split_index
        index = {}
        try:
            with open(AREA_SPLITS_PATH, encoding="utf-8") as handle:
                payload = json.load(handle)
            for entry in payload.get("assets", []):
                weights = {
                    key: float(val)
                    for key, val in (entry.get("weights") or {}).items()
                    if val is not None
                }
                if not weights:
                    continue
                for key_field in ("names", "addresses"):
                    for raw in entry.get(key_field, []) or []:
                        norm = _norm_key(raw)
                        if norm:
                            index[norm] = weights
        except FileNotFoundError:
            pass
        except Exception:
            # A malformed sidecar must never break encoding; behave as empty.
            index = {}
        _split_index = index
        return _split_index


def reset_area_split_cache():
    """Drop the cached sidecar (tests / after editing the JSON)."""
    global _split_index
    with _split_lock:
        _split_index = None


def get_area_weights(name=None, address=None):
    """Return ``{parent_type: area_share}`` for a Mixed asset, or ``None``."""
    index = _load_split_index()
    for candidate in (name, address):
        norm = _norm_key(candidate)
        if norm and norm in index:
            return dict(index[norm])
    return None


def _resolve_component_weights(components, area_weights):
    """Map an ordered list of parent types to weights summing to 1.

    ``area_weights`` is an optional ``{parent: share}``. It is used only when it
    covers *every* component (then renormalized to 1); otherwise the components
    split equally. Equal split keeps the parent dummies on the same sum-to-1
    simplex as the pure one-hot rows.
    """
    ordered = list(dict.fromkeys(components))  # preserve order, dedupe
    if not ordered:
        return {}
    if area_weights:
        picked = {
            parent: float(area_weights[parent])
            for parent in ordered
            if parent in area_weights and area_weights[parent] is not None
        }
        total = sum(picked.values())
        if len(picked) == len(ordered) and total > 0:
            return {parent: picked[parent] / total for parent in ordered}
    share = 1.0 / len(ordered)
    return {parent: share for parent in ordered}


def compute_type_dummies(type_val, subtype_val, *, name=None, address=None, area_weights=None):
    """Return ``{dummy_col: float}`` for every column in :data:`ALL_TYPE_DUMMIES`.

    Parent dummies are area-weighted (sum -> 1) for Mixed and binary ``1.0``
    otherwise; sub-sub dummies are ``0/1``. For Mixed assets, ``area_weights``
    (explicit ``{parent: share}``) wins; otherwise the sidecar is consulted by
    ``name``/``address``; otherwise the components split equally.
    """
    out = {col: 0.0 for col in ALL_TYPE_DUMMIES}

    type_norm = _clean(type_val) or "Unknown"
    subtype_norm = _clean(subtype_val)

    st_logistics = has_logistics(subtype_norm)
    st_datacenter = has_datacenter(subtype_norm)
    st_department = has_department_store(subtype_norm)

    if type_norm.lower() == "mixed":
        components = []
        if subtype_norm and "+" in subtype_norm:
            for token in subtype_norm.split("+"):
                parent = _token_parent(token)
                if parent:
                    components.append(parent)
        if components:
            if area_weights is None:
                area_weights = get_area_weights(name, address)
            for parent, weight in _resolve_component_weights(components, area_weights).items():
                out[f"type_{parent}"] = weight
            present = set(components)
            if "Retail" in present and st_department:
                out["type_Retail_DepartmentStore"] = 1.0
            if st_logistics:
                out["type_Industrial_Logistics"] = 1.0
            if st_datacenter:
                out["type_Industrial_DataCenter"] = 1.0
        else:
            # Mixed with an unparsable subtype: mirror the historical else-branch
            # (only logistics/data-center can still be inferred from the text).
            if st_logistics:
                out["type_Industrial"] = 1.0
                out["type_Industrial_Logistics"] = 1.0
            if st_datacenter:
                out["type_Industrial"] = 1.0
                out["type_Industrial_DataCenter"] = 1.0
        return out

    # ---- non-Mixed: exactly one parent (binary), plus any sub-sub flags -------
    parent = _normalize_single_type(type_norm)
    if parent in PARENT_TYPES:
        out[f"type_{parent}"] = 1.0
        if st_logistics:
            out["type_Industrial_Logistics"] = 1.0
        if st_datacenter or has_datacenter(type_norm):
            out["type_Industrial_DataCenter"] = 1.0
        if parent == "Retail" and st_department:
            out["type_Retail_DepartmentStore"] = 1.0
    return out


def compute_lodging_service_dummies(type_val, subtype_val):
    """Return ``{col: 1.0/0.0}`` for :data:`LODGING_SERVICE_DUMMIES`, or all-NaN.

    Separate from :func:`compute_type_dummies` on purpose, for two reasons:

    1. **Scope.** These columns are NOT in ``ALL_TYPE_DUMMIES``, so they never reach
       ``create_training_dataset``'s dummy loop and therefore never enter the training
       dataset or any trained model's feature list. Keeping them out of
       ``compute_type_dummies`` (whose contract is "every column in ALL_TYPE_DUMMIES")
       is what makes that boundary structural rather than conventional.
    2. **Null semantics.** ``compute_type_dummies`` returns ``0.0`` for an absent flag.
       That is wrong for a *mutually exclusive tier* consumed as a similarity feature:
       all-zeros is how the dropped reference level (Limited Service) is encoded, so a
       row with no recognizable tier would silently masquerade as a budget hotel.
       Here an unrecognized/absent subtype returns **NaN** in every column instead, so
       the matcher's ``dropna(subset=feature_cols)`` filter skips the feature rather
       than asserting a class.

    The tiers are exhaustive over classified Lodging rows, so all four summed would be
    collinear; the matcher consumes only three and treats Limited Service as the
    implicit reference. The fourth is still returned here so callers can tell "Limited
    Service" apart from "unclassified".
    """
    text = f"{_clean(type_val)} {_clean(subtype_val)}".strip()
    if text:
        for col, pattern in _LODGING_SERVICE_RES:
            if pattern.search(text):
                out = {c: 0.0 for c in LODGING_SERVICE_DUMMIES}
                out[col] = 1.0
                return out
    return {c: float("nan") for c in LODGING_SERVICE_DUMMIES}
