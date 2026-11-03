"""Proximity-tier constants the builder's model bands on.

Copied from milleans investor_tools/modeling/create_training_dataset.py (lines 2213-2216, 2262 and 2294); that
module is 7,900 lines and pulls in scikit-learn, requests and tqdm for nothing the model uses. The values must stay
identical to the ones the training side used -- see VENDORED.md.
"""
from __future__ import annotations

_RAIL_WALK_SPEED_KMH = 4.0
# Bands are exact multiples of the walking-speed basis (4 km/h = 66.7 m/min):
#   0: <1min (<67m)   1: 1-5min   2: 5-10min   3: 10-15min   4: 15min+ (>=1km)
RAIL_PROXIMITY_TIER_EDGES_KM = [
    _RAIL_WALK_SPEED_KMH / 60 * minutes for minutes in (1, 5, 10, 15)
]

# Bands (km): <0.3 | 0.3-1 | 1-3 | 3-5 | 5-10 | >=10
EXPRESSWAY_PROXIMITY_TIER_EDGES_KM = [0.3, 1.0, 3.0, 5.0, 10.0]

# The conceptual midpoint of the signed 1-5 supply/demand scale, not the median of the researched cells.
SUPPLY_DEMAND_TIER_NEUTRAL = 3.0
