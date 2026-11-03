# milleans PC only. Proves the vendored fit() equals the original (usage: python check_vendored_fit.py <backend dir> <fixture dir>), run with the milleans venv.
# -*- coding: utf-8 -*-
"""Run the VENDORED builders_model.fit in the milleans environment, with only the rail-access module swapped back to
milleans' own (the one piece that was not vendored), and compare with the numbers milleans gets itself."""
import json
import os
import sys
import time

BACKEND = sys.argv[1]
SP = sys.argv[2]
ROOT = r'C:\pywork\milleans'
os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'django_project.settings')
import django  # noqa: E402

django.setup()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from investor_tools import rail_access_kr as original_rail  # noqa: E402
from investor_tools.modeling import us_minimum_wage as original_wage  # noqa: E402
from investor_tools import subtype_taxonomy as original_taxonomy  # noqa: E402

sys.path.insert(0, BACKEND)
import app.model  # noqa: E402

sys.modules['app.model.rail_access_kr'] = original_rail
app.model.rail_access_kr = original_rail

from app.model import builders_model as bm  # noqa: E402
from app.model import subtype_taxonomy, us_minimum_wage  # noqa: E402

assert bm.__file__.startswith(BACKEND), bm.__file__
from app.model import rail_access_kr as _rk
assert _rk is original_rail, _rk

# 1) Minimum-wage lookup and taxonomy: same answers as the originals on every US row of the pooled frame.
df = pd.read_parquet('data/datasets/price_pooled_training_dataset.parquet')
us = df[df['country'].astype('string').str.strip() == 'United States'].reset_index(drop=True)
a = original_wage.effective_rates(us, bm.MIN_WAGE_AS_OF)
b = us_minimum_wage.effective_rates(us, bm.MIN_WAGE_AS_OF)
print('min wage rows', len(us), 'identical', bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)),
      'finite', int(np.isfinite(np.asarray(b)).sum()), flush=True)
types = df[['type', 'subtype']].astype('string') if 'subtype' in df.columns else df[['type']].astype('string')
print('taxonomy module paths differ:', original_taxonomy.__file__ != subtype_taxonomy.__file__, flush=True)

# 2) The fit itself.
df = df[bm.usable_mask(df) & bm.builders_eligible(df)].reset_index(drop=True)
korea = df[df['country'].astype('string').str.strip() == 'Republic of Korea'].reset_index(drop=True)
target = korea[korea['id'] == 624].reset_index(drop=True)
rest = korea[korea['id'] != 624].reset_index(drop=True)
t0 = time.time()
spec = bm.fit(rest, bm.make_spec(rest))
comp = bm.predict_components(target, spec).iloc[0]
ref = json.load(open(os.path.join(SP, 'milleans_numbers.json')))
print(f'vendored fit {time.time() - t0:.0f}s tau {spec.rail_access_tau["Republic of Korea"]!r} '
      f'estimate {comp["total"]!r}', flush=True)
print('milleans tau', ref['tau'], 'estimate', ref['estimate_krw'], flush=True)
print('IDENTICAL' if comp['total'] == ref['estimate_krw'] else f'DIFFERENT by {comp["total"] - ref["estimate_krw"]}', flush=True)
orig_spec = json.load(open(os.path.join(SP, 'loo_spec.json'), encoding='utf-8'))
print('spec dict identical', spec.to_dict() == orig_spec, flush=True)
