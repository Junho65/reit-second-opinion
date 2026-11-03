# milleans PC only. Produces tests/fixtures/hanwha_loo/ (usage: python export_loo_fixture.py <output dir>), run with the milleans venv.
# -*- coding: utf-8 -*-
"""Fit the Hanwha leave-one-out model the way figures/loo_hanwha.py does, in milleans (read-only), and export
what the vendored copy needs to price the target without milleans: the fitted spec, the target row with its rail
access stored at the learned tau, the training frame, and the numbers milleans itself gets."""
import json
import os
import sys
import time

ROOT = r'C:\pywork\milleans'
OUT = sys.argv[1]
os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'django_project.settings')
import django  # noqa: E402

django.setup()
import pandas as pd  # noqa: E402

from investor_tools import rail_access_kr  # noqa: E402
from investor_tools.modeling import builders_model as bm  # noqa: E402

TARGET_ID = 624
df = pd.read_parquet('data/datasets/price_pooled_training_dataset.parquet')
df = df[bm.usable_mask(df) & bm.builders_eligible(df)].reset_index(drop=True)
korea = df[df['country'].astype('string').str.strip() == 'Republic of Korea'].reset_index(drop=True)
target = korea[korea['id'] == TARGET_ID].reset_index(drop=True)
rest = korea[korea['id'] != TARGET_ID].reset_index(drop=True)
print('train rows', len(rest), flush=True)

t0 = time.time()
spec = bm.fit(rest, bm.make_spec(rest))
comp = bm.predict_components(target, spec).iloc[0]
tau = spec.rail_access_tau['Republic of Korea']
print(f'fit {time.time() - t0:.0f}s tau {tau} estimate {comp["total"]:.4f}', flush=True)

# What a stored rail_access column holds after `manage.py fill_rail_access`: the access at the spec's tau and the
# month it was computed for.
stored = target.copy()
stored['rail_access'] = bm.rail_access_values(target, tau).to_numpy()
stored['rail_access_tau'] = tau
stored['rail_access_month'] = rail_access_kr.frame_months(target)[0]
stored.to_parquet(os.path.join(OUT, 'target_with_stored_rail_access.parquet'))
rest.to_parquet(os.path.join(OUT, 'loo_train.parquet'))
json.dump(spec.to_dict(), open(os.path.join(OUT, 'loo_spec.json'), 'w', encoding='utf-8'), ensure_ascii=False)
json.dump({
    'estimate_krw': float(comp['total']), 'land_krw': float(comp['land_value']),
    'building_krw': float(comp['building_value']), 'tau': float(tau),
    'stored_rail_access': float(stored['rail_access'].iloc[0]), 'seconds': time.time() - t0,
}, open(os.path.join(OUT, 'milleans_numbers.json'), 'w', encoding='utf-8'), indent=1)
print('done', flush=True)
