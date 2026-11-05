# milleans PC only: run with the milleans venv (it needs the rail network and population downloads).
#   python train_bundle.py --out <bundle.json> [--country "Republic of Korea"] [--exclude-ids 624] [--folds 5]
# -*- coding: utf-8 -*-
"""Train one country's builder's model and write the bundle the API side prices from.

The bundle holds what the AWS side cannot compute: the fitted spec, the out-of-fold log errors that give each
estimate its range and each purchase price its place in that range, and the rail access of every row of the country
at the learned tau (pricing without the rail downloads reads it from here).

Rows in --exclude-ids are the target assets: left out of the fit and the calibration, then priced by the result. This
is figures/loo_hanwha.py with all target assets left out in one fit instead of one fit per asset.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

ROOT = r'C:\pywork\milleans'

parser = argparse.ArgumentParser()
parser.add_argument('--out', required=True)
parser.add_argument('--country', default='Republic of Korea')
parser.add_argument('--exclude-ids', type=int, nargs='*', default=[])
parser.add_argument('--folds', type=int, default=5)
parser.add_argument('--version', default=None)
args = parser.parse_args()

os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'django_project.settings')
import django  # noqa: E402

django.setup()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from investor_tools import rail_access_kr  # noqa: E402
from investor_tools.modeling import builders_model as bm  # noqa: E402

df = pd.read_parquet('data/datasets/price_pooled_training_dataset.parquet')
df = df[bm.usable_mask(df) & bm.builders_eligible(df)].reset_index(drop=True)
country = df[df['country'].astype('string').str.strip() == args.country].reset_index(drop=True)
held_out = country[country['id'].isin(args.exclude_ids)].reset_index(drop=True)
missing = sorted(set(args.exclude_ids) - set(held_out['id']))
if missing:
    raise SystemExit(f'excluded ids not in the usable {args.country} rows: {missing}')
rest = country[~country['id'].isin(args.exclude_ids)].reset_index(drop=True)

listing = pd.to_numeric(rest.get('listing'), errors='coerce').eq(1).values
synthetic = pd.to_numeric(rest.get('synthetic'), errors='coerce').fillna(0).gt(0).values
unscored = listing | synthetic  # trains every fold, never scored
real_idx = np.flatnonzero(~unscored)
print(f'{args.country}: {len(country)} usable rows, {len(rest)} train, {len(held_out)} held out, '
      f'{len(real_idx)} scored', flush=True)

t0 = time.time()
spec = bm.fit(rest, bm.make_spec(rest))
tau = spec.rail_access_tau.get(args.country)
print(f'full fit {time.time() - t0:.0f}s tau {tau}', flush=True)

actual = pd.to_numeric(rest['price'], errors='coerce').astype(float).values
resid = []
for fold, (tr, te) in enumerate(KFold(args.folds, shuffle=True, random_state=0).split(real_idx)):
    train = pd.concat([rest.iloc[real_idx[tr]], rest[unscored]], ignore_index=True)
    sp = bm.fit(train, bm.make_spec(train))
    pred = bm.predict(rest.iloc[real_idx[te]].reset_index(drop=True), sp)
    resid.extend(np.log(actual[real_idx[te]] / pred).tolist())
    print(f'fold {fold} done {time.time() - t0:.0f}s', flush=True)
resid = np.asarray(resid)

# What `manage.py fill_rail_access` stores: access at the learned tau, with the month it was computed for.
rail = {}
if tau is not None:
    values = bm.rail_access_values(country, tau)
    months = rail_access_kr.frame_months(country)
    for source_id, value, month in zip(country['id'], values, months):
        if np.isfinite(value) and month is not None:
            rail[str(int(source_id))] = {'value': float(value), 'month': month}

head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=ROOT).stdout.strip()
today = dt.date.today().isoformat()
bundle = {
    'version': args.version or f'{"kr" if args.country == "Republic of Korea" else "us"}-{today}',
    'country': args.country,
    'trained_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
    'milleans_head': head,
    'stack': {'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__},
    'n_train': int(len(rest)),
    'excluded_source_ids': sorted(int(i) for i in args.exclude_ids),
    'spec': spec.to_dict(),
    'calibration': {
        'folds': args.folds,
        'residuals': [float(r) for r in resid],
        'fsd': float(np.quantile(np.abs(resid), 0.68)),
        'mdape_pct': float(np.median(np.abs(np.exp(resid) - 1)) * 100),
    },
    'rail_access': rail,
}
with open(args.out, 'w', encoding='utf-8') as handle:
    json.dump(bundle, handle, ensure_ascii=False)
print(f'bundle written {args.out}: fsd {bundle["calibration"]["fsd"]:.4f} '
      f'mdape {bundle["calibration"]["mdape_pct"]:.2f}% rail rows {len(rail)} total {time.time() - t0:.0f}s', flush=True)
