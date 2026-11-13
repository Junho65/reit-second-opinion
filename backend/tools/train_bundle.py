# milleans PC only: run with the milleans venv (it needs the rail network and population downloads).
#   python train_bundle.py --dataset <price_pooled_training_dataset.parquet> --out <bundle.json>
#                          [--country "Republic of Korea"] [--exclude-ids 624 563 ...] [--as-of 815=2026-08-13] [--folds 5]
# -*- coding: utf-8 -*-
"""Train one country's builder's model and write the bundle the API side prices from.

The bundle holds what the AWS side cannot compute: the fitted spec, the out-of-fold log errors that give each
estimate its range and each purchase price its place in that range, and the rail access of every row of the country
at the learned tau (pricing without the rail downloads reads it from here).

Rows in --exclude-ids are the target assets: left out of the fit and the calibration, then priced by the result. This
is figures/loo_hanwha.py with all target assets left out in one fit instead of one fit per asset. A building that has
several rows (two sales, two appraisals) must have every one of them in --exclude-ids, or the model has seen its price.

--as-of ID=YYYY-MM-DD prices a held-out row at another date than its own (a building whose only row is an older sale,
priced at the day the REIT bought it). The date moves the time factor, the building's age and the month the rail
access is taken at; it is written into the bundle so the pricing side uses the same one.

The model is the vendored copy in app/model, not milleans' own builders_model: that project's model and its dataset
change with its work (uncommitted too), and a bundle trained by a newer model carries terms the pricing side cannot
apply. Only the rail-access module, which needs the downloads and is not vendored, is milleans'. The dataset is a file
argument for the same reason: pass a committed version (see README), never the working tree's.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = r'C:\pywork\milleans'
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', required=True, help='price_pooled_training_dataset.parquet to train on')
parser.add_argument('--out', required=True)
parser.add_argument('--country', default='Republic of Korea')
parser.add_argument('--exclude-ids', type=int, nargs='*', default=[])
parser.add_argument('--as-of', nargs='*', default=[], metavar='ID=YYYY-MM-DD')
parser.add_argument('--folds', type=int, default=5)
parser.add_argument('--version', default=None)
args = parser.parse_args()
args.dataset = os.path.abspath(args.dataset)  # the cwd moves to ROOT below
args.out = os.path.abspath(args.out)

as_of = {}
for item in args.as_of:
    source_id, _, day = item.partition('=')
    try:
        as_of[int(source_id)] = dt.date.fromisoformat(day).isoformat()
    except ValueError:
        raise SystemExit(f'--as-of wants ID=YYYY-MM-DD, got {item!r}')
if set(as_of) - set(args.exclude_ids):
    raise SystemExit(f'--as-of ids must be held-out rows (in --exclude-ids): {sorted(set(as_of) - set(args.exclude_ids))}')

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

# The vendored model, with only milleans' rail-access module swapped in (the same way tools/check_vendored_fit.py does).
sys.path.insert(0, BACKEND)
import app.model  # noqa: E402

sys.modules['app.model.rail_access_kr'] = rail_access_kr
app.model.rail_access_kr = rail_access_kr
from app.model import builders_model as bm  # noqa: E402
assert bm.__file__.startswith(BACKEND), bm.__file__


def sha256(path, normalise_newlines=False):
    with open(path, 'rb') as handle:
        data = handle.read()
    return hashlib.sha256(data.replace(b'\r\n', b'\n') if normalise_newlines else data).hexdigest()


provenance = {
    'dataset': {'file': os.path.basename(args.dataset), 'sha256': sha256(args.dataset)},
    'model_sha256': sha256(os.path.join(BACKEND, 'app', 'model', 'builders_model.py'), normalise_newlines=True),
}
df = pd.read_parquet(args.dataset)
provenance['dataset']['rows'] = len(df)
df = df[bm.usable_mask(df) & bm.builders_eligible(df)].reset_index(drop=True)
country = df[df['country'].astype('string').str.strip() == args.country].reset_index(drop=True)
for source_id, day in as_of.items():
    # contract_date is read first by both the year and the rail month rules (transaction_year, frame_months).
    country.loc[country['id'] == source_id, 'contract_date'] = day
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
    **provenance,
    'stack': {'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__},
    'n_train': int(len(rest)),
    'excluded_source_ids': sorted(int(i) for i in args.exclude_ids),
    'as_of': {str(i): day for i, day in sorted(as_of.items())},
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
