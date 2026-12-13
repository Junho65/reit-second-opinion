"""단순 가치 모델(app/simple_model.py)을 학습하고 번들 JSON을 만든다.

    python tools/train_simple.py --dataset <학습 표본.parquet> --out artifacts/simple-kr.json \
        --exclude-ids 563 571 624 815 1123 1124 1375 1972 --as-of 815=2026-08-13

--exclude-ids는 편입가를 검증할 건물의 표본 행이다. 같은 건물의 행(거래, 감정평가)을 모두 넣어야 모델이 그 건물의 값을
미리 보지 않는다. 뺀 행은 학습에도 교차검증에도 쓰지 않고, 학습이 끝난 모델로 추정만 한다.
--as-of ID=YYYY-MM-DD는 뺀 행을 그 날짜 기준으로 추정한다(표본 행이 옛 거래뿐인 건물을 편입일 기준으로 볼 때).

번들에는 모수, 5겹 교차검증의 행별 오차(log(실제 / 추정)), FSD(|오차|의 68% 분위수)와 MdAPE, 뺀 행의 추정이 들어간다.
학습 표본 파일은 저장소에 넣지 않는다(수집한 거래와 감정평가 자료).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import simple_model as sm  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--country", default="Republic of Korea")
    parser.add_argument("--exclude-ids", type=int, nargs="*", default=[])
    parser.add_argument("--as-of", nargs="*", default=[], metavar="ID=YYYY-MM-DD")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--version", default=None)
    args = parser.parse_args()

    as_of = {}
    for item in args.as_of:
        source_id, _, day = item.partition("=")
        as_of[int(source_id)] = dt.date.fromisoformat(day).isoformat()
    if set(as_of) - set(args.exclude_ids):
        raise SystemExit("--as-of의 ID는 --exclude-ids에 있어야 한다")

    with open(args.dataset, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    data = pd.read_parquet(args.dataset)
    rows = data[data["country"].astype("string").str.strip() == args.country].copy()
    for source_id, day in as_of.items():
        rows.loc[rows["id"] == source_id, "contract_date"] = day
    rows = rows[sm.eligible(rows)].reset_index(drop=True)
    held = rows[rows["id"].isin(args.exclude_ids)].reset_index(drop=True)
    missing = sorted(set(args.exclude_ids) - set(held["id"]))
    if missing:
        raise SystemExit(f"쓸 수 있는 행에 없는 ID: {missing}")
    train = rows[~rows["id"].isin(args.exclude_ids)].reset_index(drop=True)
    print(f"{args.country}: 쓸 수 있는 행 {len(rows)}, 학습 {len(train)}, 뺀 행 {len(held)}")

    cv = sm.cross_validate(train, args.folds, seed=0)
    residuals = cv["residual"].to_numpy()
    metrics = sm.summary(residuals)
    spec = sm.fit(train)
    parts = sm.predict_components(held, spec)
    held_out = [{"id": int(r["id"]), "price": float(r["price"]), "contract_date": str(r["contract_date"]),
                 "total": float(p["total"]), "land_value": float(p["land_value"]),
                 "building_value": float(p["building_value"])}
                for (_, r), (_, p) in zip(held.iterrows(), parts.iterrows())]

    bundle = {
        "version": args.version or f"simple-kr-{dt.date.today().isoformat()}",
        "model": "simple_model",
        "country": args.country,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"file": os.path.basename(args.dataset), "sha256": digest, "rows": int(len(data))},
        "stack": {"numpy": np.__version__, "pandas": pd.__version__},
        "n_train": int(len(train)),
        "excluded_source_ids": sorted(args.exclude_ids),
        "as_of": {str(k): v for k, v in sorted(as_of.items())},
        "spec": spec.to_dict(),
        "calibration": {
            "folds": args.folds,
            "residuals": [float(r) for r in residuals],
            "residual_ids": [int(train["id"].iloc[i]) for i in cv["row"]],
            **metrics,
        },
        "held_out": held_out,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(bundle, handle, ensure_ascii=False, indent=1)
    print(f"번들 {args.out}: MdAPE {metrics['mdape_pct']:.2f}%, FSD {metrics['fsd']:.4f}")
    for item in held_out:
        print(f"  {item['id']}: 추정 {item['total'] / 1e8:,.0f}억 원(토지 {item['land_value'] / 1e8:,.0f}, "
              f"건물 {item['building_value'] / 1e8:,.0f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
