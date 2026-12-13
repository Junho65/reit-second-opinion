# 근거: 단순 모델과 이전 작업 모델의 비교

- 다시 낸 날: 2026-12-13, 코드는 커밋 `55b0179`(main) + 이 문서와 함께 커밋하는 단순 모델 파일(`backend/app/simple_model.py`, `backend/tools/train_simple.py`, `backend/tests/test_simple_model.py`). DB는 쓰지 않는다(편입가만 개발 DB `asset.acquisition_price`에서 옮겨 적었다)
- 왜 이 비교를 했나: 이번 학기에 만든 변수 7개짜리 토지 + 건물 기준선에 비해 이전 작업의 구조 모델이 무엇을 더하는지, 그리고 서비스가 이전 작업 모델을 쓰는 결정이 어떤 자산들의 결과에 기대고 있는지 보이기 위해서다
- 단순 모델: 추정 가치 = 토지(대지면적 × 공시지가 × 계수) + 건물(연면적 × 용도별 단가 × 경과연수 감가), 변수 7개, 모수 4개와 용도별 단가(`app/simple_model.py` 머리말). 이번 학기에 만든 기준선이다
- 이전 작업 모델: 서비스가 쓰는 번들 `kr-2026-11-13`(`app/model/builders_model.py`, 근거는 valuation.md)
- 원본 번들과 학습 표본 파일은 저장소에 없다(SUBMISSION.md 5절)
- `is_cbd`: 학습 표본의 이 값은 종로와 중구만이 아니라 강남, 서초, 영등포, 분당과 판교도 1로 둔 주요 업무지구 표시다(한국 행 중 이 값이 1인 행의 주소에 중구, 종로구와 함께 강남구, 서초구, 영등포구, 성남시 분당구가 있다). 이 문서에서는 "주요 업무지구 표시(is_cbd=1)"와 "업무지구 표시 밖(is_cbd=0)"으로 쓴다

## 두 모델이 같은 행과 같은 폴드를 쓰는지

- 행: 이전 작업 모델은 `usable_mask & builders_eligible`(tools/train_bundle.py), 단순 모델은 `simple_model.eligible`로 거른다. 기준이 달라도 이 학습 표본에서 한국 행은 둘 다 435건이고 id 집합이 같다. 435건은 편입 자산 5곳의 8행(563 571 624 815 1123 1124 1375 1972)을 빼기 전의 수이고, 두 모델 모두 이 8행을 빼고 427건으로 학습한다(`train_simple.py`가 찍는 "쓸 수 있는 행 435, 학습 427, 뺀 행 8")
- 폴드: 이전 작업 모델은 `KFold(5, shuffle=True, random_state=0)`, 단순 모델은 같은 분할을 numpy로 다시 쓴 `kfold_indices(427, 5, seed=0)`(폴드 크기 86 86 85 85 85, 폴드 안은 행 순서). 두 도구 모두 행을 데이터 파일 순서대로 두고 나누므로 행별 폴드가 같다. train_bundle.py는 호가(listing)와 합성(synthetic) 행을 채점에서 빼고 나머지(`real_idx`)만 나누는데, 이 427건에는 그런 행이 0건이라 427건 전체를 나눈 것과 같다
- 이전 작업 번들은 오차만 담고 행 id는 담지 않는다. 같은 분할 순서로 id를 붙인 뒤, 번들 모델의 전체 적합 잔차와 교차검증 잔차의 상관을 봐서 정렬을 확인했다(같은 행끼리 0.84, 섞으면 -0.01). 이전 작업 모델은 철도 접근성 자료가 있는 PC에서만 다시 학습할 수 있어서 이 방법으로 맞췄다

## 명령

단순 모델 학습(번들 `simple-kr-2026-12-13`, 2026-12-10 번들과 오차, 모수, 편입 자산 추정이 모두 같다):

```text
$ cd backend && PYTHONIOENCODING=utf-8 PYTHONPATH=. .venv/Scripts/python tools/train_simple.py --dataset artifacts/price_pooled_training_dataset-f40c95ec.parquet \
    --out artifacts/simple-kr-2026-12-13.json --exclude-ids 563 571 624 815 1123 1124 1375 1972 --as-of 815=2026-08-13 --version simple-kr-2026-12-13
Republic of Korea: 쓸 수 있는 행 435, 학습 427, 뺀 행 8
번들 artifacts/simple-kr-2026-12-13.json: MdAPE 19.62%, FSD 0.3259
  563: 추정 1,877억 원(토지 771, 건물 1,105)
  571: 추정 3,398억 원(토지 1,040, 건물 2,358)
  624: 추정 11,464억 원(토지 9,860, 건물 1,604)
  815: 추정 1,807억 원(토지 546, 건물 1,261)
  1123: 추정 3,398억 원(토지 1,040, 건물 2,358)
  1124: 추정 3,398억 원(토지 1,040, 건물 2,358)
  1375: 추정 3,215억 원(토지 1,850, 건물 1,365)
  1972: 추정 2,954억 원(토지 577, 건물 2,377)
```

비교(두 번들과 학습 표본 파일만 읽는다. `cd backend && PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore PYTHONPATH=. .venv/Scripts/python - <<'EOF'`로 아래를 넣는다. 약 10초):

```python
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import binom

from app import simple_model as sm
from app.model import builders_model as bm
from app.model.bundle import estimate, load_bundle

DATASET = "artifacts/price_pooled_training_dataset-f40c95ec.parquet"
EXCLUDED = [563, 571, 624, 815, 1123, 1124, 1375, 1972]
AS_OF = {815: "2026-08-13"}
# 편입 자산 5곳: 이은 표본 행(app/asset_links.py)과 편입가(개발 DB asset.acquisition_price, 억 원)
TARGETS = [(624, "장교동 한화빌딩", 8080), (571, "SK플래닛판교사옥", 3607), (563, "삼성생명 잠실빌딩", 2079),
           (1375, "이마트타워", 3500), (815, "에이원타워 당산", 1630)]
SEEDS = range(5)
DRAWS = 2000

# 이전 작업 모델의 행과 분할: tools/train_bundle.py와 같은 거르기, 같은 순서, KFold(5, shuffle, 0)의 검증 폴드 순서
data = pd.read_parquet(DATASET)
rows = data[bm.usable_mask(data) & bm.builders_eligible(data)].reset_index(drop=True)
rows = rows[rows["country"].astype("string").str.strip() == "Republic of Korea"].reset_index(drop=True)
for source_id, day in AS_OF.items():
    rows.loc[rows["id"] == source_id, "contract_date"] = day
held = rows[rows["id"].isin(EXCLUDED)].set_index("id")
train = rows[~rows["id"].isin(EXCLUDED)].reset_index(drop=True)
order = np.concatenate(sm.kfold_indices(len(train), 5, seed=0))
main_ids = train["id"].to_numpy()[order]

main = load_bundle("artifacts/kr-2026-11-13.json")
simple = json.load(open("artifacts/simple-kr-2026-12-13.json", encoding="utf-8"))
assert main.n_train == simple["n_train"] == len(train) == 427
assert simple["calibration"]["residual_ids"] == main_ids.tolist()  # 같은 행, 같은 폴드, 같은 순서

# 정렬 확인: 전체 적합 잔차와 교차검증 잔차는 같은 행끼리면 상관이 높고, 섞으면 0 근처다
fit_resid = pd.Series(np.log(train["price"].astype(float).to_numpy() / estimate(main, train)["total"].to_numpy()),
                      index=train["id"]).loc[main_ids].to_numpy()
shuffled = np.random.default_rng(0).permutation(len(main_ids))
print(f"정렬 확인: 상관 {np.corrcoef(fit_resid, main.residuals)[0, 1]:.2f}(섞으면 {np.corrcoef(fit_resid, main.residuals[shuffled])[0, 1]:.2f})")

frame = train.set_index("id").loc[main_ids, ["type", "is_cbd", "name"]].copy()
# 건물 단위: 같은 건물의 거래와 감정 행을 한 묶음으로(이름의 공백을 지워 맞춘다. 이름이 없는 행은 행 하나가 한 묶음)
name = frame["name"].astype("string").str.replace(r"\s+", "", regex=True)
frame["building"] = name.where(name.notna() & (name != ""), "id" + pd.Series(main_ids, index=frame.index).astype(str))
frame["main"] = main.residuals
frame["simple"] = simple["calibration"]["residuals"]
FSD = {"main": main.fsd, "simple": float(simple["calibration"]["fsd"])}


def mdape(r, over="estimate"):
    r = np.asarray(r)
    return float(np.median(np.abs(np.exp(r if over == "estimate" else -r) - 1)) * 100)


def fsd(r):
    return float(np.quantile(np.abs(r), 0.68))


def inside(r, width):
    return int(np.sum(np.abs(r) <= width))


office = frame["type"] == "Office"
cbd = frame["is_cbd"].fillna(0) == 1
retail = frame["type"] == "Retail"
groups = [("전체", frame.index == frame.index), ("리테일 제외", ~retail), ("오피스 전체", office),
          ("  is_cbd=1 오피스", office & cbd), ("  is_cbd=0 오피스", office & ~cbd), ("리테일", retail)]
groups += [(f"기타: {t}", frame["type"] == t) for t in ["Industrial", "Lodging", "Residential", "Mixed"]]


def paired_boot(g, seed, by_building):
    """이전 - 단순 MdAPE 차이를 짝지어 다시 뽑은 값 DRAWS개. 같은 행(또는 같은 건물의 행 묶음)을 두 모델에 함께 뽑는다.
    난수는 줄마다 (시드, 줄 번호)로 새로 만들어 앞 줄이 쓴 난수와 무관하다."""
    units = [np.flatnonzero(g["building"].to_numpy() == b) for b in g["building"].unique()] if by_building \
        else [np.array([i]) for i in range(len(g))]
    rng = np.random.default_rng(seed)
    m, s = g["main"].to_numpy(), g["simple"].to_numpy()
    boot = []
    for _ in range(DRAWS):
        pick = np.concatenate([units[i] for i in rng.integers(0, len(units), len(units))])
        boot.append(mdape(m[pick]) - mdape(s[pick]))
    return np.asarray(boot)


print(f"\n교차검증 427건, 같은 행과 같은 5겹. MdAPE는 분모가 추정(번들 값), 괄호는 분모가 실제. "
      f"±1FSD는 각 모델 전체 FSD 범위에 든 행 수. 구간은 시드 0의 짝지은 부트스트랩 {DRAWS:,}번")
print(f"{'구분':18}{'n':>4}{'건물':>5} | {'이전 MdAPE':>16} {'FSD':>6} {'±1FSD':>7} | {'단순 MdAPE':>16} {'FSD':>6} {'±1FSD':>7} | "
      "차이(이전-단순)  95% 구간: 행 단위 / 건물 단위")
boots = {}
for k, (label, mask) in enumerate(groups):
    g = frame[np.asarray(mask)]
    m, s = g["main"].to_numpy(), g["simple"].to_numpy()
    boots[label] = [paired_boot(g, (seed, k), by_building=True) for seed in SEEDS]
    row_low, row_high = np.percentile(paired_boot(g, (0, k), by_building=False), [2.5, 97.5])
    bld_low, bld_high = np.percentile(boots[label][0], [2.5, 97.5])
    print(f"{label:18}{len(g):>4}{g['building'].nunique():>5} | {mdape(m):6.1f}% ({mdape(m, 'actual'):5.1f}%) {fsd(m):6.3f} "
          f"{inside(m, FSD['main']):>3}/{len(g):<3} | {mdape(s):6.1f}% ({mdape(s, 'actual'):5.1f}%) {fsd(s):6.3f} "
          f"{inside(s, FSD['simple']):>3}/{len(g):<3} | {mdape(m) - mdape(s):+5.1f}%p  "
          f"[{row_low:+5.1f}, {row_high:+5.1f}] / [{bld_low:+5.1f}, {bld_high:+5.1f}]")

print(f"\n시드 0~4에서 건물 단위 95% 구간의 끝이 움직이는 폭, 그리고 차이가 0 이상인 부트스트랩 비율(단측)")
for label, _ in groups:
    ends = np.array([np.percentile(b, [2.5, 97.5]) for b in boots[label]])
    share = [float(np.mean(b >= 0)) for b in boots[label]]
    print(f"{label:18} 아래 끝 {ends[:, 0].min():+5.1f}~{ends[:, 0].max():+5.1f}  위 끝 {ends[:, 1].min():+5.1f}~{ends[:, 1].max():+5.1f}"
          f"  0 이상 {min(share):.3f}~{max(share):.3f}")

print("\nis_cbd=1 오피스: 건물 묶는 기준을 바꿔도 같은지(건물 단위 95% 구간의 위 끝, 시드 0~4)")
k_cbd = [label for label, _ in groups].index("  is_cbd=1 오피스")
extra = train.set_index("id").loc[main_ids, ["address", "latitude", "longitude"]]
by = {
    "이름": frame["building"],
    "좌표(소수 넷째 자리)": extra["latitude"].round(4).astype(str) + "," + extra["longitude"].round(4).astype(str),
    "주소(공백 제거)": extra["address"].astype("string").str.replace(r"\s+", "", regex=True).fillna("")
    .where(lambda s: s != "", "id" + pd.Series(main_ids, index=frame.index).astype(str)),
}
for title, key in by.items():
    g = frame.assign(building=key)[np.asarray(office & cbd)]
    highs = [np.percentile(paired_boot(g, (seed, k_cbd), by_building=True), 97.5) for seed in SEEDS]
    print(f"  {title:14} 묶음 {g['building'].nunique():>3}개  위 끝 " + " ".join(f"{h:+.1f}" for h in highs))

print("\n±1 FSD 안 비율이 68%보다 낮은지(이항 분포, 한쪽 확률 P(X ≤ 관측 | 0.68))")
for label, mask in [("오피스 전체", office), ("is_cbd=1 오피스", office & cbd), ("is_cbd=0 오피스", office & ~cbd)]:
    g = frame[np.asarray(mask)]
    parts = []
    for key, title in [("main", "이전"), ("simple", "단순")]:
        k = inside(g[key], FSD[key])
        parts.append(f"{title} {k}/{len(g)} = {k / len(g) * 100:4.1f}%, P = {binom.cdf(k, len(g), 0.68):.3f}")
    print(f"  {label:16} " + "   ".join(parts))

g = frame[np.asarray(office & ~cbd)]
for key, title in [("main", "이전 작업 모델"), ("simple", "단순 모델")]:
    r = g[key].to_numpy()
    print(f"is_cbd=0 오피스, {title}: 로그 오차(실제/추정) 중앙값 {np.median(r):+.3f}(추정이 실제의 {math.exp(-np.median(r)):.2f}배), "
          f"추정이 실제보다 높은 행 {np.sum(r < 0)}/{len(r)}")

main_est = estimate(main, held.reset_index())["total"].set_axis(held.index)
simple_est = {item["id"]: item["total"] for item in simple["held_out"]}
print("\n편입 자산 5곳(학습에서 뺌, 억 원). 범위 = 추정 × exp(±FSD)")
for title, est, width in [("이전 작업 모델", main_est, FSD["main"]), ("단순 모델", simple_est, FSD["simple"])]:
    print(f"{title} (FSD {width:.4f})")
    hits, gaps = 0, []
    for source_id, asset, price in TARGETS:
        e = est[source_id] / 1e8
        low, high = e * math.exp(-width), e * math.exp(width)
        ok = low <= price <= high
        hits += ok
        gaps.append(abs(price / e - 1) * 100)
        print(f"  {asset:14} is_cbd={int(held.loc[source_id, 'is_cbd'] or 0)}  추정 {e:7,.0f}  범위 {low:6,.0f}~{high:6,.0f}  "
              f"편입가 {price:6,}  편입가/추정 {price / e:4.2f}  {'범위 안' if ok else '범위 밖'}")
    print(f"  범위 안 {hits}/5곳, 편입가와 추정의 차이 중앙값 {np.median(gaps):.1f}%(분모는 추정)")
```

## 출력

```text
정렬 확인: 상관 0.84(섞으면 -0.01)

교차검증 427건, 같은 행과 같은 5겹. MdAPE는 분모가 추정(번들 값), 괄호는 분모가 실제. ±1FSD는 각 모델 전체 FSD 범위에 든 행 수. 구간은 시드 0의 짝지은 부트스트랩 2,000번
구분                   n   건물 |         이전 MdAPE    FSD   ±1FSD |         단순 MdAPE    FSD   ±1FSD | 차이(이전-단순)  95% 구간: 행 단위 / 건물 단위
전체                 427  354 |   22.5% ( 22.8%)  0.349 290/427 |   19.6% ( 21.3%)  0.326 290/427 |  +2.9%p  [ -1.4,  +5.2] / [ -1.8,  +5.4]
리테일 제외             249  203 |   20.9% ( 21.6%)  0.344 171/249 |   24.4% ( 25.3%)  0.384 153/249 |  -3.5%p  [ -8.0,  +0.9] / [ -8.5,  +1.6]
오피스 전체              83   62 |   23.8% ( 23.6%)  0.402  52/83  |   36.5% ( 35.1%)  0.595  39/83  | -12.7%p  [-25.0,  +2.0] / [-26.3,  +3.0]
  is_cbd=1 오피스      55   38 |   14.8% ( 17.1%)  0.282  42/55  |   34.1% ( 29.8%)  0.460  29/55  | -19.3%p  [-27.1,  -2.8] / [-26.7,  -0.3]
  is_cbd=0 오피스      28   24 |   45.7% ( 41.1%)  0.585  10/28  |   45.2% ( 77.2%)  0.677  10/28  |  +0.5%p  [-17.8, +40.7] / [-20.8, +42.9]
리테일                178  151 |   23.6% ( 24.6%)  0.357 119/178 |   15.6% ( 17.3%)  0.240 137/178 |  +8.0%p  [ +3.0, +12.6] / [ +2.6, +13.5]
기타: Industrial      91   73 |   17.1% ( 18.2%)  0.281  70/91  |   19.8% ( 23.3%)  0.328  61/91  |  -2.8%p  [ -9.1,  +2.7] / [-10.1,  +3.5]
기타: Lodging         41   38 |   28.2% ( 29.5%)  0.569  24/41  |   24.5% ( 26.5%)  0.367  25/41  |  +3.7%p  [ -4.8, +22.1] / [ -5.6, +23.0]
기타: Residential     26   22 |   10.3% ( 10.4%)  0.210  21/26  |   17.0% ( 14.7%)  0.241  24/26  |  -6.7%p  [-15.1,  +4.7] / [-15.0,  +4.5]
기타: Mixed            8    8 |   31.4% ( 28.1%)  0.412   4/8   |   40.5% ( 29.5%)  0.476   4/8   |  -9.1%p  [-40.9, +37.3] / [-40.9, +37.3]

시드 0~4에서 건물 단위 95% 구간의 끝이 움직이는 폭, 그리고 차이가 0 이상인 부트스트랩 비율(단측)
전체                 아래 끝  -1.9~ -1.6  위 끝  +5.3~ +5.7  0 이상 0.861~0.877
리테일 제외             아래 끝  -8.8~ -8.5  위 끝  +1.2~ +1.7  0 이상 0.067~0.086
오피스 전체             아래 끝 -26.4~-26.1  위 끝  +3.0~ +3.6  0 이상 0.053~0.061
  is_cbd=1 오피스     아래 끝 -27.6~-26.7  위 끝  -0.5~ +0.3  0 이상 0.022~0.027
  is_cbd=0 오피스     아래 끝 -21.3~-18.5  위 끝 +42.9~+42.9  0 이상 0.503~0.536
리테일                아래 끝  +1.4~ +2.6  위 끝 +13.0~+13.7  0 이상 0.993~0.997
기타: Industrial     아래 끝 -10.5~-10.1  위 끝  +3.3~ +3.5  0 이상 0.168~0.180
기타: Lodging        아래 끝  -6.0~ -5.2  위 끝 +22.1~+23.0  0 이상 0.849~0.863
기타: Residential    아래 끝 -15.1~-15.0  위 끝  +4.5~ +5.2  0 이상 0.220~0.256
기타: Mixed          아래 끝 -43.9~-40.9  위 끝 +37.3~+42.8  0 이상 0.322~0.362

is_cbd=1 오피스: 건물 묶는 기준을 바꿔도 같은지(건물 단위 95% 구간의 위 끝, 시드 0~4)
  이름             묶음  38개  위 끝 -0.3 +0.3 -0.5 +0.1 -0.5
  좌표(소수 넷째 자리)   묶음  36개  위 끝 -0.7 -0.6 -0.5 +0.7 +0.6
  주소(공백 제거)      묶음  37개  위 끝 -0.5 -0.7 -0.5 -0.3 +0.1

±1 FSD 안 비율이 68%보다 낮은지(이항 분포, 한쪽 확률 P(X ≤ 관측 | 0.68))
  오피스 전체           이전 52/83 = 62.7%, P = 0.176   단순 39/83 = 47.0%, P = 0.000
  is_cbd=1 오피스     이전 42/55 = 76.4%, P = 0.933   단순 29/55 = 52.7%, P = 0.013
  is_cbd=0 오피스     이전 10/28 = 35.7%, P = 0.000   단순 10/28 = 35.7%, P = 0.000
is_cbd=0 오피스, 이전 작업 모델: 로그 오차(실제/추정) 중앙값 +0.115(추정이 실제의 0.89배), 추정이 실제보다 높은 행 13/28
is_cbd=0 오피스, 단순 모델: 로그 오차(실제/추정) 중앙값 -0.572(추정이 실제의 1.77배), 추정이 실제보다 높은 행 16/28

편입 자산 5곳(학습에서 뺌, 억 원). 범위 = 추정 × exp(±FSD)
이전 작업 모델 (FSD 0.3493)
  장교동 한화빌딩       is_cbd=1  추정   7,037  범위  4,962~ 9,979  편입가  8,080  편입가/추정 1.15  범위 안
  SK플래닛판교사옥      is_cbd=1  추정   4,147  범위  2,924~ 5,881  편입가  3,607  편입가/추정 0.87  범위 안
  삼성생명 잠실빌딩      is_cbd=0  추정   1,008  범위    711~ 1,429  편입가  2,079  편입가/추정 2.06  범위 밖
  이마트타워          is_cbd=1  추정   3,502  범위  2,469~ 4,966  편입가  3,500  편입가/추정 1.00  범위 안
  에이원타워 당산       is_cbd=0  추정     996  범위    703~ 1,413  편입가  1,630  편입가/추정 1.64  범위 밖
  범위 안 3/5곳, 편입가와 추정의 차이 중앙값 14.8%(분모는 추정)
단순 모델 (FSD 0.3259)
  장교동 한화빌딩       is_cbd=1  추정  11,464  범위  8,275~15,880  편입가  8,080  편입가/추정 0.70  범위 밖
  SK플래닛판교사옥      is_cbd=1  추정   3,398  범위  2,453~ 4,708  편입가  3,607  편입가/추정 1.06  범위 안
  삼성생명 잠실빌딩      is_cbd=0  추정   1,877  범위  1,355~ 2,599  편입가  2,079  편입가/추정 1.11  범위 안
  이마트타워          is_cbd=1  추정   3,215  범위  2,321~ 4,454  편입가  3,500  편입가/추정 1.09  범위 안
  에이원타워 당산       is_cbd=0  추정   1,807  범위  1,305~ 2,503  편입가  1,630  편입가/추정 0.90  범위 안
  범위 안 4/5곳, 편입가와 추정의 차이 중앙값 9.8%(분모는 추정)
```

이전 작업 모델의 수치(MdAPE 22.47%, FSD 0.3493, 5곳 추정과 범위)는 valuation.md와 같다.

## 읽는 법

- 구간은 짝지은 부트스트랩(같은 행을 두 모델에 함께 다시 뽑기, 2,000번)이다. 같은 건물의 거래와 감정 행이 함께 움직이므로 건물 이름으로 묶어 건물 단위로도 뽑았다(427행이 354개 묶음). 난수는 줄마다 (시드, 줄 번호)로 새로 만들어 앞 줄이 쓴 난수와 무관하다. 표의 구간은 시드 0이고, 시드 0~4에서 건물 단위 구간의 끝이 움직이는 폭을 따로 찍었다. 교차검증 오차를 다시 뽑은 것이라 폴드 학습의 변동은 담지 않는다
- 전체 427건에서는 단순 모델의 MdAPE가 2.9%p 낮고(19.6% 대 22.5%) FSD도 좁다(0.326 대 0.349). 차이의 구간(건물 단위 -1.8~+5.4%p, 시드 0~4에서 위 끝 +5.3~+5.7)이 0을 포함하므로 전체로는 어느 쪽이 낫다고 말할 수 없다. ±1 FSD 안은 둘 다 290/427(67.9%)인데, FSD를 그 비율로 정했으므로 방법상 나오는 값이다. 전체에서 비교할 것은 같은 비율을 담는 범위의 폭이다
- 단순 모델이 앞서는 곳은 리테일이다(178건 151개 건물, 15.6% 대 23.6%, 건물 단위 구간 +2.6~+13.5%p). 시드 0~4에서 아래 끝이 +1.4~+2.6%p로 모두 0 위에 있다. 전체 MdAPE가 낮은 것은 이 표본의 42%인 리테일 덕분이다. 리테일을 빼면(249건) 이전 작업 모델의 MdAPE가 더 낮지만(20.9% 대 24.4%) 구간(-8.5~+1.6%p, 시드 0~4에서 위 끝 +1.2~+1.7)이 0을 포함한다
- 이전 작업 모델이 앞서는 곳은 주요 업무지구 표시(is_cbd=1) 오피스다(55건 38개 건물, 14.8% 대 34.1%). 다만 경계선(구간이 0 근처에 걸침)이다. 시드 0의 구간 위 끝은 행 단위 -2.8%p, 건물 단위 -0.3%p이고, 건물 단위 위 끝은 시드 0~4에서 -0.5~+0.3%p, 건물을 이름 대신 좌표나 주소로 묶으면 -0.7~+0.7%p 사이를 오간다. 차이가 0 이상인 부트스트랩 비율은 0.022~0.027(한쪽), 양쪽으로 약 0.05다. 또 표의 여러 부분집합 가운데 결과를 본 뒤 짚은 하나라서 여러 번 비교한 데서 오는 우연을 배제하지 못한다. 오피스 전체(83건)로는 12.7%p 낮지만 구간(건물 단위 -26.3~+3.0%p)이 0을 포함해서 오피스 전체로는 어느 쪽이 낫다고 말할 수 없다
- 업무지구 표시 밖(is_cbd=0) 오피스 28건은 두 모델 다 맞추지 못한다. 분모가 추정인 MdAPE는 둘 다 45% 안팎이다(차이 +0.5%p). 분모가 실제 가격이면 단순 모델이 77.2%(이전 작업 모델 41.1%)인데, 단순 모델의 로그 오차(실제/추정) 중앙값이 -0.572, 곧 추정이 실제의 약 1.77배라는 중앙값 기준의 쏠림이다. 행 단위로 보면 단순 모델이 높게 추정한 행은 16/28(57%)로 절반을 조금 넘을 뿐이다. 전체 FSD로 그린 범위에 드는 비율은 둘 다 10/28(35.7%)이다
- ±1 FSD 범위가 "약 68%"보다 좁게 작동하는 곳: 단순 모델의 오피스 전체(39/83, 47.0%, 0.68이라면 이만큼 낮게 나올 확률 P < 0.001)와 is_cbd=1 오피스(29/55, 52.7%, P = 0.013), 두 모델의 is_cbd=0 오피스(둘 다 10/28, P < 0.001)다. 이전 작업 모델의 오피스 전체는 52/83(62.7%, P = 0.18)로 68%보다 낮다고 말할 수 없고, is_cbd=1 오피스는 42/55(76.4%)로 오히려 높다
- 편입 자산 5곳은 모두 오피스이고, 3곳(장교동 한화빌딩, SK플래닛판교사옥, 이마트타워)이 is_cbd=1, 2곳(삼성생명 잠실빌딩, 에이원타워 당산)이 is_cbd=0이다. 합계로는 단순 모델이 4곳, 이전 작업 모델이 3곳을 범위 안에 넣었고 편입가와 추정의 차이 중앙값도 단순 모델이 작다(9.8% 대 14.8%). 나눠 보면 is_cbd=1 3곳에서는 이전 작업 모델 3/3, 단순 모델 2/3(장교동을 높게 추정해 범위 밖)으로 교차검증과 방향이 같다. 갈리는 곳은 is_cbd=0 2곳뿐이다(이전 작업 모델 0/2, 둘 다 낮게 추정. 단순 모델 2/2). 교차검증에서 is_cbd=0 오피스는 두 모델의 차이가 없던 곳(+0.5%p)이고, 단순 모델이 이 묶음을 중앙값 기준으로 높게 추정하는 쏠림과 이전 작업 모델이 이 두 곳을 낮게 추정한 것이 겹친 결과일 수 있다. 5곳은 판정할 수 없는 크기라 이 결과로 어느 모델이 오피스에 낫다고 말할 수 없다
- 정리: 두 모델의 차이는 용도에 따라 갈린다. 단순 모델은 리테일에서 분명히 낫다(시드를 바꿔도 구간이 0 위). 이전 작업 모델은 is_cbd=1 오피스에서 낫게 나오지만 경계선이다. 리테일을 뺀 나머지, 오피스 전체, is_cbd=0 오피스에서는 차이를 말할 수 없다. 이 비교로는 오피스에 이전 작업 모델을 쓰는 결정을 바꿀 근거는 없다. 다만 그 결정을 받치는 근거도 경계선인 부분집합 하나(is_cbd=1 오피스 55건, 38개 건물)뿐이고, 그 우위를 오피스 전체로 넓힐 근거는 없다
- 주의: 이전 작업 모델의 항목들은 같은 학습 표본을 보면서 정한 것이라, 교차검증 우위에는 설계를 고른 데서 오는 낙관이 일부 들어 있다(단순 모델의 변수 선택도 정도는 덜하지만 같다). 용도별로 모델을 고르는 방식도 이 427건에서 본 결과이므로, 쓰려면 새 표본에서 다시 확인해야 한다
