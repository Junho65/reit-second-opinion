// `npm test`(node --test)로 돈다. 화면 맨 위 문장과 표 정렬은 데이터에서 계산한 글이라 눈으로만 확인하면 틀린 문장이 나가도 모른다.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { MINUS, moneyRange, rangeOf, signedPct, signedRange } from './format.js'
import {
  BRIEF_NOTICE,
  attributedOf,
  benchmarkName,
  datelineItems,
  dividendChange,
  loanTotal,
  priceRatio,
  readableCodes,
  refinancingFinding,
  rosterRows,
  sideOf,
  sortLedger,
  valuationFinding,
} from './findings.js'
import { sharePct } from './share.js'

const asset = (over) => ({
  asset_id: 1,
  asset_name: '가 빌딩',
  reit: '가리츠',
  currency: 'KRW',
  estimated_value: 100e8,
  range_low: 70e8,
  range_high: 140e8,
  acquisition_price: 100e8,
  within_range: true,
  needs_review: false,
  model_version: 'kr-test',
  ...over,
})

test('signedPct: 부호와 소수 자릿수, 0은 부호 없이', () => {
  assert.equal(signedPct(0.15), '+15%')
  assert.equal(signedPct(-0.043, 1), `${MINUS}4.3%`)
  assert.equal(signedPct(0.0004), '0%')
  assert.equal(signedPct(-0.0004, 1), '0.0%')
})

test('범위 표기: 같은 값은 하나로, 단위는 끝에 한 번', () => {
  assert.equal(rangeOf(133, 133), '133')
  assert.equal(rangeOf(133, 134), '133~134')
  assert.equal(signedRange(-44, -42), `${MINUS}44~${MINUS}42`)
  assert.equal(signedRange(31, 33), '+31~+33')
  assert.equal(moneyRange(4962e8, 9979e8, 'KRW'), '4,962~9,979억 원')
  assert.equal(moneyRange(711e6, 1429e6, 'USD'), 'USD 711~1,429M')
})

test('priceRatio: 편입가나 추정이 없거나 0 이하면 null', () => {
  assert.equal(priceRatio(asset({ acquisition_price: 206e8 })), 2.06)
  assert.equal(priceRatio(asset({ acquisition_price: null })), null)
  assert.equal(priceRatio(asset({ estimated_value: 0 })), null)
  assert.equal(priceRatio(asset({ estimated_value: null })), null)
})

test('valuationFinding: 자산이 없으면 null, 비교할 편입가가 없으면 그렇게 말한다', () => {
  assert.equal(valuationFinding(null), null)
  assert.equal(valuationFinding([]), null)
  const none = valuationFinding([asset({ within_range: null, acquisition_price: null })])
  assert.equal(none.n, 0)
  assert.match(none.headline, /비교할 편입가 아직 없음/)
})

test('valuationFinding: 모두 안, 일부 밖, 모두 밖, 한 곳만', () => {
  const inside = asset({})
  const above = asset({ asset_id: 2, asset_name: '나 빌딩', acquisition_price: 206e8, within_range: false, needs_review: true })
  const below = asset({ asset_id: 3, asset_name: '다 빌딩', acquisition_price: 60e8, within_range: false, needs_review: true })

  assert.equal(valuationFinding([inside, asset({ asset_id: 4 })]).headline, '편입가 2곳이 모두 추정 범위 안')
  assert.equal(valuationFinding([inside]).headline, '편입가 1곳이 추정 범위 안')
  assert.equal(valuationFinding([inside, above]).headline, '편입가 2곳 중 1곳이 추정 범위 밖')
  assert.equal(valuationFinding([above, below]).headline, '편입가 2곳이 모두 추정 범위 밖')
  assert.equal(valuationFinding([above]).headline, '편입가 1곳이 추정 범위 밖')

  const f = valuationFinding([inside, above, below])
  assert.equal(f.outCount, 2)
  // 추정에서 더 먼 쪽(2.06배)이 먼저
  assert.equal(f.flagged[0].name, '나 빌딩')
  assert.match(f.support, /나 빌딩\(편입가 206억 원, 추정 대비 \+106%, 범위 위\)/)
  assert.match(f.support, /다 빌딩\(편입가 60억 원, 추정 대비 −40%, 범위 아래\)/)
  assert.match(f.caveat, /68%/)
})

test('valuationFinding: emphasis는 headline을 before+text+after로 쪼갠 것이고, 범위 밖이 없으면 null', () => {
  const inside = (id) => asset({ asset_id: id })
  const outAt = (id) => asset({ asset_id: id, acquisition_price: 206e8, within_range: false, needs_review: true })
  const joined = (f) => f.emphasis.before + f.emphasis.text + f.emphasis.after

  const some = valuationFinding([inside(1), outAt(2), inside(3), inside(4), outAt(5)])
  assert.deepEqual(some.emphasis, { before: '편입가 5곳 중 ', text: '2곳', after: '이 추정 범위 밖' })
  assert.equal(joined(some), some.headline)

  // "12곳 중 2곳"처럼 같은 숫자가 앞에 또 있어도 칠하는 것은 범위 밖 곳 수 쪽이다.
  const twelve = valuationFinding([...Array.from({ length: 10 }, (_, i) => inside(10 + i)), outAt(2), outAt(3)])
  assert.deepEqual(twelve.emphasis, { before: '편입가 12곳 중 ', text: '2곳', after: '이 추정 범위 밖' })

  const all = valuationFinding([outAt(1), outAt(2)])
  assert.deepEqual(all.emphasis, { before: '편입가 ', text: '2곳', after: '이 모두 추정 범위 밖' })
  assert.equal(joined(all), all.headline)
  assert.deepEqual(valuationFinding([outAt(1)]).emphasis, { before: '편입가 ', text: '1곳', after: '이 추정 범위 밖' })

  assert.equal(valuationFinding([inside(1), inside(2)]).emphasis, null)
  assert.equal(valuationFinding([asset({ within_range: null, acquisition_price: null })]).emphasis, null)
})

test('valuationFinding: 범위 밖이어도 편입가나 추정이 없으면 던지지 않는다', () => {
  const odd = asset({ asset_id: 5, within_range: false, acquisition_price: null })
  const f = valuationFinding([odd])
  assert.equal(f.outCount, 1)
  assert.equal(f.flagged[0].ratio, null)
  assert.equal(f.flagged[0].side, null)
})

test('sortLedger: 범위 밖이 먼저, 그다음 추정에서 먼 순, 편입가 없는 자산은 맨 뒤', () => {
  const a = asset({ asset_id: 1, asset_name: 'a', acquisition_price: 105e8 })
  const b = asset({ asset_id: 2, asset_name: 'b', acquisition_price: 206e8, within_range: false })
  const c = asset({ asset_id: 3, asset_name: 'c', acquisition_price: 130e8 })
  const d = asset({ asset_id: 4, asset_name: 'd', acquisition_price: null, within_range: null })
  assert.deepEqual(sortLedger([a, d, c, b]).map((i) => i.asset_name), ['b', 'c', 'a', 'd'])
})

const reit = (over) => ({
  reit_id: 1,
  reit: '가리츠',
  as_of: '2026-11-13',
  snapshot_as_of: '2026-06-30',
  periods_per_year: 2,
  current_dps: 139,
  loans: [{ principal_krw: 1000e8 }, { principal_krw: 500e8, share: 0.5 }],
  scenarios: [
    { shift_pct: -1, dps_low: 146, dps_high: 147, extra_interest_low: -44e8, extra_interest_high: -42e8 },
    { shift_pct: 0, dps_low: 133.4, dps_high: 133.6, extra_interest_low: 31e8, extra_interest_high: 33e8 },
    { shift_pct: 1, dps_low: 120, dps_high: 121, extra_interest_low: 105e8, extra_interest_high: 108e8 },
  ],
  ...over,
})

test('dividendChange: 중간값 기준 변화율, 환산하지 못하면 null', () => {
  assert.ok(Math.abs(dividendChange(reit({})) - (133.5 - 139) / 139) < 1e-9)
  assert.equal(dividendChange(reit({ current_dps: null })), null)
  assert.equal(dividendChange(reit({ scenarios: [{ shift_pct: 0, dps_low: null, dps_high: null }] })), null)
  assert.equal(dividendChange(reit({ scenarios: [] })), null)
})

test('rosterRows: 변화가 큰 순, 환산하지 못한 리츠는 맨 뒤', () => {
  const small = reit({ reit_id: 2, reit: '나리츠', current_dps: 134 })
  const none = reit({ reit_id: 3, reit: '다리츠', current_dps: null })
  const rows = rosterRows([small, none, reit({})])
  assert.deepEqual(rows.map((r) => r.reit), ['가리츠', '나리츠', '다리츠'])
  assert.equal(rows[2].change, null)
})

test('refinancingFinding: 변화가 가장 큰 리츠를 고르고, 고른 기준을 밝히며, 환산 가능한 리츠가 없으면 null', () => {
  assert.equal(refinancingFinding([]), null)
  assert.equal(refinancingFinding([reit({ current_dps: null })]), null)

  const f = refinancingFinding([reit({ reit_id: 2, reit: '나리츠', current_dps: 134 }), reit({})])
  assert.equal(f.reit, '가리츠')
  assert.equal(f.from, '139')
  assert.equal(f.to, '133~134')
  assert.match(f.rule, /2곳 중 현재 금리 기준 변화가 가장 큰 리츠/)
  assert.match(f.support, /계산에 넣은 2건\(1,250억 원\)/) // 1000억 + 500억×0.5(귀속 지분)
  assert.match(f.support, /현재 대비 −4\.0%\.$/)
  assert.equal(BRIEF_NOTICE, '화면의 추정치는 확정값이 아니며 투자 권유가 아님.')
})

test('refinancingFinding: 변화가 +일 때도 부호를 따른다(차환이 늘 배당을 깎는다고 쓰지 않는다)', () => {
  const up = reit({ current_dps: 100 })
  assert.match(refinancingFinding([up]).support, /현재 대비 \+33\.5%\.$/)
})

test('datelineItems: 있는 항목만, 기준일이 여럿이면 범위로', () => {
  assert.deepEqual(datelineItems([asset({})], [reit({})]), ['추정 모델 kr-test', '기준금리 2026-11-13', '차입 공시 기준일 2026-06-30'])
  assert.deepEqual(datelineItems(null, null), [])
  const two = datelineItems([], [reit({}), reit({ reit_id: 2, snapshot_as_of: '2026-03-31' })])
  assert.ok(two.includes('차입 공시 기준일 2026-03-31~2026-06-30'))
})

test('datelineItems: 계산일은 계산 시각의 날짜, 여럿이면 범위로', () => {
  const one = datelineItems([asset({ computed_at: '2026-11-26T10:42:21Z' })], [reit({ computed_at: '2026-11-26T13:58:16Z' })])
  assert.equal(one.at(-1), '계산일 2026-11-26')
  const two = datelineItems([], [reit({ computed_at: '2026-12-04T04:30:09Z' }), reit({ reit_id: 2, computed_at: '2026-11-26T13:58:16Z' })])
  assert.equal(two.at(-1), '계산일 2026-11-26~2026-12-04')
})

test('기준금리 코드: 화면 이름으로 바꾸고, 바로 뒤 조사를 받침에 맞춘다', () => {
  assert.equal(benchmarkName('OTHER'), '기타 기준금리')
  assert.equal(benchmarkName('MOR_12M'), 'MOR 12개월')
  assert.equal(benchmarkName('XYZ'), 'XYZ')
  assert.equal(readableCodes('공시 기준일(2026-06-30) CD_91D + 가산금리'), '공시 기준일(2026-06-30) CD 91일 + 가산금리')
  assert.equal(readableCodes('기준금리 MOR_3M는 KRW 차입에서 아직 지원하지 않는다'), '기준금리 MOR 3개월은 KRW 차입에서 아직 지원하지 않는다')
  assert.equal(readableCodes('기준금리 OTHER는 KRW 차입에서 아직 지원하지 않는다'), '기타 기준금리는 KRW 차입에서 아직 지원하지 않는다')
  assert.equal(readableCodes('그 통화의 기준금리(EURIBOR_3M)와 기준일 환율'), '그 통화의 기준금리(EURIBOR 3개월)와 기준일 환율')
  assert.equal(readableCodes('사채의 기본 기준금리 KTB_3Y로 봤다'), '사채의 기본 기준금리 국고채 3년으로 봤다')
  assert.equal(readableCodes('CD_91D로'), 'CD 91일로')
  assert.equal(readableCodes('SOFR가 오르면'), 'SOFR가 오르면') // 한글로 끝나지 않는 이름은 조사를 두고
  assert.equal(readableCodes('CD_91D가산'), 'CD 91일가산') // 조사가 아닌 낱말 앞은 그대로
  assert.equal(readableCodes('OTHERS, KTB_3YX'), 'OTHERS, KTB_3YX') // 코드의 일부만 맞는 말은 두고
  assert.equal(readableCodes(null), null)
})

// API는 이 서비스가 계산한 값을 화면 자릿수로 반올림해 보낸다(backend/app/precision.py). 반올림한 값으로 다시 비교하거나 곱하지 않는다.
test('sideOf: 반올림한 범위가 아니라 API가 정한 price_side를 쓴다', () => {
  // 정밀한 범위 위끝은 999.6억이라 편입가 999.7억은 범위 위. 1억 단위로 반올림한 위끝(1,000억)과 다시 비교하면 방향을 잃는다.
  const near = asset({ acquisition_price: 999.7e8, range_high: 1000e8, within_range: false, needs_review: true, price_side: 'above' })
  assert.equal(sideOf(near), '위')
  assert.equal(sideOf({ ...near, price_side: 'below' }), '아래')
  assert.equal(sideOf({ ...near, price_side: null }), null)
  assert.match(valuationFinding([near]).support, /범위 위\)/)
  // price_side가 없는 예전 응답은 범위와 비교한다
  assert.equal(sideOf(asset({ acquisition_price: 206e8, within_range: false })), '위')
})

test('loanTotal: 귀속 원금은 API의 attributed_krw를 쓰고, 지분이 1% 미만으로 반올림돼도 사라지지 않는다', () => {
  const loans = [
    { principal_krw: 500e8, share: 1, attributed_krw: 500e8 },
    { principal_krw: 990.465e8, share: 0.99, share_bound: 'above', attributed_krw: 990e8 },
    { principal_krw: 300e8, share: 0, share_bound: 'below', attributed_krw: 1.2e8 },
  ]
  assert.equal(attributedOf(loans[2]), 1.2e8)
  assert.equal(loanTotal({ loans }), 1491.2e8)
  assert.equal(sharePct(loans[1].share, loans[1].share_bound), '99% 초과')
  assert.equal(sharePct(loans[2].share, loans[2].share_bound), '1% 미만')
  assert.equal(attributedOf({ principal_krw: 500e8, share: 0.5 }), 250e8) // attributed_krw가 없는 예전 응답
})

test('dividendChange: API가 반올림 전의 배당으로 계산한 dps_change를 쓴다', () => {
  // 배당 133.29원은 133원으로 반올림돼 온다. 133으로 다시 나누면 −5.0%, 정밀한 값은 −4.8%다.
  const item = reit({ current_dps: 140, scenarios: [{ shift_pct: 0, dps_low: 133, dps_high: 133, dps_change_low: -0.048, dps_change_high: -0.048 }] })
  assert.equal(dividendChange(item), -0.048)
  assert.equal(signedPct(dividendChange(item), 1), `${MINUS}4.8%`)
})
