// 화면 맨 위 요약(brief)과 표 정렬에 쓰는 계산. 화면 부품에서 떼어 순수 함수로 두었다(src/findings.test.js가 `npm test`로 확인한다).
// 문장은 데이터에서만 만든다: 자산 이름이나 개수를 코드에 적지 않는다.
import { eok, money, periodName, rangeOf, signedPct, signedRange, won } from './format.js'

const positive = (v) => typeof v === 'number' && v > 0

// 편입가 ÷ 추정. 둘 중 하나가 없거나 0 이하면 null.
export function priceRatio(item) {
  if (!positive(item.acquisition_price) || !positive(item.estimated_value)) return null
  return item.acquisition_price / item.estimated_value
}

// 범위 안(true), 밖(false), 비교하지 않음(null)
const outside = (item) => item.within_range === false

// 표 정렬: 범위 밖이거나 추가 확인이 필요한 자산을 먼저, 그다음 추정에서 멀리 떨어진 순. 편입가나 추정이 없으면 맨 뒤.
export function sortLedger(items) {
  const flag = (i) => (outside(i) || i.needs_review ? 1 : 0)
  const dev = (i) => {
    const r = priceRatio(i)
    return r == null ? -1 : Math.abs(Math.log(r))
  }
  return [...items].sort((a, b) => flag(b) - flag(a) || dev(b) - dev(a))
}

// 범위 밖 자산의 위치: 편입가가 범위 위인지 아래인지. API가 반올림 전의 범위로 정한 price_side를 먼저 쓴다
// (범위는 1억 원 단위로 반올림해 오므로 경계 가까운 편입가를 여기서 다시 비교하면 방향이 틀릴 수 있다).
const SIDES = { above: '위', below: '아래' }
export function sideOf(item) {
  if (item.acquisition_price == null) return null
  if (item.price_side !== undefined) return SIDES[item.price_side] ?? null
  if (item.acquisition_price > item.range_high) return '위'
  if (item.acquisition_price < item.range_low) return '아래'
  return null
}

const VALUATION_CAVEAT = '추정 범위는 교차검증 오차의 약 68%를 담도록 정한 폭. 범위 밖 표시는 편입가에 대한 판정이 아님.'

// 맨 위 요약 아래에 한 번 붙이는 고지(첫 화면에서 보이게 한다). 푸터의 문장과 같은 문장이다.
export const BRIEF_NOTICE = '화면의 추정치는 확정값이 아니며 투자 권유가 아님.'

// 편입가 검증의 한 줄 결론. items가 없으면 null.
export function valuationFinding(items) {
  if (!items || items.length === 0) return null
  const comparable = items.filter((i) => i.within_range != null)
  const n = comparable.length
  if (n === 0) return { n: 0, outCount: 0, headline: '비교할 편입가 아직 없음', emphasis: null, flagged: [], support: '', caveat: VALUATION_CAVEAT }

  // 제목은 명사형으로 끝낸다("…이 추정 범위 밖").
  // emphasis는 머리 문장 안에서 빨갛게 칠할 "범위 밖 곳 수" 조각이다: headline = before + text + after. 범위 밖이 없으면 칠하지 않는다(null).
  const out = comparable.filter(outside)
  let headline
  let emphasis = null
  if (out.length === 0) headline = n === 1 ? '편입가 1곳이 추정 범위 안' : `편입가 ${n}곳이 모두 추정 범위 안`
  else {
    const text = `${out.length}곳`
    const [before, after] =
      out.length < n ? [`편입가 ${n}곳 중 `, '이 추정 범위 밖'] : ['편입가 ', n === 1 ? '이 추정 범위 밖' : '이 모두 추정 범위 밖']
    emphasis = { before, text, after }
    headline = before + text + after
  }

  // 추정에서 멀리 떨어진 순으로 두 곳까지 이름을 든다.
  const flagged = [...out]
    .sort((a, b) => Math.abs(Math.log(priceRatio(b) ?? 1)) - Math.abs(Math.log(priceRatio(a) ?? 1)))
    .slice(0, 2)
    .map((item) => {
      const ratio = priceRatio(item)
      const side = sideOf(item)
      const parts = [`편입가 ${money(item.acquisition_price, item.currency)}`]
      if (ratio != null) parts.push(`추정 대비 ${signedPct(ratio - 1)}`)
      if (side) parts.push(`범위 ${side}`)
      return { name: item.asset_name, reit: item.reit, ratio, side, text: `${item.asset_name}(${parts.join(', ')})` }
    })
  const support = flagged.length > 0 ? `${flagged.map((f) => f.text).join(', ')}.` : ''
  return { n, outCount: out.length, headline, emphasis, flagged, support, caveat: VALUATION_CAVEAT }
}

// 차환 후 배당 시나리오 중 금리가 그대로인 것(shift 0). 없으면 첫 번째.
export function baseScenario(item) {
  return item.scenarios?.find((s) => s.shift_pct === 0) ?? item.scenarios?.[0] ?? null
}

// 시나리오 하나의 배당 변화율(낮은 쪽, 높은 쪽). API가 반올림 전의 배당으로 계산한 dps_change를 먼저 쓴다
// (배당은 원 단위로 반올림해 오므로 다시 나누면 소수 첫째 자리가 달라질 수 있다). 계산할 수 없으면 null.
export function scenarioChange(scenario, current) {
  if (!scenario || scenario.dps_low == null || scenario.dps_high == null || !positive(current)) return null
  if (scenario.dps_change_low != null && scenario.dps_change_high != null) return { low: scenario.dps_change_low, high: scenario.dps_change_high }
  return { low: (scenario.dps_low - current) / current, high: (scenario.dps_high - current) / current }
}

// 현재 배당 대비 차환 후 배당의 변화율(중간값 기준). 계산할 수 없으면 null.
export function dividendChange(item) {
  const change = scenarioChange(baseScenario(item), item.current_dps)
  return change == null ? null : (change.low + change.high) / 2
}

// 차입 하나의 리츠 귀속 원금. API가 반올림 전의 지분으로 곱해 둔 attributed_krw를 먼저 쓴다(지분은 정수 %로 반올림해 온다).
export function attributedOf(loan) {
  return loan.attributed_krw ?? loan.principal_krw * (loan.share ?? 1)
}

// 계산에 들어간 차입의 원금 합(연결 대상이 아닌 차입은 리츠 귀속 지분만큼).
export function loanTotal(item) {
  return (item.loans ?? []).reduce((sum, l) => sum + attributedOf(l), 0)
}

// 리츠 목록 표: 배당 변화가 큰 순, 배당을 환산하지 못한 리츠는 맨 뒤.
export function rosterRows(items) {
  const rows = (items ?? []).map((item) => {
    const base = baseScenario(item)
    const change = dividendChange(item)
    return {
      reitId: item.reit_id,
      reit: item.reit,
      period: periodName(item.periods_per_year),
      current: item.current_dps,
      low: base?.dps_low ?? null,
      high: base?.dps_high ?? null,
      change,
      interestLow: base?.extra_interest_low ?? null,
      interestHigh: base?.extra_interest_high ?? null,
    }
  })
  return rows.sort((a, b) => (a.change == null) - (b.change == null) || Math.abs(b.change ?? 0) - Math.abs(a.change ?? 0))
}

// 맨 위 요약의 둘째 결론: 배당을 환산한 리츠 중 현재 금리 기준 배당 변화가 가장 큰 곳. 고른 기준을 문장에 밝힌다.
export function refinancingFinding(items) {
  const rows = rosterRows(items).filter((r) => r.change != null)
  if (rows.length === 0) return null
  const top = rows[0]
  const item = items.find((i) => i.reit_id === top.reitId)
  const loans = item.loans ?? []
  const low = Math.round(top.low)
  const high = Math.round(top.high)
  const total = loanTotal(item)
  const rule = rows.length === 1 ? '배당 환산 리츠' : `배당 환산 ${rows.length}곳 중 현재 금리 기준 변화가 가장 큰 리츠`
  return {
    reitId: top.reitId,
    reit: top.reit,
    period: top.period,
    rule,
    from: String(Math.round(top.current)),
    to: rangeOf(low, high),
    unit: '원',
    change: top.change,
    support: `${top.period} 배당. 1년 안에 만기가 오는 차입 중 계산에 넣은 ${loans.length}건(${eok(total)})을 현재 금리로 차환한 경우. 현재 대비 ${signedPct(top.change, 1)}.`,
    text: `${won(top.current)} → ${rangeOf(low, high)}원`,
  }
}

// 기준금리 코드의 화면 이름. API와 캐시의 문자열은 코드 그대로 두고 화면에서만 바꾼다.
export const BENCHMARK_LABELS = {
  CD_91D: 'CD 91일',
  KTB_3Y: '국고채 3년',
  KTB_5Y: '국고채 5년',
  SOFR: 'SOFR',
  EURIBOR_3M: 'EURIBOR 3개월',
  SONIA: 'SONIA',
  MOR_3M: 'MOR 3개월',
  MOR_6M: 'MOR 6개월',
  OTHER: '기타 기준금리',
}

// 목록에 없는 MOR 만기(MOR_12M 등)도 같은 규칙으로 읽는다. 모르는 코드는 그대로 둔다.
export function benchmarkName(code) {
  if (Object.hasOwn(BENCHMARK_LABELS, code ?? '')) return BENCHMARK_LABELS[code]
  const mor = /^MOR_(\d+)M$/.exec(code ?? '')
  return mor ? `MOR ${mor[1]}개월` : code
}

// 받침 유무에 따라 고르는 조사 짝(받침 없음, 받침 있음). '로/으로'는 받침이 ㄹ일 때도 '로'다.
// 정규식에서 '으로'가 '로'보다 먼저 맞도록 받침 있는 꼴을 앞에 둔다.
const PARTICLES = [
  ['는', '은'],
  ['가', '이'],
  ['를', '을'],
  ['와', '과'],
  ['로', '으로'],
]
const PARTICLE_ALTERNATION = PARTICLES.flatMap(([plain, final]) => [final, plain]).join('|')
// 조사는 한 글자로 끝날 때만 본다('CD_91D가산금리'의 '가'는 조사가 아니다).
const CODE_IN_TEXT = new RegExp(`(?<![A-Za-z0-9_])(${Object.keys(BENCHMARK_LABELS).join('|')}|MOR_\\d+M)(?![A-Za-z0-9_])(?:(${PARTICLE_ALTERNATION})(?![가-힣]))?`, 'g')

function finalOf(word) {
  const code = word.charCodeAt(word.length - 1) - 0xac00
  return code >= 0 && code <= 11171 ? code % 28 : null
}

// 서버 문장 속 기준금리 코드를 화면 이름으로 바꾼다. 바로 뒤 조사는 바뀐 이름의 받침에 맞춘다('MOR_3M는' → 'MOR 3개월은').
export function readableCodes(text) {
  if (typeof text !== 'string') return text
  const replaced = text.replace(CODE_IN_TEXT, (_, code, particle) => {
    const name = benchmarkName(code)
    if (!particle) return name
    const final = finalOf(name)
    const pair = PARTICLES.find((p) => p.includes(particle))
    if (final == null) return name + particle
    const takesFinalForm = pair[0] === '로' ? final !== 0 && final !== 8 : final !== 0
    return name + pair[takesFinalForm ? 1 : 0]
  })
  // '기준금리 OTHER'가 '기준금리 기타 기준금리'로 겹치지 않게 한다.
  return replaced.replaceAll('기준금리 기타 기준금리', '기타 기준금리')
}

// 맨 위 한 줄(dateline): 이 화면의 값이 어느 모델과 어느 기준일로, 언제 계산됐는지. 없는 항목은 뺀다.
// 계산일은 편입가 검증과 차환 후 배당의 계산 시각(UTC)을 날짜로 합쳐, 여럿이면 범위로 쓴다.
export function datelineItems(valuation, refinancing) {
  const uniq = (list) => [...new Set(list.filter(Boolean))]
  const span = (list) => (list.length === 1 ? list[0] : `${list[0]}~${list.at(-1)}`)
  const models = uniq((valuation ?? []).map((i) => i.model_version))
  const asOf = uniq((refinancing ?? []).map((i) => i.as_of))
  const snapshots = uniq((refinancing ?? []).map((i) => i.snapshot_as_of)).sort()
  const computed = uniq([...(valuation ?? []), ...(refinancing ?? [])].map((i) => i.computed_at?.slice(0, 10))).sort()
  const items = []
  if (models.length) items.push(`추정 모델 ${models.join(', ')}`)
  if (asOf.length) items.push(`기준금리 ${asOf.sort().at(-1)}`)
  if (snapshots.length) items.push(`차입 공시 기준일 ${span(snapshots)}`)
  if (computed.length) items.push(`계산일 ${span(computed)}`)
  return items
}

export { signedRange }
