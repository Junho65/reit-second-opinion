import { useState } from 'react'
import { Callout, Empty, LoadError, Loading } from './ui.jsx'
import { attributedOf, baseScenario, benchmarkName, loanTotal, readableCodes, scenarioChange } from './findings.js'
import { MINUS, eok, money, moneyParts, moneyRange, pct, periodName, rangeOf, signed, signedPct, signedRange, won } from './format.js'
import { sharePct } from './share.js'
import './refinancing.css'

// format.js에 없는 표기 셋만 이 파일에 둔다: 천 단위 쉼표 정수(원 없이), 소수 둘째 자리 환율, 소수 넷째 자리까지 보이는 금리.
const num = (v) => (Math.round(v) || 0).toLocaleString('ko-KR')
const rate2 = (v) => v.toLocaleString('ko-KR', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const exactPct = (v) => `${Number(v).toLocaleString('ko-KR', { minimumFractionDigits: 2, maximumFractionDigits: 4 })}%`

// 억 원 단위로 먼저 반올림한 뒤 부호와 범위를 만든다(0.3억이 '−0'으로 찍히지 않게).
const toEok = (v) => (Math.round(v / 1e8) || 0) * 1e8
const eokNum = (v) => moneyParts(v, 'KRW').n
const EOK_UNIT = moneyParts(0, 'KRW').u
const eokRange = (low, high) => (low === high ? money(low, 'KRW') : moneyRange(low, high, 'KRW'))

// 부호가 있는 비율 범위: '−4.3~−3.6%'. 단위는 끝에 한 번.
function pctRange(low, high) {
  const a = signedPct(low, 1)
  const b = signedPct(high, 1)
  return a === b ? a : `${a.slice(0, -1)}~${b}`
}

const KRW_BENCHMARKS = ['CD_91D', 'KTB_3Y', 'KTB_5Y']

// 기준금리 값과 읽은 날. 월평균 값(EURIBOR)은 어느 달 평균인지, 기준일보다 앞선 값은 그 날짜를 같이 보여 준다.
function benchText(code, b, asOf) {
  const name = benchmarkName(code)
  if (b.monthly_average) return `${name} ${pct(b.value_pct)}(${(b.as_of ?? '').slice(0, 7)} 월평균)`
  if (b.as_of && b.as_of !== asOf) return `${name} ${pct(b.value_pct)}(${b.as_of.slice(5)} 기준)`
  return `${name} ${pct(b.value_pct)}`
}

const scenarioLabel = (shift) => (shift === 0 ? '현재 금리' : `금리 ${signed(shift, String(Math.abs(shift)))}%p`)

// 배당을 환산한 리츠인가: 현재 배당이 있고 현재 금리 시나리오의 차환 후 배당이 계산돼 있다.
function converts(item) {
  const base = baseScenario(item)
  return typeof item.current_dps === 'number' && item.current_dps > 0 && base?.dps_low != null && base?.dps_high != null
}

// 막대 그림의 눈금: 현재 배당을 가운데(50%)에 두고 원 단위 선형으로 좌우 같은 폭을 쓴다.
function plotScale(item, rows) {
  const c = item.current_dps
  const dev = Math.max(0, ...rows.flatMap((s) => [Math.abs(s.dps_low - c), Math.abs(s.dps_high - c)]))
  const half = Math.max(1.25 * dev, 0.02 * c, 1)
  return { c, at: (v) => 50 + ((v - c) / (2 * half)) * 100, lo: Math.round(c - half), hi: Math.round(c + half) }
}

// 한 시나리오의 막대: 범위 중심(left)과 폭, 그리고 현재 배당선에서 범위 가까운 끝까지 잇는 줄기. 범위가 현재 배당을 걸치면 줄기가 없다.
function barOf(scale, s) {
  const low = scale.at(s.dps_low)
  const high = scale.at(s.dps_high)
  const near = s.dps_low > scale.c ? low : s.dps_high < scale.c ? high : 50
  return { left: (low + high) / 2, width: high - low, stemFrom: Math.min(50, near), stemWidth: Math.abs(near - 50) }
}

const tick = (v) => (v < 0 ? `${MINUS}${num(-v)}` : num(v))

// 현재 배당 대비 변화: 원 단위는 화면에 찍히는 정수끼리 빼고, 비율은 API가 반올림 전의 배당으로 계산한 값을 쓴다.
function deltaOf(s, c) {
  const low = Math.round(s.dps_low) - Math.round(c)
  const high = Math.round(s.dps_high) - Math.round(c)
  const change = scenarioChange(s, c)
  return {
    flat: low === 0 && high === 0,
    won: signedRange(low, high),
    pct: pctRange(change.low, change.high),
  }
}

// 현재 금리 시나리오의 연 이자 변화를 문장으로. 부호가 정해지면 늘어난다/줄어든다, 0을 걸치면 부호 있는 범위로 쓴다.
function interestSentence(base) {
  if (!base || base.extra_interest_low == null || base.extra_interest_high == null) return null
  const low = toEok(base.extra_interest_low)
  const high = toEok(base.extra_interest_high)
  if (low === 0 && high === 0) return '연 이자 변동 없음.'
  if (low >= 0 && high >= 0) return `연 이자 ${eokRange(low, high)} 증가.`
  if (low <= 0 && high <= 0) return `연 이자 ${eokRange(-high, -low)} 감소.`
  return `연 이자 증감 ${signedRange(low, high, eokNum)}${EOK_UNIT}.`
}

// 맨 위 결론: 현재 배당 → 차환 후 배당 큰 숫자 줄과, 그 숫자를 풀어 쓴 문장.
function Lead({ item }) {
  const base = baseScenario(item)
  const name = periodName(item.periods_per_year)
  const loans = item.loans ?? []
  const partial = loans.some((l) => l.share != null && l.share < 1)
  const sentences = []
  let hero = null

  if (converts(item)) {
    const c = item.current_dps
    const d = deltaOf(base, c)
    // dps_period_end는 사업보고서의 결산일이거나 금전배당결정의 배당기준일이라 둘 다에 맞는 '기준'으로 쓴다.
    const end = item.dps_period_end ? `(${item.dps_period_end} 기준)` : ''
    hero = { from: num(c), to: rangeOf(base.dps_low, base.dps_high, num), name }
    sentences.push(`현재 ${name} 배당 ${won(c)}${end}, 현재 금리 기준 차환 후 ${hero.to}원.`)
    sentences.push(d.flat ? '현재 대비 변화 없음.' : `현재 대비 ${d.won}원(${d.pct}).`)
  } else {
    sentences.push('배당 환산 불가, 차환 후 배당 미계산.')
  }

  const interest = interestSentence(base)
  if (interest) sentences.push(interest)
  if (loans.length === 0) sentences.push('1년 안에 만기가 오는 차입 중 계산에 넣은 차입 없음.')
  else {
    const note = partial ? ', 연결 대상이 아닌 차입은 리츠 귀속 지분만큼만' : ''
    sentences.push(`1년 안에 만기가 오는 차입 중 계산에 넣은 ${loans.length}건(${eok(loanTotal(item))}${note})을 현재 금리로 차환한 경우.`)
  }

  return (
    <div className="entry-lead">
      {hero && (
        <p className="hero">
          <span className="sr-only">현재 {hero.name} 배당 </span>
          <span className="fig">
            {hero.from}
            <span className="u">원</span>
          </span>
          <span className="arrow" aria-hidden="true">
            →
          </span>
          <span className="sr-only">차환 후 </span>
          <span className="fig">
            {hero.to}
            <span className="u">원</span>
          </span>
        </p>
      )}
      <p className="support">{sentences.join(' ')}</p>
    </div>
  )
}

// 시나리오 표. 차환 후 배당은 현재 배당을 세로선으로 둔 막대(왼쪽 감소, 오른쪽 증가)를 곁들이고, 모든 값은 표의 글자로도 있다.
function Scenarios({ item }) {
  const name = periodName(item.periods_per_year)
  const scenarios = [...(item.scenarios ?? [])].sort((a, b) => a.shift_pct - b.shift_pct)
  if (scenarios.length === 0) return null
  const withDps = converts(item)
  const c = item.current_dps
  const scale = withDps ? plotScale(item, scenarios.filter((s) => s.dps_low != null && s.dps_high != null)) : null

  return (
    <div className="scen-block">
      <div className="table-wrap" role="region" aria-label="시나리오별 차환 후 배당" tabIndex={0}>
        <table className={`tbl scen${withDps ? '' : ' no-dps'}`} role="table">
          <colgroup>
            <col className="c-label" />
            {withDps && <col className="c-div" />}
            {withDps && <col className="c-plot" />}
            <col className="c-int" />
            {withDps && <col className="c-px" />}
          </colgroup>
          <thead role="rowgroup">
            <tr role="row">
              <th scope="col" role="columnheader" className="c-label">
                시나리오
              </th>
              {withDps && (
                <th scope="col" role="columnheader" className="c-div num">
                  차환 후 {name} 배당
                </th>
              )}
              {withDps && (
                <th scope="col" role="columnheader" className="c-plot">
                  <span className="sr-only">차환 후 배당 막대. 현재 배당에서 왼쪽은 감소, 오른쪽은 증가</span>
                  <span className="dh-sides" aria-hidden="true">
                    <span>배당 감소</span>
                    <span>배당 증가</span>
                  </span>
                  <span className="dh-scale" aria-hidden="true">
                    <span>{tick(scale.lo)}</span>
                    <span className="dh-cur">현재 {won(c)}</span>
                    <span>{tick(scale.hi)}</span>
                  </span>
                </th>
              )}
              <th scope="col" role="columnheader" className="c-int num">
                연 이자 증감
              </th>
              {withDps && (
                <th scope="col" role="columnheader" className="c-px num">
                  배당수익률 유지 시 주가
                </th>
              )}
            </tr>
          </thead>
          <tbody role="rowgroup">
            {scenarios.map((s) => {
              const label = scenarioLabel(s.shift_pct)
              const hasRow = withDps && s.dps_low != null && s.dps_high != null
              const d = hasRow ? deltaOf(s, c) : null
              const bar = hasRow ? barOf(scale, s) : null
              const range = hasRow ? rangeOf(s.dps_low, s.dps_high, num) : null
              const interest =
                s.extra_interest_low == null || s.extra_interest_high == null
                  ? null
                  : signedRange(toEok(s.extra_interest_low), toEok(s.extra_interest_high), eokNum)
              return (
                <tr key={s.shift_pct} className={s.shift_pct === 0 ? 'base' : undefined} role="row">
                  <th scope="row" role="rowheader" className="c-label">
                    {label}
                  </th>
                  {withDps && (
                    <td className="c-div num" role="cell" data-label={`차환 후 ${name} 배당`}>
                      {hasRow ? (
                        <>
                          <span className="v">
                            {range}
                            <span className="u">원</span>
                          </span>
                          <small>
                            {d.flat ? (
                              '변동 없음'
                            ) : (
                              <>
                                <span className="nw">{d.won}원</span> <span className="nw">({d.pct})</span>
                              </>
                            )}
                          </small>
                        </>
                      ) : (
                        '-'
                      )}
                    </td>
                  )}
                  {withDps && (
                    <td className="c-plot" role="cell">
                      {hasRow ? (
                        <div
                          className="dplot"
                          role="img"
                          aria-label={`${label}일 때 차환 후 배당 ${range}원, 현재 배당 ${won(c)} 대비 ${d.flat ? '변화 없음' : `${d.won}원`}`}
                        >
                          <i className="zero" />
                          {bar.stemWidth > 0 && <i className="stem" style={{ left: `${bar.stemFrom.toFixed(2)}%`, width: `${bar.stemWidth.toFixed(2)}%` }} />}
                          <i className="rng" style={{ left: `${bar.left.toFixed(2)}%`, width: `${bar.width.toFixed(2)}%` }} />
                        </div>
                      ) : (
                        <div className="dplot" aria-hidden="true">
                          <i className="zero" />
                        </div>
                      )}
                    </td>
                  )}
                  <td className="c-int num" role="cell" data-label="연 이자 증감">
                    {interest == null ? (
                      '-'
                    ) : (
                      <>
                        {interest}
                        <span className="u">{EOK_UNIT}</span>
                      </>
                    )}
                  </td>
                  {withDps && (
                    <td className="c-px num" role="cell" data-label="배당수익률 유지 시 주가">
                      {s.price_low == null || s.price_high == null ? (
                        '-'
                      ) : (
                        <>
                          {rangeOf(s.price_low, s.price_high, num)}
                          <span className="u">원</span>
                        </>
                      )}
                    </td>
                  )}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      {withDps && <p className="caption">세로선: 현재 배당. 막대: 시나리오별 차환 후 배당 범위. 눈금: 원 단위 선형.</p>}
    </div>
  )
}

function rateText(a) {
  if (a.rate_pct != null) return `금리 ${pct(a.rate_pct)}`
  if (a.benchmark && a.spread_pct != null) return `${benchmarkName(a.benchmark)} + ${pct(a.spread_pct)}`
  return '금리 미확정'
}

// 공시를 사람이 확인해 차입 목록에 반영한 내용: 덧붙인 차입과, 그 때문에 제외한 기존 차입.
function AppliedUpdates({ applied }) {
  const added = applied?.added ?? []
  const replaced = applied?.replaced ?? []
  if (added.length === 0 && replaced.length === 0) return null
  const summary = [
    added.length > 0 && `공시를 확인해 반영한 차입 ${added.length}건`,
    replaced.length > 0 && (added.length > 0 ? `그 때문에 제외한 기존 차입 ${replaced.length}건` : `공시를 확인해 제외한 기존 차입 ${replaced.length}건`),
  ]
    .filter(Boolean)
    .join(' · ')
  return (
    <details className="disclosure">
      <summary>{summary}</summary>
      <div className="dbody">
        <ul className="dlist">
          {added.map((a, i) => (
            <li key={`add-${i}`}>
              추가:{' '}
              <a href={a.url} target="_blank" rel="noreferrer">
                {a.filed_at}
              </a>{' '}
              {a.name} {a.principal_krw != null ? eok(a.principal_krw) : '금액 미확인'}, {rateText(a)}, 만기 {a.maturity_date ?? '미정'}
            </li>
          ))}
          {replaced.map((r, i) => (
            <li key={`rep-${i}`}>
              제외: {r.name} {r.principal_krw != null ? eok(r.principal_krw) : ''}(만기 {r.maturity_date ?? '미정'}). 대체 차입:{' '}
              <a href={r.url} target="_blank" rel="noreferrer">
                {r.filed_at} 공시
              </a>
              의 {r.replaced_by ?? '새 차입'}
            </li>
          ))}
        </ul>
      </div>
    </details>
  )
}

// 공시 원문을 다시 읽어 정정한 차입(app.debt_corrections): 무엇을 보완했거나 왜 제외했는지와 그 근거 공시.
const FIELD_LABELS = {
  maturity_date: '만기',
  rate_pct: '금리',
  spread_pct: '가산금리',
  benchmark_index: '기준금리',
  rate_type: '금리 유형',
  rate_as_of: '금리 기준일',
  lender: '대주',
}
const RATE_TYPES = { fixed: '고정', floating: '변동', discount: '할인' }
// 남아 있는 차입도 만기가 1년보다 멀거나 이미 지났으면 계산에는 들어가지 않으므로 "남아 있음"까지만 적는다.
const DEBT_STATES = { current: '남아 있음', replaced: '다른 차입으로 대체되어 목록에서 제외', repaid: '상환되어 목록에서 제외' }

function fieldText(name, value) {
  const label = FIELD_LABELS[name] ?? name
  if (name === 'rate_pct' || name === 'spread_pct') return `${label} ${exactPct(value)}`
  if (name === 'rate_type') return `${label} ${RATE_TYPES[value] ?? value}`
  if (name === 'benchmark_index') return `${label} ${benchmarkName(value)}`
  return `${label} ${value}`
}

function correctionText(c) {
  if (c.kind === 'link') return `대체 차입: ${c.fields.replaced_by}`
  if (c.kind === 'repaid') return `${c.fields.repaid_on}까지 상환`
  // JSONB는 키 순서를 지키지 않으므로 항목은 FIELD_LABELS의 순서로 보여 준다.
  const names = [...Object.keys(FIELD_LABELS), ...Object.keys(c.fields)].filter((name, i, all) => name in c.fields && all.indexOf(name) === i)
  const parts = names.map((name) => fieldText(name, c.fields[name]))
  return parts.length > 0 ? `${parts.join(', ')} 보완` : '원문 확인(값은 그대로)'
}

// 값 없이 근거만 남긴 확인은 정정한 것으로 세지 않는다(refi_batch의 경고 문구와 같은 기준).
const isChange = (c) => c.kind !== 'fill' || Object.keys(c.fields).length > 0

function Corrections({ corrected }) {
  if (!corrected?.length) return null
  const changed = corrected.filter((d) => d.corrections.some(isChange)).length
  const checked = corrected.length - changed
  const counts = [changed > 0 && `정정 ${changed}건`, checked > 0 && `값은 그대로 두고 확인만 ${checked}건`].filter(Boolean).join(', ')
  return (
    <details className="disclosure">
      <summary>
        공시 원문으로 다시 읽은 차입 {corrected.length}건 ({counts})
      </summary>
      <div className="dbody">
        <ul className="dlist">
          {corrected.map((d, i) => (
            <li key={i}>
              {d.name} {d.principal_krw != null ? eok(d.principal_krw) : ''} ({DEBT_STATES[d.state] ?? d.state})
              <ul>
                {d.corrections.map((c, j) => (
                  <li key={j}>
                    {correctionText(c)} · 출처{' '}
                    {c.sources.map((s, k) => (
                      <span key={s.rcept_no}>
                        {k > 0 && ', '}
                        <a href={s.url} target="_blank" rel="noreferrer">
                          {s.title} ({s.filed_at})
                        </a>
                      </span>
                    ))}
                    {c.note && <small>{readableCodes(c.note)}</small>}
                  </li>
                ))}
              </ul>
            </li>
          ))}
        </ul>
      </div>
    </details>
  )
}

function Loans({ item }) {
  const loans = item.loans ?? []
  if (loans.length === 0) return null
  const benchmarks = item.benchmarks ?? {}
  return (
    <details className="disclosure">
      <summary>계산에 넣은 차입 {loans.length}건</summary>
      <div className="dbody">
        <div className="table-wrap" role="region" aria-label="계산에 넣은 차입" tabIndex={0}>
          <table className="tbl loan-tbl">
            <thead>
              <tr>
                <th scope="col" className="c-name">
                  차입
                </th>
                <th scope="col" className="c-amt num">
                  금액
                </th>
                <th scope="col" className="num">
                  현재 금리
                </th>
                <th scope="col">차환 금리</th>
                <th scope="col">만기</th>
              </tr>
            </thead>
            <tbody>
              {loans.map((l, i) => {
                const bm = benchmarks[l.benchmark]
                const spread = l.spread_low_pct === l.spread_high_pct ? pct(l.spread_low_pct) : `${pct(l.spread_low_pct)}~${pct(l.spread_high_pct)}`
                const foreign = l.currency && l.currency !== 'KRW'
                const attributed = l.share != null && l.share < 1
                return (
                  <tr key={i}>
                    <td className="c-name">
                      {l.name}
                      <small>
                        {readableCodes(l.rate_basis)} · 가산금리: {readableCodes(l.spread_basis)}
                      </small>
                      {l.benchmark_basis && l.benchmark_basis !== '공시된 기준금리' && <small>기준금리: {readableCodes(l.benchmark_basis)}</small>}
                      {attributed && l.share_basis && <small>{readableCodes(l.share_basis)}</small>}
                    </td>
                    <td className="c-amt num">
                      {eok(l.principal_krw)}
                      {foreign && l.principal_basis && <small>{readableCodes(l.principal_basis)}</small>}
                      {attributed && (
                        <small>
                          리츠 귀속 {sharePct(l.share, l.share_bound)} → {eok(attributedOf(l))}
                        </small>
                      )}
                    </td>
                    <td className="num">{pct(l.current_rate_pct)}</td>
                    <td>
                      {benchmarkName(l.benchmark)} {bm == null ? '' : pct(bm.value_pct)}
                      {bm?.monthly_average ? '(월평균)' : ''} + {spread}
                    </td>
                    <td>{l.maturity_date}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
    </details>
  )
}

// 계산에서 제외한 차입, 1년보다 먼 만기, 이미 만기가 지난 차입. 0건인 구간은 요약에 쓰지 않는다.
function Excluded({ item }) {
  const excluded = item.excluded ?? []
  const notDue = item.not_due ?? 0
  const matured = item.already_matured ?? 0
  if (excluded.length === 0 && notDue === 0 && matured === 0) return null
  const summary = [
    excluded.length > 0 && `계산에서 제외한 차입 ${excluded.length}건`,
    notDue > 0 && `1년보다 먼 만기 ${notDue}건`,
    matured > 0 && `이미 만기가 지난 차입 ${matured}건`,
  ]
    .filter(Boolean)
    .join(' · ')
  return (
    <details className="disclosure">
      <summary>{summary}</summary>
      <div className="dbody">
        {excluded.length > 0 && (
          <ul className="dlist">
            {excluded.map((e, i) => (
              <li key={i}>
                {e.name}
                {e.principal_krw != null && ` (${eok(e.principal_krw)})`}: {readableCodes(e.reason)}
              </li>
            ))}
          </ul>
        )}
        {notDue > 0 && <p className="dnote">1년보다 먼 만기 차입은 1년 안에 만기가 오지 않아 넣지 않았다.</p>}
        {matured > 0 && <p className="dnote">이미 만기가 지난 차입은 공시 이후 차환되었을 수 있어 넣지 않았다.</p>}
      </div>
    </details>
  )
}

function Entry({ item }) {
  const loans = item.loans ?? []
  const notes = item.notes ?? []
  const newer = item.newer_borrowings ?? []
  // 원화 기준금리는 늘 보여 주고, 외화 기준금리와 환율은 계산에 넣은 차입이 쓴 것만 보여 준다.
  const usedBenchmarks = new Set(loans.map((l) => l.benchmark))
  const bench = Object.entries(item.benchmarks ?? {}).filter(([code]) => KRW_BENCHMARKS.includes(code) || usedBenchmarks.has(code))
  const usedCurrencies = new Set(loans.map((l) => l.currency).filter((cur) => cur && cur !== 'KRW'))
  const fx = Object.entries(item.fx ?? {}).filter(([currency]) => usedCurrencies.has(currency))
  const withDps = converts(item)

  return (
    <article className="entry" aria-labelledby={`refi-${item.reit_id}`}>
      <header className="entry-head">
        <h3 id={`refi-${item.reit_id}`}>{item.reit}</h3>
        <p className="entry-meta meta-list">
          <span>차입 공시 기준일 {item.snapshot_as_of ?? '없음(확인한 공시만)'}</span>
          <span>기준금리 {item.as_of}</span>
          {item.computed_at && <span>계산일 {item.computed_at.slice(0, 10)}</span>}
          {item.horizon_from && item.horizon_to && (
            <span>
              대상 만기 {item.horizon_from}~{item.horizon_to}
            </span>
          )}
        </p>
      </header>

      <Lead item={item} />
      <Scenarios item={item} />

      {notes.length > 0 && (
        <Callout tone="info">
          {notes.length === 1 ? (
            <p>{readableCodes(notes[0])}</p>
          ) : (
            <ul className="note-list">
              {notes.map((note) => (
                <li key={note}>{readableCodes(note)}</li>
              ))}
            </ul>
          )}
        </Callout>
      )}

      <p className="assume">
        <span className="assume-label">가정</span>{' '}
        {bench.length > 0 ? `만기 차입을 ${bench.map(([code, b]) => benchText(code, b, item.as_of)).join(', ')} 기준에 가산금리를 더한 금리로 재조달.` : '만기 차입을 기준금리에 가산금리를 더한 금리로 재조달.'}{' '}
        가산금리는 공시 값, 없으면 같은 유형 공시 차입의 16~84% 분위(외화 차입은 같은 통화의 공시 가산금리 분포). 추정치이며 확정이 아니다.
        금리 ±1%p 시나리오는 대상 만기 안 차입의 차환 금리에만 적용, 그 뒤 만기인 변동금리 차입의 이자 변화는 미반영.
        {fx.length > 0 &&
          ` 외화 차입은 ${fx.map(([currency, f]) => `${currency} ${rate2(f.krw_per_unit)}원`).join(', ')}(${(fx[0][1].as_of ?? '').slice(5)} 기준) 환율로 원화로 바꿨고, 환위험 회피와 금리 헤지(스왑)는 반영하지 못했다.`}
        {withDps && ' 주가는 현재 주가와 연 배당의 비율을 그대로 둔 환산값이며 주가 전망을 제시하지 않는다.'}
      </p>

      <div className="disclosures">
        <AppliedUpdates applied={item.applied} />
        <Corrections corrected={item.corrected} />
        {newer.length > 0 && (
          <details className="disclosure">
            <summary>차입 목록 이후 새로 공시된 자금차입 {newer.length}건 (아직 확인하지 않아 계산에 반영하지 못함)</summary>
            <div className="dbody">
              <ul className="dlist">
                {newer.map((b, i) => (
                  <li key={i}>
                    <a href={b.url} target="_blank" rel="noreferrer">
                      {b.filed_at}
                    </a>{' '}
                    {b.amount_krw != null ? eok(b.amount_krw) : '금액 미확인'}
                    {b.maturity_date ? `, 만기 ${b.maturity_date}` : b.term_hint ? `, 공시 문구: ${b.term_hint}` : ', 만기 미정'}
                    {b.purpose && ` · ${b.purpose}`}
                    {b.rate_hint && ` · 공시 문구: ${b.rate_hint}`}
                    {b.correction && ' (정정)'}
                  </li>
                ))}
              </ul>
            </div>
          </details>
        )}
        <Loans item={item} />
        <Excluded item={item} />
      </div>
    </article>
  )
}

export default function Refinancing({ data, error, onRetry, defaultReitId }) {
  const [picked, setPicked] = useState(null)

  let body
  if (error) {
    body = <LoadError onRetry={onRetry}>차환 후 배당을 불러오지 못했다({error})</LoadError>
  } else if (data == null) {
    body = <Loading label="차환 후 배당을 불러오는 중" wide />
  } else if (!Array.isArray(data) || data.length === 0) {
    body = <Empty>아직 계산된 차환 후 배당이 없다</Empty>
  } else {
    // 고른 리츠가 없으면 맨 위 요약이 고른 리츠, 그것도 없으면 배당을 환산한 첫 리츠를 먼저 보여 준다.
    const exists = (id) => id != null && data.some((b) => b.reit_id === id)
    const selectedId = [picked, defaultReitId].find(exists) ?? (data.find(converts) ?? data[0]).reit_id
    const item = data.find((b) => b.reit_id === selectedId)
    body = (
      <>
        <div className="picker">
          <label className="field">
            리츠
            <select value={selectedId} onChange={(e) => setPicked(Number(e.target.value))}>
              {data.map((b) => (
                <option key={b.reit_id} value={b.reit_id}>
                  {`${b.reit}${converts(b) ? '' : ' (배당 환산 없음)'}`}
                </option>
              ))}
            </select>
          </label>
        </div>
        <Entry key={item.reit_id} item={item} />
      </>
    )
  }

  return <div className="refinancing">{body}</div>
}
