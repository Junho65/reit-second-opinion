import { useEffect, useMemo, useState } from 'react'
import { Callout, Empty, LoadError, Loading } from './ui.jsx'

const won = (v) => (v == null ? '-' : `${Math.round(v).toLocaleString('ko-KR')}원`)
const eok = (v) => `${Math.round(v / 1e8).toLocaleString('ko-KR')}억\u00a0원`
const signedEok = (v) => `${v > 0 ? '+' : ''}${Math.round(v / 1e8).toLocaleString('ko-KR')}억`
const pct = (v) => `${v.toFixed(2)}%`
const rate2 = (v) => v.toLocaleString('ko-KR', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const periodName = (n) => ({ 1: '연', 2: '반기', 4: '분기' })[n] ?? '1회'

const KRW_BENCHMARKS = ['CD_91D', 'KTB_3Y', 'KTB_5Y']
const labels = {
  CD_91D: 'CD 91일',
  KTB_3Y: '국고채 3년',
  KTB_5Y: '국고채 5년',
  SOFR: 'SOFR',
  EURIBOR_3M: 'EURIBOR 3개월',
  SONIA: 'SONIA',
  MOR_3M: 'MOR 3개월',
  MOR_6M: 'MOR 6개월',
}

// 기준금리 값과 읽은 날. 월평균 값(EURIBOR)은 어느 달 평균인지, 기준일보다 앞선 값은 그 날짜를 같이 보여 준다.
function benchText(code, b, asOf) {
  const name = labels[code] ?? code
  if (b.monthly_average) return `${name} ${pct(b.value_pct)}(${b.as_of.slice(0, 7)} 월평균)`
  if (b.as_of !== asOf) return `${name} ${pct(b.value_pct)}(${b.as_of.slice(5)} 기준)`
  return `${name} ${pct(b.value_pct)}`
}

function scenarioLabel(shift) {
  if (shift === 0) return '현재 금리'
  return `금리 ${Math.abs(shift)}%p ${shift > 0 ? '추가 상승' : '하락'}`
}

// 시나리오마다 차환 후 배당 범위를 한 줄로, 현재 배당을 세로선으로 겹쳐 보여 준다.
function DividendBars({ item }) {
  const rows = item.scenarios.filter((s) => s.dps_low != null)
  if (rows.length === 0 || item.current_dps == null) return null
  const values = [item.current_dps, ...rows.flatMap((s) => [s.dps_low, s.dps_high])]
  const lo = Math.min(...values) * 0.9
  const hi = Math.max(...values) * 1.05
  const at = (v) => `${((v - lo) / (hi - lo)) * 100}%`
  // 화면 읽기 프로그램용 요약: 막대가 보여 주는 값을 글로 적는다.
  const summary = [
    `현재 배당 ${won(item.current_dps)}`,
    ...rows.map((s) => `${scenarioLabel(s.shift_pct)}일 때 차환 후 ${Math.round(s.dps_low)}~${Math.round(s.dps_high)}원`),
  ].join(', ')

  return (
    <div className="dps-bars" role="img" aria-label={summary}>
      {rows.map((s) => (
        <div className={`dps-row${s.shift_pct === 0 ? ' base' : ''}`} key={s.shift_pct}>
          <span className="dps-label">{scenarioLabel(s.shift_pct)}</span>
          <div className="dps-track">
            <div className="range-band" style={{ left: at(s.dps_low), width: `calc(${at(s.dps_high)} - ${at(s.dps_low)})` }} />
            <span className="mark purchase" style={{ left: at(item.current_dps) }} title="현재 배당" />
          </div>
          <span className="dps-value">
            {Math.round(s.dps_low)}~{Math.round(s.dps_high)}원
          </span>
        </div>
      ))}
      <p className="legend" aria-hidden="true">
        <span className="legend-item">
          <span className="swatch band" />
          차환 후 배당 범위
        </span>
        <span className="legend-item">
          <span className="swatch line" />
          현재 배당 {won(item.current_dps)}
        </span>
      </p>
    </div>
  )
}

function Scenarios({ item }) {
  const name = periodName(item.periods_per_year)
  return (
    <div className="table-wrap" role="region" aria-label="시나리오별 차환 후 배당" tabIndex={0}>
      <table className="scenarios">
        <thead>
          <tr>
            <th scope="col">시나리오</th>
            <th scope="col" className="num">연 이자 증가</th>
            <th scope="col" className="num">{name} 주당 배당</th>
            <th scope="col" className="num">주가 환산</th>
          </tr>
        </thead>
        <tbody>
          {item.scenarios.map((s) => (
            <tr key={s.shift_pct} className={s.shift_pct === 0 ? 'base' : undefined}>
              <th scope="row">{scenarioLabel(s.shift_pct)}</th>
              <td className="num">
                {signedEok(s.extra_interest_low)} ~ {signedEok(s.extra_interest_high)}
              </td>
              <td className="num">{s.dps_low == null ? '-' : `${Math.round(s.dps_low)} ~ ${Math.round(s.dps_high)}원`}</td>
              <td className="num">{s.price_low == null ? '-' : `${Math.round(s.price_low).toLocaleString('ko-KR')} ~ ${Math.round(s.price_high).toLocaleString('ko-KR')}원`}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function rateText(a) {
  if (a.rate_pct != null) return `금리 ${pct(a.rate_pct)}`
  if (a.benchmark && a.spread_pct != null) return `${a.benchmark} + ${pct(a.spread_pct)}`
  return '금리 미확정'
}

// 공시를 사람이 확인해 차입 목록에 반영한 내용: 덧붙인 차입과, 그 때문에 뺀 기존 차입.
function AppliedUpdates({ applied }) {
  const added = applied?.added ?? []
  const replaced = applied?.replaced ?? []
  if (added.length === 0 && replaced.length === 0) return null
  return (
    <details className="disclosure">
      <summary>
        공시를 확인해 반영한 차입 {added.length}건 · 그 때문에 뺀 기존 차입 {replaced.length}건
      </summary>
      <ul className="excluded">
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
            뺌: {r.name} {r.principal_krw != null ? eok(r.principal_krw) : ''} (만기 {r.maturity_date ?? '미정'}) →{' '}
            <a href={r.url} target="_blank" rel="noreferrer">
              {r.filed_at} 공시
            </a>
            의 {r.replaced_by ?? '새 차입'}이 대체
          </li>
        ))}
      </ul>
    </details>
  )
}

// 공시 원문을 다시 읽어 고친 차입(app.debt_corrections): 무엇을 채웠거나 왜 뺐는지와 그 근거 공시.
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
const DEBT_STATES = { current: '남아 있음', replaced: '다른 차입이 대신해 목록에서 뺌', repaid: '갚아서 목록에서 뺌' }
const exactPct = (v) => `${Number(v).toLocaleString('ko-KR', { minimumFractionDigits: 2, maximumFractionDigits: 4 })}%`

function fieldText(name, value) {
  const label = FIELD_LABELS[name] ?? name
  if (name === 'rate_pct' || name === 'spread_pct') return `${label} ${exactPct(value)}`
  if (name === 'rate_type') return `${label} ${RATE_TYPES[value] ?? value}`
  if (name === 'benchmark_index') return `${label} ${labels[value] ?? value}`
  return `${label} ${value}`
}

function correctionText(c) {
  if (c.kind === 'link') return `대신한 차입: ${c.fields.replaced_by}`
  if (c.kind === 'repaid') return `${c.fields.repaid_on}까지 갚음`
  // JSONB는 키 순서를 지키지 않으므로 항목은 FIELD_LABELS의 순서로 보여 준다.
  const names = [...Object.keys(FIELD_LABELS), ...Object.keys(c.fields)].filter((name, i, all) => name in c.fields && all.indexOf(name) === i)
  const parts = names.map((name) => fieldText(name, c.fields[name]))
  return parts.length > 0 ? `${parts.join(', ')} 채움` : '원문 확인(값은 그대로)'
}

// 값 없이 근거만 남긴 확인은 고친 것으로 세지 않는다(refi_batch의 경고 문구와 같은 기준).
const isChange = (c) => c.kind !== 'fill' || Object.keys(c.fields).length > 0

function Corrections({ corrected }) {
  if (!corrected?.length) return null
  const changed = corrected.filter((d) => d.corrections.some(isChange)).length
  const checked = corrected.length - changed
  const counts = [changed > 0 && `고침 ${changed}건`, checked > 0 && `값은 그대로 두고 확인만 ${checked}건`].filter(Boolean).join(', ')
  return (
    <details className="disclosure">
      <summary>
        공시 원문으로 다시 읽은 차입 {corrected.length}건 ({counts})
      </summary>
      <ul className="excluded">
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
                  {c.note && <small> {c.note}</small>}
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>
    </details>
  )
}

function Card({ item }) {
  // 연결 대상이 아닌 차입은 리츠 귀속 지분만큼만 계산에 들어가므로, 합계도 같은 기준으로 센다.
  const total = item.loans.reduce((sum, l) => sum + l.principal_krw * (l.share ?? 1), 0)
  const partial = item.loans.some((l) => l.share != null && l.share < 1)
  const base = item.scenarios.find((s) => s.shift_pct === 0) ?? item.scenarios[0]
  // 원화 기준금리는 늘 보여 주고, 외화 기준금리와 환율은 계산에 넣은 차입이 쓴 것만 보여 준다.
  const usedBenchmarks = new Set(item.loans.map((l) => l.benchmark))
  const bench = Object.entries(item.benchmarks).filter(([code]) => KRW_BENCHMARKS.includes(code) || usedBenchmarks.has(code))
  const usedCurrencies = new Set(item.loans.map((l) => l.currency).filter((c) => c && c !== 'KRW'))
  const fx = Object.entries(item.fx ?? {}).filter(([currency]) => usedCurrencies.has(currency))

  return (
    <article className="card">
      <header className="card-head">
        <div className="card-title">
          <h3>{item.reit}</h3>
          <p className="sub">
            <span className="nowrap">차입 공시 기준일 {item.snapshot_as_of ?? '없음(확인한 공시만)'}</span> ·{' '}
            <span className="nowrap">기준금리 {item.as_of}</span>
          </p>
        </div>
      </header>

      <dl className="stats">
        <div>
          <dt>현재 {periodName(item.periods_per_year)} 배당</dt>
          <dd>
            {item.current_dps == null ? '-' : won(item.current_dps)}
            {item.dps_period_end && <small>{item.dps_period_end} 결산</small>}
          </dd>
        </div>
        <div>
          <dt>차환 후 {periodName(item.periods_per_year)} 배당</dt>
          <dd>
            {base.dps_low == null ? '계산하지 않음' : `${Math.round(base.dps_low)} ~ ${Math.round(base.dps_high)}원`}
            <small>현재 금리 기준</small>
          </dd>
        </div>
        <div>
          <dt>연 이자 증가</dt>
          <dd>
            {signedEok(base.extra_interest_low)} ~ {signedEok(base.extra_interest_high)}
            <small>
              1년 안에 만기인 차입 {item.loans.length}건 · {eok(total)}
              {partial && ' (연결 대상이 아닌 차입은 리츠 귀속 지분만큼만)'}
            </small>
          </dd>
        </div>
      </dl>

      <DividendBars item={item} />
      <Scenarios item={item} />

      {item.notes.length > 0 && (
        <Callout tone="warn">
          {item.notes.length === 1 ? (
            <p>{item.notes[0]}</p>
          ) : (
            <ul>
              {item.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          )}
        </Callout>
      )}

      <AppliedUpdates applied={item.applied} />
      <Corrections corrected={item.corrected} />

      {item.newer_borrowings.length > 0 && (
        <details className="disclosure">
          <summary>
            차입 목록 이후 새로 공시된 자금차입 {item.newer_borrowings.length}건 (아직 확인하지 않아 계산에 반영하지 못함)
          </summary>
          <ul className="excluded">
            {item.newer_borrowings.map((b, i) => (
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
        </details>
      )}

      <p className="assume">
        <span className="assume-label">가정</span>
        만기 차입을 {bench.map(([code, b]) => benchText(code, b, item.as_of)).join(', ')} 기준에 가산금리를 더한 금리로 재조달.
        가산금리는 공시 값, 없으면 같은 유형 공시 차입의 16~84% 분위(외화 차입은 같은 통화의 공시 가산금리 분포). 추정치이며 확정이 아니다.
        {fx.length > 0 &&
          ` 외화 차입은 ${fx.map(([currency, f]) => `${currency} ${rate2(f.krw_per_unit)}원`).join(', ')}(${fx[0][1].as_of.slice(5)} 기준) 환율로 원화로 바꿨고, 환위험 회피와 금리 헤지(스왑)는 반영하지 못했다.`}
      </p>

      <details className="disclosure">
        <summary>계산에 넣은 차입 {item.loans.length}건</summary>
        <div className="table-wrap" role="region" aria-label="계산에 넣은 차입" tabIndex={0}>
          <table className="loans">
            <thead>
              <tr>
                <th scope="col">차입</th>
                <th scope="col" className="num">금액</th>
                <th scope="col" className="num">현재 금리</th>
                <th scope="col">차환 금리</th>
                <th scope="col">만기</th>
              </tr>
            </thead>
            <tbody>
              {item.loans.map((l, i) => {
                const bm = item.benchmarks[l.benchmark]
                const spread = l.spread_low_pct === l.spread_high_pct ? pct(l.spread_low_pct) : `${pct(l.spread_low_pct)}~${pct(l.spread_high_pct)}`
                const foreign = l.currency && l.currency !== 'KRW'
                const attributed = l.share != null && l.share < 1
                return (
                  <tr key={i}>
                    <td>
                      {l.name}
                      <small>
                        {l.rate_basis} · 가산금리: {l.spread_basis}
                      </small>
                      {l.benchmark_basis && l.benchmark_basis !== '공시된 기준금리' && <small>기준금리: {l.benchmark_basis}</small>}
                      {attributed && l.share_basis && <small>{l.share_basis}</small>}
                    </td>
                    <td className="num">
                      {eok(l.principal_krw)}
                      {foreign && l.principal_basis && <small>{l.principal_basis}</small>}
                      {attributed && (
                        <small>
                          리츠 귀속 {pct(l.share * 100)} → {eok(l.principal_krw * l.share)}
                        </small>
                      )}
                    </td>
                    <td className="num">{pct(l.current_rate_pct)}</td>
                    <td>
                      {labels[l.benchmark] ?? l.benchmark} {bm == null ? '' : pct(bm.value_pct)}
                      {bm?.monthly_average ? '(월평균)' : ''} + {spread}
                    </td>
                    <td>{l.maturity_date}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </details>

      {(item.excluded.length > 0 || item.not_due > 0 || item.already_matured > 0) && (
        <details className="disclosure">
          <summary>
            계산에서 뺀 차입 {item.excluded.length}건 · 1년보다 먼 만기 {item.not_due}건 · 이미 만기가 지난 {item.already_matured}건
          </summary>
          {item.excluded.length > 0 && (
            <ul className="excluded">
              {item.excluded.map((e, i) => (
                <li key={i}>
                  {e.name}
                  {e.principal_krw != null && ` (${eok(e.principal_krw)})`}: {e.reason}
                </li>
              ))}
            </ul>
          )}
          {item.already_matured > 0 && <p className="meta">이미 만기가 지난 차입은 공시 이후 갈아탔을 수 있어 넣지 않았다.</p>}
        </details>
      )}
    </article>
  )
}

export default function Refinancing() {
  const [items, setItems] = useState(null)
  const [error, setError] = useState(null)
  const [selected, setSelected] = useState(null)

  useEffect(() => {
    fetch('/api/refinancing')
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then((body) => {
        setItems(body)
        // 배당 환산이 되는 리츠 중 첫 번째를 먼저 보여 준다.
        const first = body.find((b) => b.scenarios.some((s) => s.dps_low != null)) ?? body[0]
        setSelected(first?.reit_id ?? null)
      })
      .catch((e) => setError(String(e)))
  }, [])

  const item = useMemo(() => items?.find((b) => b.reit_id === selected), [items, selected])

  if (error) return <LoadError>차환 후 배당을 불러오지 못했다({error})</LoadError>
  if (items === null) return <Loading label="차환 후 배당을 불러오는 중" wide />
  if (items.length === 0) return <Empty>아직 계산된 차환 후 배당이 없다</Empty>

  return (
    <div className="stack">
      <div className="toolbar">
        <label className="field">
          리츠
          <select value={selected ?? ''} onChange={(e) => setSelected(Number(e.target.value))}>
            {items.map((b) => (
              <option key={b.reit_id} value={b.reit_id}>
                {b.reit}
              </option>
            ))}
          </select>
        </label>
      </div>
      {item && <Card item={item} />}
    </div>
  )
}
