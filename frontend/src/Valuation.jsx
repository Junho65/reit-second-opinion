import { useMemo } from 'react'
import { priceRatio, sideOf, sortLedger } from './findings.js'
import { money, moneyParts, moneyRange, rangeOf } from './format.js'
import { Callout, Empty, LoadError, Loading } from './ui.jsx'
import './valuation.css'

// 01 편입가 검증: 자산마다 한 줄인 표. 모든 행이 같은 로그 축(편입가 ÷ 추정)과 같은 추정 범위 띠를 쓰므로,
// 범위 밖인 행만 띠 밖에 찍혀 눈에 띈다. 값은 모두 표 글자로도 적혀 있고, 그림은 요약을 aria-label로 가진다.

const isNum = (v) => typeof v === 'number' && Number.isFinite(v)
const positive = (v) => isNum(v) && v > 0

// 축의 반폭(로그). 표 안 모든 표시가 들어가도록 1.12배 여유를 두되 ×1.8 ~ ×4 사이로 묶는다.
const HALF_MIN = Math.log(1.8)
const HALF_MAX = Math.log(4)

// ---------- 계산 ----------

// 한 행의 표시 위치(추정 = 1배). 추정이 없거나 0 이하이면 그림을 그릴 수 없으므로 null.
// 띠는 저장된 range_low/high ÷ 추정으로 행마다 계산한다(모델 버전이 달라도 맞다).
function geometryOf(item) {
  const e = item.estimated_value
  if (!positive(e)) return null
  const ratio = priceRatio(item)
  const app = positive(item.appraisal_value) ? item.appraisal_value / e : null
  let lo = positive(item.range_low) ? item.range_low / e : null
  let hi = positive(item.range_high) ? item.range_high / e : null
  if (lo != null && hi != null && lo > hi) [lo, hi] = [hi, lo]
  return { ratio, app, lo, hi }
}

// 눈금: 반폭 안에 드는 0.5배, 추정(1), 2배. 반폭이 좁아 눈금이 둘 이하이면 0.7배, 1.4배로 바꾼다.
function ticksFor(half, raw) {
  const fits = (list) => list.filter((t) => Math.abs(Math.log(t)) <= 0.96 * half)
  const main = fits([0.25, 0.5, 1, 2, 4])
  const list = main.length >= 3 ? main : fits([0.7, 1, 1.4])
  return list.map((t) => ({ value: t, zero: t === 1, left: raw(t), label: t === 1 ? '추정' : `${t}배` }))
}

function buildModel(items) {
  const rows = sortLedger(items).map((item) => ({ item, geo: geometryOf(item) }))
  let widest = 0
  for (const { geo } of rows) {
    if (!geo) continue
    for (const x of [geo.ratio, geo.app, geo.lo, geo.hi]) if (x != null) widest = Math.max(widest, Math.abs(Math.log(x)))
  }
  const half = Math.min(HALF_MAX, Math.max(HALF_MIN, 1.12 * widest))
  const raw = (x) => 50 + (Math.log(x) / (2 * half)) * 100
  // 위치(%)는 2~98로 묶고, 묶였으면 edge가 1(오른쪽) 또는 -1(왼쪽)이다.
  const place = (x) => {
    const r = raw(x)
    return { at: Math.min(98, Math.max(2, r)), edge: r > 98 ? 1 : r < 2 ? -1 : 0 }
  }
  return { rows, axis: { place, ticks: ticksFor(half, raw) } }
}

// 상태 문구: 범위 밖이면 어느 쪽인지, 비교하지 않은 경우는 범위 밖이라고 하지 않는다.
// 판정이 아니라 비교 결과이므로 문구는 데이터에서만 만든다.
function statusOf(item) {
  if (item.acquisition_price == null) return { text: '편입가 없음', alert: false }
  if (item.within_range === false) {
    const side = isNum(item.range_low) && isNum(item.range_high) ? sideOf(item) : null
    return { text: `추정 범위 ${side ?? '밖'}`, alert: true }
  }
  if (item.within_range == null) return { text: '비교하지 않음', alert: false }
  if (item.needs_review) return { text: '추가 확인 필요', alert: true }
  return null
}

// 화면 읽기 프로그램용 요약: 그림이 보여 주는 값을 글로 적는다.
function plotLabel(item, geo, status) {
  const c = item.currency
  const parts = [`추정 ${money(item.estimated_value, c)}`]
  if (isNum(item.range_low) && isNum(item.range_high)) parts.push(`추정 범위 ${moneyRange(item.range_low, item.range_high, c)}`)
  if (item.acquisition_price != null) parts.push(`편입가 ${money(item.acquisition_price, c)}`)
  if (item.appraisal_value != null) parts.push(`감정가 ${money(item.appraisal_value, c)}`)
  if (geo.ratio != null) parts.push(`추정 대비 편입가 ${geo.ratio.toFixed(2)}배`)
  if (item.within_range === true) parts.push('추정 범위 안')
  else if (item.within_range === false) parts.push(status?.text ?? '추정 범위 밖')
  return parts.join(', ')
}

// 범위 한 줄: 숫자는 'a~b'(같으면 하나), 단위는 따로 둔다. { n: '4,962~9,979', u: '억 원' }
function rangeParts(low, high, currency) {
  if (!isNum(low) || !isNum(high)) return null
  const a = moneyParts(low, currency)
  const b = moneyParts(high, currency)
  return { n: rangeOf(a.n, b.n), u: a.u }
}

// 감정가가 추정 범위 밖이면 어느 쪽인지. 편입가처럼 판정이 아니라 비교 결과다.
function appraisalPlace(item) {
  if (item.appraisal_percentile == null) return null
  const place = `추정 기준 상위 ${item.appraisal_percentile.toFixed(0)}%`
  if (item.appraisal_within_range !== false) return place
  // 방향은 API가 반올림 전의 범위로 정한 appraisal_side를 먼저 쓴다(범위는 1억 원 단위로 반올림해 온다)
  let side = item.appraisal_side
  if (side == null) {
    if (!isNum(item.appraisal_value) || !isNum(item.range_high)) return place
    side = item.appraisal_value > item.range_high ? 'above' : 'below'
  }
  return `${place} · 추정 범위보다 ${side === 'above' ? '높다' : '낮다'}`
}

// ---------- 작은 부품 ----------

// 값이 없는 칸. 화면에는 '-', 읽기 프로그램에는 '없음'.
function Dash() {
  return (
    <>
      <span className="dash" aria-hidden="true">
        -
      </span>
      <span className="sr-only">없음</span>
    </>
  )
}

// 눈금 글자 줄. 위쪽 머리 칸과 모바일 축(.axis-m)이 같은 부품을 쓴다.
function AxisTicks({ ticks }) {
  return (
    <span className="ticks" aria-hidden="true">
      {ticks.map((t) => (
        <span key={t.value} className={t.zero ? 'zero' : undefined} style={{ left: `${t.left}%` }}>
          {t.label}
        </span>
      ))}
    </span>
  )
}

// 눈금 세로선. 칸 높이를 넘어 그려도 칸이 잘라 주므로 행마다 이어져 하나의 선으로 보인다.
function GridLines({ ticks }) {
  return ticks.map((t) => <i key={t.value} className={`gl${t.zero ? ' zero' : ''}`} style={{ left: `${t.left}%` }} />)
}

// 눈금 밖으로 나가 가장자리에 붙여 찍은 표시 옆의 » 또는 «.
function Edge({ at, side, app = false, alert = false }) {
  return (
    <span className={`edge ${side > 0 ? 'hi' : 'lo'}${app ? ' app' : ''}${alert ? ' out' : ''}`} style={{ left: `${at}%` }} aria-hidden="true">
      {side > 0 ? '»' : '«'}
    </span>
  )
}

// 행 안의 그림: 눈금선, 추정 범위 띠, 추정 세로선, 편입가 막대, 감정가 마름모.
// 범위 밖이면 편입가 막대와 수염(띠 가장자리에서 가격까지)만 빨강이다.
function Plot({ geo, axis, out, label }) {
  const price = geo.ratio != null ? axis.place(geo.ratio) : null
  const app = geo.app != null ? axis.place(geo.app) : null
  let band = null
  let whisker = null
  if (geo.lo != null && geo.hi != null) {
    const a = axis.place(geo.lo).at
    const b = axis.place(geo.hi).at
    band = { left: a, width: b - a }
    if (out && price) {
      if (price.at > b) whisker = { left: b, width: price.at - b }
      else if (price.at < a) whisker = { left: price.at, width: a - price.at }
    }
  }
  return (
    <div className="plot" role="img" aria-label={label}>
      <GridLines ticks={axis.ticks} />
      {band && <i className="mk band" style={{ left: `${band.left}%`, width: `${band.width}%` }} />}
      <i className="mk est" style={{ left: '50%' }} />
      {whisker && <i className="mk whisker" style={{ left: `${whisker.left}%`, width: `${whisker.width}%` }} />}
      {price && <i className={`mk buy${out ? ' out' : ''}`} style={{ left: `${price.at}%` }} />}
      {price && price.edge !== 0 && <Edge at={price.at} side={price.edge} alert={out} />}
      {app && <i className="mk app" style={{ left: `${app.at}%` }} />}
      {app && app.edge !== 0 && <Edge at={app.at} side={app.edge} app />}
    </div>
  )
}

function SourceLink({ source }) {
  const text = (
    <>
      {source.title}
      {source.filed_at && (
        <>
          , <span className="nw">{source.filed_at}</span>
        </>
      )}
    </>
  )
  // DART 원문 주소(http, https)만 링크로 연다.
  if (typeof source.url !== 'string' || !/^https?:\/\//i.test(source.url)) return text
  return (
    <a href={source.url} target="_blank" rel="noreferrer">
      {text}
    </a>
  )
}

function Fig({ label, children }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  )
}

// 근거와 세부 수치: 옛 카드의 모든 정보(소재지, 토지/건물, 위치, 감정가 의견, DART 원문, 원문 표기, 메모)를 담는다.
function Detail({ item, flagged }) {
  const c = item.currency
  const range = isNum(item.range_low) && isNum(item.range_high) ? moneyRange(item.range_low, item.range_high, c) : null
  const place = appraisalPlace(item)
  const hasLandBuilding = item.land_value != null || item.building_value != null
  const acq = item.acquisition_source
  const appraisal = item.appraisal_detail
  const opinions = appraisal?.opinions ?? []
  const source = appraisal?.source
  const named = source?.asset_name && source.asset_name !== item.asset_name ? source.asset_name : null

  return (
    <div className="detail-grid">
      <dl className="figs">
        {range && <Fig label="추정 범위">{range}</Fig>}
        {item.acquisition_price != null && (
          <Fig label="편입가">
            {money(item.acquisition_price, c)}
            {item.purchase_percentile != null && ` · 추정 기준 상위 ${item.purchase_percentile.toFixed(0)}%`}
          </Fig>
        )}
        {item.appraisal_value != null && (
          <Fig label="감정가">
            {money(item.appraisal_value, c)}
            {place && ` · ${place}`}
          </Fig>
        )}
        {hasLandBuilding && (
          <Fig label="토지 / 건물">
            {money(item.land_value, c)} / {money(item.building_value, c)}
          </Fig>
        )}
        {item.address && <Fig label="소재지">{item.address}</Fig>}
        {item.acquired_at && <Fig label="편입일">{item.acquired_at}</Fig>}
      </dl>
      {(acq || opinions.length > 0 || source) && (
        <dl className="figs">
          {acq && (
            <Fig label="편입가 출처">
              <SourceLink source={acq} />
            </Fig>
          )}
          {opinions.length > 0 && (
            <Fig label={`감정가${appraisal.method === 'mean' ? ` · ${opinions.length}곳 평균` : ''}`}>
              <ul>
                {opinions.map((o, i) => (
                  <li key={`${o.firm}-${i}`}>
                    {o.firm}
                    {o.side ? `(${o.side})` : ''} {money(o.value, c)}, <span className="nw">기준일 {o.as_of}</span>
                  </li>
                ))}
              </ul>
            </Fig>
          )}
          {source && (
            <Fig label="출처">
              <SourceLink source={source} />
            </Fig>
          )}
          {named && <Fig label="원문 표기">{named}</Fig>}
        </dl>
      )}
      {item.note && (
        <Callout tone={flagged ? 'warn' : 'info'}>
          <p>{item.note}</p>
        </Callout>
      )}
    </div>
  )
}

// 자산 하나: tbody 하나에 두 줄(그림이 있는 줄, 근거를 여는 줄). 모바일에서 블록 표시로 바뀌어도 표 의미가 남도록 role을 명시한다.
function LedgerRow({ item, geo, axis }) {
  const c = item.currency
  const status = statusOf(item)
  const out = item.within_range === false
  const flagged = out || Boolean(item.needs_review)
  const price = item.acquisition_price != null ? moneyParts(item.acquisition_price, c) : null
  const estimate = item.estimated_value != null ? moneyParts(item.estimated_value, c) : null
  const appraisal = item.appraisal_value != null ? moneyParts(item.appraisal_value, c) : null
  const range = rangeParts(item.range_low, item.range_high, c)
  const ratioEdge = geo?.ratio != null ? axis.place(geo.ratio).edge : 0

  return (
    <tbody role="rowgroup">
      <tr className="main" role="row">
        <th scope="row" role="rowheader">
          <h3>{item.asset_name}</h3>
          <p className="meta-list">
            {status && <span className={`flag${status.alert ? '' : ' quiet'}`}>{status.text}</span>}
            {item.reit && <span>{item.reit}</span>}
            {item.acquired_at && <span>편입 {item.acquired_at}</span>}
          </p>
        </th>
        <td className="num price" data-label="편입가" role="cell">
          {price ? (
            <>
              <b className="n">{price.n}</b>
              <span className="u">{price.u}</span>
            </>
          ) : (
            <Dash />
          )}
          {appraisal && (
            <small>
              감정가{' '}
              <span className="nw">
                {appraisal.n}
                <span className="u">{appraisal.u}</span>
              </span>
            </small>
          )}
        </td>
        <td className="num est" data-label="추정" role="cell">
          {estimate ? (
            <>
              <span className="v">{estimate.n}</span>
              <span className="u">{estimate.u}</span>
            </>
          ) : (
            <Dash />
          )}
          {range && (
            <small>
              <span className="nw">{range.n}</span> <span className="u">{range.u}</span>
            </small>
          )}
        </td>
        <td className="num ratio" data-label="편입가 ÷ 추정" role="cell">
          {geo?.ratio != null ? (
            <>
              <b className={`n${out ? ' out' : ''}`}>{geo.ratio.toFixed(2)}</b>
              <span className="u">배</span>
              {ratioEdge !== 0 && (
                <>
                  <span className="edge-text" aria-hidden="true">
                    {ratioEdge > 0 ? '»' : '«'}
                  </span>
                  <span className="sr-only">, 눈금 범위 밖</span>
                </>
              )}
            </>
          ) : (
            <Dash />
          )}
        </td>
        <td className={`plotcell${geo ? '' : ' none'}`} role="cell">
          {geo ? <Plot geo={geo} axis={axis} out={out} label={plotLabel(item, geo, status)} /> : <Dash />}
        </td>
      </tr>
      <tr className="detail" role="row">
        <td colSpan={4} role="cell">
          <details className="disclosure">
            <summary>근거와 세부 수치</summary>
            <Detail item={item} flagged={flagged} />
          </details>
        </td>
        <td className="plotfill" role="cell">
          <div className="plot gap" aria-hidden="true">
            {geo && <GridLines ticks={axis.ticks} />}
          </div>
        </td>
      </tr>
    </tbody>
  )
}

// 표 아래 한 번 나오는 키. 견본은 그래프와 같은 클래스(mk)를 쓰므로 그림과 어긋나지 않는다.
function Key() {
  return (
    <p className="key">
      <span className="key-item">
        <i className="mk buy" aria-hidden="true" />
        편입가
      </span>
      <span className="key-item">
        <i className="mk app" aria-hidden="true" />
        감정가
      </span>
      <span className="key-item">
        <i className="mk band" aria-hidden="true" />
        추정 범위
      </span>
      <span className="key-item">
        <i className="mk buy out" aria-hidden="true" />
        범위 밖
      </span>
      <span>가로축: 추정 대비 배수, 로그 눈금.</span>
    </p>
  )
}

// 표 위 한 줄: 어떤 자산을 추정하고 어떤 자산을 추정하지 않는지. 추정한 곳 수는 데이터에서 센다.
function Scope({ count }) {
  return (
    <p className="assume" style={{ marginTop: 0, marginBottom: '20px' }}>
      <span className="assume-label">추정 대상</span> 표본에 같은 건물의 행이 있는 국내 사무소 {count}곳. 그 밖의 편입
      자산(호텔, 소규모 상가, 구분소유 등)과 해외 자산은 같은 건물의 표본이 없어 미추정.
    </p>
  )
}

function Ledger({ model }) {
  const { rows, axis } = model
  return (
    <>
      <div className="table-wrap" role="region" aria-label="편입가 검증 표" tabIndex={0}>
        <div className="axis-m" aria-hidden="true">
          <span className="axis-title">편입가 ÷ 추정 · 로그 눈금</span>
          <AxisTicks ticks={axis.ticks} />
        </div>
        <table className="tbl ledger" role="table">
          <caption className="sr-only">자산별 편입가, 추정, 추정 대비 편입가</caption>
          <colgroup>
            <col style={{ width: '196px' }} />
            <col style={{ width: '128px' }} />
            <col style={{ width: '128px' }} />
            <col style={{ width: '68px' }} />
            <col />
          </colgroup>
          <thead role="rowgroup">
            <tr role="row">
              <th scope="col" role="columnheader">
                자산
              </th>
              <th scope="col" role="columnheader" className="num">
                편입가
              </th>
              <th scope="col" role="columnheader" className="num">
                추정
              </th>
              <th scope="col" role="columnheader" className="num">
                배수
              </th>
              <th scope="col" role="columnheader" className="axis">
                <span className="axis-title">편입가 ÷ 추정 · 로그 눈금</span>
                <AxisTicks ticks={axis.ticks} />
              </th>
            </tr>
          </thead>
          {rows.map(({ item, geo }) => (
            <LedgerRow key={item.asset_id ?? item.asset_name} item={item} geo={geo} axis={axis} />
          ))}
        </table>
      </div>
      <Key />
    </>
  )
}

export default function Valuation({ data, error, onRetry }) {
  const model = useMemo(() => (Array.isArray(data) && data.length > 0 ? buildModel(data) : null), [data])

  let body
  if (error) body = <LoadError onRetry={onRetry}>편입가 검증을 불러오지 못했다({error})</LoadError>
  else if (data == null) body = <Loading label="편입가 검증을 불러오는 중" cards={2} />
  else if (!model) body = <Empty>아직 계산된 추정 가치가 없다</Empty>
  else
    body = (
      <>
        <Scope count={model.rows.length} />
        <Ledger model={model} />
      </>
    )

  return <div className="valuation">{body}</div>
}
