import { useEffect, useState } from 'react'
import { Callout, Empty, Icon, LoadError, Loading } from './ui.jsx'

// 금액은 원화면 억 원, 그 밖의 통화는 백만 단위로 보여 준다. 숫자와 단위 사이는 줄이 바뀌지 않는 공백이다.
function money(value, currency) {
  if (value == null) return '-'
  if (!currency || currency === 'KRW') return `${Math.round(value / 1e8).toLocaleString('ko-KR')}억\u00a0원`
  return `${currency} ${Math.round(value / 1e6).toLocaleString('en-US')}M`
}

// 막대 아래 눈금용 짧은 표기(억, M).
function compact(value, currency) {
  if (!currency || currency === 'KRW') return `${Math.round(value / 1e8).toLocaleString('ko-KR')}억`
  return `${Math.round(value / 1e6).toLocaleString('en-US')}M`
}

// 화면 읽기 프로그램용 요약: 막대가 보여 주는 값을 글로 적는다.
function rangeSummary(item) {
  const c = item.currency
  const parts = [`추정 ${money(item.estimated_value, c)}`, `추정 범위 ${money(item.range_low, c)}~${money(item.range_high, c)}`]
  if (item.acquisition_price != null) parts.push(`편입가 ${money(item.acquisition_price, c)}`)
  if (item.appraisal_value != null) parts.push(`감정가 ${money(item.appraisal_value, c)}`)
  return parts.join(', ')
}

function RangeBar({ item }) {
  const marks = [item.range_low, item.range_high, item.estimated_value, item.acquisition_price, item.appraisal_value].filter(
    (v) => v != null,
  )
  const lo = Math.min(...marks) * 0.9
  const hi = Math.max(...marks) * 1.05
  const at = (v) => `${((v - lo) / (hi - lo)) * 100}%`

  return (
    <>
      <div className="range" role="img" aria-label={rangeSummary(item)}>
        <div className="range-band" style={{ left: at(item.range_low), width: `calc(${at(item.range_high)} - ${at(item.range_low)})` }} />
        <span className="mark estimate" style={{ left: at(item.estimated_value) }} title="추정" />
        {item.appraisal_value != null && <span className="mark appraisal" style={{ left: at(item.appraisal_value) }} title="감정가" />}
        {item.acquisition_price != null && <span className="mark purchase" style={{ left: at(item.acquisition_price) }} title="편입가" />}
      </div>
      <div className="range-scale" aria-hidden="true">
        <span style={{ left: at(item.range_low) }}>{compact(item.range_low, item.currency)}</span>
        <span style={{ left: at(item.range_high) }}>{compact(item.range_high, item.currency)}</span>
      </div>
    </>
  )
}

function Legend({ item }) {
  return (
    <p className="range-legend" aria-hidden="true">
      <span className="legend-item">
        <span className="key estimate" />
        추정
      </span>
      <span className="legend-item">
        <span className="key band" />
        추정 범위
      </span>
      {item.acquisition_price != null && (
        <span className="legend-item">
          <span className="key purchase" />
          편입가
        </span>
      )}
      {item.appraisal_value != null && (
        <span className="legend-item">
          <span className="key appraisal" />
          감정가
        </span>
      )}
    </p>
  )
}

// 카드 오른쪽 위의 상태. 색만으로 뜻을 전하지 않게 늘 글자를 함께 쓴다.
function Status({ item }) {
  if (item.needs_review)
    return (
      <span className="badge warn">
        <Icon name="alert" size={14} />
        추가 확인 필요
      </span>
    )
  // 비교하지 않은 경우(편입가가 없거나 비교할 수 없는 자산)는 범위 밖이라고 하지 않는다.
  if (item.within_range == null) return <span className="badge">{item.acquisition_price == null ? '편입가 없음' : '비교하지 않음'}</span>
  if (item.within_range)
    return (
      <span className="badge ok">
        <Icon name="check" size={14} />
        추정 범위 안
      </span>
    )
  return <span className="badge">추정 범위 밖</span>
}

// 감정가가 추정 범위 밖이면 어느 쪽인지. 편입가처럼 판정이 아니라 비교 결과다.
function appraisalPlace(item) {
  if (item.appraisal_percentile == null) return null
  const place = `추정 기준 상위 ${item.appraisal_percentile.toFixed(0)}%`
  if (item.appraisal_within_range !== false) return place
  return `${place} · 추정 범위보다 ${item.appraisal_value > item.range_high ? '높다' : '낮다'}`
}

// 감정가의 근거: 기관별 값과 기준일, 감정평가 표가 실린 문서(DART 원문).
function AppraisalSource({ item }) {
  const detail = item.appraisal_detail
  if (!detail) return null
  const opinions = detail.opinions
    .map((o) => `${o.firm}${o.side ? `(${o.side})` : ''} ${money(o.value, item.currency)}, 기준일 ${o.as_of}`)
    .join(' / ')
  const source = detail.source
  const named = source?.asset_name && source.asset_name !== item.asset_name ? `, 원문 이름 ${source.asset_name}` : ''
  return (
    <p className="meta">
      감정가{detail.method === 'mean' ? ` ${detail.opinions.length}곳 평균` : ''}: {opinions}.
      {source && (
        <>
          {' '}출처{' '}
          <a href={source.url} target="_blank" rel="noreferrer">
            {source.title}, <span className="nowrap">{source.filed_at}</span>
          </a>
          {named}
        </>
      )}
    </p>
  )
}

// 편입가의 근거: 이 자산의 편입을 알린 부동산 취득 공시(DART 원문).
function AcquisitionSource({ item }) {
  const source = item.acquisition_source
  if (!source) return null
  return (
    <p className="meta">
      편입가 출처{' '}
      <a href={source.url} target="_blank" rel="noreferrer">
        {source.title}
        {source.filed_at && (
          <>
            , <span className="nowrap">{source.filed_at}</span>
          </>
        )}
      </a>
    </p>
  )
}

function Card({ item }) {
  return (
    <article className={`card${item.needs_review ? ' review' : ''}`}>
      <header className="card-head">
        <div className="card-title">
          <h3>{item.asset_name}</h3>
          <p className="sub">
            {item.reit} · {item.address ?? '주소 없음'}
            {item.acquired_at && (
              <>
                {' · '}
                <span className="nowrap">편입 {item.acquired_at}</span>
              </>
            )}
          </p>
        </div>
        <Status item={item} />
      </header>
      <div className="chart">
        <RangeBar item={item} />
        <Legend item={item} />
      </div>
      <dl className="stats">
        <div>
          <dt>추정</dt>
          <dd>
            {money(item.estimated_value, item.currency)}
            <small>
              범위 {money(item.range_low, item.currency)} ~ {money(item.range_high, item.currency)}
            </small>
          </dd>
        </div>
        <div>
          <dt>편입가</dt>
          <dd>
            {money(item.acquisition_price, item.currency)}
            {item.purchase_percentile != null && <small>추정 기준 상위 {item.purchase_percentile.toFixed(0)}%</small>}
          </dd>
        </div>
        {item.appraisal_value != null && (
          <div>
            <dt>감정가</dt>
            <dd>
              {money(item.appraisal_value, item.currency)}
              {appraisalPlace(item) && <small>{appraisalPlace(item)}</small>}
            </dd>
          </div>
        )}
        <div>
          <dt>토지 / 건물</dt>
          <dd>
            {money(item.land_value, item.currency)} / {money(item.building_value, item.currency)}
          </dd>
        </div>
      </dl>
      {item.note && (
        <Callout tone={item.needs_review ? 'warn' : 'info'}>
          <p>{item.note}</p>
        </Callout>
      )}
      <AcquisitionSource item={item} />
      <AppraisalSource item={item} />
      <p className="card-foot">모델 {item.model_version}</p>
    </article>
  )
}

// 구역 맨 위의 한 줄 요약: 몇 곳을 봤고, 그중 범위 안과 추가 확인이 몇 곳인지.
function Summary({ items }) {
  const review = items.filter((i) => i.needs_review).length
  const within = items.filter((i) => !i.needs_review && i.within_range).length
  return (
    <ul className="summary" aria-label="편입가 검증 요약">
      <li>
        자산 <strong>{items.length}</strong>곳
      </li>
      <li className="ok">
        <Icon name="check" size={14} />
        추정 범위 안 <strong>{within}</strong>곳
      </li>
      {review > 0 && (
        <li className="warn">
          <Icon name="alert" size={14} />
          추가 확인 필요 <strong>{review}</strong>곳
        </li>
      )}
    </ul>
  )
}

export default function Valuation() {
  const [items, setItems] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch('/api/valuation')
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then(setItems)
      .catch((e) => setError(String(e)))
  }, [])

  if (error) return <LoadError>편입가 검증을 불러오지 못했다({error})</LoadError>
  if (items === null) return <Loading label="편입가 검증을 불러오는 중" cards={2} />
  if (items.length === 0) return <Empty>아직 계산된 추정 가치가 없다</Empty>

  return (
    <>
      <Summary items={items} />
      <div className="card-grid">
        {items.map((item) => (
          <Card key={item.asset_id} item={item} />
        ))}
      </div>
    </>
  )
}
