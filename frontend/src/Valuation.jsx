import { useEffect, useState } from 'react'

// 금액은 원화면 억 원, 그 밖의 통화는 백만 단위로 보여 준다.
function money(value, currency) {
  if (value == null) return '-'
  if (!currency || currency === 'KRW') return `${Math.round(value / 1e8).toLocaleString('ko-KR')}억 원`
  return `${currency} ${Math.round(value / 1e6).toLocaleString('en-US')}M`
}

function RangeBar({ item }) {
  const marks = [item.range_low, item.range_high, item.estimated_value, item.acquisition_price, item.appraisal_value].filter(
    (v) => v != null,
  )
  const lo = Math.min(...marks) * 0.9
  const hi = Math.max(...marks) * 1.05
  const at = (v) => `${((v - lo) / (hi - lo)) * 100}%`

  return (
    <div className="range" role="img" aria-label="추정 범위와 편입가, 감정가의 위치">
      <div className="range-band" style={{ left: at(item.range_low), width: `calc(${at(item.range_high)} - ${at(item.range_low)})` }} />
      <span className="mark estimate" style={{ left: at(item.estimated_value) }} title="추정" />
      {item.appraisal_value != null && <span className="mark appraisal" style={{ left: at(item.appraisal_value) }} title="감정가" />}
      {item.acquisition_price != null && <span className="mark purchase" style={{ left: at(item.acquisition_price) }} title="편입가" />}
    </div>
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
            {source.title}, {source.filed_at}
          </a>
          {named}
        </>
      )}
    </p>
  )
}

function Card({ item }) {
  return (
    <article className={`card${item.needs_review ? ' review' : ''}`}>
      <h2>{item.asset_name}</h2>
      <p className="sub">
        {item.reit} · {item.address ?? '주소 없음'}
        {item.acquired_at && ` · 편입 ${item.acquired_at}`}
      </p>
      <RangeBar item={item} />
      <Legend item={item} />
      <dl>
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
      <p className={item.needs_review ? 'verdict warn' : 'verdict'}>
        {item.note ?? (item.within_range ? '편입가가 추정 범위 안에 있다' : '편입가가 없어 비교하지 않았다')}
      </p>
      <AppraisalSource item={item} />
      <p className="meta">모델 {item.model_version}</p>
    </article>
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

  if (error) return <p>편입가 검증을 불러오지 못했다({error})</p>
  if (items === null) return <p>불러오는 중</p>
  if (items.length === 0) return <p>아직 계산된 추정 가치가 없다</p>

  return (
    <section className="cards">
      <h2>편입가 검증</h2>
      {items.map((item) => (
        <Card key={item.asset_id} item={item} />
      ))}
    </section>
  )
}
