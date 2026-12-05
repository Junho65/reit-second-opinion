import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { BRIEF_NOTICE, datelineItems, refinancingFinding, valuationFinding } from './findings.js'
import Refinancing from './Refinancing.jsx'
import { useApi } from './useApi.js'
import Valuation from './Valuation.jsx'
import { Loading } from './ui.jsx'

// 그래프 라이브러리(Cytoscape)가 커서 화면을 열 때 바로 받지 않고, 이 구역이 필요할 때 나누어 받는다.
const Ownership = lazy(() => import('./Ownership.jsx'))
// 근거 Q&A는 선택 기능이라 마지막에 두고, 이 구역이 필요할 때 나누어 받는다.
const Qa = lazy(() => import('./Qa.jsx'))

// 화면의 네 구역. 위쪽 메뉴와 구역 제목이 같은 목록을 쓴다. note는 여백 열에 싣는 정의와 주의 한 줄이다.
const SECTIONS = [
  {
    id: 'valuation',
    nav: '편입가 검증',
    title: '편입가 검증',
    note: '추정 범위 = 추정 × exp(±FSD). 교차검증 오차의 약 68%를 담도록 정한 폭.',
  },
  {
    id: 'refinancing',
    nav: '차환 후 배당',
    title: '차환 후 배당',
    note: '1년 안에 만기가 오는 차입을 현재 금리로 차환한 경우. 모든 값은 추정치이며 확정이 아님.',
  },
  {
    id: 'ownership',
    nav: '투자구조',
    title: '투자구조',
    note: '실질 지분 = 경로별 지분율을 곱한 값의 합.',
  },
  {
    id: 'qa',
    nav: '근거 Q&A',
    title: '근거 Q&A',
    note: '근거는 공시 원문과 이 서비스의 계산 결과뿐. 답마다 근거 번호 첨부.',
  },
]
const IDS = SECTIONS.map((s) => s.id)

// 기준선: 보이는 위쪽 막대 바로 아래 24px. 윗선이 기준선 이하인 마지막 구역이 지금 구역이다(없으면 첫 구역).
// 쪽 맨 아래에서는 마지막 구역의 윗선이 기준선 아래에 걸려 영영 활성이 되지 못하므로 마지막 구역으로 본다.
function sectionAtLine() {
  const bar = document.querySelector('.topbar')
  const line = (bar ? bar.getBoundingClientRect().bottom : 0) + 24
  let current = IDS[0]
  for (const id of IDS) {
    const el = document.getElementById(id)
    if (el && el.getBoundingClientRect().top <= line) current = id
  }
  const doc = document.documentElement
  const scrollable = doc.scrollHeight > window.innerHeight + 4
  if (scrollable && window.innerHeight + window.scrollY >= doc.scrollHeight - 4) current = IDS[IDS.length - 1]
  return current
}

// 지금 화면 위쪽에 걸친 구역. 위쪽 메뉴에서 그 구역을 표시한다.
// 메뉴를 누르면 부드럽게 스크롤하는 동안 지나치는 구역으로 표시가 튀지 않도록 누른 구역을 붙들고 있다가,
// 도착했거나 스크롤이 250ms 멈추면 놓고 다시 잰다.
function useActiveSection() {
  const [active, setActive] = useState(IDS[0])
  const pin = useRef({ id: null, timer: 0, arm: () => {} })

  useEffect(() => {
    const st = pin.current
    let frame = 0
    const measure = () => {
      frame = 0
      const next = sectionAtLine()
      if (st.id && next !== st.id) return
      st.id = null
      setActive(next)
    }
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(measure)
    }
    st.arm = () => {
      clearTimeout(st.timer)
      st.timer = setTimeout(() => {
        st.id = null
        schedule()
      }, 250)
    }
    const onScroll = () => {
      if (st.id) st.arm()
      schedule()
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', schedule)
    // 데이터가 도착해 쪽 높이가 바뀔 때도 다시 잰다.
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(schedule) : null
    observer?.observe(document.body)
    schedule()
    return () => {
      cancelAnimationFrame(frame)
      clearTimeout(st.timer)
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', schedule)
      observer?.disconnect()
    }
  }, [])

  const pick = useCallback((id) => {
    pin.current.id = id
    pin.current.arm()
    setActive(id)
  }, [])

  return [active, pick]
}

const API_STATES = {
  ok: { tone: 'ok', text: '정상' },
  checking: { tone: '', text: '확인 중' },
  down: { tone: 'down', text: '연결 안 됨' },
}

// 요약 문장을 만드는 중 예상 밖의 데이터가 와도 쪽 전체가 무너지지 않게 한다.
function attempt(fn) {
  try {
    return fn()
  } catch {
    return null
  }
}

// 한쪽 데이터의 상태: 받는 중, 실패(또는 배열이 아님), 받음
function sideState({ data, error }) {
  if (error) return 'error'
  if (data == null) return 'loading'
  return Array.isArray(data) ? 'ready' : 'error'
}

function Section({ section, wide = false, children }) {
  return (
    <section id={section.id} className={`section${wide ? ' wide' : ''}`} aria-labelledby={`${section.id}-title`}>
      <header className="section-head">
        <h2 id={`${section.id}-title`}>{section.title}</h2>
        <p className="section-note">{section.note}</p>
      </header>
      <div className="section-body">{children}</div>
    </section>
  )
}

function Dateline({ items, loading }) {
  if (items.length > 0) {
    return (
      <p className="dateline meta-list">
        {items.map((text) => (
          <span key={text}>{text}</span>
        ))}
      </p>
    )
  }
  if (loading) {
    return (
      <p className="dateline" aria-hidden="true">
        <span className="sk" />
      </p>
    )
  }
  return null
}

function FindingA({ f }) {
  return (
    <div className="brief-a">
      <p className="kicker">편입가 검증</p>
      <p className="headline">
        {f.emphasis ? (
          <>
            {f.emphasis.before}
            <span className="out-count">{f.emphasis.text}</span>
            {f.emphasis.after}
          </>
        ) : (
          f.headline
        )}
      </p>
      {f.support && <p className="support">{f.support}</p>}
      {f.n > 0 && <p className="caveat">{f.caveat}</p>}
    </div>
  )
}

function FindingB({ f }) {
  return (
    <div className="brief-b">
      <p className="kicker">차환 후 배당 · {f.reit}</p>
      <p className="fig-line">
        <span className="sr-only">
          현재 {f.from}
          {f.unit}, 차환 후 {f.to}
          {f.unit}
        </span>
        <span className="fig" aria-hidden="true">
          {f.from}
          <span className="u">{f.unit}</span>
        </span>
        <span className="arrow" aria-hidden="true">
          →
        </span>
        <span className="fig" aria-hidden="true">
          {f.to}
          <span className="u">{f.unit}</span>
        </span>
      </p>
      <p className="basis">{f.rule}</p>
      <p className="support">{f.support}</p>
    </div>
  )
}

function FindingSkeleton({ variant }) {
  return (
    <div className={variant} aria-hidden="true">
      <span className="sk kicker" />
      <span className="sk head" />
      <span className="sk line" />
    </div>
  )
}

// 맨 위 요약: 결론을 먼저 쓴다. 받는 중에는 골격, 한쪽이 실패하면 있는 쪽만, 둘 다 없으면 그리지 않는다.
function Brief({ a, b }) {
  const showA = a.state === 'loading' || (a.state === 'ready' && a.finding)
  const showB = b.state === 'loading' || (b.state === 'ready' && b.finding)
  if (!showA && !showB) return null
  const loading = a.state === 'loading' || b.state === 'loading'
  return (
    <section className="brief" aria-label="요점" aria-busy={loading || undefined}>
      {loading && <span className="sr-only">요점을 불러오는 중</span>}
      <div className={`brief-cols${showA && showB ? '' : ' single'}`}>
        {showA && (a.state === 'loading' ? <FindingSkeleton variant="brief-a" /> : <FindingA f={a.finding} />)}
        {showB && (b.state === 'loading' ? <FindingSkeleton variant="brief-b" /> : <FindingB f={b.finding} />)}
      </div>
      <p className="brief-notice">{BRIEF_NOTICE}</p>
    </section>
  )
}

export default function App() {
  const [api, setApi] = useState('checking')
  const [active, pick] = useActiveSection()
  const valuation = useApi('/api/valuation')
  const refinancing = useApi('/api/refinancing')

  useEffect(() => {
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then((body) => setApi(body.status === 'ok' ? 'ok' : 'down'))
      .catch(() => setApi('down'))
  }, [])

  const valuationState = sideState(valuation)
  const refinancingState = sideState(refinancing)
  const valuationRows = valuationState === 'ready' ? valuation.data : null
  const refinancingRows = refinancingState === 'ready' ? refinancing.data : null
  const valuationBrief = useMemo(() => (valuationRows ? attempt(() => valuationFinding(valuationRows)) : null), [valuationRows])
  const refinancingBrief = useMemo(
    () => (refinancingRows ? attempt(() => refinancingFinding(refinancingRows)) : null),
    [refinancingRows],
  )
  const dateline = useMemo(() => attempt(() => datelineItems(valuationRows, refinancingRows)) ?? [], [valuationRows, refinancingRows])

  const state = API_STATES[api]
  const [valuationSection, refinancingSection, ownershipSection, qaSection] = SECTIONS

  return (
    <>
      <a className="skip-link" href="#main">
        본문으로 건너뛰기
      </a>
      <header className="topbar">
        <div className="topbar-inner">
          <p className="brand">
            <a href="#main">리츠 세컨드 오피니언</a>
          </p>
          <nav className="nav" aria-label="구역">
            <ul>
              {SECTIONS.map((s) => (
                <li key={s.id}>
                  <a href={`#${s.id}`} aria-current={active === s.id ? 'location' : undefined} onClick={() => pick(s.id)}>
                    {s.nav}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
          <p className={`api-status ${state.tone}`} role="status">
            {api === 'down' ? `서버 ${state.text}` : ''}
          </p>
        </div>
      </header>

      <main id="main" className="page">
        <h1 className="sr-only">리츠 세컨드 오피니언</h1>
        <Dateline items={dateline} loading={valuationState === 'loading' || refinancingState === 'loading'} />
        <Brief a={{ state: valuationState, finding: valuationBrief }} b={{ state: refinancingState, finding: refinancingBrief }} />

        <Section section={valuationSection}>
          <Valuation data={valuation.data} error={valuation.error} onRetry={valuation.reload} />
        </Section>
        <Section section={refinancingSection}>
          <Refinancing
            data={refinancing.data}
            error={refinancing.error}
            onRetry={refinancing.reload}
            defaultReitId={refinancingBrief?.reitId}
          />
        </Section>
        <Section section={ownershipSection} wide>
          <Suspense fallback={<Loading label="투자구조 그래프를 불러오는 중" />}>
            <Ownership />
          </Suspense>
        </Section>
        <Section section={qaSection}>
          <Suspense fallback={<Loading label="근거 Q&A를 불러오는 중" />}>
            <Qa />
          </Suspense>
        </Section>
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <p className="footer-label">고지 사항</p>
          <div className="footer-body">
            <p>{BRIEF_NOTICE}</p>
            <p>
              <strong>출처</strong>: 공시 원문과 주당 배당은 금융감독원 전자공시시스템(DART), 기준금리와 환율은 한국은행 ECOS, 외화
              기준금리는 뉴욕 연준(SOFR)·유럽중앙은행(EURIBOR)·영란은행(SONIA), 종가와 상장주식수는 공공데이터포털에서 가져왔다.
            </p>
            <p>
              <strong>AI 사용</strong>: 편입가 추정과 배당 범위는 학습된 모델과 정해진 계산식이 산출하며 AI 언어모델이 계산하지 않는다.
              일부 차입 조건(금리, 만기, 차입기관)은 AI(Claude)가 공시 원문에서 읽고 사람이 원문과 대조해 승인한 값이다. 근거 Q&A의
              답은 AI가 쓴다.
            </p>
            <p className="footer-status">서버 상태 {state.text}</p>
          </div>
        </div>
      </footer>
    </>
  )
}
