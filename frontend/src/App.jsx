import { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react'
import AskBox from './AskBox.jsx'
import { BRIEF_NOTICE, datelineItems, refinancingFinding, valuationFinding } from './findings.js'
import Refinancing from './Refinancing.jsx'
import Link from './Link.jsx'
import { usePath } from './route.js'
import { useApi } from './useApi.js'
import Valuation from './Valuation.jsx'
import { Loading } from './ui.jsx'

// 그래프 라이브러리(Cytoscape)가 커서 투자구조 쪽을 열 때 나누어 받는다.
const Ownership = lazy(() => import('./Ownership.jsx'))
// 근거 Q&A는 선택 기능이라 그 쪽을 열 때 나누어 받는다.
const Qa = lazy(() => import('./Qa.jsx'))

const SITE = '리츠 세컨드 오피니언'

// 화면의 네 쪽. 위쪽 메뉴, 홈의 안내, 쪽 아래의 이전/다음이 같은 목록을 쓴다.
// note는 여백 열에 싣는 정의와 주의 한 줄이고, desc는 홈에서 이 쪽이 무엇을 보여 주는지 한두 문장으로 알린다.
const PAGES = [
  {
    id: 'valuation',
    path: '/valuation',
    nav: '편입가 검증',
    title: '편입가 검증',
    note: '추정 범위 = 추정 × exp(±FSD). 교차검증 오차의 약 68%를 담도록 정한 폭.',
    desc: '리츠가 자산을 산 가격을 이 서비스의 추정 범위와 견줘, 범위 밖인 자산과 그 근거 공시를 확인.',
  },
  {
    id: 'refinancing',
    path: '/refinancing',
    nav: '차환 후 배당',
    title: '차환 후 배당',
    note: '1년 안에 만기가 오는 차입을 현재 금리로 차환한 경우. 모든 값은 추정치이며 확정이 아님.',
    desc: '1년 안에 만기가 오는 차입을 현재 금리로 갈아탔을 때 반기 배당이 얼마나 달라지는지 리츠별로 확인.',
  },
  {
    id: 'ownership',
    path: '/ownership',
    nav: '투자구조',
    title: '투자구조',
    note: '실질 지분 = 경로별 지분율을 곱한 값의 합.',
    desc: '리츠가 자산과 펀드를 거쳐 가진 지분의 연결을 그래프로 보고, 실질 지분을 확인.',
  },
  {
    id: 'qa',
    path: '/qa',
    nav: '근거 Q&A',
    title: '근거 Q&A',
    note: '근거는 공시 원문과 이 서비스의 계산 결과뿐. 답마다 근거 번호 첨부.',
    desc: '공시 원문 발췌를 근거로 묻고 답하기. 답마다 근거 번호를 달아 원문으로 이동.',
  },
]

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

// 한 쪽의 본문 틀. 제목(h1)과 정의 한 줄이 여백 열에, 내용이 본문 열에 놓인다.
function Section({ page, wide = false, children }) {
  return (
    <section id={page.id} className={`section${wide ? ' wide' : ''}`} aria-labelledby={`${page.id}-title`}>
      <header className="section-head">
        <h1 id={`${page.id}-title`}>{page.title}</h1>
        {page.note && <p className="section-note">{page.note}</p>}
      </header>
      <div className="section-body">{children}</div>
    </section>
  )
}

// 쪽 아래: 앞뒤 쪽으로 이어 준다. 첫 쪽의 앞은 홈이다.
function PageFlow({ index }) {
  const prev = index > 0 ? PAGES[index - 1] : null
  const next = PAGES[index + 1] ?? null
  return (
    <nav className="page-flow" aria-label="다른 화면">
      <Link to={prev ? prev.path : '/'} className="flow-prev">
        <span className="flow-label">{prev ? '이전' : '처음으로'}</span>
        <span className="flow-name">{prev ? prev.title : '홈'}</span>
      </Link>
      {next && (
        <Link to={next.path} className="flow-next">
          <span className="flow-label">다음</span>
          <span className="flow-name">{next.title}</span>
        </Link>
      )}
    </nav>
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

// 처음 온 사람을 위한 소개: 무엇을 하는 서비스인지, 낯선 용어, 색의 뜻을 결론보다 먼저 한 번 읽게 한다.
const TERMS = [
  { term: '리츠', def: '부동산에 투자해 얻은 수익을 배당하는 상장 회사' },
  { term: '편입가', def: '리츠가 자산을 사들인 가격. 이 서비스는 같은 자산의 추정 가치와 견줌' },
  { term: '추정 범위', def: '모델 추정치에 오차 폭을 더하고 뺀 구간. 밖이어도 편입가가 틀렸다는 판정은 아님' },
  { term: '차환', def: '만기가 오는 차입을 새 차입으로 갈아타는 일. 금리가 다르면 이자와 배당도 달라짐' },
]

function Intro() {
  return (
    <section className="intro" aria-label="이 서비스 소개">
      <p className="intro-lead">
        상장 리츠가 자산을 산 가격이 적정했는지, 1년 안에 만기가 오는 차입을 현재 금리로 갈아타면 배당이 얼마나 달라지는지를
        공시 자료로 다시 계산해 보여 주는 서비스.
      </p>
      <AskBox />
      <dl className="intro-terms">
        {TERMS.map((t) => (
          <div key={t.term}>
            <dt>{t.term}</dt>
            <dd>{t.def}</dd>
          </div>
        ))}
      </dl>
      <p className="intro-legend">
        읽는 법: 먹색은 공시에서 가져온 값, <span className="est">파랑</span>은 이 서비스의 추정, <span className="out">빨강</span>은 추정
        범위 밖.
      </p>
    </section>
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

// 홈 아래: 네 쪽이 각각 무엇을 보여 주는지 알리고 그 쪽으로 보낸다.
function PageList() {
  return (
    <nav className="home-pages" aria-labelledby="home-pages-title">
      <h2 id="home-pages-title">네 가지 화면</h2>
      <ol>
        {PAGES.map((p, i) => (
          <li key={p.id}>
            <Link to={p.path} className="home-page">
              <span className="home-page-no" aria-hidden="true">
                {i + 1}
              </span>
              <span className="home-page-name">{p.title}</span>
              <span className="home-page-go" aria-hidden="true">
                →
              </span>
              <span className="home-page-desc">{p.desc}</span>
            </Link>
          </li>
        ))}
      </ol>
    </nav>
  )
}

// 홈: 소개, 두 결론, 네 화면 안내. 두 결론은 편입가 검증과 차환 후 배당 데이터에서 만든다.
function Home() {
  const valuation = useApi('/api/valuation')
  const refinancing = useApi('/api/refinancing')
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

  return (
    <>
      <h1 className="sr-only">{SITE}</h1>
      <Intro />
      <Dateline items={dateline} loading={valuationState === 'loading' || refinancingState === 'loading'} />
      <Brief a={{ state: valuationState, finding: valuationBrief }} b={{ state: refinancingState, finding: refinancingBrief }} />
      <PageList />
    </>
  )
}

function ValuationPage() {
  const valuation = useApi('/api/valuation')
  return (
    <>
      <Section page={PAGES[0]}>
        <Valuation data={valuation.data} error={valuation.error} onRetry={valuation.reload} />
      </Section>
      <PageFlow index={0} />
    </>
  )
}

function RefinancingPage() {
  const refinancing = useApi('/api/refinancing')
  // 처음 보여 줄 리츠는 홈의 요약과 같은, 현재 금리 기준 변화가 가장 큰 곳이다.
  const defaultReitId = useMemo(
    () => (Array.isArray(refinancing.data) ? attempt(() => refinancingFinding(refinancing.data))?.reitId : undefined),
    [refinancing.data],
  )
  return (
    <>
      <Section page={PAGES[1]}>
        <Refinancing data={refinancing.data} error={refinancing.error} onRetry={refinancing.reload} defaultReitId={defaultReitId} />
      </Section>
      <PageFlow index={1} />
    </>
  )
}

function OwnershipPage() {
  return (
    <>
      <Section page={PAGES[2]} wide>
        <Suspense fallback={<Loading label="투자구조 그래프를 불러오는 중" />}>
          <Ownership />
        </Suspense>
      </Section>
      <PageFlow index={2} />
    </>
  )
}

function QaPage() {
  return (
    <>
      <Section page={PAGES[3]}>
        <Suspense fallback={<Loading label="근거 Q&A를 불러오는 중" />}>
          <Qa />
        </Suspense>
      </Section>
      <PageFlow index={3} />
    </>
  )
}

// 서버가 모르는 경로는 index.html로 오므로, 화면에서 알려 준다.
function NotFound() {
  return (
    <Section page={{ id: 'notfound', title: '찾을 수 없는 화면', note: '주소가 바뀌었거나 잘못 입력됨.' }} wide>
      <p>
        <Link to="/">홈으로</Link>
      </p>
    </Section>
  )
}

function View({ path }) {
  switch (path) {
    case '/':
      return <Home />
    case '/valuation':
      return <ValuationPage />
    case '/refinancing':
      return <RefinancingPage />
    case '/ownership':
      return <OwnershipPage />
    case '/qa':
      return <QaPage />
    default:
      return <NotFound />
  }
}

export default function App() {
  const path = usePath()
  const [api, setApi] = useState('checking')
  const mainRef = useRef(null)
  const shownPath = useRef(path)

  useEffect(() => {
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then((body) => setApi(body.status === 'ok' ? 'ok' : 'down'))
      .catch(() => setApi('down'))
  }, [])

  // 쪽이 바뀌면 제목을 바꾸고, 맨 위로 올리고, 본문으로 초점을 옮겨 읽기 프로그램이 새 쪽을 읽게 한다.
  useEffect(() => {
    const page = PAGES.find((p) => p.path === path)
    document.title = page ? `${page.title} · ${SITE}` : path === '/' ? SITE : `찾을 수 없는 화면 · ${SITE}`
    if (shownPath.current === path) return
    shownPath.current = path
    window.scrollTo({ top: 0, left: 0, behavior: 'instant' })
    mainRef.current?.focus({ preventScroll: true })
  }, [path])

  const state = API_STATES[api]

  return (
    <>
      <a className="skip-link" href="#main">
        본문으로 건너뛰기
      </a>
      <header className="topbar">
        <div className="topbar-inner">
          <p className="brand">
            <Link to="/" aria-current={path === '/' ? 'page' : undefined}>
              {SITE}
            </Link>
          </p>
          <nav className="nav" aria-label="화면">
            <ul>
              {PAGES.map((p) => (
                <li key={p.id}>
                  <Link to={p.path} aria-current={path === p.path ? 'page' : undefined}>
                    {p.nav}
                  </Link>
                </li>
              ))}
            </ul>
          </nav>
          <p className={`api-status ${state.tone}`} role="status">
            {api === 'down' ? `서버 ${state.text}` : ''}
          </p>
        </div>
      </header>

      <main id="main" className="page" ref={mainRef} tabIndex={-1}>
        <View path={path} />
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
