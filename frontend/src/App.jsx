import { Suspense, lazy, useEffect, useState } from 'react'
import Refinancing from './Refinancing.jsx'
import Valuation from './Valuation.jsx'
import { Icon, Loading } from './ui.jsx'

// 그래프 라이브러리(Cytoscape)가 커서 화면을 열 때 바로 받지 않고, 이 구역이 필요할 때 나누어 받는다.
const Ownership = lazy(() => import('./Ownership.jsx'))
// 근거 Q&A는 선택 기능이라 마지막에 두고, 이 구역이 필요할 때 나누어 받는다.
const Qa = lazy(() => import('./Qa.jsx'))

// 화면의 네 구역. 위쪽 메뉴와 구역 제목이 같은 목록을 쓴다.
const SECTIONS = [
  {
    id: 'valuation',
    nav: '편입가 검증',
    title: '편입가 검증',
    lead: '리츠가 자산을 산 값(편입가)과 감정가를, 이 서비스가 추정한 가치 범위와 한 축에 놓고 비교한다.',
  },
  {
    id: 'refinancing',
    nav: '차환 후 배당',
    title: '차환 후 배당 전망',
    lead: '1년 안에 만기가 오는 차입을 지금 금리로 갈아탔을 때 주당 배당이 어떻게 달라지는지 범위로 보여 준다.',
  },
  {
    id: 'ownership',
    nav: '투자구조',
    title: '투자구조 그래프',
    lead: '리츠에서 자리츠와 펀드를 거쳐 자산까지 이어지는 지분, 그리고 1년 안에 만기가 오는 차입이 있는 곳을 보여 준다.',
  },
  {
    id: 'qa',
    nav: '근거 Q&A',
    title: '근거 Q&A',
    lead: '공시 원문과 이 서비스의 계산 결과에서 근거를 찾아 답하고, 답마다 근거 번호를 붙인다.',
  },
]
const IDS = SECTIONS.map((s) => s.id)

// 지금 화면 위쪽에 걸친 구역. 위쪽 메뉴에서 그 구역을 표시한다.
function useActiveSection() {
  const [active, setActive] = useState(IDS[0])
  useEffect(() => {
    const visible = new Map()
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) visible.set(entry.target.id, entry.isIntersecting)
        const first = IDS.find((id) => visible.get(id))
        if (first) setActive(first)
      },
      { rootMargin: '-120px 0px -50% 0px' },
    )
    for (const id of IDS) {
      const el = document.getElementById(id)
      if (el) observer.observe(el)
    }
    return () => observer.disconnect()
  }, [])
  return active
}

const API_STATES = {
  ok: { tone: 'ok', text: '서버 정상' },
  checking: { tone: '', text: '서버 확인 중' },
  down: { tone: 'down', text: '서버 연결 안 됨' },
}

function Section({ section, children }) {
  return (
    <section id={section.id} className="section" aria-labelledby={`${section.id}-title`}>
      <header className="section-head">
        <h2 id={`${section.id}-title`}>{section.title}</h2>
        <p>{section.lead}</p>
      </header>
      {children}
    </section>
  )
}

export default function App() {
  const [api, setApi] = useState('checking')
  const active = useActiveSection()

  useEffect(() => {
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then((body) => setApi(body.status === 'ok' ? 'ok' : 'down'))
      .catch(() => setApi('down'))
  }, [])

  const state = API_STATES[api]
  const [valuation, refinancing, ownership, qa] = SECTIONS

  return (
    <>
      <a className="skip-link" href="#main">
        본문으로 건너뛰기
      </a>
      <header className="topbar">
        <div className="topbar-inner">
          <h1 className="brand">
            <a href="#main">
              <span className="brand-mark">
                <Icon name="building" size={18} />
              </span>
              리츠 세컨드 오피니언
            </a>
          </h1>
          <nav className="nav" aria-label="구역">
            <ul>
              {SECTIONS.map((s) => (
                <li key={s.id}>
                  <a href={`#${s.id}`} aria-current={active === s.id ? 'location' : undefined}>
                    {s.nav}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
          <p className={`api-status ${state.tone}`} role="status">
            <span className="dot" aria-hidden="true" />
            {state.text}
          </p>
        </div>
      </header>

      <main id="main" className="page">
        <p className="intro">
          상장 리츠 공시를 다시 읽어, 자산 편입가가 추정 가치 범위의 어디쯤인지와 만기가 오는 차입을 갈아탄 뒤 배당이 어떻게
          달라질지를 범위로 보여 준다. 수치마다 근거 공시를 붙인다.
        </p>
        <Section section={valuation}>
          <Valuation />
        </Section>
        <Section section={refinancing}>
          <Refinancing />
        </Section>
        <Section section={ownership}>
          <Suspense fallback={<Loading label="투자구조 그래프를 불러오는 중" wide />}>
            <Ownership />
          </Suspense>
        </Section>
        <Section section={qa}>
          <Suspense fallback={<Loading label="근거 Q&A를 불러오는 중" wide />}>
            <Qa />
          </Suspense>
        </Section>
      </main>

      <footer className="footer">
        <p>화면의 추정치는 확정된 값이 아니며 투자 권유가 아니다.</p>
        <p>
          출처: 공시 원문과 주당 배당은 금융감독원 전자공시시스템(DART), 기준금리와 환율은 한국은행 ECOS, 외화 기준금리는 뉴욕
          연준(SOFR)·유럽중앙은행(EURIBOR)·영란은행(SONIA), 종가와 상장주식수는 공공데이터포털에서 가져왔다.
        </p>
        <p>
          AI 사용: 편입가 추정과 배당 범위는 학습된 모델과 정해진 계산식이 산출하며 AI 언어모델이 계산하지 않는다. 일부 차입
          조건(금리, 만기, 차입기관)은 AI(Claude)가 공시 원문에서 읽고 사람이 원문과 대조해 승인한 값이다. 근거 Q&A의 답은 AI가
          쓴다.
        </p>
      </footer>
    </>
  )
}
