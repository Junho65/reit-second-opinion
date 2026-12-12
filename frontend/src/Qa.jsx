import { memo, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import './qa.css'
import { MAX_HISTORY_TURNS, MAX_QUESTION, SCOPE, buildHistory, examplesFor, notReadyNotice } from './qaShared.js'

// 근거 Q&A(선택 기능). POST /api/qa가 보내는 SSE를 읽어 대화로 보여 준다. 이벤트 약속은 backend/app/qa/__init__.py에 있다.

const KINDS = {
  disclosure: { label: '공시', own: false },
  valuation: { label: '서비스 계산, 편입가 검증', own: true },
  refinancing: { label: '서비스 계산, 차환 후 배당', own: true },
  // 지분 구조: 공시 표를 정수 %로 반올림하고 경로를 곱해 더한 값이라 서비스 계산으로 칠하고, 근거 공시 링크를 함께 둔다
  ownership: { label: '서비스 계산, 지분 구조', own: true },
}

// [S2], [S1, S3]처럼 쓴 근거 표시. 앞의 공백은 칩 앞 간격으로 대신하므로 함께 잡는다.
const MARKER = /[ \t]*\[(S\d+(?:\s*[,，;、]\s*S\d+)*)\]/g
const MARKER_SPLIT = /\s*[,，;、]\s*/
const BOLD = /\*\*([^*\n]+?)\*\*/g

// <sse-parser>
// 응답 본문(SSE)을 읽어 `data:` 줄의 JSON을 하나씩 onEvent에 넘긴다.
// 읽기 단위가 이벤트나 UTF-8 글자 중간에서 끊겨도 이어 붙여 처리하고, 모르는 줄이나 깨진 JSON은 건너뛴다.
async function readEvents(body, onEvent) {
  const reader = body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''
  const handle = (block) => {
    const data = []
    for (const line of block.split('\n')) {
      if (line.startsWith('data:')) data.push(line.slice(line.startsWith('data: ') ? 6 : 5))
    }
    if (data.length === 0) return
    let event
    try {
      event = JSON.parse(data.join('\n'))
    } catch {
      return
    }
    if (event && typeof event === 'object' && typeof event.type === 'string') onEvent(event)
  }
  const drain = () => {
    for (;;) {
      const at = buffer.indexOf('\n\n')
      if (at < 0) return
      handle(buffer.slice(0, at))
      buffer = buffer.slice(at + 2)
    }
  }
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, '\n')
    drain()
  }
  buffer = (buffer + decoder.decode()).replace(/\r\n/g, '\n')
  drain()
  if (buffer.trim()) handle(buffer)
}
// </sse-parser>

const str = (v) => (typeof v === 'string' && v.trim() ? v : null)

// DART 같은 http(s) 주소만 링크로 쓴다. javascript: 같은 주소는 버린다.
function safeUrl(v) {
  if (typeof v !== 'string') return null
  try {
    const url = new URL(v)
    return url.protocol === 'https:' || url.protocol === 'http:' ? url.href : null
  } catch {
    return null
  }
}

function toSource(raw) {
  if (!raw || typeof raw !== 'object') return null
  const id = str(raw.id)
  if (!id) return null
  return {
    id,
    kind: str(raw.kind),
    title: str(raw.title) ?? id,
    section: str(raw.section),
    quote: str(raw.quote),
    url: safeUrl(raw.url),
    filedAt: str(raw.filed_at),
  }
}

// 도구에 넘긴 입력을 한 줄로 줄인다(예: 롯데리츠, 차환 배당).
function toolDetail(input) {
  if (!input || typeof input !== 'object') return null
  const parts = Object.values(input)
    .filter((v) => (typeof v === 'string' && v.trim()) || typeof v === 'number')
    .slice(0, 2)
    .map(String)
  return parts.length > 0 ? parts.join(', ') : null
}

const newTurn = (id, question, scope) => ({
  id,
  question,
  scope,
  status: 'streaming', // streaming, done, error, stopped, interrupted
  steps: [],
  text: '',
  sources: null, // sources 이벤트가 오기 전에는 null
  warnings: [],
  notice: null,
  blocked: null,
  error: null,
})

function applyEvent(turn, ev) {
  switch (ev.type) {
    case 'tool': {
      const id = String(ev.id ?? `t${turn.steps.length + 1}`)
      if (turn.steps.some((s) => s.id === id)) return turn
      const step = { id, label: str(ev.label) ?? str(ev.name) ?? '도구 호출', detail: toolDetail(ev.input), state: 'running', summary: null }
      return { ...turn, steps: [...turn.steps, step] }
    }
    case 'tool_result':
      return {
        ...turn,
        steps: turn.steps.map((s) => (s.id === String(ev.id) ? { ...s, state: ev.ok === false ? 'failed' : 'done', summary: str(ev.summary) } : s)),
      }
    case 'text':
      return typeof ev.delta === 'string' ? { ...turn, text: turn.text + ev.delta } : turn
    case 'sources': {
      const seen = new Set()
      const items = (Array.isArray(ev.items) ? ev.items : []).map(toSource).filter((s) => s && !seen.has(s.id) && seen.add(s.id))
      return { ...turn, sources: items }
    }
    case 'warnings':
      return { ...turn, warnings: (Array.isArray(ev.items) ? ev.items : []).map(str).filter(Boolean) }
    case 'notice':
      return { ...turn, notice: str(ev.text) }
    case 'blocked':
      return { ...turn, blocked: str(ev.text) ?? '이 질문에는 답하지 않는다.' }
    case 'done':
      return { ...turn, status: 'done' }
    case 'error':
      return { ...turn, status: 'error', error: { message: str(ev.message) ?? '답을 만들지 못했다.', code: str(ev.code) } }
    default:
      return turn // start와 모르는 이벤트는 화면에 쓰지 않는다.
  }
}

function turnsReducer(turns, action) {
  switch (action.type) {
    case 'ask':
      return [...turns, newTurn(action.id, action.question, action.scope)]
    case 'event':
      return turns.map((t) => (t.id === action.id ? applyEvent(t, action.event) : t))
    case 'end':
      // done이나 error 없이 끝난 경우(중단 버튼, 연결 끊김)만 상태를 바꾼다.
      return turns.map((t) => (t.id === action.id && t.status === 'streaming' ? { ...t, status: action.status } : t))
    case 'clear':
      return turns.some((t) => t.status === 'streaming') ? turns : []
    default:
      return turns
  }
}

// 한 번의 질문. 이벤트는 dispatch로 넘기고, 끝나면 (중단이든 끊김이든) 스스로 정리한다.
// history는 같은 대화의 앞선 질문과 답(buildHistory). 후속 질문이 무엇을 가리키는지 서버가 알게 한다.
async function stream({ id, question, reitId, history, signal, dispatch }) {
  const emit = (event) => dispatch({ type: 'event', id, event })
  try {
    const res = await fetch('/api/qa', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({ question, reit_id: reitId, history }),
      signal,
    })
    if (!res.ok || !res.body) {
      const body = await res.json().catch(() => null)
      const detail = typeof body?.detail === 'string' ? body.detail : null
      emit({ type: 'error', message: detail ?? `서버가 오류로 답했다(${res.status}).`, code: res.status === 429 ? 'daily_limit' : null })
      return
    }
    await readEvents(res.body, emit)
    dispatch({ type: 'end', id, status: 'interrupted' })
  } catch {
    if (signal.aborted) dispatch({ type: 'end', id, status: 'stopped' })
    else emit({ type: 'error', message: '서버와 연결이 끊겨 답을 끝까지 받지 못했다.' })
  }
}

const isLimit = (error) => error.code === 'daily_limit' || /한도|daily|limit/i.test(error.message)

// 근거 번호 매기기: 본문에 처음 나온 순서대로 1, 2, ... known이 null이면(근거 목록 도착 전) 나온 표시를 모두 센다.
function citeOrder(text, known) {
  const order = new Map()
  for (const m of text.matchAll(MARKER)) {
    for (const id of m[1].split(MARKER_SPLIT)) {
      if ((known === null || known.has(id)) && !order.has(id)) order.set(id, order.size + 1)
    }
  }
  return order
}

// 스트리밍 중 아직 닫히지 않은 "[S", "**굵" 같은 토막은 감춰 깜박이지 않게 한다.
function visibleText(text, streaming) {
  if (!streaming) return text
  let out = text.replace(/\[(?:S[\d\s,，;、S]*)?$/, '')
  if ((out.match(/\*\*/g) ?? []).length % 2 === 1) {
    const at = out.lastIndexOf('**')
    out = out.slice(0, at) + out.slice(at + 2)
  }
  return out
}

// 글을 React 요소로 바꾼다. HTML로 해석하지 않고, **굵게**와 근거 표시만 다룬다.
// 근거 목록에 없는 번호([S9] 등)는 칩으로 만들지 않고 지운다.
function Rich({ text, order, pending, onCite }) {
  // piece는 text의 base번째 글자부터의 토막이다. key는 글에서의 위치로 만들어 따로 세지 않는다.
  const marked = (piece, base) => {
    const nodes = []
    let last = 0
    for (const m of piece.matchAll(MARKER)) {
      if (m.index > last) nodes.push(piece.slice(last, m.index))
      m[1].split(MARKER_SPLIT).forEach((id, i) => {
        const n = order.get(id)
        if (!n) return
        const key = `c${base + m.index}-${i}`
        nodes.push(
          pending ? (
            <span key={key} className="qa-cite pending" aria-hidden="true">
              {n}
            </span>
          ) : (
            <button key={key} type="button" className="qa-cite" aria-label={`근거 ${n} 보기`} onClick={() => onCite(n)}>
              {n}
            </button>
          ),
        )
      })
      last = m.index + m[0].length
    }
    if (last < piece.length) nodes.push(piece.slice(last))
    return nodes
  }
  const out = []
  let last = 0
  for (const m of text.matchAll(BOLD)) {
    if (m.index > last) out.push(...marked(text.slice(last, m.index), last))
    out.push(<strong key={`b${m.index}`}>{marked(m[1], m.index + 2)}</strong>)
    last = m.index + m[0].length
  }
  if (last < text.length) out.push(...marked(text.slice(last), last))
  return out
}

function SourceItem({ source, n, flash, itemRef }) {
  const [open, setOpen] = useState(false)
  const [clipped, setClipped] = useState(false) // 3줄로 줄인 인용이 실제로 잘렸을 때만 "더 보기"를 둔다
  const quoteRef = useRef(null)
  const kind = KINDS[source.kind]
  const meta = [source.section, source.filedAt && `${source.filedAt} 공시`].filter(Boolean).join(', ')
  useEffect(() => {
    const el = quoteRef.current
    if (!el) return undefined
    const watch = new ResizeObserver(() => {
      if (el.scrollHeight > el.clientHeight + 1) setClipped(true)
    })
    watch.observe(el)
    return () => watch.disconnect()
  }, [source.quote])

  return (
    <li className={`qa-src${flash ? ' flash' : ''}${n ? '' : ' plain'}`} ref={itemRef} tabIndex={-1}>
      {n && (
        <span className="qa-num" aria-hidden="true">
          {n}
        </span>
      )}
      <div className="qa-src-body">
        <p className="qa-src-title">
          {n && <span className="sr-only">근거 {n}: </span>}
          {source.title}
        </p>
        <p className="qa-src-meta">
          <span className={`qa-kind${kind?.own ? ' own' : ''}`}>{kind?.label ?? '자료'}</span>
          {meta && <span>{meta}</span>}
        </p>
        {source.quote && (
          <blockquote ref={quoteRef} className={open ? undefined : 'clamp'}>
            {source.quote}
          </blockquote>
        )}
        {(clipped || open) && (
          <button type="button" className="qa-link" aria-expanded={open} onClick={() => setOpen(!open)}>
            {open ? '접기' : '원문 더 보기'}
          </button>
        )}
        {source.url ? (
          <a className="qa-src-link" href={source.url} target="_blank" rel="noopener noreferrer">
            DART에서 공시 원문 보기
          </a>
        ) : (
          kind?.own && <p className="qa-src-own">이 서비스가 자체로 계산한 값이라 공시 원문 링크는 없다.</p>
        )}
      </div>
    </li>
  )
}

function Steps({ steps, live }) {
  return (
    <ul className="qa-steps" aria-label="진행 단계">
      {steps.map((s) => {
        // 결과 없이 답이 끝났다면 계속 도는 표시를 두지 않는다.
        const state = s.state === 'running' && !live ? 'failed' : s.state
        return (
          <li key={s.id} className={`qa-step ${state}`}>
            <span className="qa-step-dot" aria-hidden="true" />
            <span className="qa-step-label">
              {state === 'running' ? `${s.label} 중...` : state === 'failed' && !s.summary ? `${s.label}: 결과를 받지 못했다` : s.label}
            </span>
            {state !== 'running' && s.summary && <span className="qa-step-sum">{s.summary}</span>}
            {s.detail && <span className="qa-step-detail">{s.detail}</span>}
          </li>
        )
      })}
    </ul>
  )
}

const Turn = memo(function Turn({ turn }) {
  const streaming = turn.status === 'streaming'
  const itemRefs = useRef({})
  const [flash, setFlash] = useState(null)

  // 근거 목록이 오기 전에는 표시를 모두 "대기" 칩으로 두고, 목록이 오면 목록에 있는 번호만 칩이 된다.
  const known = useMemo(() => (turn.sources ? new Set(turn.sources.map((s) => s.id)) : streaming ? null : new Set()), [turn.sources, streaming])
  const text = visibleText(turn.text, streaming)
  const order = useMemo(() => citeOrder(text, known), [text, known])

  const cited = useMemo(() => {
    const byId = new Map((turn.sources ?? []).map((s) => [s.id, s]))
    return [...order].map(([id, n]) => ({ n, source: byId.get(id) })).filter((c) => c.source)
  }, [turn.sources, order])
  const uncited = (turn.sources ?? []).filter((s) => !order.has(s.id))

  useEffect(() => {
    if (!flash) return undefined
    const timer = setTimeout(() => setFlash(null), 1800)
    return () => clearTimeout(timer)
  }, [flash])

  const onCite = (n) => {
    const el = itemRefs.current[n]
    if (!el) return
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    el.scrollIntoView({ block: 'nearest', behavior: calm ? 'auto' : 'smooth' })
    el.focus({ preventScroll: true })
    setFlash({ n })
  }

  const stillRunning = turn.steps.some((s) => s.state === 'running')
  const showWait = streaming && !turn.text && !turn.blocked && !stillRunning
  const limit = turn.error && isLimit(turn.error)

  return (
    <article className="qa-turn" aria-busy={streaming}>
      <div className="qa-q">
        {turn.scope && <span className="qa-scope">{turn.scope} 기준</span>}
        <p>{turn.question}</p>
      </div>
      <div className="qa-a">
        {turn.steps.length > 0 && <Steps steps={turn.steps} live={streaming} />}

        <div className="qa-body" aria-live="polite">
          {turn.blocked && (
            <div className="qa-blocked">
              <strong>이 질문에는 답하지 않는다</strong>
              <p>{turn.blocked}</p>
            </div>
          )}
          {text && (
            <p className="qa-text">
              <Rich text={text} order={order} pending={known === null} onCite={onCite} />
            </p>
          )}
          {showWait && <p className="qa-wait">답을 준비하는 중...</p>}
        </div>

        {turn.status === 'stopped' && <p className="qa-muted-line">답변을 중단했다. 받은 부분까지만 보여 주며, 근거 번호는 답을 끝까지 받아야 확인할 수 있다.</p>}
        {turn.status === 'interrupted' && <p className="qa-muted-line">응답이 끝나기 전에 연결이 닫혔다. 받은 부분까지만 보여 준다.</p>}

        {turn.error && (
          <div className={`qa-error${limit ? ' limit' : ''}`} role="alert">
            <strong>{limit ? '사용 한도에 도달했다' : '답을 만들지 못했다'}</strong>
            <p>{turn.error.message}</p>
          </div>
        )}

        {turn.warnings.length > 0 && (
          <div className="qa-warn" role="note">
            <strong>확인이 필요한 점</strong>
            <ul>
              {turn.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        {cited.length > 0 && (
          <section className="qa-sources" aria-label="근거">
            <h3>근거</h3>
            <ol>
              {cited.map(({ n, source }) => (
                <SourceItem
                  key={source.id}
                  source={source}
                  n={n}
                  flash={flash?.n === n}
                  itemRef={(el) => {
                    itemRefs.current[n] = el
                  }}
                />
              ))}
            </ol>
          </section>
        )}

        {uncited.length > 0 && (
          <details className="qa-more disclosure">
            <summary>답에 번호로 인용되지 않은 자료 {uncited.length}건</summary>
            <ul className="qa-sources-plain">
              {uncited.map((source) => (
                <SourceItem key={source.id} source={source} n={null} flash={false} itemRef={null} />
              ))}
            </ul>
          </details>
        )}

        {turn.notice && <p className="qa-notice">{turn.notice}</p>}
      </div>
    </article>
  )
})

// url의 JSON을 한 번 읽는다. 실패하면 null이다(화면에 오류를 띄우지 않는다).
function useJson(url) {
  const [result, setResult] = useState({ url: null, data: null })
  useEffect(() => {
    let live = true
    fetch(url)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => live && setResult({ url, data }))
      .catch(() => live && setResult({ url, data: null }))
    return () => {
      live = false
    }
  }, [url])
  return result.url === url ? result.data : null
}

// 홈의 질문 칸에서 온 질문은 주소의 q로 들어온다(/qa?q=...). 처음 한 번만 쓰고 주소에서 지운다.
function questionFromUrl() {
  const q = new URLSearchParams(window.location.search).get('q')?.trim()
  return q ? q.slice(0, MAX_QUESTION) : null
}

export default function Qa() {
  const status = useJson('/api/qa/status')
  const reits = useJson('/api/graph')
  const [turns, dispatch] = useReducer(turnsReducer, [])
  const [fromUrl] = useState(questionFromUrl)
  const [draft, setDraft] = useState(fromUrl ?? '')
  const askedFromUrl = useRef(false)
  const [reitId, setReitId] = useState(null) // null이면 리츠를 정하지 않은 "전체"
  const abortRef = useRef(null)
  const nextId = useRef(1)
  const logRef = useRef(null)
  const inputRef = useRef(null)
  const stick = useRef(true) // 사용자가 맨 아래를 보고 있을 때만 새 글을 따라 내려간다

  const busy = turns.some((t) => t.status === 'streaming')
  const notice = notReadyNotice(status)
  const notReady = notice !== null
  const reitList = Array.isArray(reits) ? reits.filter((r) => r && typeof r.reit_id === 'number' && typeof r.reit === 'string') : []
  const reitName = reitList.find((r) => r.reit_id === reitId)?.reit ?? null
  const canSend = draft.trim() !== '' && !busy && !notReady

  useEffect(() => {
    const el = logRef.current
    if (el && stick.current) el.scrollTop = el.scrollHeight
  }, [turns])

  useEffect(
    () => () => {
      abortRef.current?.abort()
    },
    [],
  )

  const ask = (question) => {
    if (!question || busy || notReady || abortRef.current) return
    const id = nextId.current++
    const controller = new AbortController()
    abortRef.current = controller
    stick.current = true
    setDraft('')
    const history = buildHistory(turns) // 새 차례를 넣기 전의 대화에서 고른다. 대화를 지우면 빈 목록이다
    dispatch({ type: 'ask', id, question, scope: reitName })
    stream({ id, question, reitId, history, signal: controller.signal, dispatch }).finally(() => {
      if (abortRef.current === controller) abortRef.current = null
    })
  }

  const send = () => ask(draft.trim())

  // 주소에 실려 온 질문은 서버 상태를 안 뒤에 한 번만 보낸다. 서버가 꺼져 있으면 보내지 않고 입력칸에 남겨 둔다.
  useEffect(() => {
    if (fromUrl === null || askedFromUrl.current || status === null) return
    askedFromUrl.current = true
    window.history.replaceState(null, '', window.location.pathname)
    if (!notReadyNotice(status)) ask(fromUrl)
  })

  const onKeyDown = (e) => {
    // 한글 조합 중의 Enter는 글자를 확정하는 키이므로 보내지 않는다(Safari는 isComposing이 거짓이어도 keyCode가 229다).
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
      e.preventDefault()
      send()
    }
  }

  const fill = (question) => {
    setDraft(question)
    inputRef.current?.focus()
  }

  const onScroll = (e) => {
    const el = e.currentTarget
    stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60
  }

  // scroll 이벤트는 다음 화면 갱신에야 오므로, 위로 굴리는 순간 바로 따라 내려가기를 멈춘다.
  const onWheel = (e) => {
    if (e.deltaY < 0 && e.currentTarget.scrollTop > 0) stick.current = false
  }

  const examples = examplesFor(reitName)

  return (
    <div className="qa stack">
      {notice && (
        <p className="qa-notready" role="status">
          <strong>{notice.title}</strong>
          {notice.body}
        </p>
      )}

      <article className="qa-panel">
        {/* 질문이 생기면(live) 높이를 고정한다. 빈 상태에서만 내용 높이다. */}
        <div
          className={`qa-log${turns.length ? ' live' : ''}`}
          ref={logRef}
          onScroll={onScroll}
          onWheel={onWheel}
          role="region"
          aria-label="질문과 답"
          tabIndex={0}
        >
          {turns.length === 0 ? (
            <p className="qa-empty">
              {notReady
                ? '질문을 받을 수 있게 되면 이곳에 질문과 답이 쌓임.'
                : '예시 질문을 누르거나 직접 입력. 답에 붙은 근거 번호를 누르면 원문 발췌로 이동.'}
            </p>
          ) : (
            turns.map((turn) => <Turn key={turn.id} turn={turn} />)
          )}
        </div>

        {turns.length === 0 && (
          <div className="qa-examples" role="group" aria-label="예시 질문">
            {examples.map((q) => (
              <button key={q} type="button" className="qa-chip" disabled={notReady} onClick={() => fill(q)}>
                {q}
              </button>
            ))}
          </div>
        )}

        <form
          className="qa-form"
          onSubmit={(e) => {
            e.preventDefault()
            send()
          }}
        >
          <label htmlFor="qa-question" className="sr-only">
            질문
          </label>
          <textarea
            id="qa-question"
            ref={inputRef}
            rows={2}
            value={draft}
            maxLength={MAX_QUESTION}
            disabled={notReady}
            placeholder={notReady ? '지금은 질문할 수 없음' : '질문 입력'}
            aria-describedby="qa-scope qa-hint"
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={onKeyDown}
          />
          <div className="qa-actions">
            <label className="field qa-reit">
              리츠
              <select aria-label="질문할 리츠" value={reitId ?? ''} disabled={notReady} onChange={(e) => setReitId(e.target.value === '' ? null : Number(e.target.value))}>
                <option value="">전체</option>
                {reitList.map((r) => (
                  <option key={r.reit_id} value={r.reit_id}>
                    {r.reit}
                  </option>
                ))}
              </select>
            </label>
            <span className="qa-spacer" />
            {turns.length > 0 && (
              <button type="button" className="qa-btn ghost" disabled={busy} onClick={() => dispatch({ type: 'clear' })}>
                대화 지우기
              </button>
            )}
            {busy && (
              <button type="button" className="qa-btn ghost" onClick={() => abortRef.current?.abort()}>
                중단
              </button>
            )}
            <button type="submit" className="qa-btn" disabled={!canSend}>
              {busy ? '답하는 중' : '보내기'}
            </button>
          </div>
          <p id="qa-scope" className="qa-scope-line">
            {SCOPE}
          </p>
          <p id="qa-hint" className="qa-hint">
            Enter로 전송, Shift+Enter로 줄바꿈. 이어지는 질문에는 이 대화의 최근 질문과 답 {MAX_HISTORY_TURNS}개까지 함께 전달.
          </p>
          <p className="qa-hint">
            질문과 답은 비용 관리와 품질 점검을 위해 서버에 기록되고, 답 생성을 위해 외부 AI 서비스(Anthropic)에 전달된다. 화면의 대화는 페이지를 닫으면 사라지지만 서버 기록은 남는다. 개인정보(이름, 연락처 등)는 입력하지 않는다.
          </p>
        </form>
      </article>
    </div>
  )
}
