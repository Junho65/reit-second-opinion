import { useRef, useState } from 'react'
import { EXAMPLES, MAX_QUESTION, SCOPE, notReadyNotice } from './qaShared.js'
import { go } from './route.js'
import { useApi } from './useApi.js'

// 홈 맨 위의 질문 상자: 처음 온 사람이 바로 물어볼 수 있게 한다. 보내면 근거 Q&A 쪽으로 가서 그 자리에서 답이 흐른다(/qa?q=...).
// 서버가 질문을 받지 못하는 때(키가 없는 경우 등)에는 입력 상자 대신 그 이유를 같은 자리에 밝힌다.
const HOME_EXAMPLES = EXAMPLES.slice(0, 3)
const COUNT_FROM = 400 // 글자 수는 한도가 가까워진 뒤에만 보여 준다.

export default function AskBox() {
  const status = useApi('/api/qa/status')
  const [draft, setDraft] = useState('')
  const inputRef = useRef(null)

  const waiting = status.data == null && status.error == null
  if (waiting) return <div className="ask ask-wait" aria-hidden="true" />

  const notice = notReadyNotice(status.data)
  if (notice) {
    return (
      <div className="ask off" role="status">
        <strong>근거 Q&A {notice.title}</strong>
        {notice.body}
      </div>
    )
  }

  const submit = () => {
    const question = draft.trim()
    if (question) go(`/qa?q=${encodeURIComponent(question)}`)
  }

  const onKeyDown = (e) => {
    // 한글 조합 중의 Enter는 글자를 확정하는 키이므로 보내지 않는다(Safari는 isComposing이 거짓이어도 keyCode가 229다).
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
      e.preventDefault()
      submit()
    }
  }

  return (
    <form
      className="ask"
      onSubmit={(e) => {
        e.preventDefault()
        submit()
      }}
    >
      <div className="ask-head">
        <label htmlFor="ask-question" className="ask-label">
          공시를 근거로 바로 물어보기
        </label>
        <span className="ask-sub">답마다 공시 원문 근거 번호를 붙임</span>
      </div>

      <div className="ask-box">
        <textarea
          id="ask-question"
          ref={inputRef}
          rows={3}
          value={draft}
          maxLength={MAX_QUESTION}
          placeholder="예) 롯데리츠의 1년 안에 만기가 오는 차입은 얼마인가?"
          enterKeyHint="send"
          aria-describedby="ask-scope ask-keys ask-hint"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
        />
        <div className="ask-bar">
          <span id="ask-keys" className="ask-keys">
            Enter 전송, Shift+Enter 줄바꿈
          </span>
          {draft.length >= COUNT_FROM && (
            <span className="ask-count">
              {draft.length}/{MAX_QUESTION}
            </span>
          )}
          <button type="submit" className="btn ask-send" disabled={draft.trim() === ''}>
            묻기
          </button>
        </div>
      </div>

      <p id="ask-scope" className="ask-scope">
        {SCOPE}
      </p>

      <div className="ask-try">
        <p className="ask-caption">예시 질문</p>
        <ul className="ask-examples" aria-label="예시 질문">
          {HOME_EXAMPLES.map((q) => (
            <li key={q}>
              <button
                type="button"
                className="ask-chip"
                onClick={() => {
                  setDraft(q)
                  inputRef.current?.focus()
                }}
              >
                {q}
              </button>
            </li>
          ))}
        </ul>
      </div>

      <p id="ask-hint" className="ask-hint">
        질문과 답은 서버에 기록되고 외부 AI 서비스(Anthropic)에 전달됨. 개인정보는 입력하지 않음.
      </p>
    </form>
  )
}
