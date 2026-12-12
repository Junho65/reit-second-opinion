// 근거 Q&A 쪽(Qa.jsx)과 홈의 질문 칸(AskBox.jsx)이 함께 쓰는 값. Qa.jsx는 지연해서 받으므로 홈이 그 안에서 가져오지 않게 따로 둔다.

export const MAX_QUESTION = 500

// 후속 질문("그럼 롯데리츠는?")에 함께 보내는 앞선 대화. 서버(backend/app/qa/agent.py)도 같은 수로 자르고 다시 거른다.
export const MAX_HISTORY_TURNS = 3
export const HISTORY_ANSWER_CHARS = 1500

// 대화 목록에서 끝까지 답을 받은 차례만 골라 {question, answer}로, 오래된 것부터 최근 max개를 돌려준다.
// 막힌 질문, 오류, 한도, 중단, 연결 끊김은 답이 없거나 일부만 받은 것이라 넣지 않는다.
export function buildHistory(turns, max = MAX_HISTORY_TURNS) {
  if (!Array.isArray(turns) || max <= 0) return []
  return turns
    .filter((t) => t && t.status === 'done' && !t.blocked && !t.error && typeof t.text === 'string' && t.text.trim() !== '')
    .slice(-max)
    .map((t) => ({ question: String(t.question).slice(0, MAX_QUESTION), answer: t.text.trim().slice(0, HISTORY_ANSWER_CHARS) }))
}

// 질문 예시. 리츠 이름을 넣거나 여러 리츠를 견주는 질문만 둔다(리츠가 없는 질문은 답할 대상을 정하지 못한다).
// 홈의 질문 칸은 앞의 3개만 보여 주므로 리츠 비교, 차환 후 배당, 지분 구조를 앞에 둔다.
// 백엔드 테스트(test_qa_tools_ownership_compare.py)가 이 목록을 읽어 권유 질문으로 막히지 않는지 확인한다.
export const EXAMPLES = [
  '1년 안에 만기가 오는 차입이 가장 많은 리츠는?',
  '롯데리츠의 차환 후 배당은 현재와 비교해 어떻게 달라지나?',
  '이지스레지던스리츠의 실질 지분 구조는?',
  '차환 후 배당이 현재보다 가장 많이 줄어드는 리츠는?',
  'SK리츠의 자산 편입가는 서비스 추정 범위의 어디쯤인가?',
  '신한알파리츠의 최근 자금차입 공시에 적힌 금리와 만기는?',
]

// Q&A 쪽에서 리츠를 골랐으면 예시의 리츠 이름을 그 리츠로 바꾼다. 여러 리츠를 견주는 예시는 그대로 둔다.
// 리츠 이름 뒤에는 받침과 상관없이 붙는 '의'만 쓴다('이리츠코크렙'처럼 받침으로 끝나는 이름에도 맞게).
export const EXAMPLE_REIT = /^\S+리츠(?=의 )/

export function examplesFor(reitName, examples = EXAMPLES) {
  if (typeof reitName !== 'string' || reitName.trim() === '') return [...examples]
  return [...new Set(examples.map((q) => q.replace(EXAMPLE_REIT, reitName)))]
}

// 근거 Q&A가 답할 수 있는 범위. 질문 칸 가까이에 한 줄로 보여 준다.
export const SCOPE = '답할 수 있는 범위: 편입가 검증, 차환 후 배당, 지분 구조, 리츠 간 비교, 공시 내용'

// 서버가 질문을 받지 못할 때 그 이유를 말한다. 색인이 비어 있는 경우와, 색인은 있는데 답을 쓰는 AI 연결이 꺼진 경우는 뜻이 다르다.
// status는 /api/qa/status의 응답이다. 받을 수 있으면(또는 상태를 모르면) null이다.
export function notReadyNotice(status) {
  if (!status || typeof status !== 'object') return null
  if (status.chunks === 0) return { title: '색인 준비 중', body: '근거 원문 색인이 만들어지면 질문 가능.' }
  if (status.enabled !== false) return null
  const counts = []
  if (Number.isFinite(status.chunks)) counts.push(`발췌 ${status.chunks.toLocaleString('ko-KR')}건`)
  if (Number.isFinite(status.reits)) counts.push(`리츠 ${status.reits}곳`)
  return {
    title: '현재 꺼져 있음',
    body: `답을 쓰는 AI 서비스 연결이 중지돼 질문을 받지 않음.${counts.length ? ` 근거 원문 색인(${counts.join(', ')})은 준비된 상태.` : ''}`,
  }
}
