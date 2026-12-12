// 근거 Q&A 쪽(Qa.jsx)과 홈의 질문 칸(AskBox.jsx)이 함께 쓰는 값. Qa.jsx는 지연해서 받으므로 홈이 그 안에서 가져오지 않게 따로 둔다.

export const MAX_QUESTION = 500

// 질문 예시. Q&A 쪽에서 리츠를 골랐으면 그 이름을 앞에 붙인다.
export const EXAMPLES = [
  '차환 후 배당은 현재와 비교해 어떻게 달라지나?',
  '자산 편입가는 서비스 추정 범위의 어디쯤인가?',
  '1년 안에 만기가 오는 차입은 얼마인가?',
  '자산별 취득가액은 얼마인가?',
  '최근 공시에서 새로 받은 자금차입이 있나?',
]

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
