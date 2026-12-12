// `npm test`(node --test)로 돈다. 후속 질문에 함께 보내는 앞선 대화를 고르는 규칙을 확인한다.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { EXAMPLES, HISTORY_ANSWER_CHARS, MAX_HISTORY_TURNS, MAX_QUESTION, SCOPE, buildHistory, examplesFor } from './qaShared.js'

const turn = (id, over) => ({
  id,
  question: `질문 ${id}`,
  status: 'done',
  text: `답 ${id} [S1]`,
  blocked: null,
  error: null,
  ...over,
})

test('buildHistory: 끝까지 받은 답만, 오래된 것부터', () => {
  const turns = [
    turn(1),
    turn(2, { blocked: '이 질문에는 답하지 않는다.', text: '' }),
    turn(3, { status: 'error', error: { message: '오류' } }),
    turn(4, { status: 'error', error: { message: '한도', code: 'daily_limit' } }),
    turn(5, { status: 'stopped' }),
    turn(6, { status: 'interrupted' }),
    turn(7, { status: 'streaming' }),
    turn(8, { text: '   ' }),
    turn(9),
  ]
  assert.deepEqual(buildHistory(turns), [
    { question: '질문 1', answer: '답 1 [S1]' },
    { question: '질문 9', answer: '답 9 [S1]' },
  ])
})

test('buildHistory: 최근 3개까지만', () => {
  const turns = [1, 2, 3, 4, 5].map((id) => turn(id))
  const history = buildHistory(turns)
  assert.equal(history.length, MAX_HISTORY_TURNS)
  assert.deepEqual(
    history.map((h) => h.question),
    ['질문 3', '질문 4', '질문 5'],
  )
})

test('buildHistory: 긴 글은 서버 한도에 맞춰 자른다', () => {
  const [only] = buildHistory([turn(1, { question: '가'.repeat(900), text: '나'.repeat(4000) })])
  assert.equal(only.question.length, MAX_QUESTION)
  assert.equal(only.answer.length, HISTORY_ANSWER_CHARS)
})

test('buildHistory: 빈 대화나 이상한 값은 빈 목록', () => {
  assert.deepEqual(buildHistory([]), [])
  assert.deepEqual(buildHistory(null), [])
  assert.deepEqual(buildHistory([null, turn(1)], 0), [])
})

test('EXAMPLES: 모든 예시에 리츠 이름이 있거나 여러 리츠를 견주는 질문이다', () => {
  assert.ok(EXAMPLES.length >= 3)
  for (const q of EXAMPLES) assert.match(q, /리츠/)
  // 홈은 앞의 3개만 보여 준다: 리츠 비교, 차환 후 배당, 지분 구조
  assert.match(EXAMPLES[0], /가장 많은 리츠는\?$/)
  assert.match(EXAMPLES[1], /차환 후 배당/)
  assert.match(EXAMPLES[2], /지분 구조/)
})

test('examplesFor: 고른 리츠로 예시의 리츠 이름만 바꾸고 비교 질문은 그대로 둔다', () => {
  const examples = ['1년 안에 만기가 오는 차입이 가장 많은 리츠는?', '롯데리츠의 차환 후 배당은?', 'SK리츠의 실질 지분 구조는?']
  assert.deepEqual(examplesFor('이리츠코크렙', examples), [
    '1년 안에 만기가 오는 차입이 가장 많은 리츠는?',
    '이리츠코크렙의 차환 후 배당은?',
    '이리츠코크렙의 실질 지분 구조는?',
  ])
  assert.deepEqual(examplesFor(null, examples), examples)
  assert.deepEqual(examplesFor('', examples), examples)
  // 같은 질문이 둘이 되면 하나만 남긴다(버튼의 key가 겹치지 않게)
  assert.equal(examplesFor('롯데리츠', ['롯데리츠의 지분은?', 'SK리츠의 지분은?']).length, 1)
})

test('SCOPE: 가운뎃점 없이 명사형으로 범위를 적는다', () => {
  assert.equal(SCOPE, '답할 수 있는 범위: 편입가 검증, 차환 후 배당, 지분 구조, 리츠 간 비교, 공시 내용')
  assert.ok(!SCOPE.includes('·'))
})
