// 화면 전체가 같이 쓰는 숫자·금액 표기. 구역마다 따로 만들면 같은 값이 다르게 적힌다(원 앞의 띄어쓰기, 범위의 ~ 둘레 공백, 마이너스 기호).
// 규칙: 숫자와 단위 사이는 줄이 바뀌지 않는 공백(NBSP), 범위는 'a~b'로 붙이고 단위는 끝에 한 번, 음수는 U+2212(−), 양수 변화에는 +를 붙인다.

export const NBSP = ' '
export const MINUS = '−'

const ko = (n) => Math.round(n).toLocaleString('ko-KR')
const en = (n) => Math.round(n).toLocaleString('en-US')
const isKrw = (currency) => !currency || currency === 'KRW'

// 금액 하나. 원화는 억 원, 그 밖의 통화는 백만 단위(USD 1,234M).
export function money(value, currency) {
  if (value == null) return '-'
  return isKrw(currency) ? `${ko(value / 1e8)}억${NBSP}원` : `${currency} ${en(value / 1e6)}M`
}

// 표 칸용: 숫자와 단위를 나눠 단위를 작고 흐리게 쓸 수 있게 한다. { n: '8,080', u: '억 원' }
export function moneyParts(value, currency) {
  if (value == null) return { n: '-', u: '' }
  return isKrw(currency) ? { n: ko(value / 1e8), u: `억${NBSP}원` } : { n: en(value / 1e6), u: `${currency}${NBSP}M` }
}

// 금액 범위. 단위는 끝에 한 번: '4,962~9,979억 원', 'USD 711~1,429M'.
export function moneyRange(low, high, currency) {
  if (low == null || high == null) return '-'
  if (isKrw(currency)) return `${ko(low / 1e8)}~${ko(high / 1e8)}억${NBSP}원`
  return `${currency} ${en(low / 1e6)}~${en(high / 1e6)}M`
}

// 눈금 아래 짧은 표기(단위 없이 억, M만).
export function compact(value, currency) {
  if (value == null) return '-'
  return isKrw(currency) ? `${ko(value / 1e8)}억` : `${en(value / 1e6)}M`
}

export const won = (v) => (v == null ? '-' : `${ko(v)}원`)
// 값이 없으면 0이나 NaN으로 찍지 않고 -로 둔다.
const missing = (v) => v == null || Number.isNaN(v)
export const eok = (v) => (missing(v) ? '-' : `${ko(v / 1e8)}억${NBSP}원`)
export const pct = (v) => (missing(v) ? '-' : `${v.toFixed(2)}%`)

// 부호가 있는 값. 음수는 U+2212, 양수는 +, 0은 부호 없이.
export function signed(n, text) {
  if (n > 0) return `+${text}`
  if (n < 0) return `${MINUS}${text}`
  return text
}

// 비율 변화(0.15 → '+15%', −0.043 → '−4.3%'). digits는 소수 자릿수.
export function signedPct(ratio, digits = 0) {
  const v = Math.abs(ratio * 100)
  const text = `${digits > 0 ? v.toFixed(digits) : String(Math.round(v))}%`
  const rounded = Number(digits > 0 ? v.toFixed(digits) : Math.round(v))
  if (rounded === 0) return text
  return ratio > 0 ? `+${text}` : `${MINUS}${text}`
}

// 같은 값이면 하나만: rangeOf(133, 133, fmt) → '133', 아니면 '133~134'.
export function rangeOf(low, high, fmt = (v) => String(v)) {
  const a = fmt(low)
  const b = fmt(high)
  return a === b ? a : `${a}~${b}`
}

// 부호 있는 범위: '−44~−42', '+31~+33'.
export function signedRange(low, high, fmt = (v) => String(v)) {
  const a = signed(low, fmt(Math.abs(low)))
  const b = signed(high, fmt(Math.abs(high)))
  return a === b ? a : `${a}~${b}`
}

// 1년에 몇 번 주는 배당인지(연 1회, 반기, 분기).
export const periodName = (n) => ({ 1: '연', 2: '반기', 4: '분기' })[n] ?? '1회'
