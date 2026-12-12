// 지분율(0~1 비율)을 정수 %로 쓴다. API가 이미 정수 %로 반올림해 보낸다(routes/graph.py coarse_share).
// 0 초과 1% 미만은 "1% 미만", 99% 초과 100% 미만은 "99% 초과"로 쓴다. 값이 없으면 0%가 아니라 -로 둔다.
export function sharePct(v, bound) {
  if (v == null) return '-'
  if (bound === 'below' || (v > 0 && v < 0.01)) return '1% 미만'
  if (bound === 'above' || (v > 0.99 && v < 1)) return '99% 초과'
  return `${Math.round(v * 100)}%`
}
