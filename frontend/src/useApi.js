import { useCallback, useEffect, useState } from 'react'

// 받은 응답은 쪽을 옮겨도 다시 받지 않는다(홈의 요약과 각 쪽의 본문이 같은 데이터를 쓴다). 화면을 새로고침하면 비워진다.
const cache = new Map()

// data는 받는 동안 null, 실패하면 error에 상태 코드나 메시지가 들어간다. reload()는 다시 받는다(오류 화면의 다시 시도).
export function useApi(url) {
  const [state, setState] = useState(() => ({ data: cache.has(url) ? cache.get(url) : null, error: null }))
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (cache.has(url)) return undefined // 처음 상태가 이미 캐시에서 채워져 있다
    let cancelled = false
    fetch(url)
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then((data) => {
        cache.set(url, data)
        if (!cancelled) setState({ data, error: null })
      })
      .catch((e) => !cancelled && setState({ data: null, error: String(e) }))
    return () => {
      cancelled = true
    }
  }, [url, attempt])
  const reload = useCallback(() => {
    cache.delete(url)
    setState({ data: null, error: null })
    setAttempt((n) => n + 1)
  }, [url])
  return { ...state, reload }
}
