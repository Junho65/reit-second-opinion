import { useCallback, useEffect, useState } from 'react'

// 같은 주소를 한 번만 받는다. 맨 위 요약(brief)과 구역 본문이 같은 데이터를 쓰므로 App에서 받아 내려 준다.
// data는 받는 동안 null, 실패하면 error에 상태 코드나 메시지가 들어간다. reload()는 다시 받는다(오류 화면의 다시 시도).
export function useApi(url) {
  const [state, setState] = useState({ data: null, error: null })
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    let cancelled = false
    fetch(url)
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then((data) => !cancelled && setState({ data, error: null }))
      .catch((e) => !cancelled && setState({ data: null, error: String(e) }))
    return () => {
      cancelled = true
    }
  }, [url, attempt])
  const reload = useCallback(() => {
    setState({ data: null, error: null })
    setAttempt((n) => n + 1)
  }, [])
  return { ...state, reload }
}
