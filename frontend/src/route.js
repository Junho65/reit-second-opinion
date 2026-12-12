import { useEffect, useState } from 'react'

// 쪽 나누기는 주소 경로(/valuation 같은 것)로 한다. 라우터 라이브러리 없이 History API만 쓴다.
// 운영 서버(frontend/Caddyfile)는 모르는 경로를 index.html로 돌려보내므로, 새로고침과 주소 직접 열기도 같은 쪽이 뜬다.
const EVENT = 'app:navigate'

export function currentPath() {
  const path = window.location.pathname.replace(/\/+$/, '')
  return path === '' ? '/' : path
}

export function usePath() {
  const [path, setPath] = useState(currentPath)
  useEffect(() => {
    const sync = () => setPath(currentPath())
    window.addEventListener('popstate', sync)
    window.addEventListener(EVENT, sync)
    return () => {
      window.removeEventListener('popstate', sync)
      window.removeEventListener(EVENT, sync)
    }
  }, [])
  return path
}

export function go(to) {
  if (to === currentPath()) return
  window.history.pushState(null, '', to)
  window.dispatchEvent(new Event(EVENT))
}
