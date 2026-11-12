import { Suspense, lazy, useEffect, useState } from 'react'
import Refinancing from './Refinancing.jsx'
import Valuation from './Valuation.jsx'

// 그래프 라이브러리(Cytoscape)가 커서 화면을 열 때 바로 받지 않고, 이 구역이 필요할 때 나누어 받는다.
const Ownership = lazy(() => import('./Ownership.jsx'))
// 근거 Q&A는 선택 기능이라 마지막에 두고, 이 구역이 필요할 때 나누어 받는다.
const Qa = lazy(() => import('./Qa.jsx'))

export default function App() {
  const [status, setStatus] = useState('확인 중')

  useEffect(() => {
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : Promise.reject(res.status)))
      .then((body) => setStatus(body.status))
      .catch(() => setStatus('연결 안 됨'))
  }, [])

  return (
    <main>
      <h1>리츠 세컨드 오피니언</h1>
      <p>API 상태: {status}</p>
      <Valuation />
      <Refinancing />
      <Suspense fallback={<p>불러오는 중</p>}>
        <Ownership />
      </Suspense>
      <Suspense fallback={<p>불러오는 중</p>}>
        <Qa />
      </Suspense>
    </main>
  )
}
