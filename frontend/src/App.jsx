import { useEffect, useState } from 'react'
import Refinancing from './Refinancing.jsx'
import Valuation from './Valuation.jsx'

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
    </main>
  )
}
