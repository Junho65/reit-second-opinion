import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
// 글꼴은 npm 패키지로 함께 빌드한다(외부 CDN에 기대지 않는다). 한글 글꼴은 글자 묶음(subset) 단위로 필요할 때만 받아 온다.
import 'pretendard/dist/web/variable/pretendardvariable-dynamic-subset.css'
import '@fontsource-variable/noto-serif-kr'
import './index.css'
import App from './App.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
