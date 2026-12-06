import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    // 4KB 미만 글꼴 조각이 index CSS 안에 base64로 박히면 안 쓰는 글자 조각까지 모든 방문자가 받는다(CSS가 gzip 32KB 커짐).
    assetsInlineLimit: 0,
  },
  server: {
    // 개발 중 /api/* 요청은 FastAPI(8000)로 넘긴다. 운영에서는 Caddy(frontend/Caddyfile)가 같은 역할을 한다.
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})
