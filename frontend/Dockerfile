# 화면을 빌드해 Caddy에 얹는다. Caddy가 정적 파일을 서빙하고 /api/*를 백엔드로 넘기며, 도메인을 주면 HTTPS 인증서도 받는다.
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM caddy:2-alpine
COPY Caddyfile /etc/caddy/Caddyfile
COPY --from=build /app/dist /srv
