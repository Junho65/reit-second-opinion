// 사용: npm run fonts   (= node scripts/gen-fonts-css.mjs <node_modules 폴더> <글꼴 url 앞부분> <출력.css>)
// @fontsource/ibm-plex-sans-kr 의 400/500/600/700.css 에서 woff2 만 남긴 @font-face 를 만든다(woff 대체 파일은 빼서 dist 에 안 들어가게 한다).
import fs from 'node:fs'
import path from 'node:path'

const [nm, krBase, out] = process.argv.slice(2)
if (!nm || !krBase || !out) {
  console.error('사용: node scripts/gen-fonts-css.mjs <node_modules 폴더> <글꼴 url 앞부분> <출력.css>   (보통은 npm run fonts)')
  process.exit(1)
}

const WEIGHTS = [400, 500, 600, 700]
let css = '/* 생성 파일: scripts/gen-fonts-css.mjs 로 만든다. 직접 고치지 않는다. 글꼴: IBM Plex Sans KR (SIL OFL 1.1, Copyright 2018 IBM Corp.) */\n'
let n = 0
for (const w of WEIGHTS) {
  const cssPath = path.join(nm, '@fontsource/ibm-plex-sans-kr', `${w}.css`)
  const src = fs.readFileSync(cssPath, 'utf8')
  const blocks = src.match(/@font-face\s*\{[^}]*\}/g)
  if (!blocks) {
    console.error(`${cssPath} 에서 @font-face 를 찾지 못했다. 패키지 CSS 구조가 바뀌었는지 확인한다.`)
    process.exit(1)
  }
  for (const b of blocks) {
    const file = b.match(/url\(\.\/files\/([^)]+\.woff2)\)/)?.[1]
    const range = b.match(/unicode-range:\s*([^;]+);/)?.[1]
    if (!file || !range) {
      console.error(`${cssPath} 의 @font-face 에서 woff2 주소나 unicode-range 를 못 읽었다:\n${b}`)
      process.exit(1)
    }
    css += `@font-face{font-family:'IBM Plex Sans KR';font-style:normal;font-display:swap;font-weight:${w};src:url(${krBase}${file}) format('woff2');unicode-range:${range}}\n`
    n++
  }
}
fs.writeFileSync(out, css)
console.log('faces', n, 'bytes', Buffer.byteLength(css))
