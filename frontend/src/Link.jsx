import { go } from './route.js'

// 같은 사이트 안의 쪽 이동. 새 탭으로 열기(Ctrl, Shift, 가운데 단추)는 브라우저에 맡긴다.
export default function Link({ to, onClick, children, ...rest }) {
  const handle = (e) => {
    onClick?.(e)
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    go(to)
  }
  return (
    <a href={to} onClick={handle} {...rest}>
      {children}
    </a>
  )
}
