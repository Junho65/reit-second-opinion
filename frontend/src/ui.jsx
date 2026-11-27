// 여러 화면이 함께 쓰는 작은 부품: 아이콘, 안내 상자, 불러오는 중 자리, 빈 상태.

// 선 아이콘(24px 격자, 선 굵기 2). 글자 옆에 붙여 쓰고, 뜻은 늘 옆의 글자가 전한다.
const PATHS = {
  check: <path d="M20 6 9 17l-5-5" />,
  alert: (
    <>
      <path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" />
      <path d="M12 9v4" />
      <path d="M12 17h.01" />
    </>
  ),
  info: (
    <>
      <circle cx="12" cy="12" r="9.5" />
      <path d="M12 16v-4" />
      <path d="M12 8h.01" />
    </>
  ),
  building: (
    <>
      <path d="M4 21V5a1 1 0 0 1 1-1h9a1 1 0 0 1 1 1v16" />
      <path d="M15 9h4a1 1 0 0 1 1 1v11" />
      <path d="M2 21h20" />
      <path d="M8 8h3M8 12h3M8 16h3" />
    </>
  ),
}

export function Icon({ name, size = 16 }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {PATHS[name]}
    </svg>
  )
}

// 안내 상자. tone은 info(참고), warn(확인이 필요한 점), error(불러오지 못함)다.
export function Callout({ tone = 'info', role, children }) {
  return (
    <div className={`callout ${tone}`} role={role ?? (tone === 'error' ? 'alert' : 'note')}>
      <Icon name={tone === 'info' ? 'info' : 'alert'} />
      <div className="callout-body">{children}</div>
    </div>
  )
}

// 불러오지 못했을 때: 이유와 다시 불러오기 단추. 서버가 멈추면 여러 구역이 한꺼번에 실패하므로
// 끼어드는 알림(alert) 대신 차분한 알림(status)으로 둔다.
export function LoadError({ children }) {
  return (
    <Callout tone="error" role="status">
      <p>{children}</p>
      <button type="button" className="btn ghost small" onClick={() => window.location.reload()}>
        다시 불러오기
      </button>
    </Callout>
  )
}

// 불러오는 동안 카드 자리를 미리 잡아 둔다(내용이 와도 화면이 덜 밀린다).
// 화면을 열 때 여러 구역에서 함께 생겼다 사라지므로 알림 영역으로 두지 않고, 읽기 프로그램용 글만 남긴다.
export function Loading({ label, cards = 1, wide = false }) {
  return (
    <div className={wide ? 'stack' : 'card-grid'}>
      <span className="sr-only">{label}</span>
      {Array.from({ length: cards }, (_, i) => (
        <div className="skeleton" key={i} aria-hidden="true">
          <span className="sk title" />
          <span className="sk line" />
          <span className="sk block" />
          <span className="sk line short" />
        </div>
      ))}
    </div>
  )
}

export function Empty({ children }) {
  return <p className="empty">{children}</p>
}
