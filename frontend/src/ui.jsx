// 여러 화면이 함께 쓰는 작은 부품: 안내 문단, 불러오기 실패, 불러오는 중 자리, 빈 상태.
// 아이콘은 쓰지 않는다. 뜻은 늘 글자가 전하고, 모양은 index.css의 .callout, .skeleton, .empty가 정한다.

// 안내 문단. tone은 info(참고), warn(확인이 필요한 점), error(불러오지 못함)다.
export function Callout({ tone = 'info', role, children }) {
  return (
    <div className={`callout ${tone}`} role={role ?? (tone === 'error' ? 'alert' : 'note')}>
      <div className="callout-body">{children}</div>
    </div>
  )
}

// 불러오지 못했을 때: 이유와 다시 불러오기 단추. 서버가 멈추면 여러 구역이 한꺼번에 실패하므로
// 끼어드는 알림(alert) 대신 차분한 알림(status)으로 둔다.
// onRetry가 있으면 그 구역의 데이터만 다시 받고, 없으면 화면 전체를 다시 불러온다.
export function LoadError({ children, onRetry }) {
  return (
    <Callout tone="error" role="status">
      <p>{children}</p>
      <button type="button" className="btn ghost" onClick={() => (onRetry ? onRetry() : window.location.reload())}>
        다시 불러오기
      </button>
    </Callout>
  )
}

// 불러오는 동안 자리를 미리 잡아 둔다(내용이 와도 화면이 덜 밀린다).
// 화면을 열 때 여러 구역에서 함께 생겼다 사라지므로 알림 영역으로 두지 않고, 읽기 프로그램용 글만 남긴다.
export function Loading({ label, cards = 1 }) {
  return (
    <div className="stack">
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
