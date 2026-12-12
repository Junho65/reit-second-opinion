import cytoscape from 'cytoscape'
import dagre from 'cytoscape-dagre'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { eok } from './format.js'
import { sharePct } from './share.js'
import { Callout, Empty, LoadError, Loading } from './ui.jsx'
import './ownership.css'

cytoscape.use(dagre)

const KIND = {
  reit: '상장 리츠',
  holder: '주주',
  subsidiary: '자리츠(자회사 리츠)',
  fund: '펀드',
  company: '법인',
  asset: '자산',
}
const BASIS = { shares: '주식 수 기준', units: '펀드 전체 좌수 기준', asset: '자산 전체' }
const ORIGIN = { curated: '공시 원문에서 확인해 적음', dart: 'OpenDART 표' }


// 전체를 한 화면에 맞췄을 때 이보다 작아지면(좁은 화면) 글자를 읽을 수 없으므로 이 배율까지 키운다(14px 글자가 약 11px).
const READABLE_ZOOM = 0.8
// 점이 몇 개 안 되는 그래프는 화면에 맞추면 상자가 지나치게 커지므로 이 배율에서 멈춘다.
const MAX_FIT_ZOOM = 1.2
// 글꼴을 기다리는 시간의 상한. 이 안에 받지 못하면 대체 글꼴로 그린다.
const FONT_WAIT_MS = 1200

// 기준 리츠에서 key까지 가는 모든 경로와 경로별 지분율의 곱. 실질 지분은 이 곱을 모두 더한 값이다.
function pathsTo(edges, root, key) {
  const children = new Map()
  for (const e of edges) children.set(e.owner, [...(children.get(e.owner) ?? []), e])
  const found = []
  const walk = (at, trail, product) => {
    if (at === key) {
      found.push({ trail, product })
      return
    }
    for (const e of children.get(at) ?? []) walk(e.owned, [...trail, e], product * e.share)
  }
  walk(root, [], 1)
  return found
}

// Cytoscape는 CSS 변수를 읽지 못한다. 토큰(index.css)의 현재 값을 읽어 그래프 색으로 쓴다.
// 글꼴은 계산된 값(css.fontFamily)을 넘긴다. 원문 변수 값의 홑따옴표는 Cytoscape가 받지 않는다.
function readColors(el) {
  const css = getComputedStyle(el)
  const token = (name) => css.getPropertyValue(name).trim()
  return {
    ink: token('--text-h'),
    paper: token('--bg'),
    paper2: token('--surface-2'),
    edge: token('--control-border'),
    warn: token('--warn'),
    band: token('--band-bg'),
    font: css.fontFamily,
  }
}

// 점의 종류는 색이 아니라 선 굵기와 점선으로 가른다. 리츠와 자리츠는 먹색으로 채워 그래프의 닻으로 삼고,
// 1년 안에 만기인 차입이 있는 점의 3px 테두리(--warn)가 이 그래프의 유일한 색이다.
function stylesheet(c) {
  return [
    {
      selector: 'node',
      style: {
        label: 'data(text)',
        shape: 'rectangle',
        width: 'label',
        height: 'label',
        padding: '10px',
        'text-wrap': 'wrap',
        'text-max-width': '160px',
        'text-valign': 'center',
        'text-halign': 'center',
        'font-size': 14,
        'font-weight': 500,
        'font-family': c.font,
        color: c.ink,
        'background-color': c.paper,
        'border-width': 1,
        'border-color': c.edge,
        'border-style': 'dashed',
      },
    },
    {
      selector: 'node[kind = "reit"]',
      style: { 'background-color': c.ink, color: c.paper, 'border-width': 2.5, 'border-color': c.ink, 'border-style': 'solid', 'font-weight': 600 },
    },
    {
      selector: 'node[kind = "subsidiary"]',
      style: { 'background-color': c.ink, color: c.paper, 'border-width': 1.5, 'border-color': c.ink, 'border-style': 'solid' },
    },
    {
      selector: 'node[kind = "asset"]',
      style: { 'background-color': c.paper2, 'border-width': 1, 'border-color': c.ink, 'border-style': 'solid' },
    },
    // 1년 안에 만기가 오는 차입이 있는 점. 채움은 종류대로 두고 테두리만 바꾼다.
    // 기준 리츠(먹색 채움)가 이 점인 경우가 많아, 테두리를 상자 바깥에 그려 먹색 채움 위에 겹치지 않게 한다.
    { selector: 'node[dueSoon]', style: { 'border-width': 3, 'border-color': c.warn, 'border-style': 'solid', 'border-position': 'outside' } },
    {
      selector: 'edge',
      style: {
        'curve-style': 'bezier',
        'target-arrow-shape': 'triangle',
        'arrow-scale': 0.8,
        // 선 굵기는 직접 지분에 비례한다(1~3.5px).
        width: 'mapData(share, 0, 1, 1, 3.5)',
        'line-color': c.edge,
        'target-arrow-color': c.edge,
        label: 'data(text)',
        'font-size': 14,
        'font-family': c.font,
        color: c.ink,
        // 선 위의 숫자가 선에 묻히지 않게 페이지 바탕색을 불투명하게 깐다.
        'text-background-color': c.paper,
        'text-background-opacity': 1,
        'text-background-padding': '2px',
        'text-background-shape': 'rectangle',
        'text-rotation': 'none',
      },
    },
    { selector: 'edge[small]', style: { 'line-style': 'dashed' } },
    // 자산을 갖는 선은 먹색으로 구분한다.
    { selector: 'edge[basis = "asset"]', style: { width: 1.5, 'line-color': c.ink, 'target-arrow-color': c.ink } },
    // 5% 미만의 직접 지분 숫자는 그 선을 고르기 전에는 감춘다(점 아래 숫자와 상세 열에 같은 값이 있다).
    { selector: 'edge[share < 0.05]', style: { label: '' } },
    { selector: 'node:selected', style: { 'border-width': 3.5, 'border-style': 'solid' } },
    { selector: 'edge:selected', style: { label: 'data(text)', 'line-color': c.ink, 'target-arrow-color': c.ink } },
    // 고른 점과 선은 뒤에 띠 색을 깔아 표시한다(글자는 가리지 않는다).
    { selector: ':selected', style: { 'underlay-color': c.band, 'underlay-opacity': 1, 'underlay-padding': 5, 'underlay-corner-radius': 0 } },
  ]
}

function elementsOf(graph) {
  const nodes = graph.nodes.map((n) => ({
    data: {
      id: n.key,
      kind: n.kind,
      text: n.role === 'root' || n.effective_share == null ? n.label : `${n.label}\n${sharePct(n.effective_share, n.effective_share_bound)}`,
      ...(n.borrowings_due_1y_krw > 0 ? { dueSoon: true } : {}),
    },
  }))
  const edges = graph.edges.map((e, i) => ({
    data: {
      id: `e${i}`,
      source: e.owner,
      target: e.owned,
      basis: e.basis,
      share: e.share,
      text: e.basis === 'asset' ? '' : sharePct(e.share, e.share_bound),
      ...(e.share < 0.01 || e.share_bound === 'below' ? { small: true } : {}),
    },
  }))
  return [...nodes, ...edges]
}

// 노드 너비가 글자(width: 'label')에 맞춰 정해지므로, 첫 측정이 대체 글꼴로 되면 글꼴이 바뀐 뒤 글자가 잘린다.
// 그래프에 쓰는 글자를 먼저 받아 두고(상한 FONT_WAIT_MS), 받지 못해도 그래프는 그린다.
function fontsReady(text) {
  let timer
  const timeout = new Promise((resolve) => {
    timer = setTimeout(resolve, FONT_WAIT_MS)
  })
  const loaded = document.fonts?.load ? Promise.all([document.fonts.load('500 14px "IBM Plex Sans KR"', text), document.fonts.load('600 14px "IBM Plex Sans KR"', text)]).catch(() => {}) : Promise.resolve()
  return Promise.race([loaded, timeout]).finally(() => clearTimeout(timer))
}

// 목록에서 고른 항목을 그래프에서도 표시한다. 그래프를 눌러 고른 경우에는 이미 같은 상태다.
function syncSelection(instance, selected) {
  if (!instance) return
  const target = selected ? instance.getElementById(selected.type === 'node' ? selected.id : `e${selected.id}`) : instance.collection()
  instance.elements(':selected').not(target).unselect()
  if (target.nonempty()) target.select()
}

function GraphCanvas({ graph, selected, onSelect }) {
  const box = useRef(null)
  const cy = useRef(null)
  const selectedRef = useRef(selected)

  useEffect(() => {
    let cancelled = false
    let instance = null
    let width = 0

    // 전체를 맞추되, 점이 적으면 너무 커지지 않게 하고, 너무 작아지면 읽을 수 있는 배율로 키워 그래프의 왼쪽 끝(주주와 기준 리츠)부터 보이게 둔다.
    // 세로는 기준 리츠를 가운데에 둔다. 나머지는 끌어서 본다.
    const fit = () => {
      if (!instance) return
      instance.resize()
      instance.fit(undefined, 16)
      if (instance.zoom() > MAX_FIT_ZOOM) {
        instance.zoom(MAX_FIT_ZOOM)
        instance.center()
        return
      }
      if (instance.zoom() >= READABLE_ZOOM) return
      instance.zoom(READABLE_ZOOM)
      const left = instance.elements().renderedBoundingBox().x1
      const root = instance.getElementById(graph.root)
      const dy = root.empty() ? 0 : instance.height() / 2 - root.renderedPosition().y
      instance.panBy({ x: 16 - left, y: dy })
    }
    // 휴대폰은 화면을 굴릴 때 주소창이 접히면서 높이만 바뀌어도 resize가 온다. 폭이 바뀔 때만 다시 맞춰,
    // 사용자가 끌어 옮기거나 확대한 화면을 되돌리지 않는다.
    const onResize = () => {
      if (!box.current || box.current.clientWidth === width) return
      width = box.current.clientWidth
      fit()
    }

    const elements = elementsOf(graph)
    fontsReady(elements.map((el) => el.data.text).join(''))
      .then(() => {
        if (cancelled || !box.current) return
        instance = cytoscape({
          container: box.current,
          elements,
          style: stylesheet(readColors(box.current)),
          // 배치는 만드는 동안 끝난다. 화면 맞추기는 아래 fit이 하므로 배치 자체의 맞추기는 끈다.
          layout: { name: 'dagre', rankDir: 'LR', nodeSep: 16, rankSep: 80, edgeSep: 8, padding: 16, fit: false },
          minZoom: 0.3,
          maxZoom: 2.5,
          wheelSensitivity: 0.25,
        })
        cy.current = instance
        instance.on('tap', 'node', (event) => onSelect({ type: 'node', id: event.target.id() }))
        instance.on('tap', 'edge', (event) => onSelect({ type: 'edge', id: Number(event.target.id().slice(1)) }))
        instance.on('tap', (event) => {
          if (event.target === instance) onSelect(null)
        })
        syncSelection(instance, selectedRef.current)
        width = box.current.clientWidth
        fit()
        window.addEventListener('resize', onResize)
      })
      .catch((error) => console.error(error))

    return () => {
      cancelled = true
      window.removeEventListener('resize', onResize)
      instance?.destroy()
      cy.current = null
    }
  }, [graph, onSelect])

  // 색 모드(밝은/어두운)가 바뀌면 인스턴스를 부수지 않고 색만 다시 칠해, 끌어 옮기거나 확대한 화면을 지킨다.
  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    const repaint = () => {
      if (cy.current && box.current) cy.current.style(stylesheet(readColors(box.current))).update()
    }
    media.addEventListener('change', repaint)
    return () => media.removeEventListener('change', repaint)
  }, [])

  useEffect(() => {
    selectedRef.current = selected
    syncSelection(cy.current, selected)
  }, [selected])

  return (
    <div
      className="graph-canvas"
      ref={box}
      role="img"
      aria-label={`${graph.reit} 지분 구조 그래프. 같은 내용을 '그래프를 목록으로 보기'에서 읽을 수 있다.`}
    />
  )
}

function Money({ label, value, asOf, warn }) {
  if (value == null) return null
  return (
    <div>
      <dt>{label}</dt>
      <dd className={warn ? 'warn-text' : undefined}>
        {eok(value)}
        {asOf && <small>{asOf} 기준</small>}
      </dd>
    </div>
  )
}

function SourceLink({ url }) {
  if (!url) return null
  return (
    <p className="source">
      <a href={url} target="_blank" rel="noreferrer">
        DART 공시 원문 보기<span className="sr-only"> (새 창)</span>
      </a>
    </p>
  )
}

function NodeDetail({ graph, node }) {
  const names = useMemo(() => Object.fromEntries(graph.nodes.map((n) => [n.key, n.label])), [graph])
  const paths = useMemo(() => (node.role === 'investee' ? pathsTo(graph.edges, graph.root, node.key) : []), [graph, node])
  const incoming = graph.edges.filter((e) => e.owned === node.key && node.role !== 'investee')
  const showShare = node.role === 'investee' && node.effective_share != null
  const hasFigures = showShare || [node.total_assets_krw, node.liabilities_krw, node.borrowings_krw, node.borrowings_due_1y_krw].some((v) => v != null)
  return (
    <div className="graph-detail">
      <h4>{node.label}</h4>
      <p className="sub">
        {KIND[node.kind] ?? node.kind}
        {node.label !== node.name && `, 공시 이름: ${node.name}`}
      </p>
      {hasFigures && (
        <dl>
          {showShare && (
            <div>
              <dt>{graph.reit}의 실질 지분</dt>
              <dd>{sharePct(node.effective_share, node.effective_share_bound)}</dd>
            </div>
          )}
          <Money label="자산총계" value={node.total_assets_krw} asOf={node.financials_as_of} />
          <Money label="부채총계" value={node.liabilities_krw} asOf={node.financials_as_of} />
          <Money label="공시된 차입 합계" value={node.borrowings_krw} />
          <Money label="그중 1년 안에 만기" value={node.borrowings_due_1y_krw} warn={node.borrowings_due_1y_krw > 0} />
        </dl>
      )}
      {paths.length > 0 && (
        <>
          <p className="sub">실질 지분 = 경로별 지분율의 곱을 모두 더한 값. 표시한 지분율은 정수로 반올림한 값이라 곱과 합이 1%p 안팎 다를 수 있음</p>
          <ul className="chain">
            {paths.map(({ trail, product }, i) => {
              const factors = trail.filter((e) => e.basis !== 'asset').map((e) => sharePct(e.share, e.share_bound))
              const tiny = trail.some((e) => e.share_bound === 'below')
              return (
                <li key={i}>
                  {[graph.reit, ...trail.map((e) => names[e.owned])].join(' → ')}: {factors.length > 1 ? `${factors.join(' × ')} = ` : ''}
                  {tiny ? '1% 미만' : sharePct(product)}
                </li>
              )
            })}
          </ul>
        </>
      )}
      {incoming.map((e, i) => (
        <p className="sub" key={i}>
          {names[e.owner]}: {sharePct(e.share, e.share_bound)}
          {[BASIS[e.basis], e.as_of].some(Boolean) && ` (${[BASIS[e.basis], e.as_of].filter(Boolean).join(', ')})`}
        </p>
      ))}
      {node.note && <p className="note">{node.note}</p>}
      <SourceLink url={node.source_url} />
    </div>
  )
}

function EdgeDetail({ graph, edge }) {
  const names = Object.fromEntries(graph.nodes.map((n) => [n.key, n.label]))
  const facts = [`직접 지분 ${sharePct(edge.share, edge.share_bound)}`, BASIS[edge.basis], edge.as_of && `${edge.as_of} 기준`, ORIGIN[edge.origin]].filter(Boolean)
  return (
    <div className="graph-detail">
      <h4>
        {names[edge.owner]} → {names[edge.owned]}
      </h4>
      <p className="sub">{facts.join(', ')}</p>
      {edge.evidence?.length > 0 && (
        <ul className="quotes">
          {edge.evidence.map((line, i) => (
            <li key={i}>
              <q>{line.replaceAll('|', ' | ')}</q>
            </li>
          ))}
        </ul>
      )}
      {edge.note && <p className="note">{edge.note}</p>}
      <SourceLink url={edge.source_url} />
    </div>
  )
}

// url의 JSON을 읽는다. 결과에 어느 url의 것인지 적어 두어, url이 바뀌면 이전 결과를 쓰지 않고 곧바로 "불러오는 중"으로 본다.
// reload()는 같은 주소를 다시 받는다(오류 화면의 다시 시도).
function useJson(url) {
  const [result, setResult] = useState({ url: null, data: null, error: null })
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!url) return undefined
    let live = true
    fetch(url)
      .then(async (res) => {
        if (res.ok) return res.json()
        const body = await res.json().catch(() => ({}))
        throw new Error(body.detail ?? `응답 오류 ${res.status}`)
      })
      .then((data) => live && setResult({ url, data, error: null }))
      .catch((error) => live && setResult({ url, data: null, error: error.message }))
    return () => {
      live = false
    }
  }, [url, attempt])
  const reload = useCallback(() => {
    setResult({ url: null, data: null, error: null })
    setAttempt((n) => n + 1)
  }, [])
  const ready = result.url === url
  return { loading: Boolean(url) && !ready, data: ready ? result.data : null, error: ready ? result.error : null, reload }
}

// 그래프의 점과 선을 단추 목록으로도 보여 준다. 마우스 없이(키보드, 화면 읽기 프로그램) 근거를 열 수 있게 한다.
function PickList({ graph, onPick }) {
  const names = Object.fromEntries(graph.nodes.map((n) => [n.key, n.label]))
  return (
    <details className="disclosure">
      <summary>그래프를 목록으로 보기</summary>
      <div className="pick-groups">
        <div>
          <h4>법인·자산 {graph.nodes.length}곳</h4>
          <ul className="pick-list">
            {graph.nodes.map((n) => (
              <li key={n.key}>
                <button type="button" className="pick" onClick={() => onPick({ type: 'node', id: n.key })}>
                  {n.label}
                  <small>
                    {KIND[n.kind] ?? n.kind}
                    {n.role === 'investee' && n.effective_share != null && `, 실질 지분 ${sharePct(n.effective_share, n.effective_share_bound)}`}
                    {n.borrowings_due_1y_krw > 0 && ', 1년 안에 만기인 차입 있음'}
                  </small>
                </button>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h4>지분 관계 {graph.edges.length}건</h4>
          <ul className="pick-list">
            {graph.edges.map((e, i) => (
              <li key={i}>
                <button type="button" className="pick" onClick={() => onPick({ type: 'edge', id: i })}>
                  {names[e.owner]} → {names[e.owned]}
                  <small>{e.basis === 'asset' ? '자산 보유' : `직접 지분 ${sharePct(e.share, e.share_bound)}`}</small>
                </button>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </details>
  )
}

// 리츠를 바꾸면 key가 달라져 선택한 점이 초기화된다.
function Structure({ reitId }) {
  const { loading, data: graph, error } = useJson(`/api/graph/${reitId}`)
  const [selected, setSelected] = useState(null)
  const detailRef = useRef(null)
  // 목록에서 고르면 근거가 나오는 자리로 초점을 옮겨, 키보드로도 바로 읽게 한다.
  const pick = (choice) => {
    setSelected(choice)
    requestAnimationFrame(() => detailRef.current?.focus())
  }

  const detail = useMemo(() => {
    if (!graph || !selected) return null
    if (selected.type === 'node') {
      const node = graph.nodes.find((n) => n.key === selected.id)
      return node ? <NodeDetail graph={graph} node={node} /> : null
    }
    const edge = graph.edges[selected.id]
    return edge ? <EdgeDetail graph={graph} edge={edge} /> : null
  }, [graph, selected])

  // 그래프에서 눌러 고르면 근거가 그래프 아래에 나오므로, 화면 밖이면 보이는 곳까지만 스크롤한다(초점은 옮기지 않는다).
  useEffect(() => {
    if (selected) detailRef.current?.scrollIntoView({ block: 'nearest' })
  }, [selected])

  if (error) return <Callout tone="error">{error}</Callout>
  if (loading) return <Loading label="지분 구조를 불러오는 중" wide />
  if (!graph) return null

  const dueSoon = graph.nodes.filter((n) => n.borrowings_due_1y_krw > 0).length
  return (
    <div className="own-structure">
      <div className="own-entry">
        <h3>{graph.reit}</h3>
        <p className="meta-list">
          <span>하위 {graph.depth}단계까지 표시</span>
        </p>
      </div>
      <div className="own-layout">
        <GraphCanvas graph={graph} selected={selected} onSelect={setSelected} />
        <section className="graph-detail-slot" ref={detailRef} tabIndex={-1} aria-label="선택한 항목의 근거">
          {detail ?? <p className="graph-hint">상자나 화살표를 누르면 그래프 아래에 근거 표시. 드래그로 이동, 휠이나 두 손가락으로 확대.</p>}
        </section>
        <div className="own-under">
          <div className="graph-legend">
            <p className="graph-keys">
              <span className="graph-key">
                <span className="graph-swatch reit" aria-hidden="true" />
                리츠·자리츠
              </span>
              <span className="graph-key">
                <span className="graph-swatch fund" aria-hidden="true" />
                펀드·법인·주주
              </span>
              <span className="graph-key">
                <span className="graph-swatch asset" aria-hidden="true" />
                자산
              </span>
              <span className="graph-key">
                <span className="graph-swatch due" aria-hidden="true" />
                1년 안에 만기인 차입이 있음({dueSoon}곳)
              </span>
            </p>
            <p>상자 아래 숫자는 {graph.reit}의 실질 지분, 화살표 위 숫자는 직접 지분</p>
            <p>직접 지분 5% 미만의 숫자는 그 화살표를 눌렀을 때 표시.</p>
          </div>
          {(graph.notes ?? []).length > 0 && (
            <div className="graph-notes">
              {graph.notes.map((note) => (
                <p key={note}>{note}</p>
              ))}
            </div>
          )}
          <PickList graph={graph} onPick={pick} />
        </div>
      </div>
    </div>
  )
}

export default function Ownership() {
  const list = useJson('/api/graph')
  const [chosen, setChosen] = useState(null)

  let body
  if (list.error) {
    body = <LoadError onRetry={list.reload}>지분 구조를 불러오지 못했다({list.error})</LoadError>
  } else if (list.loading || !list.data) {
    body = <Loading label="지분 구조를 불러오는 중" wide />
  } else if (!Array.isArray(list.data) || list.data.length === 0) {
    body = <Empty>아직 쌓인 지분 구조가 없다</Empty>
  } else {
    // 고르기 전에는 펀드 아래까지 확인해 둔 리츠가 있으면 그것을 먼저 보여 준다.
    const reitId = chosen ?? (list.data.find((r) => r.curated) ?? list.data[0]).reit_id
    body = (
      <>
        <div className="own-toolbar">
          <label className="field">
            리츠
            <select value={reitId} onChange={(e) => setChosen(Number(e.target.value))}>
              {list.data.map((r) => (
                <option key={r.reit_id} value={r.reit_id}>
                  {r.reit}
                  {r.curated ? ' (펀드 아래까지 확인)' : ''}
                </option>
              ))}
            </select>
          </label>
        </div>
        <Structure key={reitId} reitId={reitId} />
      </>
    )
  }
  return <div className="ownership">{body}</div>
}
