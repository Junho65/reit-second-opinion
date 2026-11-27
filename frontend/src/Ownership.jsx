import cytoscape from 'cytoscape'
import dagre from 'cytoscape-dagre'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Callout, Empty, LoadError, Loading } from './ui.jsx'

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

const pct = (v) => `${(v * 100).toFixed(2)}%`
const eok = (v) => `${Math.round(v / 1e8).toLocaleString('ko-KR')}억\u00a0원`
const ORANGE = '#d97706'
// 전체를 한 화면에 맞췄을 때 이보다 작아지면(좁은 화면) 글자를 읽을 수 없으므로 이 배율까지 키운다.
const READABLE_ZOOM = 0.7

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

function stylesheet({ text, background, accent, font }) {
  return [
    {
      selector: 'node',
      style: {
        label: 'data(text)',
        shape: 'round-rectangle',
        width: 'label',
        height: 'label',
        padding: '9px',
        'text-wrap': 'wrap',
        'text-max-width': '150px',
        'text-valign': 'center',
        'text-halign': 'center',
        'font-size': 12,
        'font-family': font,
        color: '#1f2937',
        'background-color': '#ffffff',
        'border-width': 1.5,
        'border-color': '#6b7280',
        'border-style': 'dashed',
      },
    },
    { selector: 'node[kind = "reit"]', style: { 'background-color': '#e6f4e7', 'border-color': '#43a047', 'border-width': 2.5, 'border-style': 'solid' } },
    { selector: 'node[kind = "subsidiary"]', style: { 'background-color': '#e6f4e7', 'border-color': '#43a047', 'border-style': 'solid' } },
    { selector: 'node[kind = "holder"]', style: { 'background-color': '#f3f4f6', 'border-color': '#9ca3af' } },
    { selector: 'node[kind = "company"]', style: { 'background-color': '#f3f4f6', 'border-color': '#9ca3af' } },
    { selector: 'node[kind = "asset"]', style: { 'background-color': '#eaf1fa', 'border-color': '#4b87cb', 'border-style': 'solid' } },
    // 1년 안에 만기가 오는 차입이 있는 점은 주황색으로 칠한다.
    { selector: 'node[dueSoon]', style: { 'background-color': '#fff1e0', 'border-color': ORANGE, 'border-width': 3, 'border-style': 'solid' } },
    {
      selector: 'edge',
      style: {
        'curve-style': 'bezier',
        'target-arrow-shape': 'triangle',
        'arrow-scale': 0.9,
        width: 1.5,
        'line-color': '#848d9c',
        'target-arrow-color': '#848d9c',
        label: 'data(text)',
        'font-size': 11,
        'font-family': font,
        color: text,
        // 선 위의 숫자가 선에 묻히지 않게 페이지 배경색을 깐다.
        'text-background-color': background,
        'text-background-opacity': 0.85,
        'text-background-padding': '2px',
        'text-rotation': 'none',
      },
    },
    { selector: 'edge[small]', style: { 'line-style': 'dashed', 'line-color': '#878d98', 'target-arrow-color': '#878d98' } },
    { selector: 'edge[basis = "asset"]', style: { 'line-color': '#4b87cb', 'target-arrow-color': '#4b87cb' } },
    // 고른 점과 선은 뒤에 강조색을 넓게 깔아 표시한다(글자는 가리지 않는다).
    { selector: ':selected', style: { 'underlay-color': accent, 'underlay-opacity': 0.6, 'underlay-padding': 6 } },
  ]
}

function elementsOf(graph) {
  const nodes = graph.nodes.map((n) => ({
    data: {
      id: n.key,
      kind: n.kind,
      text: n.role === 'root' ? n.label : n.effective_share != null ? `${n.label}\n${pct(n.effective_share)}` : n.label,
      ...(n.borrowings_due_1y_krw > 0 ? { dueSoon: true } : {}),
    },
  }))
  const edges = graph.edges.map((e, i) => ({
    data: {
      id: `e${i}`,
      source: e.owner,
      target: e.owned,
      basis: e.basis,
      text: e.basis === 'asset' ? '' : pct(e.share),
      ...(e.share < 0.01 ? { small: true } : {}),
    },
  }))
  return [...nodes, ...edges]
}

function GraphCanvas({ graph, onSelect }) {
  const box = useRef(null)
  const cy = useRef(null)

  useEffect(() => {
    const css = getComputedStyle(box.current)
    const colors = {
      text: css.getPropertyValue('--text-h').trim() || '#0f172a',
      // 선 위 숫자 밑에 까는 색은 그래프 바탕과 같아야 한다.
      background: css.getPropertyValue('--canvas').trim() || '#ffffff',
      accent: css.getPropertyValue('--accent').trim() || '#1e40af',
      font: css.fontFamily,
    }
    const instance = cytoscape({
      container: box.current,
      elements: elementsOf(graph),
      style: stylesheet(colors),
      // 배치는 만드는 동안 끝난다. 화면 맞추기는 아래 fit이 하므로 배치 자체의 맞추기는 끈다.
      layout: { name: 'dagre', rankDir: 'LR', nodeSep: 14, rankSep: 70, edgeSep: 8, padding: 16, fit: false },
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
    // 전체를 맞추되, 너무 작아지면 읽을 수 있는 배율로 키우고 그래프의 왼쪽 끝(주주와 기준 리츠)부터 보이게 둔다.
    // 세로는 기준 리츠를 가운데에 둔다. 나머지는 끌어서 본다.
    const fit = () => {
      instance.resize()
      instance.fit(undefined, 16)
      if (instance.zoom() >= READABLE_ZOOM) return
      instance.zoom(READABLE_ZOOM)
      const left = instance.elements().renderedBoundingBox().x1
      const root = instance.getElementById(graph.root)
      const dy = root.empty() ? 0 : instance.height() / 2 - root.renderedPosition().y
      instance.panBy({ x: 16 - left, y: dy })
    }
    fit()
    // 휴대폰은 화면을 굴릴 때 주소창이 접히면서 높이만 바뀌어도 resize가 온다. 폭이 바뀔 때만 다시 맞춰,
    // 사용자가 끌어 옮기거나 확대한 화면을 되돌리지 않는다.
    let width = box.current.clientWidth
    const onResize = () => {
      if (!box.current || box.current.clientWidth === width) return
      width = box.current.clientWidth
      fit()
    }
    window.addEventListener('resize', onResize)
    return () => {
      window.removeEventListener('resize', onResize)
      instance.destroy()
      cy.current = null
    }
  }, [graph, onSelect])

  return <div className="graph-canvas" ref={box} role="img" aria-label={`${graph.reit} 지분 구조 그래프`} />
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

function NodeDetail({ graph, node }) {
  const names = useMemo(() => Object.fromEntries(graph.nodes.map((n) => [n.key, n.label])), [graph])
  const paths = useMemo(() => (node.role === 'investee' ? pathsTo(graph.edges, graph.root, node.key) : []), [graph, node])
  const incoming = graph.edges.filter((e) => e.owned === node.key && node.role !== 'investee')
  return (
    <div className="graph-detail">
      <h4>{node.label}</h4>
      <p className="sub">
        {KIND[node.kind] ?? node.kind}
        {node.label !== node.name && ` · 공시 이름: ${node.name}`}
      </p>
      <dl>
        {node.role === 'investee' && (
          <div>
            <dt>{graph.reit}의 실질 지분</dt>
            <dd>{pct(node.effective_share)}</dd>
          </div>
        )}
        <Money label="자산총계" value={node.total_assets_krw} asOf={node.financials_as_of} />
        <Money label="부채총계" value={node.liabilities_krw} asOf={node.financials_as_of} />
        <Money label="공시된 차입 합계" value={node.borrowings_krw} />
        <Money label="그중 1년 안에 만기" value={node.borrowings_due_1y_krw} warn={node.borrowings_due_1y_krw > 0} />
      </dl>
      {paths.length > 0 && (
        <>
          <p className="sub">실질 지분 = 경로별 지분율의 곱을 모두 더한 값</p>
          <ul className="excluded">
            {paths.map(({ trail, product }, i) => {
              const factors = trail.filter((e) => e.basis !== 'asset').map((e) => pct(e.share))
              return (
                <li key={i}>
                  {[graph.reit, ...trail.map((e) => names[e.owned])].join(' → ')}: {factors.length > 1 ? `${factors.join(' × ')} = ` : ''}
                  {pct(product)}
                </li>
              )
            })}
          </ul>
        </>
      )}
      {incoming.map((e, i) => (
        <p className="sub" key={i}>
          {names[e.owner]}: {pct(e.share)} ({BASIS[e.basis]}, {e.as_of})
        </p>
      ))}
      {node.note && <p className="sub">{node.note}</p>}
      {node.source_url && (
        <p className="sub">
          <a href={node.source_url} target="_blank" rel="noreferrer">
            이 점이 나온 공시 보기
          </a>
        </p>
      )}
    </div>
  )
}

function EdgeDetail({ graph, edge }) {
  const names = Object.fromEntries(graph.nodes.map((n) => [n.key, n.label]))
  return (
    <div className="graph-detail">
      <h4>
        {names[edge.owner]} → {names[edge.owned]}
      </h4>
      <p className="sub">
        직접 지분 {pct(edge.share)} · {BASIS[edge.basis]}
        {edge.as_of && ` · ${edge.as_of} 기준`} · {ORIGIN[edge.origin]}
      </p>
      {edge.evidence.length > 0 && (
        <ul className="excluded">
          {edge.evidence.map((line, i) => (
            <li key={i}>
              <q>{line.replaceAll('|', ' | ')}</q>
            </li>
          ))}
        </ul>
      )}
      {edge.note && <p className="sub">{edge.note}</p>}
      {edge.source_url && (
        <p className="sub">
          <a href={edge.source_url} target="_blank" rel="noreferrer">
            근거 공시 보기
          </a>
        </p>
      )}
    </div>
  )
}

// url의 JSON을 읽는다. 결과에 어느 url의 것인지 적어 두어, url이 바뀌면 이전 결과를 쓰지 않고 곧바로 "불러오는 중"으로 본다.
function useJson(url) {
  const [result, setResult] = useState({ url: null, data: null, error: null })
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
  }, [url])
  const ready = result.url === url
  return { loading: Boolean(url) && !ready, data: ready ? result.data : null, error: ready ? result.error : null }
}

// 그래프의 점과 선을 단추 목록으로도 보여 준다. 마우스 없이(키보드, 화면 읽기 프로그램) 근거를 열 수 있게 한다.
function PickList({ graph, onPick }) {
  const names = Object.fromEntries(graph.nodes.map((n) => [n.key, n.label]))
  return (
    <details className="disclosure">
      <summary>그래프의 점과 선을 목록으로 보기</summary>
      <div className="pick-groups">
        <div>
          <h4>점 {graph.nodes.length}개</h4>
          <ul className="pick-list">
            {graph.nodes.map((n) => (
              <li key={n.key}>
                <button type="button" className="pick" onClick={() => onPick({ type: 'node', id: n.key })}>
                  {n.label}
                  <small>
                    {KIND[n.kind] ?? n.kind}
                    {n.role === 'investee' && n.effective_share != null && ` · 실질 지분 ${pct(n.effective_share)}`}
                    {n.borrowings_due_1y_krw > 0 && ' · 1년 안에 만기인 차입 있음'}
                  </small>
                </button>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h4>선 {graph.edges.length}개</h4>
          <ul className="pick-list">
            {graph.edges.map((e, i) => (
              <li key={i}>
                <button type="button" className="pick" onClick={() => onPick({ type: 'edge', id: i })}>
                  {names[e.owner]} → {names[e.owned]}
                  <small>{e.basis === 'asset' ? '자산 보유' : `직접 지분 ${pct(e.share)}`}</small>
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

  if (error) return <Callout tone="error">{error}</Callout>
  if (loading) return <Loading label="지분 구조를 불러오는 중" wide />
  if (!graph) return null

  const dueSoon = graph.nodes.filter((n) => n.borrowings_due_1y_krw > 0).length
  return (
    <article className="card">
      <header className="card-head">
        <div className="card-title">
          <h3>{graph.reit}</h3>
          <p className="sub">아래로 {graph.depth}단계</p>
        </div>
      </header>
      <GraphCanvas graph={graph} onSelect={setSelected} />
      <p className="legend">
        <span className="legend-item">
          <span className="swatch dot reit" /> 리츠·자리츠
        </span>
        <span className="legend-item">
          <span className="swatch dot fund" /> 펀드·법인·주주
        </span>
        <span className="legend-item">
          <span className="swatch dot asset" /> 자산
        </span>
        <span className="legend-item">
          <span className="swatch dot due" /> 1년 안에 만기인 차입이 있음({dueSoon}곳)
        </span>
        <span>점 아래 숫자는 {graph.reit}의 실질 지분, 선 위 숫자는 직접 지분</span>
      </p>
      <div className="graph-detail-slot" ref={detailRef} tabIndex={-1}>
        {detail ?? (
          <p className="graph-hint">
            점이나 선을 누르면 여기에 근거가 나온다. 그래프는 끌어서 옮기고, 휠이나 두 손가락으로 확대할 수 있다.
          </p>
        )}
      </div>
      <PickList graph={graph} onPick={pick} />
      {graph.notes.map((note) => (
        <p className="meta" key={note}>
          {note}
        </p>
      ))}
    </article>
  )
}

export default function Ownership() {
  const list = useJson('/api/graph')
  const [chosen, setChosen] = useState(null)

  if (list.error) return <LoadError>지분 구조를 불러오지 못했다({list.error})</LoadError>
  if (list.loading || !list.data) return <Loading label="지분 구조를 불러오는 중" wide />
  if (list.data.length === 0) return <Empty>아직 쌓인 지분 구조가 없다</Empty>

  // 고르기 전에는 펀드 아래까지 확인해 둔 리츠가 있으면 그것을 먼저 보여 준다.
  const reitId = chosen ?? (list.data.find((r) => r.curated) ?? list.data[0]).reit_id
  return (
    <div className="stack">
      <div className="toolbar">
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
    </div>
  )
}
