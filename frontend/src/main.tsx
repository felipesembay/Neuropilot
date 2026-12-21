import { Analytics } from "./Analytics"
import { Pilot } from "./Pilot"
import { Replay } from "./Replay"
import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Brand, Icon, Landscape, type IconName } from './Art'
import {
  columns, count, duration, filters, labels, selectRows, size,
  type Column, type Details, type Filters, type Session,
} from './catalog'
import { SessionActions, Theme } from './Controls'
import { Recording } from './Recording'
import './style.css'

function useResource<T>(path: string | null, revision: number) {
  const [result, setResult] = useState<{key: string, data?: T, error?: boolean}>()
  const key = String(revision) + path
  useEffect(() => {
    if (path === null) return
    const controller = new AbortController()
    fetch('/api/v1/' + path, {signal: controller.signal, cache: 'no-store'})
      .then(response => {
        if (!response.ok) throw new Error()
        return response.json()
      })
      .then(data => setResult({key, data}))
      .catch(() => {
        if (!controller.signal.aborted) setResult({key, error: true})
      })
    return () => controller.abort()
  }, [path, key])
  return result?.key === key ? result : undefined
}

function Status({value}: {value: string | boolean}) {
  const code = String(value)
  return <span className={'status ' + code}>{labels[code] ?? code}</span>
}

function DetailsPanel({data,active}: {data: Details,active:boolean}) {
  const facts = [
    ['Gravação', labels[data.session_status] ?? data.session_status],
    ['Duração', duration(data.duration_s)],
    ['Resolução', data.resolution ?? '—'],
    ['FPS efetivo', data.effective_fps?.toLocaleString('pt-BR') ?? '—'],
    ['Armazenamento', size(data.storage_bytes)],
  ]
  const frames = [
    ['Disponíveis', data.frames], ['Válidos no tempo', data.temporal_valid],
    ['Excluídos', data.excluded], ['Candidatos', data.training_candidates],
    ['Elegíveis', data.eligible_frames],
  ] as const
  return <aside className="panel" aria-label="Detalhes da sessão">
    <div className="detail-title">
      <Landscape/>
      <div className="flex items-center justify-between relative">
        <span className="eyebrow">Detalhes da sessão</span>
        <span className="version">{data.legacy && 'Legada · '}v{data.schema_version ?? '?'}</span>
      </div>
      <h2>{data.session_id}</h2>
      {active && <a className="watch" href={"#replay/"+data.session_id}>▶ Replay</a>}
      <span className="date">{date(data.started_at)}</span>
      {active && <div><a className="watch" href={"#analytics/"+data.session_id}>Analytics →</a></div>}
    </div>
    <section>
      <dl>
        <div><dt>Qualidade técnica</dt><dd><Status value={data.technical_status}/></dd></div>
        <div><dt>Revisão semântica</dt><dd><Status value={data.semantic_review}/></dd></div>
        <div><dt>Elegível para treino</dt><dd><Status value={data.eligible_for_training}/></dd></div>
      </dl>
      {data.eligible_for_training && <small className="muted">Parecer publicado. A verificação integral ocorre na curadoria e no uso para treino.</small>}
      {data.rejection_reasons.length > 0 && <div className="reasons">
        <Icon name="info" size={16}/>
        <ul>{data.rejection_reasons.map(r => <li title={r} key={r}>{labels[r] ?? r}</li>)}</ul>
      </div>}
    </section>
    <section><h3>Frames</h3>
      <dl>{frames.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{count(value)}</dd></div>)}</dl>
    </section>
    <section><h3>Captura</h3>
      <dl>{facts.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>
    </section>
  </aside>
}

function date(value: string | null) {
  if (!value || !Number.isFinite(Date.parse(value))) return 'Data indisponível'
  return new Date(value).toLocaleString('pt-BR', {dateStyle:'short', timeStyle:'short'})
}

function Totals({rows}: {rows: Session[]}) {
  const items: [IconName, string, string][] = [
    ['layers', 'Sessões', count(rows.length)],
    ['frames', 'Frames disponíveis', count(rows.reduce((n,r) => n + (r.frames ?? 0), 0))],
    ['check', 'Frames elegíveis', count(rows.reduce((n,r) => n + r.eligible_frames, 0))],
    ['storage', 'Armazenamento', size(rows.reduce((n,r) => n + r.storage_bytes, 0))],
  ]
  return <div className="totals grid grid-cols-2 lg:grid-cols-4">
    {items.map(([icon, label, value]) => <div key={label} className="flex items-center gap-4">
      <span className="metric-icon"><Icon name={icon} size={22}/></span>
      <div><div className="muted">{label}</div><strong>{value}</strong></div>
    </div>)}
  </div>
}

function Browser({rows, revision, source, update}: {rows: Session[], revision: number, source:string, update:()=>void}) {
  const [query,setQuery] = useState('')
  const [active,setActive] = useState<Filters>({})
  const [open,setOpen] = useState(false)
  const [sort,setSort] = useState<Column>('started_at')
  const [descending,setDescending] = useState(true)
  const [selected,setSelected] = useState('')
  const matches = selectRows(rows, query, active, sort, descending)
  const current = matches.find(row => row.session_id === selected) ?? matches[0]
  const details = useResource<Details>(current ? source + '/' + encodeURIComponent(current.session_id) : null, revision)
  const applied = Object.values(active).filter(Boolean).length

  function order(key: Column) {
    setDescending(key === sort ? !descending : key !== 'session_id')
    setSort(key)
  }

  function clear() {
    setQuery('')
    setActive({})
  }

  return <>
    <Totals rows={rows}/>
    <div className="workspace">
      <article className="panel overflow-hidden">
        <div className="tools flex items-center gap-3 flex-wrap">
          <label className="search flex items-center gap-2">
            <Icon name="search"/>
            <input type="search" aria-label="Buscar sessão" placeholder="Buscar sessão…"
              value={query} onChange={e => setQuery(e.target.value)} />
          </label>
          <button aria-expanded={open} onClick={() => setOpen(!open)}>
            <Icon name="filter" size={16}/>Filtros {applied > 0 && '(' + applied + ')'}
          </button>
          <div className="sort flex items-center ml-auto gap-1">
            <select aria-label="Ordenar por" value={sort} onChange={e => order(e.target.value as Column)}>
              {(Object.keys(columns) as Column[]).map(key => <option key={key} value={key}>{columns[key]}</option>)}
            </select>
            <button title="Inverter ordem" aria-label="Inverter ordem" onClick={() => order(sort)}>{descending ? '↓' : '↑'}</button>
          </div>
        </div>
        {open && <div className="filters flex items-end flex-wrap gap-3">
          {(Object.keys(filters) as (keyof Filters)[]).map(key => <label key={key}>{filters[key]}
            <select value={active[key] ?? ''} onChange={e => setActive({...active,[key]:e.target.value})}>
              <option value="">Todas</option>
              {[...new Set(rows.map(row => String(row[key])))].map(v =>
                <option value={v} key={v}>{labels[v] ?? v}</option>)}
            </select></label>)}
          <button onClick={clear}>Limpar</button>
        </div>}
        <div className="overflow-x-auto">
          <table aria-label="Sessões">
            <thead><tr>{(Object.keys(columns) as Column[]).filter(key=>key!=='started_at').map(key=>
              <th key={key} aria-sort={sort===key ? (descending?'descending':'ascending'):'none'}>
                <button onClick={() => order(key)}>{columns[key]} {sort===key && (descending?'↓':'↑')}</button>
              </th>)}<th>Ações</th></tr></thead>
            <tbody>{matches.map(row =>
              <tr key={row.session_id} className={row===current ? 'selected':''}
                onClick={() => setSelected(row.session_id)}>
                <td><button className="row-name" aria-pressed={row===current} onClick={() => setSelected(row.session_id)}>
                  <Icon name="film" size={17}/>
                  <span>{row.session_id}<small>{date(row.started_at)}{row.legacy ? ' · Legada' : ''}</small></span>
                </button></td>
                <td>{duration(row.duration_s)}{source==="sessions" && <a className="watch block" href={"#replay/"+row.session_id}>▶ Replay</a>}</td><td>{count(row.frames)}</td><td>{size(row.storage_bytes)}</td>
                <td><Status value={row.technical_status}/></td><td><Status value={row.semantic_review}/></td>
                <td><Status value={row.eligible_for_training}/></td>
                <SessionActions row={row} trash={source==='trash'} update={update}/>
              </tr>)}</tbody>
          </table>
        </div>
        {!matches.length && <div className="notice">{rows.length ? 'Nenhuma sessão corresponde à busca.' : 'Nenhuma sessão disponível.'}
          {rows.length > 0 && <button onClick={clear}>Limpar busca e filtros</button>}
        </div>}
        <footer>{matches.length} de {rows.length} sessões</footer>
      </article>
      {current && (details?.data ? <DetailsPanel active={source==="sessions"} data={details.data}/> :
        <aside className="panel notice">{details?.error ? 'Detalhes indisponíveis. Atualize o catálogo.' : 'Carregando detalhes…'}</aside>)}
    </div>
  </>
}

function App() {
  const [hash,setHash]=useState(location.hash)
  useEffect(()=>{const change=()=>setHash(location.hash);window.addEventListener("hashchange",change);return ()=>window.removeEventListener("hashchange",change)},[])
  const replay=/^#replay\/([A-Za-z0-9._-]+)$/.exec(hash)?.[1]
  const analytics=/^#analytics(?:\/([A-Za-z0-9._-]+))?$/.exec(hash)
  const pilot=/^#pilot(?:\/.*)?$/.test(hash)
  const [revision, refresh] = useState(0)
  const [trash, toggle] = useState(false)
  const source = trash && !analytics ? 'trash' : 'sessions'
  const result = useResource<Session[]>(replay || pilot ? null : source, revision)
  const update = () => refresh(n => n+1)
  return <>
    <header><div className="wrap flex items-center gap-3">
      <Brand/><b>NeuroPilot</b><span className="product">Dataset Explorer</span>
      <Theme/>
      {!pilot && <a className="watch" href="#pilot">Autonomous Pilot</a>}
      {!analytics && <a className="watch" href="#analytics">Analytics</a>}
      <button hidden={!!replay || !!analytics || pilot} className="flex items-center gap-2" onClick={()=>toggle(!trash)}>
        <Icon name={trash?'layers':'trash'} size={16}/>{trash?'Catálogo':'Lixeira'}
      </button>
    </div></header>
    <main className="wrap">{pilot?<Pilot/>:replay?<Replay key={replay} name={replay} update={update}/>:analytics?<Analytics key={hash} initial={analytics[1]??""} rows={result?.data??[]}/>:<>
      <div className="heading flex flex-wrap gap-3 items-center justify-between">
        <h1>{trash?'Lixeira':'Catálogo de sessões'}</h1>
        <Recording update={update}/>
      </div>
      {result?.data ? <Browser source={source} update={update} rows={result.data} revision={revision}/> :
        <div className="notice" role="status">{result?.error ? 'Falha ao carregar o catálogo. Tente atualizar.' : 'Carregando sessões…'}</div>}
    </>}</main>
  </>
}

createRoot(document.getElementById('root')!).render(<App/>)
