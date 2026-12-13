import { useEffect, useRef, useState } from 'react'
import { Icon } from './Art'
import { api, Dialog, STALE } from './Controls'
import { labels, size } from './catalog'

interface Screen {id:string, name:string, width:number, height:number, x:number, y:number, image:string|null}
interface Setup {
  monitors:Screen[], controller:string|null, name:string, free:number, minimum:number, stop:number,
  rate:number, snapshot_hz:number, video:{encoder:string, target_fps:number, preset:string, cq:number, tune:string}
}
interface Status {
  active:boolean, job:string, state:string, name:string, elapsed:number, free:number, remaining:number,
  technical:string|null, reasons:string[], stopping:boolean,
  duration:number|null, monitor:string, fps:number, size:number|null
}
const gib = (bytes:number) => (bytes/2**30).toLocaleString('pt-BR',{maximumFractionDigits:2})+' GiB'
const clock = (s:number) => [s/3600, s/60%60, s%60].map(n=>String(Math.floor(n)).padStart(2,'0')).join(':')

function Form({close, started}: {close:()=>void, started:(s:Status)=>void}) {
  const [setup, set] = useState<Setup>()
  const [monitor, select] = useState('')
  const [preset, choose] = useState('60')
  const [custom, seconds] = useState('90')
  const [busy, wait] = useState(false)
  const [error, fail] = useState('')
  const length = preset==='free' ? null : Number(preset==='custom' ? custom : preset)
  useEffect(()=>{
    api<Setup>('recording/options',{}).then(data=>{
      // Com mais de uma tela a escolha é explícita: nenhuma é presumida como a do simulador.
      set(data); select(data.monitors.length===1 ? data.monitors[0].id : '')
    }).catch(e=>fail(e.message))
  }, [])
  async function submit(form:HTMLFormElement) {
    const values = new FormData(form)
    wait(true); fail('')
    try {
      started(await api<Status>('recording/start', {name:values.get('name'), monitor,
        duration:length, countdown:Number(values.get('countdown'))}))
      close()
    } catch(e) { fail((e as Error).message) }
    finally { wait(false) }
  }
  const v = setup?.video
  return <Dialog title="Nova gravação" close={close} busy={busy} wide>
    {!setup && !error && <p>Identificando telas e controle…</p>}
    {setup && v && <form onSubmit={e=>{e.preventDefault(); void submit(e.currentTarget)}}>
      <label>Nome da sessão<input name="name" required maxLength={100} defaultValue={setup.name}
        pattern="[A-Za-z0-9][A-Za-z0-9._\-]*" title="Comece com letra ou número. Use letras, números, ponto, hífen ou sublinhado."/></label>
      <fieldset><legend>Monitor de captura</legend>
        <div className="screens">{setup.monitors.map(m=>
          <button key={m.id} type="button" aria-pressed={monitor===m.id} onClick={()=>select(m.id)}>
            {m.image ? <img alt="" src={m.image}/> : <span>Prévia indisponível</span>}
            <b>{m.name}{monitor===m.id && ' · selecionado'}</b>
            <small>{m.width} × {m.height} · X {m.x}, Y {m.y}</small>
          </button>)}</div>
        {!setup.monitors.length ? <p role="alert">Nenhum monitor XRandR disponível.</p> :
          !monitor && <p className="muted">Escolha pela miniatura a tela que mostra o simulador.</p>}
      </fieldset>
      <div className="flex flex-wrap gap-3">
        <label>Duração<select value={preset} onChange={e=>choose(e.target.value)}>
          <option value="60">1 minuto</option><option value="120">2 minutos</option>
          <option value="300">5 minutos</option><option value="600">10 minutos</option>
          <option value="custom">Personalizada (segundos)</option><option value="free">Livre — até parar</option>
        </select></label>
        {preset==='custom' && <label>Segundos<input required type="number" min="1" max="86400" value={custom}
          onChange={e=>seconds(e.target.value)}/></label>}
        <label>Contagem regressiva (s)<input required name="countdown" type="number" defaultValue="5" min="0" max="300"/></label>
      </div>
      {length===null && <p className="muted">Grava até você clicar em “Parar gravação”.</p>}
      <div className="settings">
        <p>Controle · {setup.controller ?? 'Não identificado'} · {setup.snapshot_hz} Hz</p>
        <p>{v.target_fps} FPS · {v.encoder} · {v.preset} · {v.tune} · CQ {v.cq}</p>
        <p>{gib(setup.free)} livres · Estimativa de {length===null ? setup.rate+' MB/min' : gib(setup.rate*length/60*2**20)}</p>
        <p>Mínimo de {setup.minimum} GiB para iniciar · Parada abaixo de {setup.stop} GiB</p>
      </div>
      <div className="buttons">
        <button type="button" disabled={busy} onClick={close}>Cancelar</button>
        <button className="primary" disabled={busy || !monitor || !setup.controller || setup.free < setup.minimum*2**30}>
          {busy ? 'Verificando…':'Iniciar gravação'}</button>
      </div>
    </form>}
    {error && <p role="alert">{error}</p>}
  </Dialog>
}

export function Recording({update}: {update:()=>void}) {
  const [open, show] = useState(false)
  const [status, set] = useState<Status>()
  const [error, fail] = useState('')
  const [dismissed, hide] = useState(false)
  const latest = useRef<Status | undefined>(undefined)
  const version = useRef(0)
  function accept(data:Status) {
    version.current++
    if (latest.current?.active && !data.active) update()
    if (data.active || data.name!==latest.current?.name) hide(false)
    latest.current = data
    set(data); fail('')
  }
  useEffect(()=>{
    let timer:number
    let disposed = false
    async function poll() {
      const id = version.current
      try {
        const data = await api<Status>('recording')
        if (!disposed && id===version.current) accept(data)
      } catch(e) {
        if (!disposed) fail((e as Error).message===STALE ? STALE : 'Conexão com o recorder indisponível. Tentando novamente…')
      }
      if (!disposed) timer = window.setTimeout(poll, latest.current?.active ? 700 : 3000)
    }
    void poll()
    return ()=>{disposed=true; clearTimeout(timer)}
  }, [status?.active])
  const s = status
  return <>
    <div className="buttons">
      <button onClick={update}><Icon name="refresh" size={16}/>Atualizar</button>
      <button className="primary" disabled={!s || s.active || !!error} onClick={()=>show(true)}><span aria-hidden="true">＋</span>Nova gravação</button>
    </div>
    {open && <Form close={()=>show(false)} started={data=>{hide(false);accept(data);if(!data.active)update()}}/>}
    {error && <p role="alert" className="w-full">{error}</p>}
    {s && s.state!=='idle' && !dismissed && <section className="record-panel panel w-full" aria-label="Acompanhamento da gravação">
      <div className="record-head">
        <b>{s.active && <i className="dot" aria-hidden="true"/>}
          {s.stopping && s.state==='recording' ? 'Encerrando…' :
            s.active ? (s.state==='recording' ? 'Gravação em andamento' : labels[s.state] ?? s.state) :
            'Gravação ' + (labels[s.state] ?? s.state).toLowerCase()}</b>
        <span className="muted">{s.duration===null ? 'Modo livre' : 'Duração ' + clock(s.duration)}</span>
      </div>
      <div className="record-time">{s.state==='countdown' ? s.remaining+' s' : clock(s.elapsed)}</div>
      <div className="record-name">{s.name}</div>
      <dl className="record-facts">
        <div><dt>Captura configurada</dt><dd>{s.fps} FPS</dd></div>
        <div><dt>Controle</dt><dd>Verificado no início</dd></div>
        <div><dt>Armazenamento utilizado</dt><dd>{s.size===null ? '—' : size(s.size)}</dd></div>
        <div><dt>Monitor</dt><dd>{s.monitor}</dd></div>
      </dl>
      <p className="muted">{gib(s.free)} livres{s.technical && ' · Qualidade técnica: ' + (labels[s.technical] ?? s.technical)}</p>
      {s.reasons?.map(r=><p key={r}>{labels[r] ?? r}</p>)}
      {s.active ? ['countdown','starting','recording'].includes(s.state) &&
        <button className="stop" disabled={s.stopping}
          onClick={()=>api<Status>('recording/stop',{job:s.job}).then(accept).catch(e=>fail(e.message))}>
          {s.stopping ? 'Encerrando…' : s.state==='recording' ? 'Parar gravação' : 'Cancelar'}</button> :
        <button onClick={()=>hide(true)}>Fechar</button>}
    </section>}
  </>
}
