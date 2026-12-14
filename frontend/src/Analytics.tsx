import {useEffect,useState} from 'react'
import {axes,fmt,limits,percent,ratio,type Stats,type Overview,type Summary} from './analytics'
import {duration,labels,type Session} from './catalog'
import './analytics.css'

function Histogram({bins,axis}:{bins:number[],axis:string}){
  const peak=Math.max(...bins)
  return <>
    <svg viewBox="0 0 320 84" role="img" aria-label={'Distribuição de '+axis}>
      <path d="M0 83H320 M160 0V83" stroke="var(--border)" strokeDasharray="3 3"/>
      {bins.map((p,i)=>{
        const h=80*p/peak
        return <rect key={i} x={8*i} y={83-h} width={7} height={h} fill="currentColor">
          <title>{limits(i,axis).map(n=>fmt(n)).join(' a ')} · {percent(p)}</title>
        </rect>
      })}
    </svg>
    <div className="flex justify-between muted"><span>{axis==='throttle'?0:'−1'}</span><span>{axis==='throttle'?'0,5':0}</span><span>1</span></div>
  </>
}

function Commands({stats,time}:{stats:Stats,time:boolean}){
  return <>
    <div className="analysis-heading"><h2>Distribuição dos comandos</h2>
      <span>{time?fmt(stats.population)+' frames · '+fmt(stats.used)+' intervalos utilizados · '+fmt(stats.weight/1e9)+' s':fmt(stats.used)+' de '+fmt(stats.population)+' frames utilizados'} · {fmt(stats.missing)} sem comando válido</span>
    </div>
    {!stats.used?<p className="notice panel">Sem amostras nesta população.</p>:<>
      <div className="axis-cards">{axes.map(k=>{
        const a=stats.axes[k]!
        return <div className={'panel '+k} key={k}>
          <div className="flex justify-between"><strong>{k}</strong><span>Máx. {percent(Math.max(...a.bins))}</span></div>
          <Histogram bins={a.bins} axis={k}/>
          <dl>{[['Média',fmt(a.mean,5)],['Desvio padrão',fmt(a.sd,5)],['Centro',percent(a.center)],
            ['Abaixo / acima',percent(a.negative)+' / '+percent(a.positive)],['Saturação',percent(a.saturated)],
            ['Variação média',fmt(a.variation,5)],['Variação / s',fmt(a.speed,5)],['Pares válidos',fmt(a.pairs)]
          ].map(([label,v])=><div key={label}><dt>{label}</dt><dd>{v}</dd></div>)}</dl>
        </div>
      })}</div>
      <div className="panel overflow-x-auto">
        <table><thead><tr><th>Quantis</th>{[1,5,25,50,75,95,99].map(q=><th key={q}>P{q}</th>)}<th>Classes vazias</th></tr></thead>
          <tbody>{axes.map(k=>{
            const a=stats.axes[k]!
            return <tr key={k}><td>{k}{a.approximate?' ≈':''}</td>
              {a.quantiles.map((v,i)=><td key={i}>{fmt(v,5)}</td>)}<td>{a.bins.filter(n=>!n).length} / 40</td></tr>
          })}</tbody></table>
      </div>
      <div className="panel analysis-block">
        <h3>Comandos simultâneos · fora do centro</h3>
        <div className="combo-grid">{Array.from({length:16},(_,mask)=>axes.filter((_,i)=>mask&(1<<i)).join(' + ')||'Centro')
          .sort((a,b)=>(stats.combinations[b]||0)-(stats.combinations[a]||0)).map(k=>
            <div key={k}><span>{k}</span><b>{percent(stats.combinations[k]??0)}</b></div>)}</div>
        <small>Combinações exclusivas. Zero indica ausência na população selecionada. Histogramas com escalas verticais independentes. ≈ indica quantis por grade de 4.096 divisões.</small>
      </div>
    </>}
  </>
}

const counts=(values:Record<string,number>)=>Object.entries(values).map(([k,v])=>(labels[k]??k)+' '+fmt(v)).join(' · ')
function Diagnostics({s}:{s:Summary}){
  const {official:o,maximum,degraded,presentation,capture}=s.cadence
  const ff:Record<string,string>={unavailable:'Indisponível',compromised:'Comprometido',available_no_events:'Disponível, sem eventos',captured_events:'Capturado'}
  return <div className="panel analysis-block">
    <div className="flex flex-wrap items-center gap-3"><h2>{s.name}</h2><a href={'#replay/'+s.name}>Abrir Replay →</a></div>
    <p>Cadência oficial · {fmt(o.effective_fps)} FPS · mínimo local {fmt(o.min_local_fps)} FPS · {fmt(o.gaps)} lacunas · {fmt(o.duplicate_content_frames)} repetidos</p>
    <p>Diagnóstico · máximo local {fmt(maximum)} FPS · {fmt(degraded)} de {fmt(o.local_windows_evaluated)} janelas de 1 s abaixo de 54 FPS</p>
    <div className="overflow-x-auto">
      <table><thead><tr><th>Intervalos (ms)</th>{['N','P50','P95','P99','Máx.','< 8','< 13','> 20','> 25','> 100','Rajadas','Maior sequência'].map(h=><th key={h}>{h}</th>)}</tr></thead>
      <tbody>{[presentation,capture,s.delta,s.age].map((r,i)=><tr key={i}><td>{['PTS','Captura','Δ ação − imagem','Idade do comando'][i]}</td>
        {['count','p50_ms','p95_ms','p99_ms','max_ms','lt8','lt13','gt20','gt25','gt100','bursts','longest_burst'].map(k=><td key={k}>{fmt(r[k])}</td>)}</tr>)}</tbody></table>
    </div>
    <small>PTS e captura abrangem a sessão inteira. Δ e idade usam frames válidos da população, sem ponderação. Rajada inclui pelo menos dois intervalos consecutivos positivos abaixo de 13 ms.</small>
    <p>Validade temporal · {ratio(s.valid,s.frames)} · {fmt(s.frames-s.valid)} inválidos {counts(s.invalid)}</p>
    <p>Force Feedback · {ff[s.feedback]} {counts(s.events)}</p>
    <small>Tipo/código/valor e contagem da sessão. Eventos não comprovam colisões.</small>
  </div>
}

export function Analytics({initial,rows}:{initial:string,rows:Session[]}){
  const [ids,choose]=useState<string[]>(initial?[initial]:[])
  const [population,filter]=useState('all'),[time,weigh]=useState(false)
  const [center,tune]=useState('5'),[sat,adjust]=useState('2.5')
  const [result,set]=useState<Overview>(),[error,fail]=useState('')
  const [focus,inspect]=useState(initial)
  const [revision,refresh]=useState(0)
  useEffect(()=>{
    const ctl=new AbortController()
    set(undefined);fail('')
    const params=new URLSearchParams({population,weighting:time?'time':'frame',center:String(+center/100),saturation:String(+sat/100)})
    ids.forEach(id=>params.append('ids',id))
    const timer=setTimeout(()=>fetch('/api/v1/analytics/'+(ids.length?'compare':'overview')+'?'+params,{signal:ctl.signal})
      .then(r=>{if(!r.ok)throw r.status;return r.json()})
      .then(data=>{if(!ctl.signal.aborted)set(data)})
      .catch(status=>{if(!ctl.signal.aborted)fail(status===422?'Centro aceita de 0 a 25% e saturação de 0 a 20%.':
        'Acervo alterado ou indisponível. Atualize ou selecione outras sessões.')}),180)
    return ()=>{clearTimeout(timer);ctl.abort()}
  },[ids,population,time,center,sat,revision])
  const t=result?.totals
  const selected=result?.sessions.find(s=>s.name===focus)??result?.sessions[0]
  return <article className="analytics">
    <div className="heading flex gap-4 items-center flex-wrap"><a href="#">← Catálogo</a><h1>Analytics</h1>
      <span className="muted">{ids.length?ids.length+' selecionada(s)':'Acervo ativo'}</span>
      <button className="ml-auto" onClick={()=>refresh(n=>n+1)}>Atualizar</button></div>
    <div className="panel analysis-block">
      <div className="flex items-end gap-4 flex-wrap">
        <label>População<select value={population} onChange={e=>filter(e.target.value)}>
          <option value="all">Todos os frames</option><option value="candidates">Candidatos</option><option value="eligible">Elegíveis</option></select></label>
        <label>Ponderação<select value={time?'time':'frame'} onChange={e=>weigh(e.target.value==='time')}>
          <option value="frame">Por frame</option><option value="time">Por tempo de captura</option></select></label>
        <label>Centro ± %<input type="number" min="0" max="25" step=".5" value={center} onChange={e=>tune(e.target.value)}/></label>
        <label>Saturação por extremo (%)<input type="number" min="0" max="20" step=".5" value={sat} onChange={e=>adjust(e.target.value)}/></label>
        <button onClick={()=>choose([])}>Todas as sessões</button>
      </div>
      <small>Centro do throttle em 0,5 e dos demais em 0. Tolerâncias sobre a amplitude total. Variação usa pares consecutivos válidos, sem lacunas ou exclusões.</small>
      <details><summary>Selecionar sessões para comparar</summary><div className="flex flex-wrap gap-4">
        {rows.filter(r=>['completed','failed','interrupted','rejected'].includes(r.session_status)).map(r=>
          <label key={r.session_id}><input type="checkbox" checked={ids.includes(r.session_id)}
            onChange={e=>choose(e.target.checked?[...ids,r.session_id]:ids.filter(v=>v!==r.session_id))}/> {r.session_id}</label>)}
      </div></details>
    </div>
    {error?<p role="alert">{error}</p>:result&&t?<>
      {result.errors.length>0&&<p role="alert">Totais parciais. Sem dados consistentes em {result.errors.join(', ')}</p>}
      <div className="analytics-counts panel">{[['Sessões',result.sessions.length],['Disponíveis',t.frames],['Válidos',t.valid],['Excluídos',t.excluded],
        ['Candidatos',t.candidates],['Elegíveis',t.eligible_frames],['Duração',duration(t.duration)]].map(([k,v])=>
        <div key={k}><span className="muted">{k}</span><strong>{typeof v==='number'?fmt(v):v}</strong></div>)}</div>
      <p className="muted">Técnica · {counts(t.technical)}　 Revisão · {counts(t.review)}　 Duração ausente · {t.unknown_duration}</p>
      <Commands stats={result.stats} time={time}/>
      <div className="analysis-heading"><h2>Comparação por sessão</h2><span>Contribuição por {time?'tempo':'frame'} · médias por eixo</span></div>
      <div className="panel overflow-x-auto">
        <table><thead><tr>{['Sessão','Técnica','Revisão','Elegível',time?'Intervalos / frames':'Usados','Contribuição',...axes,'FPS','P99 ms'].map(k=><th key={k}>{k}</th>)}</tr></thead>
          <tbody>{result.sessions.map(s=><tr key={s.name} onClick={()=>inspect(s.name)} className={s===selected?'selected':''}>
            <td><button>{s.name}</button></td><td><span className={'status '+s.technical}>{labels[s.technical]}</span></td>
            <td>{labels[s.review]}</td><td>{s.eligible?'Sim':'Não'}</td><td>{fmt(s.stats.used)} / {fmt(s.stats.population)}</td>
            <td>{ratio(s.stats.weight,result.stats.weight)}</td>{axes.map(k=><td key={k}>{fmt(s.stats.axes[k]?.mean,4)}</td>)}
            <td>{fmt(s.cadence.official.effective_fps)}</td><td>{fmt(s.cadence.official.interval_ms.p99)}</td>
          </tr>)}</tbody></table>
      </div>
      {selected&&<Diagnostics s={selected}/>}
    </>:<p className="notice" role="status">Calculando sobre os registros originais…</p>}
  </article>
}
