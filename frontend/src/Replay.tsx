import {Timeline} from './Timeline'
import {flushSync} from 'react-dom'
import {keptFrame,type Item} from './curation'
import {useCallback,useEffect,useRef,useState} from 'react'
import {STALE} from './Controls'
import {labels,type Details} from './catalog'
import {coverage,locate,measure,type Sample} from './replay'

const fields=['frame_id','action_id','pts_ns','capture_ns','action_ns','delta_ns','control_age_ms',
  'conversion_uncertainty_ns','clock_reliable','duplicate_frame','gap_detected','event_received_after_frame']
function stick(x:number|null,y:number|null,h:string,v:string){
  return <div><svg viewBox="-60 -60 120 120" role="img" aria-label={h+' / '+v}>
    <rect x="-52" y="-52" width="104" height="104" rx="12" fill="var(--field)" stroke="var(--border)"/>
    <path d="M-52 0H52 M0 -52V52" stroke="var(--border)" strokeDasharray="3 3"/>
    {x!==null && y!==null && <circle cx={46*x} cy={-46*(v==='Throttle'?2*y-1:y)} r="6" fill="var(--accent)"/>}
  </svg>{v} <b title={String(y)}>{y?.toFixed(5)??'—'}</b><br/>{h} <b title={String(x)}>{x?.toFixed(5)??'—'}</b></div>
}
type Page={feedback:string,rows:Sample[]}
type View={id:number,row?:Sample,feedback?:string,reason?:string}
type Command={stop:()=>void,filter:(items:Item[]|null)=>void,step:(dir:number)=>void,go:(i:number)=>void,toggle:()=>void, jump:(s:number)=>void}
function clock(s:number) {
  return String(Math.floor(s/3600)).padStart(2,'0')+new Date(s*1000).toISOString().slice(13,23)
}

export function Replay({name,update}:{name:string,update:()=>void}){
  const [generation,restart]=useState(0),[notice,notify]=useState('')
  const [working,busy]=useState(false)
  const resume=useRef(0)
  const saved=useRef<{revision:string,history:Item[][]}|null>(null)
  const [cuts,store]=useState<Item[]>(),[dirty,markDirty]=useState(false)
  const [curated,setCurated]=useState(false)
  const currentMode=useRef(false)
  const edition=useCallback((items:Item[],changed:boolean)=>{
    store(items);markDirty(changed)
    if(!currentMode.current)return
    // Sem cortes pendentes não há prévia: volta à gravação atual.
    if(!items.some(i=>i.status==='confirmed')){currentMode.current=false;setCurated(false)}
    commands.current?.filter(currentMode.current?items:null)
  },[])
  function switchMode(next:boolean){
    currentMode.current=next;setCurated(next)
    commands.current?.filter(next?cuts??[]:null)
  }
  const pendingCuts=!!cuts?.some(i=>i.status==='confirmed')
  const [conflict,halt]=useState('')
  const conflictHandler=useCallback((reason:string)=>{
    commands.current?.stop()
    halt(reason==='busy'?'Sessão em processamento. Aguarde e atualize.':reason==='stale'?
      'A sessão mudou. Atualize para carregar a nova edição.':'Amostras inconsistentes. Confira a sessão.')
  },[])
  const video=useRef<HTMLVideoElement>(null),canvas=useRef<HTMLCanvasElement>(null)
  const commands=useRef<Command|null>(null)
  const [timeline,connect]=useState<{pts:Float64Array,revision:string}>()
  const [details,setDetails]=useState<Details>()
  const [total,setTotal]=useState(0),[playing,setPlaying]=useState(false)
  const [rate,setRate]=useState(1)
  const rateRef=useRef(1)
  const [view,setView]=useState<View>({id:-1}),[error,fail]=useState('')
  const [end,setEnd]=useState(0),[position,setPosition]=useState(0)
  const [stats,report]=useState(coverage)
  useEffect(()=>{
    const player=video.current!, display=canvas.current!, ctx=display.getContext('2d')!
    const root='/api/v1/sessions/'+encodeURIComponent(name)
    const base=root+'/replay/'
    const controller=new AbortController()
    const signal=controller.signal
    const counts=coverage()
    let filter:Item[]|null=null
    const allowed=(n:number,dir=1)=>filter?keptFrame(filter,n,dir,pts.length):n
    const unavailable=new Set<number>()
    let revision='', pts=new Float64Array(), selected=0, generation=0, callback=0, last=0
    let jumping=false, jumpTarget=-1
    let extraction:AbortController|undefined
    const pages=new Map<number,Promise<Page>>(), ready=new Map<number,Page>()
    const url=(path:string)=>base+path+(path.includes('?')?'&':'?')+'revision='+revision
    async function get(path:string){
      const response=await fetch(path,{signal})
      if(!response.ok) {
        const code=response.headers.get('X-Replay-Conflict')
        if(response.status===409&&code&&!signal.aborted)conflictHandler(code)
        const detail=(await response.json()).detail
        throw Error(detail==='Not Found'?STALE:detail||'Dados indisponíveis. Confira a sessão e recarregue.')
      }
      return response.json()
    }
    function load(i:number,background=false){
      if(signal.aborted||(background&&unavailable.has(i-i%512)))return Promise.resolve({feedback:'unavailable',rows:[]})
      const start=i-i%512
      if(!pages.has(start)){
        if(pages.size>=8){
          const old=pages.keys().next().value!
          pages.delete(old); ready.delete(old)
        }
        const pending:Promise<Page>=get(url('samples?start='+start)).then(page=>{
          if(pages.get(start)===pending){ready.set(start,page);unavailable.delete(start)}
          return page
        }).catch(()=>{
          if(pages.get(start)===pending){pages.delete(start);unavailable.add(start)}  // falha transitória não fica em cache
          return {feedback:'unavailable',rows:[]}
        })
        pages.set(start,pending)
      }
      return pages.get(start)!
    }
    function paint(image:CanvasImageSource,w:number,h:number){
      if(display.width!==w || display.height!==h){display.width=w;display.height=h}
      ctx.drawImage(image,0,0)
    }
    function publish(i:number,page?:Page,continuous=false){
      const row=page?.rows[i%512]
      const ok=row && row.session_id===name && row.frame_id===String(i) && row.pts_ns===String(pts[i])
      const reason=i<0?'PTS ambíguo':!ok?'Amostra indisponível':!row.valid?row.invalid_reason||'Inválida':undefined
      if(i>=0){selected=i;setPosition(pts[i]/1e9)}
      setView({id:i,row:ok?row:undefined,feedback:page?.feedback,reason})
      if(continuous){
        measure(counts,reason??null)
        counts.dropped=player.getVideoPlaybackQuality().droppedVideoFrames
        report({...counts})
      }
    }
    function invalidate(){
      generation++
      jumping=false;jumpTarget=-1;last=0
      extraction?.abort()
      if(callback) player.cancelVideoFrameCallback(callback)
      player.pause();setPlaying(false)
      return generation
    }
    function stop(){
      controller.abort();invalidate();pages.clear();ready.clear()
      player.removeAttribute('src');player.load()
      setView({id:-1,reason:'Reprodução suspensa'})
      ctx.clearRect(0,0,display.width,display.height)
    }
    async function go(target:number,dir=1){
      if(!pts.length||signal.aborted||(currentMode.current&&!filter))return
      fail('')
      const id=invalidate()
      const clamped=Math.max(0,Math.min(pts.length-1,target))
      const n=allowed(clamped,dir)
      const i=selected=n<0?allowed(clamped,-dir):n
      if(i<0){
        ctx.clearRect(0,0,display.width,display.height)
        setView({id:-1,reason:'Nenhum frame mantido'});return
      }
      const abort=extraction=new AbortController()
      setView({id:-1,reason:'Buscando frame…'})
      ctx.clearRect(0,0,display.width,display.height)
      setPosition(pts[i]/1e9)
      try{
        const [response,page]=await Promise.all([fetch(url('frames/'+i+'/image'),{signal:abort.signal}),load(i)])
        if(response.status===409&&response.headers.get('X-Replay-Conflict')&&!signal.aborted)conflictHandler('stale')
        if(!response.ok || response.headers.get('X-Frame-Id')!==String(i) ||
           response.headers.get('X-Pts-Ns')!==String(pts[i])) throw Error()
        const bitmap=await createImageBitmap(await response.blob())
        if(id===generation){paint(bitmap,bitmap.width,bitmap.height);flushSync(()=>publish(i,page))}
        bitmap.close()
      }catch{if(id===generation)setView({id:-1,reason:'Imagem exata indisponível'})}
    }
    async function toggle(){
      if(!player.paused){invalidate();return}
      if(!pts.length||selected<0||signal.aborted||(currentMode.current&&!filter))return
      if(!player.requestVideoFrameCallback||!window.VideoFrame){fail('O navegador não suporta sincronização contínua. Use os passos individuais.');return}
      fail('')
      const id=invalidate()
      if(selected===allowed(pts.length-1,-1))selected=allowed(0)
      if(selected<0)return
      await load(selected)
      if(selected+512<pts.length)void load(selected+512)
      if(filter){
        const upcoming=filter.find(c=>c.first>selected)
        if(upcoming){
          const land=allowed(upcoming.first)
          if(land>=0)void load(land,true)
        }
      }
      if(id!==generation)return
      const start=selected
      last=0;jumping=false;jumpTarget=-1
      const tick:VideoFrameRequestCallback=(_,meta)=>{
        if(id!==generation)return
        callback=player.requestVideoFrameCallback(tick)
        // drawImage(video) pode pegar um frame mais novo que meta.mediaTime.
        // VideoFrame fixa pixels e timestamp no mesmo objeto.
        let shown:VideoFrame
        try{shown=new VideoFrame(player)}catch{
          if(!jumping&&!player.seeking&&last){
            const lost=Math.max(0,meta.presentedFrames-last-1)
            counts.missed+=lost
            for(let k=0;k<lost;k++)measure(counts,'Sem callback')
            last=meta.presentedFrames
            measure(counts,'Frame indisponível')
            counts.dropped=player.getVideoPlaybackQuality().droppedVideoFrames
            report({...counts})
          }
          return
        }
        const i=locate(pts,shown.timestamp/1e6)
        // Descartar quadros anteriores ao destino enquanto o salto da prévia ainda busca.
        if(jumping){
          if(i<0||(player.seeking&&i<jumpTarget)){
            shown.close()
            return
          }
          if(filter&&allowed(i)!==i){
            shown.close()
            if(player.seeking)return
            const next=allowed(i)
            if(next<0){void go(pts.length-1,-1);return}
            jumpTarget=next
            player.currentTime=pts[next]/1e9
            void load(next,true)
            return
          }
          jumping=false;jumpTarget=-1;last=0
        }
        // Rejeitar antes de pintar pixels ou publicar comandos, inclusive durante seeks.
        if(filter && (i<0||allowed(i)!==i)){
          shown.close()
          if(last){
            const lost=Math.max(0,meta.presentedFrames-last-1)
            counts.missed+=lost
            for(let k=0;k<lost;k++)measure(counts,'Sem callback')
            counts.dropped=player.getVideoPlaybackQuality().droppedVideoFrames
          }
          if(i<0||player.seeking){last=0;report({...counts});return}
          const next=allowed(i)
          if(next<0){last=0;report({...counts});void go(pts.length-1,-1);return}
          jumping=true;jumpTarget=next;last=0;counts.jumps++
          player.currentTime=pts[next]/1e9
          void load(next,true)
          report({...counts})
          return
        }
        if(last){
          const lost=Math.max(0,meta.presentedFrames-last-1)
          counts.missed+=lost
          for(let k=0;k<lost;k++)measure(counts,'Sem callback')
        }
        last=meta.presentedFrames
        paint(shown,shown.displayWidth,shown.displayHeight)
        shown.close()
        flushSync(()=>publish(i,ready.get(i-i%512),true))
        if(i>=0){
          void load(i,true)
          if(i+512<pts.length)void load(i+512,true)
          if(filter){
            const upcoming=filter.find(c=>c.first>i)
            if(upcoming){
              const land=allowed(upcoming.first)
              if(land>=0)void load(land,true)
            }
          }
        }
      }
      try{
        player.playbackRate=rateRef.current
        player.currentTime=pts[start]/1e9
        callback=player.requestVideoFrameCallback(tick)
        await player.play()
        if(id===generation)setPlaying(true)
        else player.pause()
      }catch{if(id===generation){invalidate();fail('Reprodução contínua indisponível')}}
    }
    commands.current={stop,filter:items=>{
      filter=items?.filter(item=>item.status==='confirmed').sort((a,b)=>a.first-b.first)??null
      void go(Math.max(0,selected))
    },step:dir=>go(selected+dir,dir),go,toggle,jump:s=>go(locate(pts,s,false))}
    function key(e:KeyboardEvent){
      if((e.target as HTMLElement).closest('input,textarea,select,button,[contenteditable],dialog')||e.ctrlKey||e.metaKey||e.altKey)return
      if(e.key===' ')void toggle()
      else if(e.key==='Home')void go(0)
      else if(e.key==='End')void go(pts.length-1)
      else if(['ArrowLeft','ArrowRight'].includes(e.key)){
        const dir=e.key==='ArrowLeft'?-1:1
        void go(e.shiftKey?locate(pts,pts[selected]/1e9+dir*5,false):selected+dir,dir)
      }else if(e.key.toLowerCase()==='f')void display.closest('article')?.requestFullscreen()
      else return
      e.preventDefault()
    }
    async function init(){
      const m=await get(base+'manifest')
      if(signal.aborted)return
      revision=m.revision
      player.preload='metadata'
      player.src=url('video')
      if(!m.count){fail(m.reason);return}
      if(!Number.isSafeInteger(m.count)||m.count<1||m.count>5500000)throw Error('Índice excede o limite')
      pts=new Float64Array(m.count)
      for(let start=0;start<m.count;start+=32768){
        const chunk:string[]=await get(url('index?start='+start))
        if(chunk.length!==Math.min(32768,m.count-start))throw Error('Índice incompleto')
        pts.set(chunk.map(t=>{
          if(!Number.isSafeInteger(Number(t)))throw Error('Precisão temporal insuficiente')
          return Number(t)
        }),start)
      }
      if(signal.aborted)return
      if(pts[0]!==0||pts.some((t,i)=>i>0&&t<=pts[i-1]))throw Error('Origem ou PTS ambíguo')
      connect({pts,revision})
      setTotal(pts.length);setEnd(pts[pts.length-1]/1e9)
      window.addEventListener('keydown',key)
      selected=Math.min(pts.length-1,resume.current)
      if(!currentMode.current)await go(selected)
    }
    void init().catch(e=>{if(!signal.aborted)fail(e.message)})
    return ()=>{controller.abort();invalidate();window.removeEventListener('keydown',key);player.removeAttribute('src');player.load()}
  },[name,generation])
  const row=view.row
  const eventState=view.feedback
  const value=(key:string)=>row?.[key]==null?'—':typeof row[key]==='boolean'?labels[String(row[key])]:String(row[key])
  return <article className="replay">
    <div className="heading flex items-center gap-4 flex-wrap">
      <a href="#">← Catálogo</a><h1>{name}</h1>
      {working?<span>Curadoria em andamento · Inelegível</span>:dirty?<span>Edição não confirmada</span>:details && <span>Técnica · {labels[details.technical_status]}　 Revisão · {labels[details.semantic_review]}　 Elegível · {details.eligible_for_training?'Sim':'Não'}</span>}
      <a href={"#analytics/"+name}>Analytics →</a>
      <button className="ml-auto" onClick={e=>document.fullscreenElement?document.exitFullscreen():e.currentTarget.closest('article')?.requestFullscreen()}>Tela cheia</button>
    </div>
    {conflict&&<p role="alert">{conflict} <button onClick={()=>location.reload()}>Atualizar sessão</button></p>}
    {error && <p role="alert">{error}</p>}
    <div className="workspace">
      <div className="panel overflow-hidden">
        <video preload="none" ref={video} hidden={!error || !!total} controls muted playsInline onEnded={()=>{setPlaying(false);commands.current?.go(total-1)}}
          onError={e=>{if(!e.currentTarget.getAttribute('src'))return;setPlaying(false);setView({id:-1,reason:'Sincronização indisponível'});fail('Vídeo ausente, incompleto ou incompatível')}}/>
        <canvas ref={canvas} hidden={!!error&&!total} aria-label="Frame apresentado" data-frame={view.id}/>
        <section hidden={!total}>
          <fieldset disabled={working||!!conflict} className="min-w-0">
          {pendingCuts&&<div className="cur-row playback-mode">
            <b>Reprodução</b>
            <button disabled={working||!!conflict} aria-pressed={!curated} onClick={()=>switchMode(false)}>Gravação atual</button>
            <button disabled={working||!!conflict} aria-pressed={curated} onClick={()=>switchMode(true)}>Prévia do resultado</button>
            <span>{curated?'Só o que ficará após a confirmação':'Todos os frames da sessão'}</span>
          </div>}
          <input className="w-full" aria-label="Progresso" type="range" min={0} max={end} step="any" value={position}
            onChange={e=>commands.current?.jump(+e.target.value)}/>
          <div className="tools flex gap-3 flex-wrap items-center">
            <button title="Primeiro" onClick={()=>commands.current?.go(0)}>│◀</button>
            <button title="Anterior" onClick={()=>commands.current?.step(-1)}>◀</button>
            <button onClick={()=>commands.current?.toggle()}>{playing?'Pausar':'Reproduzir'}</button>
            <button title="Seguinte" onClick={()=>commands.current?.step(1)}>▶</button>
            <button title="Último" onClick={()=>commands.current?.go(total-1)}>▶│</button>
            <select aria-label="Velocidade" value={String(rate)} onChange={e=>{const v=+e.target.value;rateRef.current=v;setRate(v);if(video.current)video.current.playbackRate=v}}>
              {[.25,.5,1,1.5,2].map(v=><option key={v} value={v}>{v}×</option>)}</select>
            {clock(position)} / {clock(end)}
            <form onSubmit={e=>{e.preventDefault();commands.current?.go(Number(new FormData(e.currentTarget).get('id')))}}><input name="id" type="number" min="0" max={total-1} required placeholder="frame_id" aria-label="frame_id"/><button>Ir</button></form>
          </div>
          <small>Espaço · reproduzir ou pausar　 ← → · um frame　 Shift + ← → · 5 s　 Home / End · extremos　 F · tela cheia</small>
          </fieldset>
          <p className="muted">Contínuo · {stats.presented} apresentados · {stats.associated} associados · {stats.unavailable} indisponíveis · Cobertura {stats.presented?(100*stats.associated/stats.presented).toFixed(2)+'%':'—'} · {stats.dropped} descartados · {stats.missed} sem callback{stats.jumps?` · ${stats.jumps} saltos`:''}</p>
          {Object.entries(stats.reasons).map(([k,n])=><small key={k}>{k} · {n}</small>)}
        </section>
      </div>
      <aside className="panel">
        <section><h3>Controle · {view.reason??'Válido'}</h3>
          <div className="sticks">{stick(row?.yaw??null,row?.throttle??null,'Yaw','Throttle')}{stick(row?.roll??null,row?.pitch??null,'Roll','Pitch')}</div>
          <small>Associação do dataset. Latência física não medida.</small>
        </section>
        <section><h3>Frame e sincronização</h3><dl>{fields.map(k=><div key={k}><dt>{k}</dt><dd>{value(k)}</dd></div>)}</dl></section>
        <section><h3>Force Feedback</h3>
          {row && ['captured_events','available_no_events'].includes(eventState??'')?
            row.events.length?row.events.map(e=><p key={e.feedback_id}>{e.feedback_timestamp_ns} ns · tipo {e.event_type} · código {e.event_code} · valor {e.event_value}</p>):row.open_interval?'Sem evento no instante':'Sem eventos no intervalo':
            eventState==='compromised'?'Captura comprometida':'Indisponível'}
          {row?.open_interval===true && <small>Último frame sem limite final confirmado. Apenas o instante de captura foi consultado.</small>}
        </section>
      </aside>
    </div>
    {notice&&<p role="status">{notice}</p>}
    {timeline&&<Timeline key={generation} edition={edition} onDetails={setDetails} conflict={conflictHandler}
      suspended={working||!!conflict} curated={curated} busy={v=>{
      busy(v)
      if(v)commands.current?.stop()
    }} initialHistory={saved.current?.revision===timeline.revision?saved.current.history:undefined} reload={(message,history)=>{
      saved.current=history?{revision:timeline.revision,history}:null
      currentMode.current=false;setCurated(false)
      if(view.id>=0)resume.current=view.id
      store(undefined);markDirty(false);halt('')
      connect(undefined);setDetails(undefined);busy(false);notify(message);update()
      setView({id:-1});fail('');restart(n=>n+1)
    }} {...timeline} name={name} frame={view.id} go={i=>commands.current?.go(i)}/>}
  </article>
}
