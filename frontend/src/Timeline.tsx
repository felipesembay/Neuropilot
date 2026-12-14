import {memo,useEffect,useMemo,useRef,useState,type PointerEvent} from 'react'
import {useCuration} from './Curation'
import {axes,fmt} from './analytics'
import {boundary,frameAt,trace,windowAround,type Point,type WindowRange} from './timeline'
import type {Sample} from './replay'

type Result={points:Point[],markers:Record<string,[Record<string,number>,Record<string,string>]>,feedback:string}
type Props={suspended:boolean,curated:boolean,conflict:(reason:string)=>void,
  edition:(items:import('./curation').Item[],dirty:boolean)=>void,onDetails:(d:import('./catalog').Details)=>void,busy:(value:boolean)=>void,initialHistory?:import('./curation').Item[][],reload:(message:string,history?:import('./curation').Item[][])=>void,name:string,revision:string,pts:Float64Array,frame:number,go:(i:number)=>void}
const flags:Record<string,string>={ff:'Force Feedback',invalid:'Inválidos',gap:'Lacunas',duplicate:'Repetidos',
  lt8:'< 8 ms',lt13:'8 a <13 ms',gt20:'>20 a 25 ms',gt25:'> 25 ms'}
const colors=['accent','danger','warning','violet','blue','blue','warning','danger']
const Plot=memo(function Plot({data,left,span,width}:{data:Result,left:number,span:number,width:number}){
  return <>
    {axes.map((axis,i)=><svg key={axis} className={axis} viewBox="0 0 1000 50" preserveAspectRatio="none">
      <path stroke="var(--border)" strokeDasharray="4 5" d="M0 25H1000"/>
      <path d={trace(data.points,i,left,span)} stroke="currentColor" strokeWidth="1.4" fill="none" strokeLinecap="round" vectorEffect="non-scaling-stroke"/>
    </svg>)}
    <svg className="markers" viewBox={'0 0 '+width+' 80'} preserveAspectRatio="none">
      {Object.keys(flags).map((key,j)=><path key={key} stroke={'var(--'+colors[j]+')'} strokeWidth={key==='ff'?4:1.6}
        d={Object.entries(data.markers).filter(([,m])=>m[0][key]).map(([b])=>'M'+(+b+.5)+' '+(j*10+1)+'v8').join('')}/>)}
    </svg>
  </>
})

export function Timeline(props:Props){
  const {name,revision,pts,frame,go}=props
  const editor=useCuration(props)
  const paused=props.suspended||editor.blocked
  const [range,setRange]=useState<WindowRange>([0,pts.length-1])
  const [width,resize]=useState(800)
  const [data,set]=useState<Result>()
  const [error,fail]=useState(false)
  const [hover,inspect]=useState<number>()
  const [raw,show]=useState<Sample>()
  const area=useRef<HTMLDivElement>(null)
  const drag=useRef<{x:number,range:WindowRange,anchor?:number}|undefined>(undefined)
  const [start,end]=range
  const left=pts[start],span=pts[end]-left
  const base='/api/v1/sessions/'+encodeURIComponent(name)
  const x=(i:number)=>(pts[i]-left)*100/(span||1)+'%'
  const reset=()=>{inspect(undefined);show(undefined)}
  useEffect(()=>{
    const observer=new ResizeObserver(([entry])=>resize(Math.min(2048,Math.max(1,Math.round(entry.contentRect.width)))))
    observer.observe(area.current!)
    return ()=>observer.disconnect()
  },[])
  useEffect(()=>{
    if(paused)return
    const ctl=new AbortController()
    set(undefined);fail(false);reset()
    const timer=setTimeout(()=>fetch(base+'/timeline?'+new URLSearchParams({revision,start:String(start),end:String(end),width:String(width)}),{signal:ctl.signal})
      .then(r=>{if(!r.ok)throw Error();return r.json()})
      .then(d=>{if(!ctl.signal.aborted&&d.revision===revision)set(d)})
      .catch(()=>{if(!ctl.signal.aborted)fail(true)}),100)
    return ()=>{clearTimeout(timer);ctl.abort()}
  },[base,revision,start,end,width,paused])
  useEffect(()=>{
    if(hover==null)return
    if(paused)return
    const ctl=new AbortController()
    const timer=setTimeout(()=>fetch(base+'/replay/samples?revision='+revision+'&start='+hover+'&limit=1',{signal:ctl.signal})
      .then(r=>{
        const code=r.headers.get('X-Replay-Conflict')
        if(r.status===409&&code&&!ctl.signal.aborted)props.conflict(code)
        if(!r.ok)throw Error()
        return r.json()
      }).then(d=>{if(!ctl.signal.aborted)show(d.rows[0])}).catch(()=>{}),45)
    return ()=>{clearTimeout(timer);ctl.abort()}
  },[hover,base,revision,paused])
  const totals=useMemo(()=>{
    const counts:Record<string,number>={}
    for(const [group] of Object.values(data?.markers??{}))
      for(const [k,n] of Object.entries(group)) counts[k]=(counts[k]??0)+n
    return counts
  },[data])
  function pointer(e:PointerEvent<HTMLDivElement>){
    const box=e.currentTarget.getBoundingClientRect(),offset=(e.clientX-box.left)/box.width
    const lane=Math.floor((e.clientY-box.top-200)/10)
    const mark=data?.markers[Math.min(width-1,Math.floor(offset*width))]?.[1][Object.keys(flags)[lane]]
    return mark==null?frameAt(pts,range,offset):Number(mark)
  }
  const hidden=props.curated&&hover!=null&&editor.items.some(x=>x.status==='confirmed'&&x.first<=hover&&hover<=x.last)
  const tip=!paused&&!hidden&&raw?.frame_id===String(hover)?raw:undefined
  return <div className="timeline panel">
    <div className="flex items-center flex-wrap gap-3"><h2>Timeline</h2>
      <span className="timeline-muted">PTS {fmt(left/1e9,6)} – {fmt(pts[end]/1e9,6)} s</span>
      <button className="ml-auto" onClick={()=>setRange(windowAround(pts,range,1,.5,-.7))}>←</button>
      <button onClick={()=>setRange(windowAround(pts,range,1,.5,.7))}>→</button>
      <button onClick={()=>setRange(windowAround(pts,range,2))}>−</button>
      <button onClick={()=>setRange(windowAround(pts,range,.5,frame>=start&&frame<=end?(pts[frame]-left)/(span||1):.5))}>+</button>
      <button onClick={()=>setRange([0,pts.length-1])}>Ajustar tudo</button>
    </div>
    {editor.controls}
    <div className="track-grid">
      <div>{axes.map(a=><div className={'lane '+a} key={a}>{a}<small>{a==='throttle'?'0 a 1':'−1 a 1'}</small></div>)}
        <div className="timeline-muted">Eventos<br/>Cadência</div></div>
      <div className={editor.loaded?"tracks kept":"tracks"} ref={area} onDoubleClick={e=>{
        const box=e.currentTarget.getBoundingClientRect()
        setRange(windowAround(pts,range,.5,(e.clientX-box.left)/box.width))
      }}
        onPointerDown={e=>{drag.current={x:e.clientX,range,anchor:editor.selecting?pointer(e):undefined};e.currentTarget.setPointerCapture(e.pointerId)}}
        onPointerMove={e=>{
          if(drag.current?.anchor!=null)editor.start(drag.current.anchor,pointer(e))
          else if(drag.current && Math.abs(drag.current.x-e.clientX)>4){
            setRange(windowAround(pts,drag.current.range,1,.5,(drag.current.x-e.clientX)/e.currentTarget.clientWidth))
          }else inspect(pointer(e))
        }}
        onPointerUp={e=>{
          if(drag.current?.anchor!=null)editor.start(drag.current.anchor,pointer(e))
          else if(drag.current&&Math.abs(drag.current.x-e.clientX)<=4)go(pointer(e))
          drag.current=undefined
        }}
        onPointerCancel={()=>{drag.current=undefined;reset()}} onPointerLeave={reset}>
        {data?<Plot data={data} left={left} span={span} width={width}/>:<div className="notice">{error?'Dados indisponíveis. Recarregue ou aproxime a janela.':'Carregando faixas…'}</div>}
        {[...editor.items,editor.draft].map((item,i)=>{
          if(!item||item.first>end||item.last<start||item.status==='rejected'&&item!==editor.draft)return null
          const a=Math.max(start,item.first),b=Math.min(end,item.last+1)
          return <i key={i} className={'cur-band '+(item===editor.draft?'draft':item.status)}
            style={{left:x(a),width:(pts[b]-pts[a])*100/(span||1)+'%'}}/>
        })}
        {Object.values(data?.markers??{}).map(([count,first])=>count.cut?<i key={first.cut} className="cut-line" title="Corte: comandos não atravessam este ponto" style={{left:x(Number(first.cut))}}/>:null)}
        {frame>=start&&frame<=end&&<i data-current={frame} className="play-line" style={{left:x(frame)}}/>}
        {hover!=null&&<i className="inspect-line" style={{left:x(hover)}}/>}
      </div>
    </div>
    <div className="timeline-scale">{[0,.25,.5,.75,1].map(q=><span key={q}>{fmt((left+span*q)/1e9,span<1e9?6:2)} s</span>)}</div>
    <div className="flex flex-wrap gap-x-4 gap-y-1">
      {Object.entries(flags).map(([key,label],i)=><span key={key} style={{color:'var(--'+colors[i]+')'}}>
        {label} · {key==='ff'&&data?.feedback==='unavailable'?'indisponível':key==='ff'&&data?.feedback==='compromised'?'comprometido':data?fmt(totals[key]??0):'—'}</span>)}
      {!!totals.cut&&<span className="cur-warn">┆ Cortes · {fmt(totals.cut)}</span>}
    </div>
    <div role="tooltip" className="timeline-tip" data-capture={tip?boundary(tip).capture_ns:undefined}>
      {hover==null?editor.selecting?'Arraste para selecionar · Escolha manter ou excluir e confira os totais antes de confirmar':'Clique para navegar · Arraste para deslocar · Duplo clique para ampliar · Linha contínua indica o frame exibido':
        <>Frame {hover} · PTS {String(pts[hover])} ns {tip&&<> · Captura {String(tip.capture_ns)} ns · {tip.valid?axes.map(k=>k+' '+String(tip[k])).join(' · '):tip.invalid_reason}
          {tip.events.map(event=><div key={event.feedback_id}>FF {event.feedback_timestamp_ns} ns · tipo {event.event_type} · código {event.event_code} · valor {event.event_value}</div>)}</>}</>}
    </div>
    {editor.panel}
  </div>
}
