import {useState,useEffect,useMemo,useLayoutEffect,useRef} from 'react'
import {api,Dialog} from './Controls'
import {labels,type Details} from './catalog'
import {editIntervals,selection,reasons,seconds,megabytes,type Effect,type Item,type Summary,type State} from './curation'
import './curation.css'

type Job={id:string,done:boolean,phase:string,ok:boolean}
type Props={onDetails:(d:Details)=>void,name:string,revision:string,pts:Float64Array,frame:number,go:(i:number)=>void,
  edition:(items:Item[],dirty:boolean)=>void,busy:(v:boolean)=>void,initialHistory?:Item[][],reload:(message:string,history?:Item[][])=>void}

async function send<T>(base:string,key:string,revision:string,body:object,signal?:AbortSignal):Promise<T>{
  const {token}=await api<{token:string}>('csrf')
  const res=await fetch('/api/v1/'+base+'/'+key,{method:key==='annotations'?'PUT':'POST',signal,
    headers:{'Content-Type':'application/json','If-Match':'"'+revision+'"','X-CSRF-Token':token},
    body:JSON.stringify(body)})
  const data=await res.json()
  if(!res.ok)throw Error(typeof data.detail==='string'?data.detail:'Confira os limites e o motivo.')
  return data
}

export function useCuration({name,revision,pts,frame,go,busy,reload,edition,onDetails,initialHistory}:Props){
  const base='sessions/'+name+'/curation'
  const [doc,setDoc]=useState<State>()
  const [empty,clear]=useState('')
  const [mode,select]=useState(false)
  const [draft,set]=useState<Item>(),[editing,edit]=useState<number>()
  const [history,saveHistory]=useState<Item[][]>(initialHistory??[])
  const historyRef=useRef(history)
  historyRef.current=history
  const [job,track]=useState(''), [phase,progress]=useState('')
  const [error,fail]=useState(''), [confirm,ask]=useState(false)
  const [effect,measure]=useState<{value?:Effect,error?:string}>(), [agreed,agree]=useState(false)
  const [preview,show]=useState<{body:object,value?:Summary,error?:string}>()
  const last=pts.length-1
  const editable=!!doc&&!doc.recovery&&!phase&&!confirm
  const dirty=history.length>0
  const original=useMemo(()=>doc?.intervals.map(({first,last,reason,status,source})=>({first,last,reason,status,source}))??[],[doc])
  const items=history.at(-1)??original
  useLayoutEffect(()=>{if(doc)edition(items,dirty)},[items,doc,dirty,edition])
  function cancel(){set(undefined);edit(undefined)}
  function apply(next:Item[]){saveHistory(h=>[...h.slice(-99),next]);cancel()}
  function start(a:number,b:number){
    if(!editable)return
    const {first,last}=selection(a,b)
    set(draft?{...draft,first,last}:selection(a,b))
  }
  function mark(edge:'first'|'last'){
    if(!editable||frame<0)return
    select(true)
    const item=draft??selection(frame,frame)
    set({...item,first:edge==='first'?frame:Math.min(frame,item.first),
      last:edge==='last'?frame:Math.max(frame,item.last)})
  }
  useEffect(()=>{
    let live=true
    api<State & {job?:Job,detail:Details}>(base).then(data=>{
      if(!live)return
      if(data.job){busy(true);progress(data.job.phase);track(data.job.id)}
      else if(data.revision===revision){setDoc(data);onDetails(data.detail)}
      else fail('Revisão alterada. Recarregue a sessão.')
    }).catch(e=>{
      if(!live)return
      fail(e.message)
      api<Details>('sessions/'+name).then(d=>{if(live)onDetails(d)}).catch(()=>{})
    })
    return ()=>{live=false}
  },[base,revision])
  useEffect(()=>{
    if(!job)return
    let live=true,timer:number
    async function poll(){
      try{
        const data=await api<Job>(base+'/jobs/'+job)
        if(!live)return
        if(data.done){reload(data.phase,data.ok?undefined:historyRef.current);return}
        progress(data.phase)
        timer=window.setTimeout(poll,350)
      }catch{if(live)reload('Conexão interrompida. Conferindo a sessão…',historyRef.current)}
    }
    void poll()
    return ()=>{live=false;clearTimeout(timer)}
  },[job,base])
  useEffect(()=>{
    function key(e:KeyboardEvent){
      if(!editable||e.ctrlKey||e.altKey||e.metaKey||e.isComposing||
        (e.target as HTMLElement).closest('input,textarea,select,[contenteditable],dialog'))return
      if(e.key==='Escape')cancel()
      else if(e.key.toLowerCase()==='i')mark('first')
      else if(e.key.toLowerCase()==='o')mark('last')
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown',key)
    return ()=>window.removeEventListener('keydown',key)
  })
  const body=useMemo(()=>dirty&&!phase?{intervals:items}:null,[dirty,items,phase])
  useEffect(()=>{
    if(!body)return
    const ctl=new AbortController()
    const timer=setTimeout(()=>send<Summary>(base,'preview',revision,body,ctl.signal)
      .then(value=>{if(!ctl.signal.aborted)show({body,value})})
      .catch(e=>{if(!ctl.signal.aborted)show({body,error:e.message})}),180)
    return ()=>{ctl.abort();clearTimeout(timer)}
  },[base,revision,body])
  async function submit(action:string,payload:object){
    ask(false);busy(true);progress('Solicitando operação…');fail('')
    try{track((await send<Job>(base,action,revision,payload)).id)}
    catch(e){reload((e as Error).message,history)}
  }
  // A edição só existe no navegador até a confirmação.
  useEffect(()=>{
    if(!dirty)return
    const warn=(e:BeforeUnloadEvent)=>e.preventDefault()
    window.addEventListener('beforeunload',warn)
    return ()=>window.removeEventListener('beforeunload',warn)
  },[dirty])
  const cuts=items.filter(x=>x.status==='confirmed').length
  async function review(){
    ask(true);measure(undefined);agree(false)
    if(!cuts)return
    try{measure({value:await send<Effect>(base,'effect',revision,{intervals:items})})}
    catch(e){measure({error:(e as Error).message})}
  }
  const ready=body&&preview?.body===body?preview:undefined
  const stats=dirty?ready?.value:doc
  const pending=items.some(x=>x.status==='candidate')
  const kept=useMemo(()=>{
    const spans:string[]=[]
    let first=0
    for(const item of items){
      if(item.status!=='confirmed')continue
      if(first<item.first)spans.push(first+'–'+(item.first-1))
      first=item.last+1
    }
    if(first<=last)spans.push(first+'–'+last)
    return spans.join(', ')||'Nenhum'
  },[items,last])
  const duration=doc?BigInt(doc.excluded_ns)+BigInt(doc.kept_ns):0n
  function limit(edge:'first'|'last',title:string){
    const n=draft?.[edge]??(edge==='first'?0:last)
    function adjust(v:number){
      if(!Number.isInteger(v)||v<0||v>last)return
      select(true)
      const base=draft??selection(0,last)
      set({...base,first:edge==='first'?v:Math.min(base.first,v),last:edge==='last'?v:Math.max(v,base.last)})
    }
    return <div className="cur-row"><label>{title} <input type="number" aria-label={title} value={empty===edge?'':n} onBlur={()=>clear('')} onFocus={e=>e.target.select()}
      min={0} max={last} onChange={e=>{clear(e.target.value?'':edge);adjust(e.target.valueAsNumber)}}/></label>
      <button aria-label={title+' anterior'} disabled={n===0} onClick={()=>adjust(n-1)}>−</button>
      <button aria-label={title+' seguinte'} disabled={n===last} onClick={()=>adjust(n+1)}>+</button>
      <button title="Ir ao frame" onClick={()=>go(n)}>{seconds(String(pts[n]))}</button></div>
  }
  const controls=<div className="cur-row cur-mode">
    <button aria-pressed={!mode} onClick={()=>select(false)}>Navegação</button>
    <button aria-pressed={mode} disabled={!editable} onClick={()=>select(true)}>Seleção</button>
    <span>{mode?'Arraste para selecionar':'Arraste para deslocar'}</span>
    <span className="ml-auto cur-yes">■ Mantido</span><span className="cur-red">■ Excluído</span>
    <span className="cur-blue">■ Seleção</span>
  </div>
  const blocked=!!phase
  const panel=<section className="curation" aria-label="Curadoria semântica">
    <div className="cur-row"><h2>Curadoria</h2>
      {phase?<strong role="status">{phase} · Inelegível</strong>:doc&&<>
        <b className={dirty||cuts?'cur-warn':''}>{dirty||cuts?'Edição não confirmada':'Sem alterações pendentes'}</b>
        <span>Técnica · {labels[doc.technical]}</span>
        <b>{doc.approved&&!dirty?'Revisão aprovada':'Revisão pendente'}</b>
        <span>Elegível · {doc.eligible&&!dirty?'Sim':'Não'}</span></>}
    </div>
    {error&&<p role="alert">{error} <button onClick={()=>location.reload()}>Recarregar</button></p>}
    {!doc&&!phase&&!error&&<p>Conferindo a sessão…</p>}
    {doc&&!phase&&<>
      {doc.recovery&&<p role="alert">Operação interrompida. Revalidar manterá a revisão pendente.</p>}
      <div className="cur-row cur-impact">
        <span>Atuais <strong>{pts.length}</strong> · {seconds(String(duration))}</span>
        <span className="cur-yes">Mantidos <strong>{stats?.kept??'…'}</strong> · {stats&&seconds(stats.kept_ns)}</span>
        <span className="cur-red">A excluir <strong>{stats?.excluded??'…'}</strong> · {stats&&seconds(stats.excluded_ns)}</span>
        <span>{dirty?'Prévia · ':''}Verde indica o que ficará na sessão.</span>
      </div>
      <p className="kept-summary">Frames mantidos na edição · <b>{kept}</b></p>
      {ready?.error&&<p role="alert">{ready.error}</p>}
      <fieldset disabled={!editable} className="cur-edit">
        <div className="cur-row">{limit('first','Início')}{limit('last','Fim')}
          <button disabled={frame<0} onClick={()=>mark('first')}>Marcar início · I</button>
          <button disabled={frame<0} onClick={()=>mark('last')}>Marcar fim · O</button>
          <button onClick={()=>{select(true);set({...draft??selection(Math.max(0,frame),last),last})}}>Até o final</button>
          {draft&&<button onClick={cancel}>Cancelar · Esc</button>}
        </div>
        {draft&&<div className="cur-row"><b>Seleção · {draft.first} a {draft.last} ({draft.last-draft.first+1} frames)</b>
          <label>Motivo <select value={Object.hasOwn(reasons,draft.reason)?draft.reason:''}
            onChange={e=>set({...draft,reason:e.target.value})}>
            {Object.entries(reasons).map(([v,label])=><option key={v} value={v}>{label}</option>)}
            <option value="">Outro motivo</option></select></label>
          {!Object.hasOwn(reasons,draft.reason)&&<input aria-label="Outro motivo" placeholder="Descreva o motivo" maxLength={512}
            value={draft.reason} onChange={e=>set({...draft,reason:e.target.value})}/>}
        </div>}
        <div className="cur-row">
          <button className="keep" disabled={!draft?.reason.trim()||pending} onClick={()=>draft&&apply(editIntervals(items,draft,pts.length,true))}>Manter só a seleção</button>
          <button className="exclude" disabled={!draft?.reason.trim()} onClick={()=>draft&&apply(editIntervals(items,draft,pts.length,false,editing))}>Excluir seleção</button>
          <span>{draft?'Manter fica só com o trecho azul. Excluir retira esse trecho.':'Selecione na faixa ou ajuste Início e Fim.'}</span>
        </div>
      </fieldset>
      <div className="cur-row">
        <button disabled={!dirty} onClick={()=>{saveHistory(h=>h.slice(0,-1));cancel()}}>Desfazer</button>
        <button disabled={!editable||!items.some(i=>i.status!=='rejected')} onClick={()=>apply(items.filter(i=>i.status==='rejected'))}>Restaurar todos os frames</button>
        <span>Nada é apagado antes da confirmação definitiva.</span>
        <button className="ml-auto" disabled={!editable||!stats||!!draft||pending||!stats.candidates||
          !cuts&&(doc.approved||doc.technical!=='approved')} onClick={()=>void review()}>Confirmar edição definitiva</button>
      </div>
      <div className="cur-list">
        {items.every(x=>x.status==='rejected')&&<p>Todos os frames estão na edição.</p>}
        {items.map((item,i)=>item.status!=='rejected'&&
          <div className="cur-row" key={i}><button onClick={()=>go(item.first)}>#{item.first} – {item.last}</button>
            <span>{item.status==='candidate'?'A decidir':'A excluir'} · {Object.hasOwn(reasons,item.reason)?reasons[item.reason]:item.reason}</span>
            <button className="ml-auto" disabled={!editable||!!draft} onClick={()=>{select(true);set(item);edit(i)}}>Editar</button>
            <button disabled={!editable||!!draft} onClick={()=>apply(items.filter((_,k)=>i!==k))}>Restaurar trecho</button></div>)}
      </div>
      {!stats?.candidates&&stats&&<p role="alert">Nenhum frame candidato. Restaure um trecho válido antes de confirmar.</p>}
      {pending&&<p>Resolva os trechos a decidir antes de confirmar.</p>}
      {!dirty&&<div className="cur-row"><span>{doc.reasons.map(r=>labels[r]??r).join(' · ')}</span>
        <button className="ml-auto" disabled={!!draft} onClick={()=>submit('revalidate',{})}>Revalidar</button></div>}
      {confirm&&!cuts&&<Dialog title="Confirmar revisão" close={()=>ask(false)}>
        <p>Confirmo que revisei toda a sessão {name}. Nenhum frame será apagado. Há {doc.candidates} candidatos.</p>
        <div className="cur-row"><button onClick={()=>ask(false)}>Cancelar</button>
          <button onClick={()=>submit('apply',{confirm:true,edit:{intervals:items}})}>Confirmar aprovação humana</button></div>
      </Dialog>}
      {confirm&&!!cuts&&<Dialog title="Apagar trechos definitivamente" close={()=>ask(false)}>
        {effect?.error&&<p role="alert">{effect.error}</p>}
        {!effect&&<p>Calculando o que será apagado…</p>}
        {effect?.value&&<>
          <p>Confirmo que revisei a sessão {name}. Serão apagados <b>{effect.value.frames}</b> frames
            ({seconds(effect.value.duration_ns)}) e restarão {effect.value.kept} frames. Há cerca de <b>{effect.value.actions}</b> registros de controle nesses intervalos. Os registros necessários para reconstruir os comandos serão preservados.</p>
          <p>Esta confirmação única autoriza duas ações: apagar definitivamente os trechos excluídos e aprovar a revisão semântica dos trechos mantidos. A publicação da elegibilidade continua condicionada à validação oficial.</p>
          <p>Economia estimada: cerca de {megabytes(effect.value.estimated_bytes)} (vídeo atual {megabytes(effect.value.video_bytes)}).</p>
          {effect.value.reencode&&<p>Este corte exige recodificar o vídeo mantido: há perda visual pequena e usa a GPU.</p>}
          <p className="cur-red">Não há como desfazer: não fica cópia do que for apagado. Se a validação falhar, nada é alterado.</p>
          <label><input type="checkbox" checked={agreed} onChange={e=>agree(e.target.checked)}/> Entendo que os trechos serão apagados definitivamente e autorizo a revisão semântica dos trechos mantidos</label>
        </>}
        <div className="cur-row"><button onClick={()=>ask(false)}>Cancelar</button>
          <button disabled={!effect?.value||!agreed} onClick={()=>submit('apply',{confirm:true,edit:{intervals:items}})}>Apagar e publicar</button></div>
      </Dialog>}
    </>}
  </section>
  return {controls,panel,selecting:mode&&editable,start,draft,items,blocked,loaded:!!doc}
}
