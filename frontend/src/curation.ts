export const reasons:Record<string,string> = {
  manual:'Seleção manual', outside_simulator:'Fora do simulador', menu_loading:'Menu ou carregamento', reset:'Reset',
  capture_issue:'Problema de captura', unsuitable_demo:'Demonstração inadequada',
}
export type Item={first:number,last:number,reason:string,status:'confirmed'|'candidate'|'rejected',source?:number}
export type Saved=Item & {start_ns:string,end_ns:string,first_pts:string,last_pts:string}
export type Summary={intervals:Saved[],excluded:number,kept:number,candidates:number,excluded_ns:string,kept_ns:string}
export type State=Summary & {revision:string,technical:string,approved:boolean,eligible:boolean,recovery:boolean,reasons:string[]}
export function selection(a:number,b:number):Item {
  return {first:Math.min(a,b),last:Math.max(a,b),reason:'manual',status:'confirmed'}
}
export function changes(items:Saved[],draft:Item,remove:boolean){
  const result:Item[]=items.map(({first,last,reason,status,source})=>({first,last,reason,status,source}))
  if(draft.source==null)result.push(draft)
  else result.splice(draft.source,1,...remove?[]:[draft])
  return result
}
export function seconds(value:string){
  const n=BigInt(value)
  return (n/1000000000n).toString()+','+(n%1000000000n).toString().padStart(9,'0').slice(0,6)+' s'
}

export function editIntervals(items:Item[],draft:Item,total:number,keep:boolean,editing?:number):Item[]{
  const {first,last,reason}=draft
  const cut=(a:number,b:number):Item=>({first:a,last:b,reason,status:'confirmed'})
  if(keep){
    const outside:Item[]=[]
    if(first>0)outside.push(cut(0,first-1))
    if(last<total-1)outside.push(cut(last+1,total-1))
    return [...items.filter(x=>x.status==='rejected'),...outside]
  }
  // Mantém os motivos dos demais trechos. A seleção substitui somente a parte sobreposta.
  const result:Item[]=[]
  items.forEach((item,i)=>{
    if(i===editing)return
    if(item.status==='rejected'||item.last<first||item.first>last){result.push(item);return}
    if(item.first<first)result.push({...item,last:first-1})
    if(item.last>last)result.push({...item,first:last+1})
  })
  result.push(cut(first,last))
  return result.sort((a,b)=>a.first-b.first)
}

export function keptFrame(cuts:Item[],id:number,direction:number,total:number){
  const ranges=direction<0?[...cuts].reverse():cuts
  for(const cut of ranges){
    if(cut.status==='confirmed'&&cut.first<=id&&id<=cut.last)
      id=direction<0?cut.first-1:cut.last+1
  }
  return id>=0&&id<total?id:-1
}

export type Effect={frames:number,kept:number,actions:number,duration_ns:string,estimated_bytes:number,video_bytes:number,reencode:boolean}
export function megabytes(bytes:number){
  return (bytes/1e6).toFixed(1).replace('.',',')+' MB'
}
