export const axes=['throttle','yaw','pitch','roll'] as const
export interface Axis {
  bins:number[],mean:number,sd:number,quantiles:number[],approximate:boolean,
  pairs:number,variation:number|null,speed:number|null,center:number,
  saturated:number,negative:number,positive:number
}
export interface Stats {
  population:number,missing:number,used:number,weight:number,axes:Record<string,Axis|null>,
  combinations:Record<string,number>
}
type Measures=Record<string,number|null>
interface Counts {
  frames:number,valid:number,excluded:number,candidates:number,eligible_frames:number,duration:number|null
}
export interface Summary extends Counts {
  name:string,technical:string,review:string,eligible:boolean,stats:Stats,delta:Measures,age:Measures,
  invalid:Record<string,number>,feedback:string,events:Record<string,number>,
  cadence:{official:{effective_fps:number|null,min_local_fps:number|null,local_windows_evaluated:number,
    duplicate_content_frames:number,gaps:number,interval_ms:Measures},
    maximum:number|null,degraded:number,capture:Measures,presentation:Measures}
}
export interface Overview {
  totals:Counts & {unknown_duration:number,technical:Record<string,number>,review:Record<string,number>},
  sessions:Summary[],errors:string[],stats:Stats
}
export const fmt=(n?:number|null,digits=3)=>n==null?'—':n.toLocaleString('pt-BR',{maximumFractionDigits:digits})
export const percent=(n?:number|null)=>n==null?'—':fmt(100*n,2)+'%'
export const ratio=(a:number,b:number)=>b?percent(a/b):'—'
export const limits=(i:number,axis:string)=>{
  const low=axis==='throttle'?0:-1
  return [low+(1-low)*i/40,low+(1-low)*(i+1)/40]
}
