export type Sample = {
  frame_id:string, pts_ns:string, valid:boolean, invalid_reason:string|null,
  yaw:number|null, throttle:number|null, pitch:number|null, roll:number|null,
  events:Record<string,string|number>[], [field:string]:unknown
}

export function locate(pts:Float64Array, seconds:number, exact=true) {
  const ns=Math.round(seconds*1e9)
  let a=0,b=pts.length
  while(a<b){
    const m=(a+b)>>>1
    if(pts[m]<ns) a=m+1
    else b=m
  }
  if(a===pts.length || (a && ns-pts[a-1]<pts[a]-ns)) a--
  if(!exact) return a
  const gap=Math.min(a ? pts[a]-pts[a-1] : Infinity,a+1<pts.length ? pts[a+1]-pts[a] : Infinity)
  const error=Math.abs(pts[a]-ns)
  return error<=1000 && 2*error<gap ? a : -1
}

export function coverage(){
  return {presented:0, associated:0, unavailable:0, dropped:0, missed:0, jumps:0,
    reasons:{} as Record<string,number>}
}

export function measure(stats:ReturnType<typeof coverage>, reason:string|null){
  stats.presented++
  if(reason){
    stats.unavailable++
    stats.reasons[reason]=(stats.reasons[reason]??0)+1
  }else stats.associated++
}
