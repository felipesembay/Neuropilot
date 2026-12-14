import {locate} from './replay'

export type Point=[string,string,number,number,number,number]|null
export type WindowRange=[number,number]
export function frameAt(pts:Float64Array,[start,end]:WindowRange,position:number){
  const time=pts[start]+(pts[end]-pts[start])*Math.min(1,Math.max(0,position))
  return locate(pts,time/1e9,false)
}
export function windowAround(pts:Float64Array,range:WindowRange,factor:number,pivot=.5,pan=0):WindowRange{
  const [a,b]=range
  const last=pts.length-1
  if(last<1)return [0,0]
  const span=pts[b]-pts[a]
  const next=Math.min(pts[last],span*factor)
  const left=Math.max(0,Math.min(pts[last]-next,pts[a]+(span-next)*pivot+pan*span))
  const start=Math.min(last-1,locate(pts,left/1e9,false))
  return [start,Math.max(start+1,locate(pts,(left+next)/1e9,false))]
}

// A timeline armazena PTS relativos seguros. A fronteira de captura permanece int64 decimal.
export function boundary(row:{capture_ns?:unknown,frame_id:string}){
  return {frame_id:row.frame_id,capture_ns:typeof row.capture_ns==='string'?row.capture_ns:null}
}
export function trace(points:Point[],axis:number,left:number,span:number){
  let path='',first=true
  for(const p of points){
    if(!p){first=true;continue}
    const x=1000*(Number(p[1])-left)/(span||1)
    const y=axis===0?48-46*p[2]:25-23*Number(p[axis+2])
    path+=first?'M'+x+' '+y+'h0.01':'H'+x+'V'+y
    first=false
  }
  return path
}
