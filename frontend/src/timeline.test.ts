import {expect,test} from 'vitest'
import {boundary,frameAt,trace,windowAround} from './timeline'
import {limits,ratio} from './analytics'
const pts=new Float64Array([0,1e6,2e6,50e6,55e6,60e6])
test('navegação não pressupõe FPS nominal',()=>{
  expect(frameAt(pts,[0,5],.04)).toBe(2)
  expect(frameAt(pts,[0,5],.82)).toBe(3)
  expect(frameAt(pts,[1,4],1)).toBe(4)
  expect(windowAround(pts,[0,5],.5,0)).toEqual([0,3])
  expect(windowAround(pts,[0,3],1,.5,1)).toEqual([2,5])
})
test('desenho interrompido e fronteira sem perda de int64',()=>{
  const path=trace([['1','0',0,0,0,1],null,['3','1',1,0,0,0]],0,0,1)
  expect(path.match(/M/g)).toHaveLength(2)
  expect(path).not.toContain('H')
  const sample={frame_id:'2517',capture_ns:'9007199254740993'}
  expect(boundary(sample)).toEqual(sample)
})
test('classes e população vazia',()=>{
  expect(limits(0,'throttle')).toEqual([0,.025])
  expect(limits(20,'yaw')[0]).toBe(0)
  expect(ratio(0,0)).toBe('—')
})
