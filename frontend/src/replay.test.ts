import {test,expect} from 'vitest'
import {coverage,locate,measure} from './replay'
test('PTS irregulares, precisão e empate',()=>{
  const t=new Float64Array([0,1055000,40000000,40001000])
  expect(locate(t,.001055)).toBe(1)
  expect(locate(t,.02)).toBe(-1)
  expect(locate(t,.0400005)).toBe(-1)
  expect(locate(t,.040001)).toBe(3)
  expect(locate(t,.0006,false)).toBe(1)
})
test('indisponibilidade faz parte do denominador',()=>{
  const c=coverage()
  expect(c.jumps).toBe(0)
  measure(c,null);measure(c,'PTS');measure(c,'PTS')
  expect([c.presented,c.associated,c.unavailable,c.reasons.PTS]).toEqual([3,1,2,2])
})
