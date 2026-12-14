import {expect,test} from 'vitest'
import {changes,seconds,selection} from './curation'
test('arraste invertido e fim inclusivo',()=>{
  expect(selection(2518,2517)).toMatchObject({first:2517,last:2518})
  expect(selection(0,0)).toMatchObject({first:0,last:0})
})
test('edição e remoção conservam os outros intervalos',()=>{
  const items=[0,2].map((first,source)=>({...selection(first,first),source,start_ns:'1',end_ns:'2',first_pts:'0',last_pts:'1'}))
  expect(changes(items,{...selection(3,4),source:1},false).map(x=>x.first)).toEqual([0,3])
  expect(changes(items,{...selection(0,0),source:0},true).map(x=>x.source)).toEqual([1])
})
test('int64 preservado até a apresentação',()=>{
  expect(seconds('9223372036854775999')).toBe('9223372036,854775 s')
  expect(seconds('41950880000')).toBe('41,950880 s')
})

import {editIntervals,keptFrame} from './curation'
test('arquivar e excluir o complemento preservam exatamente os mesmos IDs',()=>{
  const keep=editIntervals([],selection(0,2514),3611,true)
  const cut=editIntervals([],selection(2515,3610),3611,false)
  expect(keep).toEqual(cut)
  const ids=Array.from({length:3611},(_,i)=>i)
  expect(ids.filter(i=>keptFrame(keep,i,1,3611)===i)).toEqual(ids.slice(0,2515))
  expect(ids.filter(i=>keptFrame(cut,i,1,3611)!==i)).toEqual(ids.slice(2515))
})
test('intervalos separados, adjacentes e passos em ambas as direções',()=>{
  const cuts=[selection(0,2),selection(4,6),selection(7,8),selection(10,11)]
  expect(keptFrame(cuts,0,1,12)).toBe(3)
  expect(keptFrame(cuts,4,1,12)).toBe(9)
  expect(keptFrame(cuts,8,-1,12)).toBe(3)
  expect(keptFrame(cuts,11,1,12)).toBe(-1)
  expect(keptFrame(cuts,11,-1,12)).toBe(9)
})
test('arquivar mantém somente a faixa escolhida, excluir preserva os buracos anteriores',()=>{
  const initial=[selection(2,5)]
  expect(editIntervals(initial,selection(4,8),10,true)).toEqual([selection(0,3),selection(9,9)])
  expect(editIntervals(initial,selection(4,8),10,false)).toEqual([selection(2,3),selection(4,8)])
  expect(editIntervals(initial,selection(0,9),10,true)).toEqual([])
})
