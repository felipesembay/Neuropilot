import { expect, test } from 'vitest'
import { duration, selectRows, type Session } from './catalog'

const session: Session = {
  session_id: 'voo_2', schema_version: '1.4', legacy: false, started_at: null,
  session_status: 'completed', technical_status: 'approved', semantic_review: 'pending',
  eligible_for_training: false, frames: 20, training_candidates: 20, eligible_frames: 0,
  duration_s: 125, storage_bytes: 9000, rejection_reasons: ['semantic_review_pending'],
}
const rows = [session, {...session, session_id: 'voo_10', frames: 12, legacy: true},
  {...session, session_id: 'fim', frames: null, session_status: 'interrupted'}]

test('combina busca e filtros sem transformar aprovação técnica em elegibilidade', () => {
  expect(selectRows(rows, ' VOO ', {legacy: 'false', technical_status: 'approved'}, 'frames', false))
    .toEqual([session])
  expect(selectRows(rows, '', {eligible_for_training: 'true'}, 'frames', true)).toEqual([])
})
test('ordem numérica preserva os originais e deixa ausentes no fim', () => {
  expect(selectRows(rows, '', {}, 'frames', false).map(r => r.frames)).toEqual([12, 20, null])
  expect(selectRows(rows, '', {}, 'frames', true)).toEqual(rows)
  expect(rows[0]).toBe(session)
})
test('duração ausente, zero e sessões longas', () => {
  expect([null,0,3601].map(duration)).toEqual(['—','00:00','01:00:01'])
})
test('ordena datas pelo instante mesmo com fusos diferentes', () => {
  const early = {...session, started_at: '2026-12-12T12:00:00Z'}
  const late = {...session, started_at: '2026-12-12T10:00:00-03:00'}
  expect(selectRows([early, session, late], '', {}, 'started_at', true)).toEqual([late, early, session])
})
