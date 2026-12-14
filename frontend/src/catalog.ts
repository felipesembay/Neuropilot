export interface Session {
  session_id: string
  schema_version: string | null
  legacy: boolean
  started_at: string | null
  session_status: string
  technical_status: 'approved' | 'rejected' | 'unknown'
  semantic_review: 'approved' | 'pending' | 'invalid_annotations' | 'unknown'
  eligible_for_training: boolean
  frames: number | null
  training_candidates: number | null
  eligible_frames: number
  duration_s: number | null
  storage_bytes: number
  rejection_reasons: string[]
}

export interface Details extends Session {
  effective_fps: number | null
  resolution: string | null
  actions: number | null
  feedback: number | null
  temporal_valid: number | null
  excluded: number | null
}

export const filters = {
  technical_status: 'Qualidade técnica',
  semantic_review: 'Revisão semântica',
  eligible_for_training: 'Elegibilidade',
  session_status: 'Gravação',
  legacy: 'Legada',
}
export type Filters = Partial<Record<keyof typeof filters, string>>
export const columns = {
  session_id: 'Sessão', duration_s: 'Duração', frames: 'Frames', storage_bytes: 'Tamanho',
  technical_status: 'Técnica', semantic_review: 'Revisão', eligible_for_training: 'Elegível',
  started_at: 'Data',
}
export type Column = keyof typeof columns

function instant(value: string | null) {
  const time = value ? Date.parse(value) : NaN
  return Number.isFinite(time) ? time : null
}

export function selectRows(rows: Session[], search: string, active: Filters, key: Column, desc: boolean) {
  const query = search.trim().toLowerCase()
  return rows.filter(row =>
    row.session_id.toLowerCase().includes(query) &&
    Object.entries(active).every(([field, value]) => !value || String(row[field as keyof Filters]) === value)
  ).sort((a, b) => {
    const first = key === "started_at" ? instant(a.started_at) : a[key]
    const second = key === "started_at" ? instant(b.started_at) : b[key]
    if (first === null || second === null) return Number(first === null) - Number(second === null)
    const cmp = typeof first === 'number' && typeof second === 'number'
      ? first - second : String(first).localeCompare(String(second), 'pt-BR', { numeric: true })
    return (desc ? -cmp : cmp) || a.session_id.localeCompare(b.session_id)
  })
}

export const count = (n: number | null) => n?.toLocaleString('pt-BR') ?? '—'
export function size(bytes: number) {
  const mb = bytes / 1e6
  return (mb >= 1000 ? mb / 1000 : mb).toLocaleString('pt-BR', {
    maximumFractionDigits: mb >= 1000 ? 2 : 1,
  }) + (mb >= 1000 ? ' GB' : ' MB')
}
export function duration(seconds: number | null) {
  if (seconds === null) return '—'
  const whole = Math.floor(seconds)
  const pad = (n: number) => String(n).padStart(2, '0')
  const hour = Math.floor(whole / 3600)
  return (hour ? pad(hour) + ':' : '') + pad(Math.floor(whole / 60) % 60) + ':' + pad(whole % 60)
}

export const labels: Record<string, string> = {
  cancelled: 'Cancelada', countdown: 'Contagem regressiva', starting: 'Iniciando',
  approved: 'Aprovada', rejected: 'Reprovada', pending: 'Pendente', unknown: 'Indisponível',
  completed: 'Concluída', interrupted: 'Interrompida', failed: 'Falhou', processing: 'Processando',
  recording: 'Gravando', validating: 'Validando', invalid_annotations: 'Anotações inválidas',
  true: 'Sim', false: 'Não',
  semantic_review_stale: 'Aprovação desatualizada',
  validation_incomplete: 'Revalidação incompleta',
  validation_unavailable: 'Validação indisponível',
  candidate_intervals_unresolved: 'Resolva os intervalos candidatos',
  no_training_frames: 'Nenhum frame candidato',
  semantic_review_pending: 'Revisão semântica pendente',
  interrupted_by_sigterm: 'Gravação interrompida pelo sistema',
  disk_space_low: 'Espaço em disco abaixo do limite',
  controller_disconnected: 'Controle desconectado',
  video_capture_exited: 'A captura de vídeo encerrou inesperadamente',
  video_no_first_frame: 'A captura não entregou o primeiro frame',
  video_stalled: 'A captura de vídeo travou',
  frame_interval_p95_exceeded: 'Intervalo P95 acima do limite',
  frame_interval_p99_exceeded: 'Intervalo P99 acima do limite',
  local_fps_below_minimum: 'FPS local abaixo do mínimo',
  interrupted_by_sigint: 'Gravação interrompida pelo operador',
  'session_not_completed: interrupted': 'Sessão incompleta',
  legacy_schema_ineligible: 'Versão legada sem elegibilidade',
  awaiting_i4d_validation: 'Relatório provisório',
  catalog_conflict: 'Registros da sessão em conflito',
  artifact_changed_after_verdict: 'Artefato alterado após o parecer. Revalide a sessão.',
  incomplete_session: 'Artefatos ausentes ou incompletos',
  terminal_structural_rejection: 'Rejeição estrutural terminal',
}
