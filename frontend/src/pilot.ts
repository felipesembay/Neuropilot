export const SHADOW_MODE_BANNER = 'SHADOW MODE — NO AUTONOMOUS CONTROL'

export const ANNOTATION_CATEGORIES = [
  'Decolagem',
  'Sustentação',
  'Subida',
  'Descida',
  'Deslocamento frontal',
  'Curva',
  'Correção de pitch',
  'Correção de roll',
  'Correção de yaw',
  'Aproximação de obstáculo',
  'Travessia de obstáculo',
  'Recuperação',
  'Pouso',
  'Colisão observada',
  'Divergência relevante entre humano e modelo',
  'Outros',
] as const

export const COUNTDOWN_OPTIONS: { label: string; value: number }[] = [
  { label: '3 s', value: 3 },
  { label: '5 s (padrão)', value: 5 },
  { label: '10 s', value: 10 },
  { label: '15 s', value: 15 },
]

export const DURATION_PRESETS: { label: string; value: number | null }[] = [
  { label: '60 s (Teste C — Simulador aberto)', value: 60 },
  { label: '180 s (Teste D — Pilotagem Freestyle)', value: 180 },
  { label: '600 s (Teste F — Estabilidade 10 min)', value: 600 },
  { label: 'Manual (encerrar pelo botão)', value: null },
]

export interface Command4 {
  throttle: number | null
  yaw: number | null
  pitch: number | null
  roll: number | null
}

export interface OfflineSplitMetrics {
  map?: string
  n_samples?: number | null
  macro_mae?: number | null
  macro_rmse?: number | null
  macro_active_mae?: number | null
  macro_active_f1?: number | null
  macro_event_f1?: number | null
  macro_far?: number | null
  macro_dir_acc?: number | null
  collapse_axes?: number | null
  intermediate_throttle_mae?: number | null
}

export interface PilotModel {
  checkpoint_id: string
  label: string
  priority_tier: 'priority' | 'alternative' | 'other_verified' | string
  notes: string
  experiment_id: string
  run_id: string
  architecture: string
  checkpoint_relpath: string
  checkpoint_sha256: string
  checkpoint_bytes: number
  best_epoch: number
  seed: number
  sequence_length: number
  target_hz: number
  input_height: number
  input_width: number
  normalization_policy: string
  inference_contract: {
    public_output_space?: string
    forward_returns_physical?: boolean
    apply_external_throttle_decode?: boolean
    internal_representation?: string
  }
  offline_metrics: {
    e05_i7_test?: OfflineSplitMetrics
    e05_i7_ood?: OfflineSplitMetrics
    overfitting_v2_1?: {
      comparison_space?: string | null
      best_epoch?: number | null
      val_over_train_at_best?: number | null
      best_val_loss_physical?: number | null
    }
  }
}

export interface MonitorOption {
  id: string
  name: string
  width: number
  height: number
  x: number
  y: number
  image: string | null
}

export interface PilotOptions {
  banner: string
  mode: string
  monitors: MonitorOption[]
  controller: {
    connected: boolean
    label: string
    name: string | null
    path: string | null
  }
  default_session_id: string
  default_checkpoint_id: string
  ui_preview_hz: number
  annotation_categories: string[]
}

export interface PilotStatus {
  active: boolean
  state: string
  mode: string
  banner: string
  simulator_commands_sent: number
  session_id: string | null
  started_at_utc: string | null
  elapsed_s: number
  duration_s: number | null
  countdown_total_s?: number
  countdown_remaining_s?: number
  stop_reason: string | null
  failures: string[]
  last_error?: string | null
  ui_preview_hz: number
  ui_preview_note: string
  preview_image: string | null
  model: {
    loaded: boolean
    checkpoint_id?: string
    label?: string
    architecture?: string
    device?: string
    precision?: string
    target_hz?: number
    input_size?: [number, number]
    sequence_length?: number
  }
  capture: {
    running?: boolean
    eof?: boolean
    error?: string | null
    frames_captured?: number
    dropped_frames?: number
    repeated_frames?: number
    queue_size?: number
    queue_maxsize?: number
  }
  controller: {
    connected?: boolean
    disconnected?: boolean
    disconnect_reason?: string | null
    samples_seen?: number
  }
  commands: {
    pred: Command4 | null
    human_causal: Command4 | null
    human_operational: Command4 | null
    diff_pred_minus_human: Command4 | null
  }
  telemetry_latest: {
    timestamp_ns?: string
    capture_fps?: number
    effective_inference_hz?: number
    e2e_ms?: number
    inference_ms?: number
    frame_age_ms?: number
    dropped_frames?: number
    stale_frames?: number
    gpu_util_percent?: number | null
    vram_allocated_mib?: number | null
    gpu_mem_used_mib?: number | null
    ram_rss_mib?: number | null
  } | null
  telemetry_summary: Record<string, unknown>
  alerts: { level: string; code: string; message: string }[]
}

export interface ShadowSessionSummary {
  session_id: string
  started_at_utc: string | null
  ended_at_utc: string | null
  status: string
  technical_status?: string
  legacy_metrics?: boolean
  stop_reason: string | null
  failures_count?: number
  checkpoint_id: string | null
  checkpoint_label: string | null
  architecture: string | null
  duration_s: number | null
  active_duration_s?: number | null
  total_duration_s?: number | null
  effective_inference_hz: number | null
  e2e_p95_ms: number | null
  predictions_total?: number
  predictions_valid: number
  valid_human_assoc_pct?: number | null
  causal_macro_mae: number | null
  causal_event_f1: number | null
  has_video: boolean
  annotations_count: number
  storage_bytes?: number
  simulator_commands_sent: number
}

export interface ShadowManagePreview {
  name: string
  action: 'discard' | 'restore' | 'purge'
  predictions_count: number
  storage_bytes: number
  token: string
}

export interface ShadowAnnotation {
  annotation_id: string
  category: string
  start_ns: string
  end_ns: string
  start_s: number
  end_s: number
  note: string
  created_at_utc: string
}

export interface ShadowSample {
  prediction_id: number
  frame_id: number
  elapsed_s: number
  capture_timestamp_ns: string
  inference_start_ns: string
  inference_end_ns: string
  prediction_available_ns: string
  pred: Command4
  human_causal: Command4 & { action_id: number | null; timestamp_ns: string | null; delta_ms: number | null }
  human_operational: Command4 & { action_id: number | null; timestamp_ns: string | null; delta_ms: number | null }
  latency_e2e_ms: number | null
  frame_age_ms: number | null
  valid: boolean
  causal_valid: boolean
  operational_valid: boolean
  invalid_reason: string | null
}

export interface ShadowSessionDetail {
  session_id: string
  metadata: Record<string, unknown>
  quality_report: Record<string, unknown> | null
  annotations: ShadowAnnotation[]
  has_video: boolean
  annotation_categories: string[]
}

export function stickPosition(x: number | null, y: number | null, isThrottle: boolean): { cx: number; cy: number } | null {
  if (x === null || y === null || !Number.isFinite(x) || !Number.isFinite(y)) return null
  const clampedX = Math.max(-1, Math.min(1, x))
  const mappedY = isThrottle ? Math.max(0, Math.min(1, y)) * 2 - 1 : Math.max(-1, Math.min(1, y))
  return {
    cx: 46 * clampedX,
    cy: -46 * mappedY,
  }
}

export function axisDiff(pred: Command4 | null, human: Command4 | null): Command4 | null {
  if (!pred || !human) return null
  const sub = (a: number | null, b: number | null) =>
    a !== null && b !== null && Number.isFinite(a) && Number.isFinite(b) ? a - b : null
  return {
    throttle: sub(pred.throttle, human.throttle),
    yaw: sub(pred.yaw, human.yaw),
    pitch: sub(pred.pitch, human.pitch),
    roll: sub(pred.roll, human.roll),
  }
}

export function formatMetric(val: number | null | undefined, digits = 4): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—'
  return val.toFixed(digits)
}

export function formatSeconds(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec) || sec < 0) return '00:00'
  const m = Math.floor(sec / 60)
  const s = Math.floor(sec % 60)
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

export function locateShadowSample(samples: ShadowSample[], timeSec: number): ShadowSample | null {
  if (!samples.length) return null
  let lo = 0
  let hi = samples.length - 1
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if (samples[mid].elapsed_s <= timeSec) lo = mid
    else hi = mid - 1
  }
  return samples[lo] ?? samples[0]
}

export function buildAxisPolyline(
  samples: ShadowSample[],
  axis: keyof Command4,
  source: 'pred' | 'human_causal',
  width: number,
  height: number,
): string {
  if (samples.length < 2) return ''
  const maxT = Math.max(samples[samples.length - 1].elapsed_s, 0.05)
  const isThrottle = axis === 'throttle'
  const step = Math.max(1, Math.floor(samples.length / 400))
  const pts: string[] = []
  for (let i = 0; i < samples.length; i += step) {
    const s = samples[i]
    const v = source === 'pred' ? s.pred[axis] : s.human_causal[axis]
    if (v === null || !Number.isFinite(v)) continue
    const norm = isThrottle ? Math.max(0, Math.min(1, v)) : (Math.max(-1, Math.min(1, v)) + 1) / 2
    const x = (s.elapsed_s / maxT) * width
    const y = (1 - norm) * (height - 8) + 4
    pts.push(`${x.toFixed(1)},${y.toFixed(1)}`)
  }
  return pts.join(' ')
}
