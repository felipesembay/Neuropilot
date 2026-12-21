import { useEffect, useMemo, useRef, useState } from 'react'
import { size } from './catalog'
import { Dialog, api } from './Controls'
import {
  ANNOTATION_CATEGORIES,
  COUNTDOWN_OPTIONS,
  DURATION_PRESETS,
  SHADOW_MODE_BANNER,
  axisDiff,
  buildAxisPolyline,
  formatMetric,
  formatSeconds,
  locateShadowSample,
  stickPosition,
  type Command4,
  type PilotModel,
  type PilotOptions,
  type PilotStatus,
  type ShadowManagePreview,
  type ShadowSample,
  type ShadowSessionDetail,
  type ShadowSessionSummary,
} from './pilot'
import './pilot.css'

type PilotTab = 'config' | 'monitor' | 'history'

const AXES: { key: keyof Command4; label: string; isThrottle: boolean }[] = [
  { key: 'throttle', label: 'Throttle', isThrottle: true },
  { key: 'yaw', label: 'Yaw', isThrottle: false },
  { key: 'pitch', label: 'Pitch', isThrottle: false },
  { key: 'roll', label: 'Roll', isThrottle: false },
]

function ComparativeStick({
  humanX,
  humanY,
  aiX,
  aiY,
  hLabel,
  vLabel,
}: {
  humanX: number | null
  humanY: number | null
  aiX: number | null
  aiY: number | null
  hLabel: string
  vLabel: string
}) {
  const isThrottle = vLabel === 'Throttle'
  const hp = stickPosition(humanX, humanY, isThrottle)
  const ap = stickPosition(aiX, aiY, isThrottle)
  return (
    <div className="pilot-stick-box">
      <svg viewBox="-60 -60 120 120" role="img" aria-label={`Comparativo ${hLabel} / ${vLabel}`}>
        <rect x="-52" y="-52" width="104" height="104" rx="12" fill="var(--surface)" stroke="var(--border)" />
        <path d="M-52 0H52 M0 -52V52" stroke="var(--border)" strokeDasharray="3 3" />
        {hp && ap && (
          <line x1={hp.cx} y1={hp.cy} x2={ap.cx} y2={ap.cy} stroke="var(--muted)" strokeWidth="1.5" strokeDasharray="2 2" />
        )}
        {hp && <circle cx={hp.cx} cy={hp.cy} r="6.5" fill="var(--blue)" opacity="0.92" />}
        {ap && <circle cx={ap.cx} cy={ap.cy} r="5.5" fill="#f59e0b" stroke="#0b0f16" strokeWidth="1.2" />}
      </svg>
      <div className="text-xs text-center">
        <strong>{vLabel} / {hLabel}</strong>
        <div className="muted">
          Humano: {formatMetric(humanY, 3)} / {formatMetric(humanX, 3)}
        </div>
        <div style={{ color: '#f59e0b' }}>
          Modelo IA: {formatMetric(aiY, 3)} / {formatMetric(aiX, 3)}
        </div>
      </div>
    </div>
  )
}

function AxisCompareBars({ human, pred }: { human: Command4 | null; pred: Command4 | null }) {
  const diff = axisDiff(pred, human)
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-4 text-xs muted">
        <span><b style={{ color: 'var(--blue)' }}>■</b> Humano</span>
        <span><b style={{ color: '#f59e0b' }}>■</b> Modelo IA (previsto)</span>
      </div>
      {AXES.map(({ key, label, isThrottle }) => {
        const hv = human?.[key] ?? null
        const pv = pred?.[key] ?? null
        const dv = diff?.[key] ?? null
        const toPct = (v: number | null) => {
          if (v === null) return null
          const n = isThrottle ? v : (v + 1) / 2
          return Math.max(0, Math.min(100, n * 100))
        }
        const hp = toPct(hv)
        const pp = toPct(pv)
        return (
          <div className="pilot-axis-row" key={key}>
            <strong>{label}</strong>
            <div className="pilot-axis-bar">
              {hp !== null && <div className="pilot-marker-human" style={{ left: `${hp}%` }} title={`Humano: ${hv?.toFixed(4)}`} />}
              {pp !== null && <div className="pilot-marker-ai" style={{ left: `${pp}%` }} title={`IA: ${pv?.toFixed(4)}`} />}
            </div>
            <span className="text-xs muted">
              Δ {dv !== null ? `${dv >= 0 ? '+' : ''}${dv.toFixed(3)}` : '—'}
            </span>
          </div>
        )
      })}
    </div>
  )
}

export function Pilot() {
  const [tab, setTab] = useState<PilotTab>('config')
  const [models, setModels] = useState<PilotModel[]>([])
  const [options, setOptions] = useState<PilotOptions | null>(null)
  const [status, setStatus] = useState<PilotStatus | null>(null)
  const [sessions, setSessions] = useState<ShadowSessionSummary[]>([])
  const [trashedSessions, setTrashedSessions] = useState<ShadowSessionSummary[]>([])
  const [showTrash, setShowTrash] = useState(false)
  const [managePreview, setManagePreview] = useState<ShadowManagePreview | null>(null)
  const [manageBusy, setManageBusy] = useState(false)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  // Config form state
  const [selectedModelId, setSelectedModelId] = useState('bc01_v5b_tanh_seed42')
  const [selectedMonitor, setSelectedMonitor] = useState('')
  const [customRegion, setCustomRegion] = useState('')
  const [sessionName, setSessionName] = useState('')
  const [durationS, setDurationS] = useState<number | null>(60)
  const [countdownS, setCountdownS] = useState<number>(5)
  const [recordVideo, setRecordVideo] = useState(true)

  // History / replay / annotations state
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null)
  const [detail, setDetail] = useState<ShadowSessionDetail | null>(null)
  const [samples, setSamples] = useState<ShadowSample[]>([])
  const [videoTime, setVideoTime] = useState(0)
  const videoRef = useRef<HTMLVideoElement>(null)

  // Manual annotation form
  const [annCategory, setAnnCategory] = useState<string>(ANNOTATION_CATEGORIES[0])
  const [annStart, setAnnStart] = useState('0')
  const [annEnd, setAnnEnd] = useState('5')
  const [annNote, setAnnNote] = useState('')

  const selectedModel = useMemo(
    () => models.find(m => m.checkpoint_id === selectedModelId) ?? models[0] ?? null,
    [models, selectedModelId],
  )

  async function refreshModelsAndSessions() {
    try {
      const [mRes, sRes, tRes] = await Promise.all([
        api<{ models: PilotModel[] }>('pilot/models'),
        api<{ sessions: ShadowSessionSummary[] }>('pilot/sessions'),
        api<{ sessions: ShadowSessionSummary[] }>('pilot/trash'),
      ])
      setModels(mRes.models)
      setSessions(sRes.sessions)
      setTrashedSessions(tRes.sessions)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const wasActiveRef = useRef(false)

  async function refreshOptions(forceNewSessionName = false) {
    try {
      const opt = await api<PilotOptions>('pilot/options', {})
      setOptions(opt)
      setSessionName(prev => (forceNewSessionName || !prev ? opt.default_session_id : prev))
      if (!selectedMonitor && opt.monitors.length > 0) {
        setSelectedMonitor(opt.monitors[0].id)
      }
    } catch (e) {
      setError((e as Error).message)
    }
  }

  useEffect(() => {
    refreshModelsAndSessions()
    refreshOptions(false)
  }, [])

  // Poll live status: faster (~330 ms) when active, slower (3 s) when idle.
  // On transition active -> idle (duration_completed, manual stop, or failure),
  // refresh sessions and generate a fresh default_session_id so a new run never hits HTTP 409.
  useEffect(() => {
    let alive = true
    let timer: number | undefined
    async function poll() {
      try {
        const st = await api<PilotStatus>('pilot/status')
        if (!alive) return
        setStatus(st)
        if (wasActiveRef.current && !st.active) {
          if (st.failures && st.failures.length > 0 && st.stop_reason === 'invalid_capture_region') {
            setError(st.failures[0])
          }
          refreshModelsAndSessions()
          refreshOptions(true)
        }
        wasActiveRef.current = st.active
        timer = window.setTimeout(poll, st.active ? 330 : 3000)
      } catch {
        if (alive) timer = window.setTimeout(poll, 3000)
      }
    }
    poll()
    return () => {
      alive = false
      if (timer) window.clearTimeout(timer)
    }
  }, [])

  async function handleStart() {
    setError('')
    setBusy(true)
    try {
      const payload: Record<string, unknown> = {
        checkpoint_id: selectedModelId,
        session_id: sessionName.trim(),
        duration_s: durationS,
        countdown_s: countdownS,
        precision: 'fp32',
        record_video: recordVideo,
      }
      if (customRegion.trim()) {
        payload.region = customRegion.trim()
      } else {
        payload.monitor = selectedMonitor
      }
      const st = await api<PilotStatus>('pilot/start', payload)
      wasActiveRef.current = st.active
      setStatus(st)
      setTab('monitor')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function handleStop() {
    setError('')
    setBusy(true)
    try {
      const st = await api<PilotStatus>('pilot/stop', { reason: 'user_requested_ui' })
      setStatus(st)
      window.setTimeout(() => {
        refreshModelsAndSessions()
        refreshOptions(true)
      }, 1200)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function openSession(sid: string) {
    setSelectedSessionId(sid)
    setError('')
    try {
      const [det, smp] = await Promise.all([
        api<ShadowSessionDetail>('pilot/sessions/' + encodeURIComponent(sid)),
        api<{ samples: ShadowSample[] }>('pilot/sessions/' + encodeURIComponent(sid) + '/samples?offset=0&limit=5000'),
      ])
      setDetail(det)
      setSamples(smp.samples)
      setVideoTime(0)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function handleAddAnnotation() {
    if (!selectedSessionId) return
    setError('')
    try {
      await api('pilot/sessions/' + encodeURIComponent(selectedSessionId) + '/annotations', {
        category: annCategory,
        start_s: Number(annStart),
        end_s: Number(annEnd),
        note: annNote,
      })
      setAnnNote('')
      await openSession(selectedSessionId)
      await refreshModelsAndSessions()
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function handleDeleteAnnotation(annotationId: string) {
    if (!selectedSessionId) return
    try {
      await api('pilot/sessions/' + encodeURIComponent(selectedSessionId) + '/annotations/delete', {
        annotation_id: annotationId,
      })
      await openSession(selectedSessionId)
      await refreshModelsAndSessions()
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function openManagePreview(name: string, action: 'discard' | 'restore' | 'purge') {
    setError('')
    setManageBusy(true)
    try {
      const prev = await api<ShadowManagePreview>('pilot/management/preview', { name, action })
      setManagePreview(prev)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setManageBusy(false)
    }
  }

  async function confirmManageAction() {
    if (!managePreview) return
    setError('')
    setManageBusy(true)
    try {
      await api('pilot/management/confirm', {
        name: managePreview.name,
        action: managePreview.action,
        token: managePreview.token,
      })
      if (selectedSessionId === managePreview.name) {
        setSelectedSessionId(null)
        setDetail(null)
        setSamples([])
      }
      setManagePreview(null)
      await refreshModelsAndSessions()
      await refreshOptions(true)
    } catch (e) {
      setError((e as Error).message)
      setManagePreview(null)
    } finally {
      setManageBusy(false)
    }
  }

  const activeSample = useMemo(() => locateShadowSample(samples, videoTime), [samples, videoTime])
  const maxSessionTime = samples.length ? Math.max(samples[samples.length - 1].elapsed_s, 0.1) : 1

  const qr = detail?.quality_report as Record<string, any> | null
  const causalMetrics = qr?.behavioral_metrics?.causal_capture_aligned
  const opMetrics = qr?.behavioral_metrics?.operational_prediction_available

  return (
    <section className="pilot-shell" aria-label="Autonomous Pilot Shadow Mode">
      <div className="pilot-safety-banner" role="status">
        <div>
          <span>⚠ {SHADOW_MODE_BANNER}</span>
          <div>
            <small>
              Observação e inferência apenas. O piloto humano mantém 100% do controle do drone.
              Nenhum comando é enviado ao simulador e nenhum dispositivo virtual é criado.
            </small>
          </div>
        </div>
        <span className="pilot-pill ok">Comandos enviados ao jogo: 0</span>
      </div>

      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1>Autonomous Pilot — Shadow Mode</h1>
          <p className="muted">
            Motor de inferência em tempo real (E06-I1) e diagnóstico comparativo humano vs. modelo no mapa Freestyle (E06-I2).
          </p>
        </div>
        <a className="watch" href="#">← Voltar ao catálogo</a>
      </div>

      {error && <div className="pilot-alert error" role="alert">{error}</div>}

      {(status?.state === 'preparing' || status?.state === 'countdown') && (
        <div className="pilot-alert warning flex items-center justify-between flex-wrap gap-3" role="status">
          <div>
            {status.state === 'preparing' ? (
              <strong>Preparando modelo e GPU… (nenhuma captura iniciada)</strong>
            ) : (
              <strong>
                Iniciando Shadow Mode em {status.countdown_remaining_s ?? 0} s — coloque o FPV Drone Simulator em primeiro plano no monitor selecionado.
              </strong>
            )}
            <div className="muted">
              Nenhum vídeo, comando humano ou previsão é gravado durante a contagem regressiva.
            </div>
          </div>
          <button type="button" className="pilot-btn-danger" onClick={handleStop} disabled={busy}>
            Cancelar preparação
          </button>
        </div>
      )}

      <div className="pilot-tabs" role="tablist">
        <button role="tab" aria-selected={tab === 'config'} className={tab === 'config' ? 'active' : ''} onClick={() => setTab('config')}>
          1. Configuração &amp; Controle
        </button>
        <button role="tab" aria-selected={tab === 'monitor'} className={tab === 'monitor' ? 'active' : ''} onClick={() => setTab('monitor')}>
          2. Monitoramento em Tempo Real {status?.active ? '● AO VIVO' : ''}
        </button>
        <button role="tab" aria-selected={tab === 'history'} className={tab === 'history' ? 'active' : ''} onClick={() => { setTab('history'); refreshModelsAndSessions() }}>
          3. Histórico, Replay &amp; Anotações ({sessions.length})
        </button>
      </div>

      {tab === 'config' && (
        <div className="pilot-grid">
          <div className="pilot-card">
            <h2>Seleção do Modelo e Sessão Shadow Mode</h2>
            <label className="pilot-field">
              Checkpoint oficial verificado (carregamento único na GPU)
              <select value={selectedModelId} onChange={e => setSelectedModelId(e.target.value)} disabled={!!status?.active}>
                {models.map(m => (
                  <option key={m.checkpoint_id} value={m.checkpoint_id}>
                    [{m.priority_tier === 'priority' ? 'PRIORITÁRIO' : m.priority_tier === 'alternative' ? 'ALTERNATIVO' : 'VERIFICADO'}] {m.label} — {m.architecture} ({m.checkpoint_id})
                  </option>
                ))}
              </select>
            </label>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <label className="pilot-field">
                Nome da sessão Shadow Mode
                <input
                  value={sessionName}
                  onChange={e => setSessionName(e.target.value)}
                  disabled={!!status?.active}
                  placeholder="shadow_YYYYMMDD-HHMMSS"
                />
              </label>
              <label className="pilot-field">
                Duração da sessão
                <select
                  value={durationS === null ? 'manual' : String(durationS)}
                  onChange={e => setDurationS(e.target.value === 'manual' ? null : Number(e.target.value))}
                  disabled={!!status?.active}
                >
                  {DURATION_PRESETS.map(p => (
                    <option key={p.label} value={p.value === null ? 'manual' : String(p.value)}>{p.label}</option>
                  ))}
                </select>
              </label>
              <label className="pilot-field">
                Contagem regressiva
                <select
                  value={String(countdownS)}
                  onChange={e => setCountdownS(Number(e.target.value))}
                  disabled={!!status?.active}
                >
                  {COUNTDOWN_OPTIONS.map(c => (
                    <option key={c.value} value={String(c.value)}>{c.label}</option>
                  ))}
                </select>
              </label>
            </div>

            <div className="pilot-field">
              <span>Monitor X11 / Região do simulador</span>
              <div className="pilot-monitors">
                {(options?.monitors ?? []).map(m => (
                  <button
                    type="button"
                    key={m.id}
                    className={'pilot-monitor-btn ' + (selectedMonitor === m.id && !customRegion ? 'selected' : '')}
                    onClick={() => { setSelectedMonitor(m.id); setCustomRegion('') }}
                    disabled={!!status?.active}
                  >
                    {m.image && <img src={m.image} alt={`Preview ${m.name}`} />}
                    <strong>{m.name}</strong>
                    <small className="muted">{m.width}×{m.height} (+{m.x},{m.y})</small>
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-2 mt-2">
                <input
                  value={customRegion}
                  onChange={e => setCustomRegion(e.target.value)}
                  disabled={!!status?.active}
                  placeholder="Opcional: região explícita x,y,width,height (ex.: 0,0,1920,1080)"
                />
                <button type="button" className="pilot-btn-secondary" onClick={() => refreshOptions(true)} disabled={!!status?.active}>
                  Atualizar previews
                </button>
              </div>
            </div>

            <label className="flex items-center gap-2 text-xs">
              <input
                type="checkbox"
                checked={recordVideo}
                onChange={e => setRecordVideo(e.target.checked)}
                disabled={!!status?.active}
                style={{ flex: 'none' }}
              />
              Gravar vídeo sincronizado (<code>session.mp4</code>) em <code>data/shadow_sessions/</code> (isolado do dataset de treino)
            </label>

            <div className="pilot-pills">
              <span className={'pilot-pill ' + (options?.controller.connected ? 'ok' : 'warn')}>
                Controle físico: {options?.controller.label ?? 'verificando...'}
              </span>
              <span className="pilot-pill">Atuação autônoma: DESABILITADA (E06-I2)</span>
            </div>

            <div className="flex items-center gap-3 flex-wrap">
              <button
                type="button"
                className="pilot-btn-primary"
                disabled={busy || !!status?.active || !sessionName.trim() || (!selectedMonitor && !customRegion.trim())}
                onClick={handleStart}
              >
                ▶ Iniciar Shadow Mode (Sem Controle Autônomo)
              </button>
              <button
                type="button"
                className="pilot-btn-danger"
                disabled={busy || !status?.active}
                onClick={handleStop}
              >
                ■ Encerrar Shadow Mode
              </button>
            </div>
          </div>

          <aside className="pilot-card">
            <h2>Contrato e Métricas Offline do Modelo</h2>
            {selectedModel ? (
              <>
                <div className="pilot-pills">
                  <span className="pilot-pill ok">{selectedModel.label}</span>
                  <span className="pilot-pill">{selectedModel.architecture}</span>
                  <span className="pilot-pill">{selectedModel.input_width}×{selectedModel.input_height} @ {selectedModel.target_hz} Hz (T={selectedModel.sequence_length})</span>
                </div>
                <p className="muted">{selectedModel.notes}</p>
                <div className="text-xs flex flex-col gap-1">
                  <div><b>Contrato público:</b> <code>{selectedModel.inference_contract.public_output_space}</code> · <code>forward_returns_physical={String(selectedModel.inference_contract.forward_returns_physical)}</code> · <code>apply_external_throttle_decode={String(selectedModel.inference_contract.apply_external_throttle_decode)}</code></div>
                  <div><b>Normalização RGB:</b> <code>{selectedModel.normalization_policy}</code></div>
                  <div><b>SHA-256:</b> <code>{selectedModel.checkpoint_sha256.slice(0, 16)}…</code> · Época: {selectedModel.best_epoch} · Seed: {selectedModel.seed}</div>
                </div>
                <h3>Avaliação Final Protegida (E05-I7)</h3>
                <table className="pilot-metrics-table">
                  <thead>
                    <tr><th>Partição</th><th>MAE</th><th>RMSE</th><th>Evt F1</th><th>FAR</th><th>Colapso</th></tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Test Freestyle</td>
                      <td>{formatMetric(selectedModel.offline_metrics.e05_i7_test?.macro_mae)}</td>
                      <td>{formatMetric(selectedModel.offline_metrics.e05_i7_test?.macro_rmse)}</td>
                      <td>{formatMetric(selectedModel.offline_metrics.e05_i7_test?.macro_event_f1)}</td>
                      <td>{formatMetric(selectedModel.offline_metrics.e05_i7_test?.macro_far)}</td>
                      <td>{selectedModel.offline_metrics.e05_i7_test?.collapse_axes ?? '—'}/4</td>
                    </tr>
                    <tr>
                      <td>OOD Warehouse</td>
                      <td>{formatMetric(selectedModel.offline_metrics.e05_i7_ood?.macro_mae)}</td>
                      <td>{formatMetric(selectedModel.offline_metrics.e05_i7_ood?.macro_rmse)}</td>
                      <td>{formatMetric(selectedModel.offline_metrics.e05_i7_ood?.macro_event_f1)}</td>
                      <td>{formatMetric(selectedModel.offline_metrics.e05_i7_ood?.macro_far)}</td>
                      <td>{selectedModel.offline_metrics.e05_i7_ood?.collapse_axes ?? '—'}/4</td>
                    </tr>
                  </tbody>
                </table>
                <div className="pilot-alert info">
                  Todos os modelos apresentaram colapso de pitch/roll, nenhuma previsão de throttle ≤ 0.05 e falha no Warehouse OOD.
                  Use os primeiros testes exclusivamente no mapa <b>Freestyle</b>.
                </div>
              </>
            ) : (
              <p className="muted">Carregando catálogo de checkpoints…</p>
            )}
          </aside>
        </div>
      )}

      {tab === 'monitor' && (
        <div className="flex flex-col gap-4">
          <div className="pilot-card">
            <div className="flex items-center justify-between flex-wrap gap-3">
              <div className="pilot-pills">
                <span className={'pilot-pill ' + (status?.active ? 'ok' : '')}>Estado: {status?.state ?? 'idle'}</span>
                <span className={'pilot-pill ' + (status?.model.loaded ? 'ok' : '')}>
                  Modelo: {status?.model.label ?? status?.model.checkpoint_id ?? 'não carregado'} ({status?.model.device ?? '—'})
                </span>
                <span className={'pilot-pill ' + (status?.capture.running ? 'ok' : status?.capture.error ? 'err' : '')}>
                  Captura: {status?.capture.running ? 'ativa' : status?.capture.error ?? 'parada'}
                </span>
                <span className={'pilot-pill ' + (status?.controller.connected ? 'ok' : status?.controller.disconnected ? 'err' : 'warn')}>
                  Controle físico: {status?.controller.connected ? 'conectado' : status?.controller.disconnect_reason ?? 'aguardando'}
                </span>
              </div>
              {status?.active && (
                <button type="button" className="pilot-btn-danger" onClick={handleStop} disabled={busy}>
                  ■ Encerrar Shadow Mode
                </button>
              )}
            </div>

            <div className="pilot-kpis">
              <div className="pilot-kpi"><span>Tempo de sessão</span><strong>{formatSeconds(status?.elapsed_s)}</strong></div>
              <div className="pilot-kpi"><span>Inferência efetiva</span><strong>{formatMetric(status?.telemetry_latest?.effective_inference_hz, 1)} Hz</strong></div>
              <div className="pilot-kpi"><span>Latência E2E (software)</span><strong>{formatMetric(status?.telemetry_latest?.e2e_ms, 1)} ms</strong></div>
              <div className="pilot-kpi"><span>Inferência pura</span><strong>{formatMetric(status?.telemetry_latest?.inference_ms, 2)} ms</strong></div>
              <div className="pilot-kpi"><span>GPU / VRAM</span><strong>{status?.telemetry_latest?.gpu_util_percent ?? '—'}% · {formatMetric(status?.telemetry_latest?.vram_allocated_mib, 0)} MiB</strong></div>
              <div className="pilot-kpi"><span>Frames descartados</span><strong>{status?.telemetry_latest?.dropped_frames ?? 0}</strong></div>
            </div>

            {status?.alerts && status.alerts.length > 0 && (
              <div className="flex flex-col gap-2">
                {status.alerts.map((a, i) => (
                  <div key={a.code + i} className={'pilot-alert ' + a.level}>{a.message}</div>
                ))}
              </div>
            )}
          </div>

          <div className="pilot-grid">
            <div className="pilot-card">
              <h2>Preview do Simulador</h2>
              <small className="muted">{status?.ui_preview_note}</small>
              {status?.preview_image ? (
                <img className="pilot-preview-img" src={status.preview_image} alt="Preview ao vivo do simulador" />
              ) : (
                <div className="notice">Nenhuma imagem em exibição. Inicie uma sessão de Shadow Mode na aba Configuração.</div>
              )}
            </div>

            <div className="pilot-card">
              <h2>Comandos Comparativos (Humano vs. Modelo IA)</h2>
              <div className="pilot-sticks">
                <ComparativeStick
                  humanX={status?.commands.human_operational?.yaw ?? null}
                  humanY={status?.commands.human_operational?.throttle ?? null}
                  aiX={status?.commands.pred?.yaw ?? null}
                  aiY={status?.commands.pred?.throttle ?? null}
                  hLabel="Yaw"
                  vLabel="Throttle"
                />
                <ComparativeStick
                  humanX={status?.commands.human_operational?.roll ?? null}
                  humanY={status?.commands.human_operational?.pitch ?? null}
                  aiX={status?.commands.pred?.roll ?? null}
                  aiY={status?.commands.pred?.pitch ?? null}
                  hLabel="Roll"
                  vLabel="Pitch"
                />
              </div>
              <AxisCompareBars human={status?.commands.human_operational ?? null} pred={status?.commands.pred ?? null} />
            </div>
          </div>
        </div>
      )}

      {tab === 'history' && (
        <div className="flex flex-col gap-4">
          <div className="pilot-card">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <h2>
                {showTrash
                  ? `Lixeira Shadow Mode (${trashedSessions.length})`
                  : `Sessões Shadow Mode gravadas (${sessions.length})`}
              </h2>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  className="pilot-btn-secondary"
                  onClick={() => { setShowTrash(v => !v); setSelectedSessionId(null); setDetail(null); setSamples([]) }}
                >
                  {showTrash ? `← Sessões ativas (${sessions.length})` : `Lixeira (${trashedSessions.length})`}
                </button>
                <button type="button" className="pilot-btn-secondary" onClick={refreshModelsAndSessions}>Atualizar</button>
              </div>
            </div>
            {(showTrash ? trashedSessions : sessions).length === 0 ? (
              <div className="notice">
                {showTrash ? 'A lixeira de sessões Shadow Mode está vazia.' : 'Nenhuma sessão de Shadow Mode registrada ainda.'}
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="pilot-metrics-table">
                  <thead>
                    <tr>
                      <th>Sessão</th>
                      <th>Modelo</th>
                      <th>Status operacional</th>
                      <th>Status técnico</th>
                      <th>Encerramento</th>
                      <th>Duração ativa</th>
                      <th>Hz efetivo</th>
                      <th>Assoc. humana válida</th>
                      <th>E2E P95</th>
                      <th>Anotações</th>
                      <th>Ações</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(showTrash ? trashedSessions : sessions).map(s => {
                      const isRunning =
                        status?.active && status.session_id === s.session_id ||
                        ['preparing', 'countdown', 'starting', 'running', 'stopping'].includes(s.status)
                      const tech = s.technical_status ?? 'unknown'
                      return (
                        <tr
                          key={s.session_id}
                          style={{ cursor: showTrash ? 'default' : 'pointer', background: selectedSessionId === s.session_id ? 'var(--selection)' : undefined }}
                          onClick={() => { if (!showTrash) openSession(s.session_id) }}
                        >
                          <td>
                            <b>{s.session_id}</b>
                            {s.legacy_metrics && <span className="pilot-pill warn ml-2">Legada</span>}
                          </td>
                          <td>{s.checkpoint_label ?? s.checkpoint_id ?? '—'}</td>
                          <td>{s.status}</td>
                          <td>
                            <span className={'pilot-pill ' + (tech === 'ok' ? 'ok' : tech === 'compromised' ? 'err' : 'warn')}>
                              {tech === 'ok' ? 'OK' : tech === 'compromised' ? 'Comprometida' : tech}
                            </span>
                          </td>
                          <td>{s.stop_reason ?? '—'}</td>
                          <td>{formatSeconds(s.active_duration_s ?? s.duration_s)}</td>
                          <td>{formatMetric(s.effective_inference_hz, 1)}</td>
                          <td>{s.valid_human_assoc_pct !== null && s.valid_human_assoc_pct !== undefined ? `${s.valid_human_assoc_pct.toFixed(1)}%` : '—'}</td>
                          <td>{formatMetric(s.e2e_p95_ms, 1)} ms</td>
                          <td>{s.annotations_count}</td>
                          <td onClick={e => e.stopPropagation()}>
                            <div className="flex items-center gap-2">
                              {!showTrash ? (
                                <button
                                  type="button"
                                  className="pilot-btn-secondary"
                                  disabled={isRunning || manageBusy}
                                  title={isRunning ? 'Sessão ativa ou em finalização' : 'Mover para a lixeira'}
                                  onClick={() => openManagePreview(s.session_id, 'discard')}
                                >
                                  Lixeira
                                </button>
                              ) : (
                                <>
                                  <button
                                    type="button"
                                    className="pilot-btn-secondary"
                                    disabled={manageBusy}
                                    onClick={() => openManagePreview(s.session_id, 'restore')}
                                  >
                                    Restaurar
                                  </button>
                                  <button
                                    type="button"
                                    className="pilot-btn-danger"
                                    disabled={manageBusy}
                                    onClick={() => openManagePreview(s.session_id, 'purge')}
                                  >
                                    Excluir
                                  </button>
                                </>
                              )}
                            </div>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {managePreview && (
            <Dialog
              title={
                managePreview.action === 'discard'
                  ? 'Mover sessão Shadow Mode para a lixeira'
                  : managePreview.action === 'restore'
                    ? 'Restaurar sessão Shadow Mode'
                    : 'Excluir sessão Shadow Mode permanentemente'
              }
              busy={manageBusy}
              close={() => setManagePreview(null)}
            >
              <strong>{managePreview.name}</strong>
              <p>
                {managePreview.predictions_count} previsões · {size(managePreview.storage_bytes)}
              </p>
              <p>
                {managePreview.action === 'purge'
                  ? 'Todos os arquivos desta sessão Shadow Mode serão apagados permanentemente. Esta ação é irreversível e não afeta os datasets de treinamento.'
                  : managePreview.action === 'discard'
                    ? 'A sessão será movida para a lixeira isolada do Shadow Mode e poderá ser restaurada posteriormente.'
                    : 'A sessão voltará à lista de sessões ativas do Shadow Mode.'}
              </p>
              <div className="buttons">
                <button type="button" disabled={manageBusy} onClick={() => setManagePreview(null)}>Cancelar</button>
                <button
                  type="button"
                  className={managePreview.action === 'purge' ? 'danger' : 'primary'}
                  disabled={manageBusy}
                  onClick={confirmManageAction}
                >
                  Confirmar
                </button>
              </div>
            </Dialog>
          )}

          {detail && (
            <div className="pilot-grid">
              <div className="pilot-card">
                <h2>Replay Sincronizado — {detail.session_id}</h2>
                {detail.has_video ? (
                  <video
                    ref={videoRef}
                    className="pilot-video"
                    controls
                    src={'/api/v1/pilot/sessions/' + encodeURIComponent(detail.session_id) + '/video'}
                    onTimeUpdate={e => setVideoTime(e.currentTarget.currentTime)}
                  />
                ) : (
                  <div className="notice">Sessão gravada sem arquivo de vídeo (<code>session.mp4</code>). Use a timeline abaixo para inspecionar os comandos.</div>
                )}

                <div className="pilot-sticks">
                  <ComparativeStick
                    humanX={activeSample?.human_causal.yaw ?? null}
                    humanY={activeSample?.human_causal.throttle ?? null}
                    aiX={activeSample?.pred.yaw ?? null}
                    aiY={activeSample?.pred.throttle ?? null}
                    hLabel="Yaw"
                    vLabel="Throttle"
                  />
                  <ComparativeStick
                    humanX={activeSample?.human_causal.roll ?? null}
                    humanY={activeSample?.human_causal.pitch ?? null}
                    aiX={activeSample?.pred.roll ?? null}
                    aiY={activeSample?.pred.pitch ?? null}
                    hLabel="Roll"
                    vLabel="Pitch"
                  />
                </div>

                <h3>Timeline Comparativa (clique para navegar · azul = humano · âmbar = modelo)</h3>
                {AXES.map(({ key, label }) => {
                  const humanPts = buildAxisPolyline(samples, key, 'human_causal', 600, 64)
                  const predPts = buildAxisPolyline(samples, key, 'pred', 600, 64)
                  const cursorX = (videoTime / maxSessionTime) * 600
                  return (
                    <div key={key}>
                      <small className="muted">{label}</small>
                      <svg
                        className="pilot-timeline-svg"
                        viewBox="0 0 600 64"
                        preserveAspectRatio="none"
                        onClick={e => {
                          const rect = e.currentTarget.getBoundingClientRect()
                          const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
                          const t = ratio * maxSessionTime
                          setVideoTime(t)
                          if (videoRef.current) videoRef.current.currentTime = t
                        }}
                      >
                        <line x1="0" y1="32" x2="600" y2="32" stroke="var(--border)" strokeDasharray="3 3" />
                        {humanPts && <polyline fill="none" stroke="var(--blue)" strokeWidth="1.6" points={humanPts} />}
                        {predPts && <polyline fill="none" stroke="#f59e0b" strokeWidth="1.6" points={predPts} />}
                        <line x1={cursorX} y1="0" x2={cursorX} y2="64" stroke="var(--accent)" strokeWidth="1.5" />
                      </svg>
                    </div>
                  )
                })}
              </div>

              <div className="flex flex-col gap-4">
                <div className="pilot-card">
                  <h2>Métricas Comportamentais (v2.0)</h2>
                  <table className="pilot-metrics-table">
                    <thead>
                      <tr><th>Métrica</th><th>Causal (captura)</th><th>Operacional (previsão)</th></tr>
                    </thead>
                    <tbody>
                      <tr><td>Amostras válidas</td><td>{causalMetrics?.n_valid_samples ?? 0}</td><td>{opMetrics?.n_valid_samples ?? 0}</td></tr>
                      <tr><td>Macro MAE</td><td>{formatMetric(causalMetrics?.regression?.macro?.macro_mae)}</td><td>{formatMetric(opMetrics?.regression?.macro?.macro_mae)}</td></tr>
                      <tr><td>Macro RMSE</td><td>{formatMetric(causalMetrics?.regression?.macro?.macro_rmse)}</td><td>{formatMetric(opMetrics?.regression?.macro?.macro_rmse)}</td></tr>
                      <tr><td>Active MAE</td><td>{formatMetric(causalMetrics?.regression?.macro?.macro_active_mae)}</td><td>{formatMetric(opMetrics?.regression?.macro?.macro_active_mae)}</td></tr>
                      <tr><td>Active F1</td><td>{formatMetric(causalMetrics?.activity?.macro?.macro_active_f1)}</td><td>{formatMetric(opMetrics?.activity?.macro?.macro_active_f1)}</td></tr>
                      <tr><td>Event F1 (±150 ms)</td><td>{formatMetric(causalMetrics?.events?.macro?.macro_event_f1)}</td><td>{formatMetric(opMetrics?.events?.macro?.macro_event_f1)}</td></tr>
                      <tr><td>False Activation Rate</td><td>{formatMetric(causalMetrics?.activity?.macro?.macro_false_activation_rate)}</td><td>{formatMetric(opMetrics?.activity?.macro?.macro_false_activation_rate)}</td></tr>
                      <tr><td>Direction Acc (Active)</td><td>{formatMetric(causalMetrics?.activity?.macro?.macro_direction_accuracy_on_true_active)}</td><td>{formatMetric(opMetrics?.activity?.macro?.macro_direction_accuracy_on_true_active)}</td></tr>
                      <tr><td>Throttle prev ≤ 0.05</td><td>{formatMetric((causalMetrics?.operational_diagnostics?.pred_throttle_pct_le_005 ?? 0) * 100, 1)}%</td><td>{formatMetric((opMetrics?.operational_diagnostics?.pred_throttle_pct_le_005 ?? 0) * 100, 1)}%</td></tr>
                      <tr><td>Throttle prev ≥ 0.95</td><td>{formatMetric((causalMetrics?.operational_diagnostics?.pred_throttle_pct_ge_095 ?? 0) * 100, 1)}%</td><td>{formatMetric((opMetrics?.operational_diagnostics?.pred_throttle_pct_ge_095 ?? 0) * 100, 1)}%</td></tr>
                    </tbody>
                  </table>
                  {(causalMetrics?.operational_diagnostics?.diagnostic_flags ?? []).length > 0 && (
                    <div className="pilot-alert warning">
                      <b>Alertas operacionais detectados:</b> {(causalMetrics.operational_diagnostics.diagnostic_flags as string[]).join(', ')}
                    </div>
                  )}
                </div>

                <div className="pilot-card">
                  <h2>Anotações Manuais de Comportamento</h2>
                  <small className="muted">
                    Categorias são anotações humanas para diagnóstico (não são telemetria automática do simulador).
                  </small>
                  <label className="pilot-field">
                    Categoria
                    <select value={annCategory} onChange={e => setAnnCategory(e.target.value)}>
                      {ANNOTATION_CATEGORIES.map(c => <option key={c} value={c}>{c}</option>)}
                    </select>
                  </label>
                  <div className="grid grid-cols-2 gap-2">
                    <label className="pilot-field">
                      Início (s)
                      <input type="number" step="0.1" min="0" value={annStart} onChange={e => setAnnStart(e.target.value)} />
                    </label>
                    <label className="pilot-field">
                      Fim (s)
                      <input type="number" step="0.1" min="0" value={annEnd} onChange={e => setAnnEnd(e.target.value)} />
                    </label>
                  </div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      className="pilot-btn-secondary"
                      onClick={() => {
                        setAnnStart(videoTime.toFixed(1))
                        setAnnEnd((videoTime + 3).toFixed(1))
                      }}
                    >
                      Usar tempo atual ({videoTime.toFixed(1)} s)
                    </button>
                  </div>
                  <label className="pilot-field">
                    Observação
                    <textarea rows={2} value={annNote} onChange={e => setAnnNote(e.target.value)} placeholder="Descreva a divergência ou manobra observada..." />
                  </label>
                  <button type="button" className="pilot-btn-primary" onClick={handleAddAnnotation}>
                    + Adicionar anotação
                  </button>

                  {detail.annotations.length > 0 && (
                    <ul className="flex flex-col gap-2 text-xs">
                      {detail.annotations.map(a => (
                        <li key={a.annotation_id} className="pilot-kpi flex items-start justify-between gap-2">
                          <div>
                            <b>{a.category}</b> ({a.start_s.toFixed(1)} s – {a.end_s.toFixed(1)} s)
                            {a.note && <div className="muted">{a.note}</div>}
                          </div>
                          <div className="flex gap-2">
                            <button
                              type="button"
                              className="pilot-btn-secondary"
                              onClick={() => {
                                setVideoTime(a.start_s)
                                if (videoRef.current) videoRef.current.currentTime = a.start_s
                              }}
                            >
                              Ir
                            </button>
                            <button type="button" className="pilot-btn-danger" onClick={() => handleDeleteAnnotation(a.annotation_id)}>
                              ×
                            </button>
                          </div>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
