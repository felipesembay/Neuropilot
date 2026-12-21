import { describe, expect, it } from 'vitest'
import {
  ANNOTATION_CATEGORIES,
  COUNTDOWN_OPTIONS,
  SHADOW_MODE_BANNER,
  axisDiff,
  buildAxisPolyline,
  formatMetric,
  formatSeconds,
  locateShadowSample,
  stickPosition,
  type ShadowSample,
} from './pilot'

describe('Autonomous Pilot — Shadow Mode helpers', () => {
  it('preserves mandatory safety banner, countdown options [3,5,10,15], and all 16 behavioral annotation categories', () => {
    expect(SHADOW_MODE_BANNER).toBe('SHADOW MODE — NO AUTONOMOUS CONTROL')
    expect(COUNTDOWN_OPTIONS.map(o => o.value)).toEqual([3, 5, 10, 15])
    expect(ANNOTATION_CATEGORIES).toHaveLength(16)
    expect(ANNOTATION_CATEGORIES).toContain('Decolagem')
    expect(ANNOTATION_CATEGORIES).toContain('Divergência relevante entre humano e modelo')
    expect(ANNOTATION_CATEGORIES).toContain('Outros')
  })

  it('maps virtual joystick coordinates identically to Replay geometry', () => {
    expect(stickPosition(0, 0.5, true)).toEqual({ cx: 0, cy: -0 })
    expect(stickPosition(1, 1, true)).toEqual({ cx: 46, cy: -46 })
    expect(stickPosition(-1, 0, true)).toEqual({ cx: -46, cy: 46 })
    expect(stickPosition(0.5, -0.5, false)).toEqual({ cx: 23, cy: 23 })
    expect(stickPosition(null, 0.5, true)).toBeNull()
  })

  it('computes per-axis prediction minus human difference cleanly', () => {
    const diff = axisDiff(
      { throttle: 0.7, yaw: 0.2, pitch: -0.1, roll: 0.0 },
      { throttle: 0.5, yaw: -0.1, pitch: 0.1, roll: 0.0 },
    )
    expect(diff?.throttle).toBeCloseTo(0.2, 6)
    expect(diff?.yaw).toBeCloseTo(0.3, 6)
    expect(diff?.pitch).toBeCloseTo(-0.2, 6)
    expect(diff?.roll).toBeCloseTo(0.0, 6)
  })

  it('locates synchronized samples by elapsed time and builds SVG polylines', () => {
    const samples: ShadowSample[] = [0, 0.5, 1.0].map((t, idx) => ({
      prediction_id: idx,
      frame_id: idx,
      elapsed_s: t,
      capture_timestamp_ns: String(1_000_000_000 + idx * 500_000_000),
      inference_start_ns: String(1_000_001_000 + idx * 500_000_000),
      inference_end_ns: String(1_000_002_000 + idx * 500_000_000),
      prediction_available_ns: String(1_000_003_000 + idx * 500_000_000),
      pred: { throttle: 0.4 + idx * 0.2, yaw: 0, pitch: 0, roll: 0 },
      human_causal: { action_id: idx, timestamp_ns: String(999_000_000 + idx * 500_000_000), delta_ms: -1, throttle: 0.5, yaw: 0, pitch: 0, roll: 0 },
      human_operational: { action_id: idx, timestamp_ns: String(1_000_003_000 + idx * 500_000_000), delta_ms: 0, throttle: 0.5, yaw: 0, pitch: 0, roll: 0 },
      latency_e2e_ms: 3.0,
      frame_age_ms: 1.0,
      valid: true,
      causal_valid: true,
      operational_valid: true,
      invalid_reason: null,
    }))
    expect(locateShadowSample(samples, 0.6)?.prediction_id).toBe(1)
    expect(locateShadowSample(samples, 1.5)?.prediction_id).toBe(2)
    expect(buildAxisPolyline(samples, 'throttle', 'pred', 600, 64).split(' ').length).toBe(3)
    expect(formatMetric(0.123456, 4)).toBe('0.1235')
    expect(formatMetric(null)).toBe('—')
    expect(formatSeconds(185)).toBe('03:05')
  })
})
