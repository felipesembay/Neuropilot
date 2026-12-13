"""Validação interativa curta do controle físico ThrustMaster (Etapa 03 — I2).

Executa somente mediante autorização do responsável. Não cria dispositivo virtual
nem utiliza EVIOCGRAB.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neuropilot.recorder.config import ControllerConfig
from neuropilot.recorder.controller import (
    ActionRecord,
    ControllerError,
    PhysicalControllerRecorder,
)

PROVISIONAL_THRESHOLDS = {
    "min_effective_snapshot_hz": 118.0,
    "max_abs_jitter_p95_ms": 2.0,
    "max_abs_jitter_p99_ms": 5.0,
    "max_missed_deadlines_pct": 1.0,
    "max_receive_latency_p95_ms": 5.0,
    "max_receive_latency_p99_ms": 10.0,
    "max_kernel_ts_regressions": 0,
    "max_queue_overflow_count": 0,
    "max_syn_dropped_count": 0,
    "max_out_of_range_values": 0,
}


def find_longest_fixed_hold(records: list[ActionRecord], *, non_initial_only: bool = False) -> dict | None:
    """Identifica a maior sequência contínua de snapshots periódicos mantendo exatamente os 4 eixos."""
    init = next((r for r in records if r.record_subtype == "initial_snapshot"), None)
    init_tuple = (
        (init.throttle_raw, init.yaw_raw, init.pitch_raw, init.roll_raw) if init is not None else None
    )

    best: dict | None = None
    run_start: ActionRecord | None = None
    run_last: ActionRecord | None = None
    run_key: tuple[int, int, int, int] | None = None
    run_count = 0

    def close_run() -> None:
        nonlocal best
        if run_start is None or run_last is None or run_key is None or run_count < 2:
            return
        if non_initial_only and init_tuple is not None:
            # Considera posição fixa deslocada da posição inicial (> 2000 unidades em algum eixo)
            if max(abs(a - b) for a, b in zip(run_key, init_tuple)) < 2000:
                return
        dur_ms = (run_last.timestamp_ns - run_start.timestamp_ns) / 1e6
        if best is None or dur_ms > best["duration_ms"]:
            best = {
                "snapshot_count": run_count,
                "duration_ms": round(dur_ms, 3),
                "raw": {
                    "throttle": run_start.throttle_raw,
                    "yaw": run_start.yaw_raw,
                    "pitch": run_start.pitch_raw,
                    "roll": run_start.roll_raw,
                },
                "norm": {
                    "throttle": round(run_start.throttle, 4),
                    "yaw": round(run_start.yaw, 4),
                    "pitch": round(run_start.pitch, 4),
                    "roll": round(run_start.roll, 4),
                },
                "updated_ns_unchanged": (
                    run_start.throttle_updated_ns == run_last.throttle_updated_ns
                    and run_start.yaw_updated_ns == run_last.yaw_updated_ns
                    and run_start.pitch_updated_ns == run_last.pitch_updated_ns
                    and run_start.roll_updated_ns == run_last.roll_updated_ns
                ),
            }

    for r in records:
        if r.record_subtype != "periodic_snapshot":
            continue
        key = (r.throttle_raw, r.yaw_raw, r.pitch_raw, r.roll_raw)
        if key == run_key:
            run_last = r
            run_count += 1
        else:
            close_run()
            run_start = r
            run_last = r
            run_key = key
            run_count = 1
    close_run()
    return best


def summarize_records(records: list[ActionRecord]) -> dict:
    axes = ("throttle", "yaw", "pitch", "roll")
    init = next((r for r in records if r.record_subtype == "initial_snapshot"), None)
    last = records[-1] if records else None
    bounds = {}
    out_of_range = 0
    for ax in axes:
        raw_vals = [getattr(r, f"{ax}_raw") for r in records]
        norm_vals = [getattr(r, ax) for r in records]
        lo, hi = (0.0, 1.0) if ax == "throttle" else (-1.0, 1.0)
        oor = sum(1 for v in norm_vals if v < lo - 1e-6 or v > hi + 1e-6)
        out_of_range += oor
        bounds[ax] = {
            "rest_initial_raw": getattr(init, f"{ax}_raw") if init is not None else None,
            "rest_initial_norm": round(getattr(init, ax), 4) if init is not None else None,
            "final_raw": getattr(last, f"{ax}_raw") if last is not None else None,
            "final_norm": round(getattr(last, ax), 4) if last is not None else None,
            "raw_min": min(raw_vals) if raw_vals else None,
            "raw_max": max(raw_vals) if raw_vals else None,
            "norm_min": round(min(norm_vals), 4) if norm_vals else None,
            "norm_max": round(max(norm_vals), 4) if norm_vals else None,
            "out_of_range_count": oor,
        }

    # Checa ordenação estrita de action_id e monotonicidade de snapshots
    action_ids = [r.action_id for r in records]
    action_id_strictly_increasing = all(b > a for a, b in zip(action_ids, action_ids[1:]))
    snap_ts = [r.timestamp_ns for r in records if r.record_type == "snapshot"]
    snapshot_ts_strictly_increasing = all(b > a for a, b in zip(snap_ts, snap_ts[1:]))

    return {
        "total_records": len(records),
        "out_of_range_total": out_of_range,
        "action_id_strictly_increasing": action_id_strictly_increasing,
        "snapshot_ts_strictly_increasing": snapshot_ts_strictly_increasing,
        "longest_fixed_hold_any": find_longest_fixed_hold(records, non_initial_only=False),
        "longest_fixed_hold_displaced": find_longest_fixed_hold(records, non_initial_only=True),
        "axes": bounds,
    }


def evaluate_criteria(stats: dict, rec_summary: dict) -> dict:
    abs_jit = stats.get("snapshot_abs_jitter_ms", {})
    lat = stats.get("event_receive_latency_ms", {})
    checks = {
        "effective_snapshot_hz": {
            "value": stats["effective_snapshot_hz"],
            "limit": f">= {PROVISIONAL_THRESHOLDS['min_effective_snapshot_hz']}",
            "passed": stats["effective_snapshot_hz"] >= PROVISIONAL_THRESHOLDS["min_effective_snapshot_hz"],
        },
        "abs_jitter_p95_ms": {
            "value": abs_jit.get("p95_ms"),
            "limit": f"<= {PROVISIONAL_THRESHOLDS['max_abs_jitter_p95_ms']}",
            "passed": abs_jit.get("p95_ms") is not None
            and abs_jit["p95_ms"] <= PROVISIONAL_THRESHOLDS["max_abs_jitter_p95_ms"],
        },
        "abs_jitter_p99_ms": {
            "value": abs_jit.get("p99_ms"),
            "limit": f"<= {PROVISIONAL_THRESHOLDS['max_abs_jitter_p99_ms']}",
            "passed": abs_jit.get("p99_ms") is not None
            and abs_jit["p99_ms"] <= PROVISIONAL_THRESHOLDS["max_abs_jitter_p99_ms"],
        },
        "missed_deadlines_pct": {
            "value": stats["missed_deadlines_pct"],
            "limit": f"<= {PROVISIONAL_THRESHOLDS['max_missed_deadlines_pct']}%",
            "passed": stats["missed_deadlines_pct"] <= PROVISIONAL_THRESHOLDS["max_missed_deadlines_pct"],
        },
        "receive_latency_p95_ms": {
            "value": lat.get("p95_ms"),
            "limit": f"<= {PROVISIONAL_THRESHOLDS['max_receive_latency_p95_ms']}",
            "passed": True if lat.get("count", 0) == 0 else lat["p95_ms"] <= PROVISIONAL_THRESHOLDS["max_receive_latency_p95_ms"],
            "note": "sem eventos nativos" if lat.get("count", 0) == 0 else "latência kernel->usuário (não latência física USB)",
        },
        "receive_latency_p99_ms": {
            "value": lat.get("p99_ms"),
            "limit": f"<= {PROVISIONAL_THRESHOLDS['max_receive_latency_p99_ms']}",
            "passed": True if lat.get("count", 0) == 0 else lat["p99_ms"] <= PROVISIONAL_THRESHOLDS["max_receive_latency_p99_ms"],
            "note": "sem eventos nativos" if lat.get("count", 0) == 0 else "latência kernel->usuário (não latência física USB)",
        },
        "kernel_ts_regressions": {
            "value": stats["kernel_ts_regressions"],
            "limit": "== 0",
            "passed": stats["kernel_ts_regressions"] == 0,
        },
        "queue_overflow_count": {
            "value": stats["queue_overflow_count"],
            "limit": "== 0",
            "passed": stats["queue_overflow_count"] == 0,
        },
        "syn_dropped_count": {
            "value": stats["syn_dropped_count"],
            "limit": "== 0",
            "passed": stats["syn_dropped_count"] == 0,
        },
        "out_of_range_values": {
            "value": rec_summary["out_of_range_total"],
            "limit": "== 0",
            "passed": rec_summary["out_of_range_total"] == 0,
        },
    }
    return {
        "all_passed": all(item["passed"] for item in checks.values()),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-id", default="i2_physical_validation", help="identificador do ensaio")
    parser.add_argument("--duration", type=float, default=15.0, help="duração em segundos (padrão: 15)")
    parser.add_argument("--countdown", type=int, default=5, help="contagem regressiva em segundos (padrão: 5)")
    parser.add_argument("--hz", type=int, default=120, help="frequência alvo dos snapshots (padrão: 120)")
    parser.add_argument("--out-json", type=Path, default=None, help="caminho opcional para salvar resumo JSON")
    args = parser.parse_args()

    stop_requested = False

    def handle_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    cfg = ControllerConfig(session_id=args.session_id, snapshot_hz=args.hz)
    records: list[ActionRecord] = []

    if args.countdown > 0:
        print(f"Preparar para {args.session_id} ({args.duration:.1f} s)...", flush=True)
        for sec in range(args.countdown, 0, -1):
            if stop_requested:
                print("Cancelado antes do início.", flush=True)
                return
            print(f"  Iniciando em {sec} s...", flush=True)
            time.sleep(1.0)
        print("  GRAVANDO AGORA!", flush=True)

    with PhysicalControllerRecorder(cfg) as rec:
        assert rec.discovered is not None
        print(
            f"Controle detectado: {rec.discovered.name} ({rec.discovered.path}, "
            f"{rec.discovered.vendor:04x}:{rec.discovered.product:04x})",
            flush=True,
        )
        t_end = time.monotonic() + args.duration
        next_print = time.monotonic() + 1.0
        while not stop_requested and time.monotonic() < t_end:
            records.extend(rec.drain_queue())
            if rec.stats()["disconnected"]:
                print("ALERTA: controle físico desconectado!", flush=True)
                break
            now = time.monotonic()
            if now >= next_print:
                raw, _, valid = rec.current_state_snapshot()
                norm = cfg.calibration.normalize_all(raw)
                rem = max(0.0, t_end - now)
                print(
                    f"[{rem:4.1f}s] T={norm['throttle']:+.3f}({raw['throttle']:6d}) "
                    f"Y={norm['yaw']:+.3f}({raw['yaw']:6d}) "
                    f"P={norm['pitch']:+.3f}({raw['pitch']:6d}) "
                    f"R={norm['roll']:+.3f}({raw['roll']:6d}) valid={valid}",
                    flush=True,
                )
                next_print = now + 1.0
            time.sleep(0.02)

        rec.stop()
        records.extend(rec.drain_queue())
        st = rec.stats()
        rec_summary = summarize_records(records)
        criteria = evaluate_criteria(st, rec_summary)
        report = {
            "metadata": rec.metadata(),
            "stats": st,
            "records_summary": rec_summary,
            "provisional_criteria": criteria,
        }

    print("\n=== Resumo da validação I2 ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Resumo salvo em {args.out_json}")


if __name__ == "__main__":
    try:
        main()
    except (ControllerError, OSError, ValueError) as exc:
        sys.exit(f"Falha na validação do controle físico: {exc}")
