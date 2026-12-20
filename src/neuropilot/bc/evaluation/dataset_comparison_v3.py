"""Three-way quantitative dataset comparison (BC-01 V1 vs V2.1 vs V3) and SVG plots (E05-I4.2).

Reuses `analyze_command_population` and `THROTTLE_BAND_SPECS` from `dataset_comparison.py`.
Strictly analyzes train splits (and read-only metadata inventory); never accesses `test`/`ood`.
"""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow.parquet as pq

from neuropilot.bc.config import TARGET_ORDER, TARGET_RANGES
from neuropilot.bc.evaluation.dataset_comparison import (
    AUTOCORR_LAGS,
    THROTTLE_BAND_LABELS,
    THROTTLE_BAND_SPECS,
    analyze_command_population,
    load_snapshot_split_records,
)
from neuropilot.bc.sampling import select_segment_frame_indices

VERSION_COLORS = {
    "V1": "#2563eb",    # blue
    "V2.1": "#ea580c",  # orange
    "V3": "#059669",    # emerald
}


def _svg_open(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="16" '
        f'font-weight="bold" fill="#111827">{escape(title)}</text>',
    ]


def build_v3_sessions_inventory(
    sessions_root: Path,
    *,
    v1_manifest: Mapping[str, Any],
    v2_1_manifest: Mapping[str, Any],
    v3_config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build full official inventory across V1, V2.1, and V3 from real session metadata/reports."""
    sroot = Path(sessions_root).resolve()
    v1_map = {s["session_id"]: s["split"] for s in v1_manifest.get("sessions", [])}
    v2_map = {s["session_id"]: s["split"] for s in v2_1_manifest.get("sessions", [])}
    v3_splits = v3_config.get("splits", {})
    v3_role_by_sid: dict[str, str] = {}
    for sp, sids in v3_splits.items():
        for sid in sids:
            v3_role_by_sid[str(sid)] = sp
    map_lookup = dict(v3_config.get("session_maps", {}))

    rows: list[dict[str, Any]] = []
    for d in sorted(sroot.iterdir()):
        if not d.is_dir() or not (d / "metadata.json").is_file():
            continue
        sid = d.name
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        qr = json.loads((d / "quality_report.json").read_text(encoding="utf-8")) if (d / "quality_report.json").is_file() else {}
        ft = pq.read_table(d / "frames.parquet", columns=["capture_ns", "valid"])
        caps = [int(c) for c, v in zip(ft["capture_ns"].to_pylist(), ft["valid"].to_pylist()) if v]
        est_20hz = len(select_segment_frame_indices(caps, 20)) if caps else 0
        vid = qr.get("video") or {}
        reasons = list(qr.get("rejection_reasons") or meta.get("rejection_reasons") or [])
        v3_role = v3_role_by_sid.get(sid, "unassigned")

        excl_reason: str | None = None
        if v3_role == "excluded":
            if sid in ("i5_a_idle_r2", "i5_b_axes", "i5_b_axes_r2", "i5_b_roll"):
                excl_reason = "Teste diagnóstico estático de eixos/hardware da Etapa E03 (não-voo)."
            elif sid == "v2_takeoff_landing_02":
                excl_reason = "Mapa visual Forest/Nature fora do domínio Freestyle-first (mantida fora do treino V3 por decisão experimental)."
            else:
                excl_reason = ", ".join(reasons) or "Excluída no manifesto V3."

        rows.append({
            "session_id": sid,
            "is_new_since_v2_1": sid not in v2_map,
            "map_visual": map_lookup.get(sid, "unknown"),
            "schema_version": meta.get("schema_version"),
            "duration_s": round(float(qr.get("duration_s") or 0.0), 2),
            "frames_total": int((qr.get("frames") or {}).get("total") or 0),
            "estimated_samples_20hz": est_20hz,
            "effective_fps": vid.get("effective_fps"),
            "min_local_fps": vid.get("min_local_fps"),
            "technical_status": qr.get("technical_status"),
            "semantic_review": qr.get("semantic_review"),
            "eligible_for_training": bool(meta.get("eligible_for_training") and qr.get("eligible_for_training")),
            "rejection_reasons": reasons,
            "v1_role": v1_map.get(sid, "not_present"),
            "v2_1_role": v2_map.get(sid, "not_present"),
            "v3_role": v3_role,
            "exclusion_reason": excl_reason,
        })
    return rows


def plot_3way_throttle_bands(stats_by_ver: Mapping[str, Mapping[str, Any]], out_path: Path) -> Path:
    w, h = 960, 450
    lines = _svg_open(w, h, "Cobertura de Throttle em Faixas Mutuamente Exclusivas — V1 vs V2.1 vs V3 (%)")
    x0, y0, pw, ph = 75, 65, 845, 290
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    vers = ("V1", "V2.1", "V3")
    all_v = [float(stats_by_ver[v]["throttle_bands"][k]["pct"]) for v in vers for k in THROTTLE_BAND_LABELS]
    y_max = max(max(all_v) * 1.18, 10.0)

    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{frac * y_max:.1f}%</text>')

    group_w = pw / len(THROTTLE_BAND_SPECS)
    bar_w = (group_w * 0.78) / 3.0
    for i, (label, interval) in enumerate(THROTTLE_BAND_SPECS):
        gx = x0 + i * group_w + group_w * 0.11
        for b_idx, v in enumerate(vers):
            val = float(stats_by_ver[v]["throttle_bands"][label]["pct"])
            bh = (val / y_max) * ph
            bx = gx + b_idx * bar_w
            by = y0 + ph - bh
            lines.append(f'<rect x="{bx + 1:.1f}" y="{by:.1f}" width="{max(2.0, bar_w - 2):.1f}" height="{bh:.1f}" fill="{VERSION_COLORS[v]}" opacity="0.9"/>')
            lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 3:.1f}" text-anchor="middle" font-size="8.5" fill="#1e293b">{val:.1f}</text>')
        lines.append(f'<text x="{x0 + (i + 0.5) * group_w:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="11" font-weight="bold" fill="#1e293b">{escape(interval)}</text>')

    lx, ly = x0, y0 + ph + 52
    for v in vers:
        n = stats_by_ver[v]["n_samples"]
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="12" fill="{VERSION_COLORS[v]}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly}" font-size="12" fill="#1e293b">{v} Train (N={n:,})</text>')
        lx += 220

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def plot_3way_activity_rates(stats_by_ver: Mapping[str, Mapping[str, Any]], out_path: Path) -> Path:
    w, h = 920, 440
    lines = _svg_open(w, h, "Percentual de Comandos Ativos por Eixo — Treino V1 vs V2.1 vs V3 (%)")
    x0, y0, pw, ph = 75, 65, 805, 285
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    vers = ("V1", "V2.1", "V3")
    y_max = 100.0
    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{frac * y_max:.0f}%</text>')

    group_w = pw / 4.0
    bar_w = (group_w * 0.72) / 3.0
    for g_idx, ax in enumerate(TARGET_ORDER):
        gx = x0 + g_idx * group_w + group_w * 0.14
        for b_idx, v in enumerate(vers):
            val = float(stats_by_ver[v]["per_axis"][ax]["active_pct"])
            bh = (val / y_max) * ph
            bx = gx + b_idx * bar_w
            by = y0 + ph - bh
            lines.append(f'<rect x="{bx + 1:.1f}" y="{by:.1f}" width="{max(2.0, bar_w - 2):.1f}" height="{bh:.1f}" fill="{VERSION_COLORS[v]}" opacity="0.9"/>')
            lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="10" fill="#1e293b">{val:.1f}%</text>')
        lines.append(f'<text x="{x0 + (g_idx + 0.5) * group_w:.1f}" y="{y0 + ph + 20}" text-anchor="middle" font-size="13" font-weight="bold" fill="#1e293b">{ax}</text>')

    lx, ly = x0, y0 + ph + 50
    for v in vers:
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="12" fill="{VERSION_COLORS[v]}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly}" font-size="12" fill="#1e293b">{v} Train</text>')
        lx += 160

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def plot_3way_axis_distributions(stats_by_ver: Mapping[str, Mapping[str, Any]], out_path: Path) -> Path:
    w, h = 920, 580
    lines = _svg_open(w, h, "Distribuicao dos Comandos (10 Faixas, %) — Treino V1 vs V2.1 vs V3")
    panels = [(0, 65, 58), (1, 495, 58), (2, 65, 315), (3, 495, 315)]
    pw, ph = 385, 195
    vers = ("V1", "V2.1", "V3")

    for col_idx, x0, y0 in panels:
        axis = TARGET_ORDER[col_idx]
        lo, hi = TARGET_RANGES[axis]
        hists = {v: stats_by_ver[v]["per_axis"][axis]["histogram_10_bins"]["pcts"] for v in vers}
        y_max = max(max(val for arr in hists.values() for val in arr) * 1.15, 5.0)
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" font-size="13" font-weight="bold" fill="#1e293b">{axis} [{lo:.0f}, {hi:.0f}]</text>')

        bin_w = pw / 10.0
        for v in vers:
            pts = []
            for b, pct in enumerate(hists[v]):
                px = x0 + (b + 0.5) * bin_w
                py = y0 + ph - (pct / y_max) * (ph - 12)
                pts.append(f"{px:.1f},{py:.1f}")
            lines.append(f'<polyline fill="none" stroke="{VERSION_COLORS[v]}" stroke-width="2.0" opacity="0.9" points="{" ".join(pts)}"/>')

        for lbl, frac in ((f"{lo:.1f}", 0.0), (f"{(lo + hi) / 2:.1f}", 0.5), (f"{hi:.1f}", 1.0)):
            lines.append(f'<text x="{x0 + frac * pw:.1f}" y="{y0 + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">{lbl}</text>')
        lines.append(f'<text x="{x0 - 6}" y="{y0 + 14}" text-anchor="end" font-size="10" fill="#475569">{y_max:.0f}%</text>')

    lx, ly = 65, 560
    for v in vers:
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{VERSION_COLORS[v]}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{v} Train</text>')
        lx += 140

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def plot_3way_autocorrelation(stats_by_ver: Mapping[str, Mapping[str, Any]], out_path: Path) -> Path:
    w, h = 920, 580
    lines = _svg_open(w, h, "Autocorrelacao Intrassegmento (20 Hz) — Treino V1 vs V2.1 vs V3")
    panels = [(0, 65, 58), (1, 495, 58), (2, 65, 315), (3, 495, 315)]
    pw, ph = 385, 195
    vers = ("V1", "V2.1", "V3")
    max_lag = max(AUTOCORR_LAGS)

    for col_idx, x0, y0 in panels:
        axis = TARGET_ORDER[col_idx]
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" font-size="13" font-weight="bold" fill="#1e293b">{axis}</text>')
        for val in (1.0, 0.5, 0.0, -0.2):
            gy = y0 + ph - ((val - (-0.2)) / 1.2) * ph
            lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
            lines.append(f'<text x="{x0 - 6}" y="{gy + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{val:.1f}</text>')
        for v in vers:
            pts = []
            for lag in AUTOCORR_LAGS:
                r = stats_by_ver[v]["per_axis"][axis]["autocorrelation"].get(str(lag))
                if r is None:
                    continue
                px = x0 + ((lag - 1) / max(max_lag - 1, 1)) * pw
                py = y0 + ph - ((float(r) - (-0.2)) / 1.2) * ph
                pts.append(f"{px:.1f},{py:.1f}")
                lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="{VERSION_COLORS[v]}"/>')
            if len(pts) >= 2:
                lines.append(f'<polyline fill="none" stroke="{VERSION_COLORS[v]}" stroke-width="1.9" points="{" ".join(pts)}"/>')
        for lag in (1, 5, 10, 20):
            px = x0 + ((lag - 1) / max(max_lag - 1, 1)) * pw
            lines.append(f'<text x="{px:.1f}" y="{y0 + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">{lag * 50}ms</text>')

    lx, ly = 65, 560
    for v in vers:
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{VERSION_COLORS[v]}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{v} Train</text>')
        lx += 140

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_v1_v2_1_v3_dataset_comparison(
    *,
    v1_snapshot_dir: Path,
    v2_1_snapshot_dir: Path,
    v3_snapshot_dir: Path,
    v3_config_path: Path,
    sessions_root: Path,
    output_dir: Path,
    doc_md_path: Path | None = None,
) -> dict[str, Any]:
    """Compare V1, V2.1, and V3 training datasets quantitatively and generate individual SVG charts."""
    m1 = json.loads((Path(v1_snapshot_dir) / "snapshot_manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((Path(v2_1_snapshot_dir) / "snapshot_manifest.json").read_text(encoding="utf-8"))
    m3 = json.loads((Path(v3_snapshot_dir) / "snapshot_manifest.json").read_text(encoding="utf-8"))
    v3_cfg = json.loads(Path(v3_config_path).read_text(encoding="utf-8"))

    inventory = build_v3_sessions_inventory(
        sessions_root, v1_manifest=m1, v2_1_manifest=m2, v3_config=v3_cfg
    )

    stats_by_ver: dict[str, Any] = {}
    orig_60hz_by_ver: dict[str, int] = {}
    session_counts_by_ver: dict[str, int] = {}
    v3_tr_records = None

    for tag, sdir, man in (("V1", v1_snapshot_dir, m1), ("V2.1", v2_1_snapshot_dir, m2), ("V3", v3_snapshot_dir, m3)):
        rec = load_snapshot_split_records(sdir, "train")
        if tag == "V3":
            v3_tr_records = rec
        stats_by_ver[tag] = analyze_command_population(
            rec["targets"], rec["session_id"], rec["segment_id"], rec["capture_ns"]
        )
        train_meta = [s for s in man["sessions"] if s["split"] == "train"]
        orig_60hz_by_ver[tag] = int(sum(int(s.get("eligible_frames") or 0) for s in train_meta))
        session_counts_by_ver[tag] = len(train_meta)

    assert v3_tr_records is not None
    per_session: dict[str, Any] = {}
    s_arr = np.asarray(v3_tr_records["session_id"], dtype=object)
    for sid in sorted(set(v3_tr_records["session_id"])):
        idxs = np.where(s_arr == sid)[0]
        per_session[sid] = analyze_command_population(
            v3_tr_records["targets"][idxs],
            [v3_tr_records["session_id"][i] for i in idxs],
            [v3_tr_records["segment_id"][i] for i in idxs],
            v3_tr_records["capture_ns"][idxs],
        )

    out_dir = Path(output_dir).resolve()
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = [
        plot_3way_throttle_bands(stats_by_ver, plots_dir / "v1_v2_1_v3_throttle_bands.svg"),
        plot_3way_activity_rates(stats_by_ver, plots_dir / "v1_v2_1_v3_activity_rates.svg"),
        plot_3way_axis_distributions(stats_by_ver, plots_dir / "v1_v2_1_v3_axis_distributions.svg"),
        plot_3way_autocorrelation(stats_by_ver, plots_dir / "v1_v2_1_v3_autocorrelation.svg"),
    ]

    payload = {
        "snapshots": {
            "V1": {"snapshot_id": m1["snapshot_id"], "manifest_digest": m1["manifest_digest"], "normalization": m1["normalization"], "train_sessions_count": session_counts_by_ver["V1"], "train_frames_60hz": orig_60hz_by_ver["V1"]},
            "V2.1": {"snapshot_id": m2["snapshot_id"], "manifest_digest": m2["manifest_digest"], "normalization": m2["normalization"], "train_sessions_count": session_counts_by_ver["V2.1"], "train_frames_60hz": orig_60hz_by_ver["V2.1"]},
            "V3": {"snapshot_id": m3["snapshot_id"], "manifest_digest": m3["manifest_digest"], "normalization": m3["normalization"], "train_sessions_count": session_counts_by_ver["V3"], "train_frames_60hz": orig_60hz_by_ver["V3"]},
        },
        "sessions_inventory": inventory,
        "train_by_version": stats_by_ver,
        "per_train_session_v3": per_session,
        "plots": [p.name for p in plot_paths],
    }

    (out_dir / "dataset_comparison_v1_v2_1_v3.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = render_3way_dataset_md(payload)
    (out_dir / "dataset_comparison_v1_v2_1_v3.md").write_text(md, encoding="utf-8")
    if doc_md_path is not None:
        p = Path(doc_md_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    return payload


def _f(v: float | None, d: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{d}f}"


def render_3way_dataset_md(payload: Mapping[str, Any]) -> str:
    snaps = payload["snapshots"]
    tr = payload["train_by_version"]
    inv = payload["sessions_inventory"]
    per_s = payload["per_train_session_v3"]

    lines = [
        "# NeuroPilot — E05-I4.2: Inventário e Comparação Quantitativa dos Datasets (`V1` vs `V2.1` vs `V3`)",
        "",
        f"- **Snapshot V1 (preservado):** `{snaps['V1']['snapshot_id']}` (`{snaps['V1']['manifest_digest'][:16]}…`)",
        f"- **Snapshot V2.1 (preservado):** `{snaps['V2.1']['snapshot_id']}` (`{snaps['V2.1']['manifest_digest'][:16]}…`)",
        f"- **Snapshot V3 (novo):** `{snaps['V3']['snapshot_id']}` (`{snaps['V3']['manifest_digest'][:16]}…`)",
        "- **Holdouts (`test` e `ood`):** bloqueados e não acessados.",
        "- **Ressalva semântica:** faixas de `throttle` descrevem exclusivamente o sinal de controle; não se infere automaticamente decolagem ou pouso sem telemetria de altitude/contato.",
        "",
        "---",
        "",
        "## 1. Inventário das Sessões em `data/sessions/`",
        "",
        "| Sessão | Nova pós-V2.1? | Cenário (visual) | Duração (s) | Frames 60 Hz | Est. 20 Hz | Técnico | Semântico | Elegível | Papel V3 | Motivo de Exclusão |",
        "|---|---|---|---:|---:|---:|---|---|---|---|---|",
    ]
    for r in inv:
        nf = "**Sim**" if r["is_new_since_v2_1"] else "Não"
        lines.append(
            f"| `{r['session_id']}` | {nf} | **{r['map_visual']}** | {r['duration_s']:.2f} | {r['frames_total']:,} | "
            f"{r['estimated_samples_20hz']:,} | `{r['technical_status']}` | `{r['semantic_review']}` | "
            f"`{'Sim' if r['eligible_for_training'] else 'Não'}` | `{r['v3_role']}` | {r['exclusion_reason'] or '—'} |"
        )

    lines.extend([
        "",
        "> **Validações complementares (`val_takeoff_landing_01` e `val_obstacles_01`):** não foram encontradas em `data/sessions/` no momento da construção do snapshot V3. Mantemos a validação histórica `i5_c_controlled` (`N = 602`) e deixamos pronto o avaliador dedicado (`scripts/evaluate_bc_complementary.py`) para avaliá-las separadamente com a normalização original de cada checkpoint assim que forem gravadas e aprovadas.",
        "",
        "---",
        "",
        "## 2. Evolução de Escala e Normalização (`V1` → `V2.1` → `V3`)",
        "",
        "| Versão | Sessões Treino | Duração Total (min) | Frames 60 Hz | Amostras 20 Hz (`T=1`) | Batches/Época (`B=64`) | Normalização RGB `mean` (train-only) | Normalização RGB `std` (train-only) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ])
    for v in ("V1", "V2.1", "V3"):
        s = snaps[v]
        st = tr[v]
        n20 = st["n_samples"]
        batches = (n20 + 63) // 64
        lines.append(
            f"| **`{v}`** | {s['train_sessions_count']} | {st['effective_duration_s'] / 60.0:.2f} | "
            f"{s['train_frames_60hz']:,} | **{n20:,}** | `{batches}` | `{s['normalization']['mean']}` | `{s['normalization']['std']}` |"
        )

    lines.extend([
        "",
        "## 3. Estatísticas Descritivas e Percentis por Eixo (`V1` vs `V2.1` vs `V3`)",
        "",
        "| Versão | Eixo | Média | Mediana | DP | P01 | P05 | P25 | P50 | P75 | P95 | P99 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for v in ("V1", "V2.1", "V3"):
        for ax in TARGET_ORDER:
            a = tr[v]["per_axis"][ax]
            p = a["percentiles"]
            lines.append(
                f"| `{v}` | `{ax}` | {_f(a['mean'])} | {_f(a['median'])} | {_f(a['std'])} | "
                f"{_f(p['p01'], 3)} | {_f(p['p05'], 3)} | {_f(p['p25'], 3)} | {_f(p['p50'], 3)} | "
                f"{_f(p['p75'], 3)} | {_f(p['p95'], 3)} | {_f(p['p99'], 3)} |"
            )

    lines.extend([
        "",
        "## 4. Comandos Ativos (Proporção e Contagem Absoluta), Direção, Saturação e Dinâmica Temporal",
        "",
        "| Versão | Eixo | Ativos (N) | Ativo% | Ativo+% | Ativo-% | Neutro% | Sat. Total% | Mean `|Δu|` | P95 `|Δu|` | AC1 (50ms) | AC5 (250ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for v in ("V1", "V2.1", "V3"):
        n_tot = tr[v]["n_samples"]
        for ax in TARGET_ORDER:
            a = tr[v]["per_axis"][ax]
            act_n = int(round((a["active_pct"] / 100.0) * n_tot))
            fd = a["first_diff"]
            ac = a["autocorrelation"]
            lines.append(
                f"| `{v}` | `{ax}` | {act_n:,} | {a['active_pct']:.2f}% | {a['active_pos_pct']:.2f}% | "
                f"{a['active_neg_pct']:.2f}% | {a['neutral_pct']:.2f}% | {a['saturation_total_pct']:.2f}% | "
                f"{_f(fd['mean_abs_diff'])} | {_f(fd['p95_abs_diff'])} | {_f(ac['1'], 3)} | {_f(ac['5'], 3)} |"
            )

    lines.extend([
        "",
        "### Proporção de frames com os 3 eixos bipolares simultaneamente neutros (`0 / 1 / 2 / 3` bipolares ativos)",
        "",
        "| Versão | 0 Bip. Ativos (todos neutros) | 1 Bipolar Ativo | 2 Bipolares Ativos | 3 Bipolares Ativos | Transições de Faixa Throttle% |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for v in ("V1", "V2.1", "V3"):
        jd = tr[v]["joint_distribution"]["active_bipolar_count_pct"]
        tc = tr[v]["throttle_band_transitions"]["band_change_pct"]
        lines.append(f"| **`{v}`** | {jd['0']:.2f}% | {jd['1']:.2f}% | {jd['2']:.2f}% | {jd['3']:.2f}% | {tc:.2f}% |")

    lines.extend([
        "",
        "## 5. Cobertura de Throttle em Faixas Mutuamente Exclusivas (`V1` vs `V2.1` vs `V3`)",
        "",
        "| Faixa (mutuamente exclusiva) | V1 (N / %) | V2.1 (N / %) | V3 (N / %) | Δ V3 − V2.1 (p.p.) | Δ V3 − V1 (p.p.) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for lbl, interval in THROTTLE_BAND_SPECS:
        b1 = tr["V1"]["throttle_bands"][lbl]
        b2 = tr["V2.1"]["throttle_bands"][lbl]
        b3 = tr["V3"]["throttle_bands"][lbl]
        lines.append(
            f"| `{interval}` | {b1['count']:,} ({b1['pct']:.2f}%) | {b2['count']:,} ({b2['pct']:.2f}%) | "
            f"**{b3['count']:,} ({b3['pct']:.2f}%)** | {b3['pct'] - b2['pct']:+.2f} | {b3['pct'] - b1['pct']:+.2f} |"
        )

    lines.extend([
        "",
        "## 6. Contribuição Individual de Cada Sessão no Treino V3 (20 Hz)",
        "",
        "| Sessão | Amostras | % do Treino V3 | Duração (s) | `thr` Méd/DP/≤0.05%/(0.05,0.45)%/≥0.95% | `yaw` DP/Ativo% | `pitch` DP/Ativo% | `roll` DP/Ativo% | 3 Bip. Neutros% |",
        "|---|---:|---:|---:|---|---|---|---|---:|",
    ])
    n_v3 = tr["V3"]["n_samples"]
    for sid, st in per_s.items():
        t = st["per_axis"]["throttle"]
        y = st["per_axis"]["yaw"]
        p = st["per_axis"]["pitch"]
        r = st["per_axis"]["roll"]
        mid_low = st["throttle_bands"]["0.05-0.25"]["pct"] + st["throttle_bands"]["0.25-0.45"]["pct"]
        n3b = st["joint_distribution"]["active_bipolar_count_pct"]["0"]
        lines.append(
            f"| `{sid}` | {st['n_samples']:,} | {st['n_samples'] / n_v3 * 100:.1f}% | {st['effective_duration_s']:.1f} | "
            f"{t['mean']:.3f}/{t['std']:.3f}/{t['saturation_low_pct']:.1f}%/{mid_low:.2f}%/{t['saturation_high_pct']:.1f}% | "
            f"{y['std']:.3f}/{y['active_pct']:.1f}% | {p['std']:.3f}/{p['active_pct']:.1f}% | {r['std']:.3f}/{r['active_pct']:.1f}% | {n3b:.1f}% |"
        )

    lines.extend([
        "",
        "## 7. Top 12 Combinações Conjuntas de Movimentos em V3 (`throttle × bipolares ativos`)",
        "",
        "| Combinação | Contagem V3 | % V3 |",
        "|---|---:|---:|",
    ])
    for item in tr["V3"]["joint_distribution"]["top_joint_combos"][:12]:
        lines.append(f"| `{item['combo']}` | {item['count']:,} | {item['pct']:.2f}% |")

    lines.extend([
        "",
        "## 8. Gráficos Comparativos Gerados (SVG Individuais)",
        "",
        *[f"- `experiments/behavioral_cloning/BC-01/v3_dataset_analysis/plots/{fn}`" for fn in payload["plots"]],
    ])
    return "\n".join(lines) + "\n"


__all__ = [
    "build_v3_sessions_inventory",
    "render_3way_dataset_md",
    "run_v1_v2_1_v3_dataset_comparison",
]
