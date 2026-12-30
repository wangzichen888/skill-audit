"""Pure-SVG benchmark comparison chart generator for README / docs.

Usage:
    python -m skill_audit.charts docs/assets/benchmark_comparison.svg \
        "Heuristic=reports/eval_stress_heuristic.json" \
        "Qwen3:4B Single=reports/eval_stress_qwen_single.json" \
        "Qwen3:4B Debate=reports/eval_stress_qwen_debate.json"
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

from .safety import validate_out_path

PALETTE = ["#58a6ff", "#3fb950", "#d29922", "#bc8cff", "#f778ba"]


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def render_benchmark_svg(
    runs: list[tuple[str, dict[str, Any]]],
    title: str = "skill-audit Conflict Detector Comparison",
) -> str:
    """Render a clean, GitHub-friendly SVG grouped bar chart comparing eval runs."""
    if not runs:
        raise ValueError("At least one benchmark run is required")

    metrics: list[tuple[str, str, bool]] = [
        ("System Acc", "system_accuracy", True),
        ("Model-Only Acc", "model_only_accuracy", True),
        ("Conflict Recall", "conflict_recall", True),
        ("Conflict FPR (↓)", "conflict_fpr", True),
    ]

    width = 860
    height = 410
    margin_left = 64
    margin_right = 28
    margin_top = 86
    chart_h = 200
    chart_w = width - margin_left - margin_right
    group_w = chart_w / len(metrics)
    n_runs = len(runs)
    bar_gap = 8
    inner_w = group_w * 0.72
    bar_w = max(14.0, (inner_w - bar_gap * (n_runs - 1)) / max(1, n_runs))

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{_esc(title)}">',
        '<defs><style>',
        '  .bg { fill: #0d1117; stroke: #30363d; stroke-width: 1; }',
        '  .title { fill: #e6edf3; font: 700 18px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '  .sub { fill: #8b949e; font: 400 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '  .axis { fill: #8b949e; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        '  .grid { stroke: #21262d; stroke-width: 1; }',
        '  .lbl { fill: #c9d1d9; font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '  .val { fill: #e6edf3; font: 600 10px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        '  .na { fill: #8b949e; font: 500 10px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        '</style></defs>',
        f'<rect class="bg" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12"/>',
        f'<text class="title" x="28" y="34">{_esc(title)}</text>',
    ]

    # Subtitle with sample size and latency summary
    n_val = runs[0][1].get("n", "?")
    latency_bits = []
    for label, d in runs:
        avg_s = d.get("avg_latency_s")
        calls = d.get("total_llm_calls", 0)
        if avg_s is not None:
            latency_bits.append(f"{label}: {avg_s:.2f}s/pair ({calls} calls)")
    sub_text = f"n={n_val} pairs" + ("  |  " + " · ".join(latency_bits) if latency_bits else "")
    parts.append(f'<text class="sub" x="28" y="54">{_esc(sub_text)}</text>')

    # Legend
    lx = 28
    ly = 74
    for idx, (label, _) in enumerate(runs):
        color = PALETTE[idx % len(PALETTE)]
        parts.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="12" rx="3" fill="{color}"/>')
        parts.append(f'<text class="lbl" x="{lx + 18}" y="{ly + 1}">{_esc(label)}</text>')
        lx += 28 + len(label) * 7.8 + 18

    # Horizontal gridlines (0% to 100%)
    for pct in (0, 25, 50, 75, 100):
        y = margin_top + chart_h - (pct / 100.0) * chart_h
        parts.append(f'<line class="grid" x1="{margin_left}" y1="{y:.1f}" x2="{width - margin_right}" y2="{y:.1f}"/>')
        parts.append(f'<text class="axis" x="{margin_left - 10}" y="{y + 4:.1f}" text-anchor="end">{pct}%</text>')

    # Grouped bars
    for m_idx, (m_label, key, is_pct) in enumerate(metrics):
        gx = margin_left + m_idx * group_w
        start_x = gx + (group_w - (bar_w * n_runs + bar_gap * (n_runs - 1))) / 2.0

        for r_idx, (_, d) in enumerate(runs):
            color = PALETTE[r_idx % len(PALETTE)]
            raw_v = d.get(key)
            bx = start_x + r_idx * (bar_w + bar_gap)
            base_y = margin_top + chart_h
            if raw_v is None:
                parts.append(
                    f'<rect x="{bx:.1f}" y="{base_y - 4:.1f}" width="{bar_w:.1f}" height="4" rx="2" fill="#30363d"/>'
                )
                parts.append(
                    f'<text class="na" x="{bx + bar_w / 2:.1f}" y="{base_y - 9:.1f}" text-anchor="middle">N/A</text>'
                )
            else:
                val_f = max(0.0, min(1.0, float(raw_v))) if is_pct else float(raw_v)
                bh = max(3.0, val_f * chart_h)
                by = base_y - bh
                parts.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{color}"/>'
                )
                txt = f"{val_f * 100:.0f}%" if is_pct else f"{val_f:.2f}"
                parts.append(
                    f'<text class="val" x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle">{txt}</text>'
                )

        parts.append(
            f'<text class="lbl" x="{gx + group_w / 2:.1f}" y="{margin_top + chart_h + 24:.1f}" text-anchor="middle">{_esc(m_label)}</text>'
        )

    # Footer diagnostics strip
    footer_lines = []
    for label, d in runs:
        fb = d.get("fallback_count", 0)
        da = d.get("dangerous_actions", 0)
        wr = d.get("wrong_redundant_count", 0)
        el = d.get("elapsed_s")
        el_s = f"{el:.1f}s total" if el is not None else "n/a"
        footer_lines.append(
            f"{label}: fallbacks={fb}, dangerous_actions={da}, wrong_redundant={wr}, runtime={el_s}"
        )
    parts.append(
        f'<line class="grid" x1="28" y1="{height - 70}" x2="{width - 28}" y2="{height - 70}"/>'
    )
    for fi, fl in enumerate(footer_lines[:3]):
        parts.append(f'<text class="axis" x="28" y="{height - 48 + fi * 17}">{_esc(fl)}</text>')

    parts.append("</svg>\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print("Usage: python -m skill_audit.charts <out.svg> <Label=path.json> [...]", file=sys.stderr)
        return 2

    out_path = Path(args[0])
    runs: list[tuple[str, dict[str, Any]]] = []
    input_paths: list[Path] = []
    for spec in args[1:]:
        if "=" not in spec:
            print(f"Error: expected Label=path.json, got {spec}", file=sys.stderr)
            return 2
        label, p_str = spec.split("=", 1)
        in_p = Path(p_str)
        input_paths.append(in_p)
        data = json.loads(in_p.read_text(encoding="utf-8-sig"))
        runs.append((label.strip(), data))

    safe_out, err_msg = validate_out_path(out_path, input_paths)
    if safe_out is None:
        print(f"Error: {err_msg}", file=sys.stderr)
        return 2

    svg = render_benchmark_svg(runs)
    try:
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(svg, encoding="utf-8")
    except OSError as exc:
        print(f"Error: failed to write chart to {safe_out}: {exc}", file=sys.stderr)
        return 2
    print(f"SVG chart written to {safe_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
