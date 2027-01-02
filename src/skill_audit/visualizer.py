"""Single-file, 100% offline read-only HTML report viewer for `skill-audit`.

Features:
  - KPI summary cards (discovered skills, resident/body inventory, duplicates, candidates, log status).
  - Inventory by source root & duplicate skill name groups (with exact paths and `identical_content`).
  - Top 15 skills by resident catalog token estimate with warning badges.
  - Filterable collision & verdict cards (`All` / `conflict` / `redundant` / `complementary`),
    showing physical source line references and debate notes when present.

Design & Security guarantees (P0-02):
  - Strictly read-only presentation — NO savings simulator, NO merge/removal toggles,
    and NO conversion of candidate pairs into estimated token savings.
  - Zero external CDN dependencies (inline CSS + minimal filter-only vanilla JS).
  - Strict HTML escaping (`html.escape(..., quote=True)`) on all untrusted data.
"""

from __future__ import annotations

import html
from typing import Any

from .findings import grouped_findings
from .resources import package_details


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def render_html_report(report: dict[str, Any]) -> str:
    """Render a standalone read-only HTML audit report (no savings simulation)."""
    skill_count = int(report.get("skill_count", 0))
    unique_names = int(report.get("unique_skill_names", skill_count))
    total_resident = int(report.get("total_resident_tokens", 0))
    total_body = int(report.get("total_body_tokens", 0))
    tokenizer = _esc(report.get("tokenizer", "heuristic"))
    skipped_dirs = int(report.get("skipped_excluded_dirs", 0))
    dup_groups = report.get("duplicate_groups") or []
    collisions = report.get("collisions") or []
    verdicts = report.get("verdicts") or []
    prof = report.get("profile")
    th = report.get("thresholds") or {}
    max_res_th = int(th.get("max_resident_tokens", 120))

    if prof is None:
        log_status = "not_analyzed"
        log_sub = "--logs not provided"
    elif prof.get("status") == "insufficient_data":
        log_status = "insufficient_data"
        log_sub = (
            f"files={prof.get('input_files', 0)}, valid_lines={prof.get('valid_lines', 0)}, "
            f"local_reads={prof.get('matched_local_reads', 0)}"
        )
    else:
        log_status = "valid"
        log_sub = (
            f"{prof.get('sessions_scanned', 0)} sessions, "
            f"{prof.get('total_skill_reads', 0)} confirmed reads"
        )

    skills = report.get("skills") or []
    finding_rows = []
    for level, rule, advice, locations in grouped_findings(skills):
        paths = "<br>".join(f"<code>{_esc(item)}</code>" for item in locations)
        finding_rows.append(
            f"<tr><td>{level}</td><td><code>{_esc(rule)}</code> ({len(locations)})"
            f"<br>{_esc(advice)}</td><td>{paths}</td></tr>"
        )
    findings_html = (
        '<section class="panel"><h2>All findings</h2><table><thead>'
        '<tr><th>Priority</th><th>Check</th><th>Locations</th></tr></thead>'
        f'<tbody>{"".join(finding_rows)}</tbody></table></section>'
    ) if finding_rows else ""
    loads_by_path = (
        (prof.get("load_counts_by_path") or {})
        if (prof and prof.get("local_coverage_sufficient"))
        else {}
    )

    # Top 15 skills by resident catalog tokens
    top_skills = sorted(skills, key=lambda s: int(s.get("resident_tokens", 0)), reverse=True)[:15]
    max_bar = max((int(s.get("resident_tokens", 0)) for s in top_skills), default=1) or 1

    top_rows_html = []
    for s in top_skills:
        name = _esc(s.get("name", ""))
        rt = int(s.get("resident_tokens", 0))
        bt = int(s.get("body_tokens", 0))
        pct = min(100.0, (rt / max_bar) * 100.0)
        bar_cls = "bar-warn" if rt > max_res_th else "bar-ok"
        warns = s.get("warnings") or []
        warn_html = " ".join(f'<span class="badge badge-warn">{_esc(w)}</span>' for w in warns)
        load_str = (
            str(loads_by_path.get(s.get("path", ""), 0))
            if (prof and prof.get("local_coverage_sufficient"))
            else "—"
        )
        top_rows_html.append(
            f'<div class="bar-row">'
            f'  <div class="bar-meta">'
            f'    <span class="skill-name">{name}</span>'
            f'    <span class="skill-stats">resident <b>{rt}</b> tok · body {bt} tok · loads {load_str} {warn_html}</span>'
            f'  </div>'
            f'  <div class="bar-track"><div class="bar-fill {bar_cls}" style="width:{pct:.1f}%"></div></div>'
            f'</div>'
        )
    top_chart_html = "\n".join(top_rows_html) if top_rows_html else '<p class="muted">No skills discovered.</p>'

    # Collision & verdict cards
    cards_html = []
    if verdicts:
        items_to_render = verdicts
        is_verdict_mode = True
    else:
        items_to_render = collisions
        is_verdict_mode = False

    for item in items_to_render:
        sa = _esc(item.get("skill_a", ""))
        sb = _esc(item.get("skill_b", ""))
        pa = _esc(item.get("path_a", ""))
        pb = _esc(item.get("path_b", ""))
        if is_verdict_mode:
            lbl = str(item.get("label", "complementary")).lower()
            action = str(item.get("action", "keep_observe"))
            conf = float(item.get("confidence", 0.0))
            method = _esc(item.get("method", "heuristic"))
            reason = _esc(item.get("reason", ""))
            ev_status = _esc(item.get("evidence_status", "not_provided"))
            fb = ' <span class="badge badge-warn">fallback</span>' if item.get("is_fallback") else ""
            nr = ' <span class="badge badge-warn">needs_review</span>' if item.get("needs_review") else ""
            ev_a = _esc(item.get("evidence_a", ""))
            ev_b = _esc(item.get("evidence_b", ""))
            slocs = item.get("source_locations") or {}
            loc_a = ", ".join(f"L{ln}" for ln in (slocs.get("a") or []))
            loc_b = ", ".join(f"L{ln}" for ln in (slocs.get("b") or []))
            pros = _esc(item.get("prosecutor_point", ""))
            defn = _esc(item.get("defender_point", ""))

            paths_line = ""
            if pa or pb:
                paths_line = (
                    f'<div class="pair-paths">'
                    f'<span>A: <code>{pa or "—"}</code>{f" ({_esc(loc_a)})" if loc_a else ""}</span>'
                    f'<span>B: <code>{pb or "—"}</code>{f" ({_esc(loc_b)})" if loc_b else ""}</span>'
                    f'</div>'
                )

            ev_block = ""
            if ev_a or ev_b:
                ev_block = (
                    '<div class="evidence-grid">'
                    f'<div><span class="ev-lbl">Evidence A ({ev_status})</span><code>{ev_a or "—"}</code></div>'
                    f'<div><span class="ev-lbl">Evidence B ({ev_status})</span><code>{ev_b or "—"}</code></div>'
                    '</div>'
                )
            debate_block = ""
            if pros or defn:
                debate_block = (
                    '<div class="debate-box">'
                    f'<div><strong>Prosecutor:</strong> {pros or "—"}</div>'
                    f'<div><strong>Defender:</strong> {defn or "—"}</div>'
                    '</div>'
                )
            cards_html.append(
                f'<div class="pair-card" data-label="{_esc(lbl)}">'
                f'  <div class="card-head">'
                f'    <div class="pair-title"><code>{sa}</code> <span class="muted">&lt;-&gt;</span> <code>{sb}</code></div>'
                f'    <div class="badges">'
                f'      <span class="badge badge-{_esc(lbl)}">{_esc(lbl)}</span>'
                f'      <span class="badge badge-act">{_esc(action)}</span>'
                f'      <span class="badge badge-meta">{conf:.2f} · {method}</span>{fb}{nr}'
                f'    </div>'
                f'  </div>'
                f'  {paths_line}'
                f'  <p class="card-reason">{reason}</p>'
                f'  {ev_block}{debate_block}'
                f'</div>'
            )
        else:
            score = float(item.get("score", 0.0))
            chs = ", ".join(item.get("channels") or ["text_overlap"])
            kws = ", ".join(item.get("shared_keywords") or [])
            cards_html.append(
                f'<div class="pair-card" data-label="candidate">'
                f'  <div class="card-head">'
                f'    <div class="pair-title"><code>{sa}</code> <span class="muted">&lt;-&gt;</span> <code>{sb}</code></div>'
                f'    <div class="badges">'
                f'      <span class="badge badge-meta">score {score:.3f}</span>'
                f'      <span class="badge badge-act">{_esc(chs)}</span>'
                f'    </div>'
                f'  </div>'
                f'  <p class="card-reason">Shared keywords: {_esc(kws or "—")}</p>'
                f'</div>'
            )

    cards_markup = (
        "\n".join(cards_html)
        if cards_html
        else '<p class="muted">No collision candidates or verdicts in this scan.</p>'
    )

    # Duplicate groups table
    dup_html = ""
    if dup_groups:
        rows = []
        for g in dup_groups:
            gname = _esc(g.get("name", ""))
            cnt = int(g.get("count", 0))
            ident = "Yes" if g.get("identical_content") else "No (differing content)"
            package = g.get("package", {})
            status = _esc(package.get("status", "unchecked"))
            plist = "<br>".join(f"#{i} <code>{_esc(p)}</code>" for i, p in enumerate(g.get("paths", []), 1))
            details = "".join(f"<br><code>{_esc(item)}</code>" for item in package_details(package))
            rows.append(f"<tr><td><code>{gname}</code></td><td>{cnt}</td><td>{ident}</td>"
                        f"<td>{status}{details}</td><td>{plist}</td></tr>")
        dup_html = (
            '<section class="panel">'
            '<h2>Duplicate Skill Name Groups</h2>'
            '<p class="muted">Package comparison covers SKILL.md, scripts, references, assets and agents. Check the numbered paths before changing any copy.</p>'
            '<table><thead><tr><th>Skill</th><th>Copies</th><th>Same SKILL.md text</th><th>Package</th><th>Paths</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>'
            '</section>'
        )

    by_root = report.get("by_root") or {}
    root_html = ""
    if len(by_root) > 1:
        rrows = [
            f"<tr><td><code>{_esc(rp)}</code></td><td>{int(st.get('skill_count', 0))}</td>"
            f"<td>{int(st.get('resident_tokens', 0))}</td><td>{int(st.get('body_tokens', 0))}</td></tr>"
            for rp, st in by_root.items()
        ]
        root_html = (
            '<section class="panel">'
            '<h2>Inventory by Source Root</h2>'
            '<p class="muted">Cross-agent totals are inventory estimates, not guaranteed single-turn bills.</p>'
            '<table><thead><tr><th>Root</th><th>Skills</th><th>Resident Tok</th><th>Body Tok</th></tr></thead>'
            f'<tbody>{"".join(rrows)}</tbody></table>'
            '</section>'
        )

    cov_notice = ""
    if prof and prof.get("coverage_warning"):
        cov_notice = f'<div class="notice">{_esc(prof["coverage_warning"])}</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>skill-audit Read-Only Report</title>
<style>
  :root {{
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --ok: #3fb950;
    --warn: #d29922;
    --bad: #f85149;
    --purple: #bc8cff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; }}
  h1 {{ margin: 0; font-size: 26px; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 12px 0; font-size: 18px; }}
  .subtitle {{ color: var(--muted); font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi .lbl {{ color: var(--muted); font-size: 12px; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: var(--text); }}
  .kpi .sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .panel {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px 20px; margin-bottom: 18px;
  }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  .notice {{
    font-size: 12px; color: #e3b341; background: rgba(210,153,34,0.1);
    border: 1px solid rgba(210,153,34,0.35); padding: 8px 12px; border-radius: 8px; margin-bottom: 14px;
  }}
  .bar-row {{ margin-bottom: 10px; }}
  .bar-meta {{ display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; font-size: 13px; margin-bottom: 4px; }}
  .skill-name {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }}
  .skill-stats {{ color: var(--muted); font-size: 12px; }}
  .bar-track {{ height: 10px; background: #21262d; border-radius: 5px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 5px; }}
  .bar-ok {{ background: var(--accent); }}
  .bar-warn {{ background: var(--warn); }}
  .filters {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }}
  .filter-btn {{
    background: #21262d; color: var(--text); border: 1px solid var(--border);
    border-radius: 999px; padding: 5px 12px; font-size: 12px; cursor: pointer;
  }}
  .filter-btn.active {{ background: var(--accent); color: #0d1117; border-color: var(--accent); font-weight: 600; }}
  .pair-card {{
    border: 1px solid var(--border); border-radius: 10px; padding: 14px;
    background: #0d1117; margin-bottom: 10px;
  }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .pair-title {{ font-size: 14px; }}
  .pair-paths {{ display: grid; gap: 2px; margin-top: 6px; font-size: 11px; color: var(--muted); overflow-wrap: anywhere; }}
  .card-reason {{ margin: 8px 0 0 0; font-size: 13px; color: #c9d1d9; }}
  .badges {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; border: 1px solid transparent; }}
  .badge-conflict {{ background: rgba(248,81,73,0.18); color: #ff7b72; border-color: rgba(248,81,73,0.4); }}
  .badge-redundant {{ background: rgba(210,153,34,0.18); color: #e3b341; border-color: rgba(210,153,34,0.4); }}
  .badge-complementary {{ background: rgba(63,185,80,0.15); color: #56d364; border-color: rgba(63,185,80,0.35); }}
  .badge-warn {{ background: rgba(210,153,34,0.18); color: #e3b341; }}
  .badge-act {{ background: rgba(188,140,255,0.15); color: var(--purple); border-color: rgba(188,140,255,0.35); }}
  .badge-meta {{ background: #21262d; color: var(--muted); }}
  .evidence-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; font-size: 12px; }}
  @media (max-width: 700px) {{ .evidence-grid {{ grid-template-columns: 1fr; }} }}
  .evidence-grid code {{ display: block; background: #161b22; padding: 6px 8px; border-radius: 6px; margin-top: 4px; color: #c9d1d9; overflow-wrap: anywhere; }}
  .ev-lbl {{ color: var(--muted); font-size: 11px; }}
  .debate-box {{ margin-top: 10px; padding: 10px; background: #161b22; border-left: 3px solid var(--accent); border-radius: 4px; font-size: 12px; display: grid; gap: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 24px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>skill-audit Report</h1>
      <div class="subtitle">Read-only local inventory · Tokenizer: <code>{tokenizer}</code> · Excluded dirs: {skipped_dirs}</div>
    </div>
    <div class="subtitle">Zero external CDNs · No automated removal or savings estimates</div>
  </header>

  {cov_notice}

  <section class="kpi-grid">
    <div class="kpi"><div class="lbl">Discovered Skills</div><div class="val">{skill_count}</div><div class="sub">{unique_names} unique names</div></div>
    <div class="kpi"><div class="lbl">Resident Catalog Tok</div><div class="val">{total_resident:,}</div><div class="sub">inventory estimate</div></div>
    <div class="kpi"><div class="lbl">On-Demand Body Tok</div><div class="val">{total_body:,}</div><div class="sub">loaded only when triggered</div></div>
    <div class="kpi"><div class="lbl">Duplicate Groups</div><div class="val">{len(dup_groups)}</div><div class="sub">same-name across paths</div></div>
    <div class="kpi"><div class="lbl">Candidates / Verdicts</div><div class="val">{len(verdicts) if verdicts else len(collisions)}</div><div class="sub">dual-channel recall</div></div>
    <div class="kpi"><div class="lbl">Log Status</div><div class="val" style="font-size:17px">{_esc(log_status)}</div><div class="sub">{_esc(log_sub)}</div></div>
  </section>

  {findings_html}
  {dup_html}
  {root_html}

  <section class="panel">
    <h2>Top Skills by Resident Catalog Cost</h2>
    {top_chart_html}
  </section>

  <section class="panel">
    <h2>Collision Candidates &amp; Review Verdicts</h2>
    <p class="muted">Candidates and manual-review flags identify items to inspect in context; they are not deletion recommendations or token-saving predictions.</p>
    <div class="filters">
      <button class="filter-btn active" data-filter="all">All</button>
      <button class="filter-btn" data-filter="conflict">conflict</button>
      <button class="filter-btn" data-filter="redundant">redundant</button>
      <button class="filter-btn" data-filter="complementary">complementary</button>
    </div>
    <div id="cards-list">{cards_markup}</div>
  </section>

  <footer>Generated by <code>skill-audit</code> (offline read-only audit). Always inspect exact paths and source lines before changing any skill.</footer>
</div>

<script>
document.querySelectorAll('.filter-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const f = btn.dataset.filter;
    document.querySelectorAll('.pair-card').forEach(card => {{
      if (f === 'all' || card.dataset.label === f) {{
        card.style.display = '';
      }} else {{
        card.style.display = 'none';
      }}
    }});
  }});
}});
</script>
</body>
</html>
"""
