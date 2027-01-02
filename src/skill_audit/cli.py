"""CLI entry point for `skill-audit` (`scan` and `eval`)."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import __version__
from .findings import grouped_findings
from .resources import package_details
from .conflicts import classify_pair_debate, classify_pair_heuristic, classify_pair_llm
from .profiler import _collect_jsonl_files, profile_logs
from .safety import validate_out_path
from .scanner import scan_skills


def _md_escape(val: Any) -> str:
    """Escape untrusted text for safe Markdown prose and table cells (P1-01).

    Escapes backslashes FIRST so pre-escaped sequences like `\\[click\\](url)`
    cannot unescape into live links when rendered by CommonMark + tables.
    """
    text = str(val or "").replace("\r", " ").replace("\n", " ")
    text = text.replace("\\", "\\\\")
    text = html.escape(text, quote=False)
    for ch in ("|", "`", "[", "]", "(", ")", "!", "*", "_"):
        text = text.replace(ch, f"\\{ch}")
    return text


def _md_code(val: Any) -> str:
    """Render untrusted text safely inside a Markdown table cell without breaking columns.

    Uses HTML entities for Markdown punctuation so CommonMark never parses links,
    emphasis, images, or escapes between inline `<code>` and `</code>` tags.
    """
    text = str(val or "").replace("\r", " ").replace("\n", " ")
    text = html.escape(text, quote=False)
    for ch in ("\\", "|", "`", "[", "]", "(", ")", "!", "*", "_"):
        text = text.replace(ch, f"&#{ord(ch)};")
    return f"<code>{text}</code>"


def _canon_path(p: Path) -> str:
    resolved = str(p.resolve())
    return resolved.lower() if os.name == "nt" else resolved


def _literal(value: str) -> str:
    """Keep ordinary paths readable in a terminal and protect Markdown delimiters."""
    if not value or any(c in value for c in "`|\r\n"):
        return _md_code(value)
    return f"`{value}`"


def _render_markdown(report: dict[str, Any], *, ascii_mode: bool = True) -> str:
    sep = "<->" if ascii_mode else "↔"
    lines: list[str] = []
    lines.append("# Skill Audit Report")
    lines.append("")
    lines.append("## Summary")
    lines.append(
        f"- **Discovered skill files**: `{report['skill_count']}` "
        f"(unique names: `{report['unique_skill_names']}`, tokenizer: `{report['tokenizer']}`)"
    )
    if report.get("skipped_excluded_dirs", 0):
        lines.append(f"- **Excluded backup/cache/marketplace dirs**: `{report['skipped_excluded_dirs']}`")
    findings = grouped_findings(report["skills"])
    totals = Counter()
    for priority, _, _, locations in findings:
        totals[priority] += len(locations)
    lines.append(
        f"- **Findings**: {totals['Review']} to review, {totals['Advisory']} advisory, "
        f"{len(report.get('duplicate_groups', []))} same-name groups"
    )

    def append_findings(priority: str) -> None:
        if totals[priority]:
            lines.extend(["", f"## {priority} ({totals[priority]})"])
        for level, code, advice, locations in findings:
            if level != priority:
                continue
            lines.extend(["", f"**{_literal(code)}** ({len(locations)}) — {advice}"])
            lines.extend(f"- {_literal(location)}" for location in locations)

    append_findings("Review")
    if report.get("duplicate_groups"):
        lines.extend([
            "", "## Duplicate Skill Name Groups",
            "Compare SKILL.md and the scripts, references, assets and agents folders.",
            "Copy numbers refer to the paths below. Values are SHA-256 prefixes or file states.",
        ])
        for g in report["duplicate_groups"]:
            package = g.get("package", {})
            status = package.get("status", "unchecked")
            same = "same" if g["identical_content"] else "different"
            lines.extend(["", f"### {_literal(g['name'])} — package {status} (SKILL.md text {same})"])
            lines.extend(f"- #{i} {_literal(p)}" for i, p in enumerate(g["paths"], 1))
            lines.extend(f"- {_literal(detail)}" for detail in package_details(package))

    append_findings("Advisory")
    lines.extend(["", "## Inventory"])
    lines.append(
        f"- **Estimated resident catalog inventory**: `{report['total_resident_tokens']}` tok "
        f"(sum across discovered roots — NOT a guaranteed single-turn bill)"
    )
    lines.append(f"- **Estimated on-demand body inventory**: `{report['total_body_tokens']}` tok")
    th = report.get("thresholds", {})
    lines.append(
        f"- **Thresholds**: collision=`{th.get('collision_threshold')}`, "
        f"resident>`{th.get('max_resident_tokens')}`, "
        f"body>`{th.get('max_body_tokens')}` / <`{th.get('min_body_tokens')}`"
    )

    cstats = report.get("collision_stats")
    if cstats:
        lines.append(
            f"- **Candidate funnel**: `{cstats['total_pairs']}` pairs -> "
            f"`{cstats['after_recall']}` recalled "
            f"(text=`{cstats['text_overlap_hits']}`, policy=`{cstats['policy_hint_hits']}`) -> "
            f"`{cstats['selected']}` selected "
            f"(family_capped=`{cstats['family_capped']}`, top_k_capped=`{cstats['top_k_capped']}`)"
        )

    if report["duplicate_names"]:
        lines.append(
            f"- **Duplicate skill names**: "
            f"{', '.join(f'`{_md_escape(n)}`' for n in report['duplicate_names'])}"
        )

    prof = report.get("profile")
    if prof is None:
        lines.append("- **Log analysis status**: `not_analyzed` (`--logs` not provided)")
    elif prof["status"] == "insufficient_data":
        warn = f" — {_md_escape(prof['coverage_warning'])}" if prof.get("coverage_warning") else ""
        lines.append(
            f"- **Log analysis status**: `insufficient_data` "
            f"(files=`{prof['input_files']}`, valid_lines=`{prof['valid_lines']}`, "
            f"parse_errors=`{prof['parse_errors']}`, recognized_events=`{prof['recognized_events']}`, "
            f"valid_empty_sessions=`{prof.get('valid_empty_sessions', 0)}`, "
            f"failed_attempts=`{prof['failed_attempts']}`, unconfirmed=`{prof['unknown_outcome_attempts']}`, "
            f"orphan_results=`{prof.get('orphan_results', 0)}`, status_conflicts=`{len(prof.get('status_conflicts') or [])}`){warn}"
        )
    else:
        empty_note = (
            f", valid_empty_sessions=`{prof['valid_empty_sessions']}`"
            if prof.get("valid_empty_sessions", 0)
            else ""
        )
        lines.append(
            f"- **Log analysis status**: `valid` "
            f"(sessions_with_events=`{prof['sessions_scanned']}`{empty_note}, skill_reads=`{prof['total_skill_reads']}`, "
            f"deduped_events=`{prof['deduped_events']}`, skipped_shadow_logs=`{prof['skipped_shadow_logs']}`, "
            f"failed_attempts=`{prof['failed_attempts']}`, unconfirmed=`{prof['unknown_outcome_attempts']}`, "
            f"orphan_results=`{prof.get('orphan_results', 0)}`, status_conflicts=`{len(prof.get('status_conflicts') or [])}`, "
            f"ambiguous_reads=`{prof['ambiguous_reads']}`)"
        )
        lines.append(
            f"- **Unobserved skill files**: `{len(prof['unobserved_skill_paths'])}` / `{report['skill_count']}` "
            f"(unobserved unique names: `{len(prof['unobserved_skills'])}`, "
            f"resident inventory: `{prof['unobserved_resident_tokens']}` tok — never auto-delete based on 0 loads)"
        )
        lines.append(f"- **Same-range duplicate reads**: `{len(prof['duplicate_reads'])}`")
        if prof.get("total_unmatched_reads", 0):
            lines.append(f"- **External/unmatched skill reads**: `{prof['total_unmatched_reads']}`")
        if prof.get("unconfirmed_events"):
            lines.append(f"- **Unconfirmed/pending events**: `{len(prof['unconfirmed_events'])}` (excluded from successful loads)")

    if len(report.get("by_root", {})) > 1:
        lines.append("")
        lines.append("## Inventory by Source Root")
        lines.append("| Root | Skills | Resident Tok | Body Tok |")
        lines.append("| :--- | ---: | ---: | ---: |")
        for root_path, stats in report["by_root"].items():
            lines.append(
                f"| `{_md_escape(root_path)}` | {stats['skill_count']} | "
                f"{stats['resident_tokens']} | {stats['body_tokens']} |"
            )

    lines.append("")
    lines.append("## Top Skills by Resident Catalog Cost")
    lines.append("| Skill | Resident Tok | Body Tok | Loads (by path) | Warnings |")
    lines.append("| :--- | ---: | ---: | ---: | :--- |")
    loads_by_path = prof["load_counts_by_path"] if (prof and prof["status"] == "valid") else {}
    top_skills = sorted(report["skills"], key=lambda s: s["resident_tokens"], reverse=True)[:15]
    for s in top_skills:
        w = len(s["warnings"])
        ld = str(loads_by_path.get(s["path"], 0)) if (prof and prof["status"] == "valid") else "-"
        lines.append(
            f"| `{_md_escape(s['name'])}` | {s['resident_tokens']} | {s['body_tokens']} | {ld} | {w} |"
        )

    if report["collisions"]:
        lines.append("")
        lines.append("## Candidate Pairs (Text Overlap + Opposing Policy Recall)")
        lines.append("| Pair | Score | Channels | Desc Cos | Desc Jac | Shared Keywords |")
        lines.append("| :--- | ---: | :--- | ---: | ---: | :--- |")
        for c in report["collisions"]:
            kw = _md_escape(", ".join(c["shared_keywords"][:5]))
            ch = ",".join(c.get("channels", ["text_overlap"]))
            lines.append(
                f"| `{_md_escape(c['skill_a'])}` {sep} `{_md_escape(c['skill_b'])}` | "
                f"{c['score']:.3f} | `{ch}` | {c['desc_cosine']:.3f} | {c['desc_jaccard']:.3f} | {kw} |"
            )

    if report.get("verdicts"):
        lines.append("")
        lines.append("## Semantic Conflict / Redundancy Verdicts")
        lines.append("| Pair | Verdict | Action | Conf | Method | Evidence | Reason |")
        lines.append("| :--- | :--- | :--- | ---: | :--- | :--- | :--- |")
        for v in report["verdicts"]:
            fb = " (fallback)" if v.get("is_fallback") else ""
            slocs = v.get("source_locations") or {}
            loc_bits = []
            if slocs.get("a"):
                loc_bits.append("A:" + ",".join(f"L{ln}" for ln in slocs["a"]))
            if slocs.get("b"):
                loc_bits.append("B:" + ",".join(f"L{ln}" for ln in slocs["b"]))
            ev_cell = _md_escape(v.get("evidence_status", "not_provided"))
            if loc_bits:
                ev_cell += " (" + _md_escape(" ".join(loc_bits)) + ")"
            lines.append(
                f"| {_md_code(v['skill_a'])} {sep} {_md_code(v['skill_b'])} | "
                f"**`{v['label']}`** | `{v.get('action', 'keep_observe')}` | "
                f"{v['confidence']:.2f} | {_md_code(v.get('method', 'heuristic'))}{fb} | "
                f"{ev_cell} | {_md_escape(v['reason'])} |"
            )

        debates = [v for v in report["verdicts"] if v.get("prosecutor_point") or v.get("defender_point")]
        if debates:
            lines.append("")
            lines.append("### Stage 3 Adversarial Review Notes")
            for v in debates:
                lines.append(
                    f"- **`{_md_escape(v['skill_a'])}` {sep} `{_md_escape(v['skill_b'])}`** "
                    f"-> `{v['label']}` / `{v['action']}`"
                )
                if v.get("prosecutor_point"):
                    lines.append(f"  - *Prosecutor*: {_md_escape(v['prosecutor_point'])}")
                if v.get("defender_point"):
                    lines.append(f"  - *Defender*: {_md_escape(v['defender_point'])}")

    if prof and prof["status"] == "valid" and prof["duplicate_reads"]:
        lines.append("")
        lines.append("## Duplicate Reads Detected (Same Path & Range)")
        for d in prof["duplicate_reads"][:10]:
            lines.append(
                f"- Session `{_md_escape(d['session_id'])}`: `{_md_escape(d['skill'])}` "
                f"read **{d['reads']}x** (`{d.get('range_kind')}` {d.get('range')})"
            )

    if prof and prof["status"] == "valid" and prof["co_loaded_pairs"]:
        lines.append("")
        lines.append("## Session Co-Occurrence Pairs (Not Necessarily Redundant)")
        for cp in prof["co_loaded_pairs"][:10]:
            lines.append(
                f"- `{_md_escape(cp['skill_a'])}` + `{_md_escape(cp['skill_b'])}`: "
                f"`{cp['co_occurrence_sessions']}` session(s)"
            )

    if prof and prof["unmatched_skill_reads"]:
        lines.append("")
        lines.append(f"## External / Unmatched Skill Reads (total: {prof['total_unmatched_reads']})")
        shown = list(prof["unmatched_skill_reads"].items())[:20]
        extra = len(prof["unmatched_skill_reads"]) - len(shown)
        body = ", ".join(f"`{_md_escape(k)}` ({v})" for k, v in shown)
        if extra > 0:
            body += f" ... (+{extra} more distinct names)"
        lines.append(body)

    if prof and prof["status"] == "valid" and prof["unobserved_skills"]:
        lines.append("")
        lines.append(
            f"## Unobserved Skill Names ({len(prof['unobserved_skills'])}, 0 loads in scanned window)"
        )
        lines.append(", ".join(f"`{_md_escape(z)}`" for z in prof["unobserved_skills"][:40]))

    return "\n".join(lines) + "\n"


def _classify_pair(
    sa_name: str,
    sa_desc: str,
    sa_body: str,
    sb_name: str,
    sb_desc: str,
    sb_body: str,
    provider: str,
    review_mode: str,
    model: str | None,
    base_url: str | None,
    *,
    desc_line_a: int = 1,
    body_line_a: int = 1,
    desc_line_b: int = 1,
    body_line_b: int = 1,
) -> dict[str, Any]:
    if provider == "heuristic":
        return classify_pair_heuristic(
            sa_name, sa_desc, sa_body, sb_name, sb_desc, sb_body,
            desc_line_a=desc_line_a, body_line_a=body_line_a,
            desc_line_b=desc_line_b, body_line_b=body_line_b,
        ).to_dict()
    if review_mode == "debate":
        return classify_pair_debate(
            sa_name, sa_desc, sa_body, sb_name, sb_desc, sb_body,
            provider=provider, model=model, base_url=base_url,
            desc_line_a=desc_line_a, body_line_a=body_line_a,
            desc_line_b=desc_line_b, body_line_b=body_line_b,
        ).to_dict()
    return classify_pair_llm(
        sa_name, sa_desc, sa_body, sb_name, sb_desc, sb_body,
        provider=provider, model=model, base_url=base_url,
        desc_line_a=desc_line_a, body_line_a=body_line_a,
        desc_line_b=desc_line_b, body_line_b=body_line_b,
    ).to_dict()


def _validate_out_path(out_arg: str, protected_paths: list[Path]) -> Path | None:
    safe_out, err = validate_out_path(out_arg, protected_paths)
    if safe_out is None:
        print(f"Error: {err}", file=sys.stderr)
        return None
    return safe_out


def cmd_scan(args: argparse.Namespace) -> int:
    # Validate CLI parameters (M04)
    if not math.isfinite(args.threshold) or args.threshold < 0.0 or args.threshold > 1.0:
        print(f"Error: --threshold must be finite in [0, 1], got {args.threshold}", file=sys.stderr)
        return 2
    if args.top_k < 0 or args.max_pairs < 0:
        print("Error: --top-k and --max-pairs must be >= 0", file=sys.stderr)
        return 2
    if args.provider == "heuristic" and args.review_mode == "debate":
        print("Error: --review-mode debate requires --provider ollama or openai", file=sys.stderr)
        return 2

    dirs = [Path(d) for d in args.dirs]
    missing_dirs = [str(d) for d in dirs if not d.exists()]
    if missing_dirs:
        print(f"Error: scan path(s) do not exist: {', '.join(missing_dirs)}", file=sys.stderr)
        return 2

    log_paths = [Path(p) for p in args.logs] if args.logs else []
    log_files: list[Path] = []
    if log_paths:
        log_files, missing_logs = _collect_jsonl_files(log_paths)
        if missing_logs:
            print(f"Error: --logs path(s) do not exist or are unsupported: {', '.join(missing_logs)}", file=sys.stderr)
            return 2

    exclude_dirs = set() if args.include_backups else None
    include_dirs = set(args.include_dir or [])
    scan = scan_skills(
        dirs,
        threshold=args.threshold,
        top_k=args.top_k,
        exclude_dirs=exclude_dirs,
        include_dirs=include_dirs,
        max_resident_tokens=args.max_resident_tokens,
        max_body_tokens=args.max_body_tokens,
        min_body_tokens=args.min_body_tokens,
        tokenizer=args.tokenizer,
    )
    skills = scan["skills"]
    # Key strictly by canonical path (F02) — never by name!
    by_path = {_canon_path(Path(s.path)): s for s in skills}

    protected: list[Path] = list(dirs) + [Path(s.path) for s in skills] + list(log_paths) + list(log_files)
    if args.out:
        out_p = _validate_out_path(args.out, protected)
        if out_p is None:
            return 2
    else:
        out_p = None

    prof = profile_logs(log_paths, skills).to_dict() if log_paths else None

    verdicts: list[dict[str, Any]] = []
    if args.provider != "none" and args.max_pairs > 0 and scan["collisions"]:
        for pair in scan["collisions"][: args.max_pairs]:
            sa = by_path.get(_canon_path(Path(pair.path_a)))
            sb = by_path.get(_canon_path(Path(pair.path_b)))
            if not sa or not sb:
                continue
            v = _classify_pair(
                sa.name, sa.description, sa.body,
                sb.name, sb.description, sb.body,
                provider=args.provider,
                review_mode=args.review_mode,
                model=args.model,
                base_url=args.base_url,
                desc_line_a=sa.desc_start_line,
                body_line_a=sa.body_start_line,
                desc_line_b=sb.desc_start_line,
                body_line_b=sb.body_start_line,
            )
            v["skill_a_id"] = sa.skill_id
            v["skill_b_id"] = sb.skill_id
            v["path_a"] = sa.path
            v["path_b"] = sb.path
            v["hash_a"] = sa.content_hash
            v["hash_b"] = sb.content_hash
            verdicts.append(v)

    report = {
        "skill_count": scan["skill_count"],
        "unique_skill_names": scan["unique_skill_names"],
        "skipped_excluded_dirs": scan["skipped_excluded_dirs"],
        "excluded_records": scan["excluded_records"],
        "tokenizer": scan["tokenizer"],
        "thresholds": scan["thresholds"],
        "total_resident_tokens": scan["total_resident_tokens"],
        "total_body_tokens": scan["total_body_tokens"],
        "by_root": scan["by_root"],
        "duplicate_names": scan["duplicate_names"],
        "duplicate_groups": scan["duplicate_groups"],
        "collision_stats": scan["collision_stats"],
        "skills": [s.to_dict(include_body=args.include_body) for s in skills],
        "collisions": [c.to_dict() for c in scan["collisions"]],
        "profile": prof,
        "verdicts": verdicts,
    }

    if args.format == "json":
        output = json.dumps(report, indent=2, ensure_ascii=False)
    elif args.format == "html":
        from .visualizer import render_html_report

        output = render_html_report(report)
    else:
        output = _render_markdown(report, ascii_mode=args.ascii)
    if out_p is not None:
        try:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(output, encoding="utf-8")
        except OSError as exc:
            print(f"Error: failed to write report to {out_p}: {exc}", file=sys.stderr)
            return 2
        print(f"Report written to {out_p}")
    else:
        print(output)
    return 0


def _per_class_metrics(confusion: Counter[tuple[str, str]]) -> dict[str, dict[str, Any]]:
    labels = ("conflict", "redundant", "complementary")
    out: dict[str, dict[str, Any]] = {}
    for lbl in labels:
        tp = confusion[(lbl, lbl)]
        fp = sum(confusion[(g, lbl)] for g in labels if g != lbl)
        fn = sum(confusion[(lbl, p)] for p in labels if p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        rec = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
        out[lbl] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4) if prec is not None else None,
            "recall": round(rec, 4) if rec is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
        }
    return out


def cmd_eval(args: argparse.Namespace) -> int:
    if args.provider == "heuristic" and args.review_mode == "debate":
        print("Error: --review-mode debate requires --provider ollama or openai", file=sys.stderr)
        return 2

    bench_path = Path(args.benchmark)
    if not bench_path.exists():
        print(f"Error: benchmark file not found: {bench_path}", file=sys.stderr)
        return 2

    if args.out:
        out_p = _validate_out_path(args.out, [bench_path])
        if out_p is None:
            return 2
    else:
        out_p = None

    rows = [json.loads(line) for line in bench_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

    correct_sys = 0
    correct_model = 0
    valid_model_count = 0
    evidence_pass_count = 0
    evidence_ungrounded_count = 0
    evidence_not_provided_count = 0
    conflict_supported_count = 0
    fallback_count = 0
    total_llm_calls = 0
    fp_conflict = 0
    non_conflict = 0
    tp_conflict = 0
    actual_conflict = 0
    dangerous_actions = 0
    wrong_redundant_count = 0
    confusion: Counter[tuple[str, str]] = Counter()
    results = []
    actual_methods: Counter[str] = Counter()
    t_eval_start = time.perf_counter()

    for r in rows:
        t0 = time.perf_counter()
        v = _classify_pair(
            r["skill_a"]["name"], r["skill_a"]["description"], r["skill_a"]["body"],
            r["skill_b"]["name"], r["skill_b"]["description"], r["skill_b"]["body"],
            provider=args.provider,
            review_mode=args.review_mode,
            model=args.model,
            base_url=args.base_url,
        )
        pair_s = round(time.perf_counter() - t0, 3)
        gold = r["label"]
        pred = v["label"]
        is_fb = bool(v.get("is_fallback"))
        ev_ok = bool(v.get("evidence_ok", False))
        ev_status = str(v.get("evidence_status", "not_provided"))
        if v.get("conflict_supported"):
            conflict_supported_count += 1
        pair_calls = int(v.get("llm_calls", 0))
        total_llm_calls += pair_calls
        actual_methods[str(v.get("method", "unknown"))] += 1
        if v.get("action") == "remove_or_merge":
            dangerous_actions += 1
        if pred == "redundant" and gold != "redundant":
            wrong_redundant_count += 1
        if is_fb:
            fallback_count += 1
        else:
            if ev_status == "grounded" and ev_ok:
                evidence_pass_count += 1
            elif ev_status == "ungrounded":
                evidence_ungrounded_count += 1
            else:
                evidence_not_provided_count += 1
            if args.provider != "heuristic":
                valid_model_count += 1
                if pred == gold:
                    correct_model += 1

        confusion[(gold, pred)] += 1
        if pred == gold:
            correct_sys += 1
        if gold == "conflict":
            actual_conflict += 1
            if pred == "conflict":
                tp_conflict += 1
        else:
            non_conflict += 1
            if pred == "conflict":
                fp_conflict += 1

        mark = "OK" if pred == gold else "XX"
        fb_tag = f" [FALLBACK:{v.get('failed_stage')}]" if is_fb else ""
        print(f"[{mark}] {r['id']:8s} | gold={gold:13s} | pred={pred:13s} | act={v.get('action'):16s} | ev={ev_status:12s} | {pair_s:5.2f}s | {v['reason'][:50]}{fb_tag}")
        results.append(
            {
                "id": r["id"],
                "gold": gold,
                "pred": pred,
                "action": v.get("action"),
                "needs_review": v.get("needs_review", False),
                "evidence_ok": ev_ok,
                "evidence_status": ev_status,
                "conflict_supported": bool(v.get("conflict_supported", False)),
                "llm_calls": pair_calls,
                "is_fallback": is_fb,
                "failed_stage": v.get("failed_stage", ""),
                "reason_code": v.get("reason_code", ""),
                "method": v.get("method", ""),
                "latency_s": pair_s,
                "reason": v["reason"],
            }
        )

    elapsed_s = round(time.perf_counter() - t_eval_start, 3)
    n = len(rows)
    avg_latency_s = round(elapsed_s / n, 3) if n > 0 else 0.0
    sys_acc = correct_sys / n if n > 0 else None
    model_acc = (correct_model / valid_model_count) if (args.provider != "heuristic" and valid_model_count > 0) else None
    evidence_applicable_count = evidence_pass_count + evidence_ungrounded_count
    quote_match_rate = (
        (evidence_pass_count / evidence_applicable_count) if evidence_applicable_count > 0 else None
    )
    # Keep `evidence_pass_rate` strictly aligned with quote-match denominator (no silent 100% on empty quotes)
    evidence_pass_rate = quote_match_rate
    fpr = fp_conflict / non_conflict if non_conflict > 0 else None
    rec = tp_conflict / actual_conflict if actual_conflict > 0 else None
    prec = tp_conflict / (tp_conflict + fp_conflict) if (tp_conflict + fp_conflict) > 0 else None
    per_class = _per_class_metrics(confusion)

    def _fmt_pct(val: float | None) -> str:
        return f"{val:.1%}" if val is not None else "N/A"

    effective_model = args.model or (
        "heuristic" if args.provider == "heuristic" else ("qwen3:4b" if args.provider == "ollama" else "gpt-4o-mini")
    )
    print(
        f"\nBenchmark (requested={args.provider}/{args.review_mode}, model={effective_model}, "
        f"n={n}, client_calls={total_llm_calls}, elapsed={elapsed_s:.2f}s, avg={avg_latency_s:.2f}s/pair, "
        f"valid_model={valid_model_count}, quote_matched={evidence_pass_count}/{evidence_applicable_count} "
        f"(ungrounded={evidence_ungrounded_count}, not_provided={evidence_not_provided_count}, fallbacks={fallback_count}), "
        f"conflict_supported={conflict_supported_count}, "
        f"dangerous_actions={dangerous_actions}, wrong_redundant={wrong_redundant_count}): "
        f"system_acc={_fmt_pct(sys_acc)} | model_only_acc={_fmt_pct(model_acc)} | "
        f"quote_match_rate={_fmt_pct(quote_match_rate)} | "
        f"conflict_precision={_fmt_pct(prec)} | conflict_recall={_fmt_pct(rec)} | conflict_FPR={_fmt_pct(fpr)}"
    )

    if out_p is not None:
        try:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps(
                    {
                        "requested_provider": args.provider,
                        "requested_review_mode": args.review_mode,
                        "requested_model": effective_model,
                        "actual_methods": dict(actual_methods),
                        "n": n,
                        "total_llm_calls": total_llm_calls,
                        "elapsed_s": elapsed_s,
                        "avg_latency_s": avg_latency_s,
                        "valid_model_count": valid_model_count,
                        "evidence_applicable_count": evidence_applicable_count,
                        "evidence_pass_count": evidence_pass_count,
                        "evidence_ungrounded_count": evidence_ungrounded_count,
                        "evidence_not_provided_count": evidence_not_provided_count,
                        "quote_match_rate": round(quote_match_rate, 4) if quote_match_rate is not None else None,
                        "evidence_pass_rate": round(evidence_pass_rate, 4) if evidence_pass_rate is not None else None,
                        "conflict_supported_count": conflict_supported_count,
                        "fallback_count": fallback_count,
                        "dangerous_actions": dangerous_actions,
                        "wrong_redundant_count": wrong_redundant_count,
                        "system_accuracy": round(sys_acc, 4) if sys_acc is not None else None,
                        "model_only_accuracy": round(model_acc, 4) if model_acc is not None else None,
                        "conflict_precision": round(prec, 4) if prec is not None else None,
                        "conflict_recall": round(rec, 4) if rec is not None else None,
                        "conflict_fpr": round(fpr, 4) if fpr is not None else None,
                        "per_class": per_class,
                        "confusion_matrix": {f"{g}->{p}": c for (g, p), c in sorted(confusion.items())},
                        "results": results,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            print(f"Error: failed to write evaluation report to {out_p}: {exc}", file=sys.stderr)
            return 2

    # E01: explicit LLM eval must exit non-zero when ZERO valid model outputs succeeded
    if args.provider != "heuristic" and valid_model_count == 0:
        print("Error: 0 valid model outputs succeeded (all fell back).", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="skill-audit",
        description="Offline, read-only CLI for listing Agent Skills, comparing same-name copies, and checking SKILL.md metadata across directories.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Check local references, compare same-name packages and list metadata warnings")
    p_scan.add_argument("dirs", nargs="+", help="One or more directories containing SKILL.md files")
    p_scan.add_argument("--logs", nargs="*", help="Optional (experimental) JSONL transcript files or directories")
    p_scan.add_argument("--include-backups", action="store_true", help="Do not skip backup/cache/marketplace dirs")
    p_scan.add_argument("--include-dir", action="append", help="Explicitly allow a dir name normally excluded")
    p_scan.add_argument("--threshold", type=float, default=0.20, help="Minimum text-overlap score in [0, 1]")
    p_scan.add_argument("--top-k", type=int, default=12, help="Max candidate pairs to keep")
    p_scan.add_argument("--max-pairs", type=int, default=6, help="Max pairs to pass to conflict classifier")
    p_scan.add_argument("--max-resident-tokens", type=int, default=120, help="Resident entry warning threshold (strict >)")
    p_scan.add_argument("--max-body-tokens", type=int, default=2500, help="Body size warning threshold (strict >)")
    p_scan.add_argument("--min-body-tokens", type=int, default=40, help="Short body warning threshold (strict <)")
    p_scan.add_argument("--provider", choices=["none", "heuristic", "ollama", "openai"], default="none", help="Optional conflict review: none (default; still lists candidates), heuristic, ollama, or openai")
    p_scan.add_argument("--review-mode", choices=["single", "debate"], default="single", help="single (default); debate is frozen/experimental")
    p_scan.add_argument("--tokenizer", choices=["heuristic", "tiktoken"], default="heuristic", help="Token estimator: heuristic (default, offline) or tiktoken (local cache only)")
    p_scan.add_argument("--model", default=None)
    p_scan.add_argument("--base-url", default=None)
    p_scan.add_argument("--format", choices=["md", "json", "html"], default="md")
    p_scan.add_argument("--include-body", action="store_true", help="Include full SKILL.md body in JSON output")
    p_scan.add_argument("--ascii", action=argparse.BooleanOptionalAction, default=True)
    p_scan.add_argument("--out", default=None)
    p_scan.set_defaults(func=cmd_scan)

    p_eval = sub.add_parser("eval", help="Evaluate conflict detector on a labeled JSONL benchmark")
    p_eval.add_argument("--benchmark", default="benchmarks/skill_pairs.jsonl")
    p_eval.add_argument("--provider", choices=["heuristic", "ollama", "openai"], default="heuristic")
    p_eval.add_argument("--review-mode", choices=["single", "debate"], default="single")
    p_eval.add_argument("--model", default=None)
    p_eval.add_argument("--base-url", default=None)
    p_eval.add_argument("--out", default=None)
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
