"""CLI entry point for `skill-audit` (`scan` and `eval`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .conflicts import classify_pair_heuristic, classify_pair_llm
from .profiler import profile_logs
from .scanner import scan_skills


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Skill Audit Report")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- **Skills discovered**: `{report['skill_count']}`")
    lines.append(f"- **Resident catalog tokens (every turn)**: `{report['total_resident_tokens']}`")
    lines.append(f"- **Total on-demand body tokens**: `{report['total_body_tokens']}`")
    if report["duplicate_names"]:
        lines.append(f"- **Duplicate skill names**: {', '.join(f'`{n}`' for n in report['duplicate_names'])}")

    prof = report.get("profile")
    if prof:
        lines.append(f"- **Sessions scanned**: `{prof['sessions_scanned']}` (`{prof['total_skill_reads']}` skill reads)")
        lines.append(
            f"- **Zombie skills (0 loads)**: `{len(prof['zombie_skills'])}` "
            f"(wasting **`{prof['wasted_resident_tokens']}`** resident tokens per turn)"
        )
        lines.append(f"- **Duplicate reads in same session**: `{len(prof['duplicate_reads'])}`")

    lines.append("")
    lines.append("## Top Skills by Resident Catalog Cost")
    lines.append("| Skill | Resident Tok | Body Tok | Loads | Warnings |")
    lines.append("| :--- | ---: | ---: | ---: | :--- |")
    loads = prof["load_counts"] if prof else {}
    top_skills = sorted(report["skills"], key=lambda s: s["resident_tokens"], reverse=True)[:15]
    for s in top_skills:
        w = ", ".join(s["warnings"]) if s["warnings"] else "-"
        ld = str(loads.get(s["name"], 0)) if prof else "-"
        lines.append(f"| `{s['name']}` | {s['resident_tokens']} | {s['body_tokens']} | {ld} | {w} |")

    if report["collisions"]:
        lines.append("")
        lines.append("## Trigger Collision & Overlap Candidates")
        lines.append("| Pair | Score | Desc Cos | Desc Jac | Shared Keywords |")
        lines.append("| :--- | ---: | ---: | ---: | :--- |")
        for c in report["collisions"]:
            kw = ", ".join(c["shared_keywords"][:5])
            lines.append(
                f"| `{c['skill_a']}` ↔ `{c['skill_b']}` | {c['score']:.3f} | "
                f"{c['desc_cosine']:.3f} | {c['desc_jaccard']:.3f} | {kw} |"
            )

    if report.get("verdicts"):
        lines.append("")
        lines.append("## Semantic Conflict / Redundancy Verdicts")
        lines.append("| Pair | Verdict | Conf | Reason |")
        lines.append("| :--- | :--- | ---: | :--- |")
        for v in report["verdicts"]:
            lines.append(
                f"| `{v['skill_a']}` ↔ `{v['skill_b']}` | **`{v['label']}`** | "
                f"{v['confidence']:.2f} | {v['reason']} |"
            )

    if prof and prof["duplicate_reads"]:
        lines.append("")
        lines.append("## Duplicate Reads Detected")
        for d in prof["duplicate_reads"][:10]:
            lines.append(f"- Session `{d['session_id']}`: `{d['skill']}` read **{d['reads']}x**")

    if prof and prof["co_loaded_pairs"]:
        lines.append("")
        lines.append("## Co-Loaded Skill Pairs")
        for cp in prof["co_loaded_pairs"][:10]:
            lines.append(f"- `{cp['skill_a']}` + `{cp['skill_b']}`: `{cp['sessions']}` session(s)")

    if prof and prof["zombie_skills"]:
        lines.append("")
        lines.append(f"## Zombie Skills ({len(prof['zombie_skills'])}, never loaded in scanned logs)")
        lines.append(", ".join(f"`{z}`" for z in prof["zombie_skills"][:30]))

    return "\n".join(lines) + "\n"


def cmd_scan(args: argparse.Namespace) -> int:
    dirs = [Path(d) for d in args.dirs]
    scan = scan_skills(dirs, threshold=args.threshold, top_k=args.top_k)
    skills = scan["skills"]
    by_name = {s.name: s for s in skills}

    prof = None
    if args.logs:
        prof = profile_logs([Path(p) for p in args.logs], skills).to_dict()

    verdicts: list[dict[str, Any]] = []
    if args.provider != "none" and scan["collisions"]:
        for pair in scan["collisions"][: args.max_pairs]:
            sa, sb = by_name.get(pair.skill_a), by_name.get(pair.skill_b)
            if not sa or not sb:
                continue
            if args.provider == "heuristic":
                v = classify_pair_heuristic(sa.name, sa.description, sa.body, sb.name, sb.description, sb.body)
            else:
                v = classify_pair_llm(
                    sa.name, sa.description, sa.body,
                    sb.name, sb.description, sb.body,
                    provider=args.provider,
                    model=args.model,
                    base_url=args.base_url,
                )
            verdicts.append(v.to_dict())

    report = {
        "skill_count": scan["skill_count"],
        "total_resident_tokens": scan["total_resident_tokens"],
        "total_body_tokens": scan["total_body_tokens"],
        "duplicate_names": scan["duplicate_names"],
        "skills": [s.to_dict() for s in skills],
        "collisions": [c.to_dict() for c in scan["collisions"]],
        "profile": prof,
        "verdicts": verdicts,
    }

    output = json.dumps(report, indent=2, ensure_ascii=False) if args.format == "json" else _render_markdown(report)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(output, encoding="utf-8")
        print(f"Report written to {out_p}")
    else:
        print(output)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    bench_path = Path(args.benchmark)
    rows = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    correct = 0
    fp_conflict = 0
    non_conflict = 0
    tp_conflict = 0
    actual_conflict = 0
    confusion: Counter[tuple[str, str]] = Counter()
    results = []

    for r in rows:
        if args.provider == "heuristic":
            v = classify_pair_heuristic(
                r["skill_a"]["name"], r["skill_a"]["description"], r["skill_a"]["body"],
                r["skill_b"]["name"], r["skill_b"]["description"], r["skill_b"]["body"],
            )
        else:
            v = classify_pair_llm(
                r["skill_a"]["name"], r["skill_a"]["description"], r["skill_a"]["body"],
                r["skill_b"]["name"], r["skill_b"]["description"], r["skill_b"]["body"],
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
            )
        gold = r["label"]
        pred = v.label
        confusion[(gold, pred)] += 1
        if pred == gold:
            correct += 1
        if gold == "conflict":
            actual_conflict += 1
            if pred == "conflict":
                tp_conflict += 1
        else:
            non_conflict += 1
            if pred == "conflict":
                fp_conflict += 1
        mark = "OK" if pred == gold else "XX"
        print(f"[{mark}] {r['id']:8s} | gold={gold:13s} | pred={pred:13s} | {v.reason[:60]}")
        results.append({"id": r["id"], "gold": gold, "pred": pred, "reason": v.reason})

    n = len(rows)
    acc = correct / max(1, n)
    fpr = fp_conflict / max(1, non_conflict)
    rec = tp_conflict / max(1, actual_conflict)
    prec = tp_conflict / max(1, tp_conflict + fp_conflict)

    print(
        f"\nBenchmark ({args.provider}, model={args.model or 'heuristic'}, n={n}): "
        f"acc={acc:.1%} | conflict_precision={prec:.1%} | "
        f"conflict_recall={rec:.1%} | conflict_FPR={fpr:.1%}"
    )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "provider": args.provider,
                    "model": args.model or "heuristic",
                    "n": n,
                    "accuracy": round(acc, 4),
                    "conflict_precision": round(prec, 4),
                    "conflict_recall": round(rec, 4),
                    "conflict_fpr": round(fpr, 4),
                    "results": results,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="skill-audit", description="Audit Agent SKILL.md packs for bloat, collisions, zombies, and conflicts.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Scan SKILL.md directories and optional transcript logs")
    p_scan.add_argument("dirs", nargs="+", help="One or more directories containing SKILL.md files")
    p_scan.add_argument("--logs", nargs="*", help="Optional JSONL transcript files or directories")
    p_scan.add_argument("--threshold", type=float, default=0.20, help="Minimum collision score")
    p_scan.add_argument("--top-k", type=int, default=12, help="Max collision pairs to show")
    p_scan.add_argument("--max-pairs", type=int, default=6, help="Max pairs to pass to conflict classifier")
    p_scan.add_argument("--provider", choices=["none", "heuristic", "ollama", "openai"], default="none")
    p_scan.add_argument("--model", default=None)
    p_scan.add_argument("--base-url", default=None)
    p_scan.add_argument("--format", choices=["md", "json"], default="md")
    p_scan.add_argument("--out", default=None)
    p_scan.set_defaults(func=cmd_scan)

    p_eval = sub.add_parser("eval", help="Evaluate conflict detector on a labeled JSONL benchmark")
    p_eval.add_argument("--benchmark", default="benchmarks/skill_pairs.jsonl")
    p_eval.add_argument("--provider", choices=["heuristic", "ollama", "openai"], default="heuristic")
    p_eval.add_argument("--model", default=None)
    p_eval.add_argument("--base-url", default=None)
    p_eval.add_argument("--out", default=None)
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
