"""Dynamic runtime profiler for Agent conversation transcripts.

Supports two log formats purely locally (no data leaves the machine):
  1. Antigravity `transcript.jsonl`: detects `read_file` tool calls touching `SKILL.md`.
  2. Generic JSONL: lines shaped like:
       {"session_id": "s1", "skills_loaded": ["skill-a", "skill-b", "skill-a"]}
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .scanner import SkillInfo

SKILL_PATH_RE = re.compile(r"[/\\]([^/\\]+)[/\\]SKILL\.md\b", re.IGNORECASE)


@dataclass
class ProfileSummary:
    sessions_scanned: int
    total_skill_reads: int
    load_counts: dict[str, int]
    zombie_skills: list[str]
    wasted_resident_tokens: int
    duplicate_reads: list[dict[str, Any]]
    co_loaded_pairs: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_skill_name_from_path(raw_path: str, known_by_path: dict[str, str], known_names: set[str]) -> str | None:
    norm = raw_path.replace("/", "\\").lower()
    if norm in known_by_path:
        return known_by_path[norm]
    m = SKILL_PATH_RE.search(raw_path)
    if m:
        folder = m.group(1)
        if folder in known_names:
            return folder
        for k in known_names:
            if k.lower() == folder.lower():
                return k
        return folder
    return None


def _parse_jsonl_session(
    path: Path,
    known_by_path: dict[str, str],
    known_names: set[str],
) -> list[tuple[str, list[str]]]:
    """Return list of (session_id, [loaded_skill_names_in_order]) from one JSONL file."""
    sessions: dict[str, list[str]] = {}
    default_sid = path.parent.parent.name if path.name == "transcript.jsonl" else path.stem

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Format 1: Generic JSONL event
            if isinstance(obj.get("skills_loaded"), list):
                sid = str(obj.get("session_id") or default_sid)
                bucket = sessions.setdefault(sid, [])
                for sname in obj["skills_loaded"]:
                    if isinstance(sname, str) and sname.strip():
                        bucket.append(sname.strip())
                continue

            # Format 2: Antigravity transcript.jsonl (tool_calls / read_file)
            text_blob = json.dumps(obj, ensure_ascii=False)
            if "SKILL.md" not in text_blob and "skill.md" not in text_blob.lower():
                continue

            # Look specifically in tool_calls / Path fields to avoid false hits from plain prose
            candidates: list[str] = []
            for key in ("tool_calls", "calls", "function_calls"):
                tc_list = obj.get(key)
                if isinstance(tc_list, list):
                    for tc in tc_list:
                        if not isinstance(tc, dict):
                            continue
                        name = str(tc.get("name") or tc.get("function", {}).get("name") or "")
                        if "read" in name.lower():
                            args = tc.get("args") or tc.get("arguments") or tc.get("input") or {}
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except json.JSONDecodeError:
                                    args = {"raw": args}
                            if isinstance(args, dict):
                                pval = args.get("Path") or args.get("path") or args.get("file_path") or ""
                                if isinstance(pval, str) and "skill.md" in pval.lower():
                                    candidates.append(pval)
            # Also handle flat tool-call records (`"type": "tool_call"`, `"name": "read_file"`)
            if isinstance(obj.get("name"), str) and "read" in obj["name"].lower():
                args = obj.get("args") or obj.get("input") or {}
                if isinstance(args, dict):
                    pval = args.get("Path") or args.get("path") or args.get("file_path") or ""
                    if isinstance(pval, str) and "skill.md" in pval.lower():
                        candidates.append(pval)

            if candidates:
                bucket = sessions.setdefault(default_sid, [])
                for c in candidates:
                    resolved = _extract_skill_name_from_path(c, known_by_path, known_names)
                    if resolved:
                        bucket.append(resolved)

    return list(sessions.items())


def profile_logs(log_paths: list[Path], skills: list[SkillInfo]) -> ProfileSummary:
    known_by_path = {s.path.replace("/", "\\").lower(): s.name for s in skills}
    known_names = {s.name for s in skills}

    files: list[Path] = []
    for p in log_paths:
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() == ".jsonl":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))

    load_counts: Counter[str] = Counter()
    duplicate_reads: list[dict[str, Any]] = []
    co_load_counter: Counter[tuple[str, str]] = Counter()
    sessions_scanned = 0
    total_skill_reads = 0

    for fp in files:
        for sid, loaded in _parse_jsonl_session(fp, known_by_path, known_names):
            sessions_scanned += 1
            total_skill_reads += len(loaded)
            c = Counter(loaded)
            load_counts.update(c)
            for sname, cnt in c.items():
                if cnt > 1:
                    duplicate_reads.append({"session_id": sid, "skill": sname, "reads": cnt})
            uniq = sorted(set(loaded))
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    co_load_counter[(uniq[i], uniq[j])] += 1

    zombie_skills = sorted(s.name for s in skills if load_counts.get(s.name, 0) == 0)
    wasted_resident = sum(s.resident_tokens for s in skills if s.name in set(zombie_skills))
    co_loaded_pairs = [
        {"skill_a": a, "skill_b": b, "sessions": cnt}
        for (a, b), cnt in co_load_counter.most_common(15)
    ]

    return ProfileSummary(
        sessions_scanned=sessions_scanned,
        total_skill_reads=total_skill_reads,
        load_counts=dict(load_counts.most_common()),
        zombie_skills=zombie_skills,
        wasted_resident_tokens=wasted_resident,
        duplicate_reads=duplicate_reads,
        co_loaded_pairs=co_loaded_pairs,
    )
