"""Dynamic runtime profiler for Agent conversation transcripts.

Fixes from P0-P2 audit (F03, I08-I11):
  - Explicit observability status (`valid` vs `insufficient_data`) with line/event counts.
  - Canonical session IDs derived from full session directory paths (prevents merging
    unrelated sessions under generic stems like `transcript_full` or `00000000`).
  - Event-level deduplication by `(session_id, call_id)` across `transcript.jsonl` and
    `transcript_full.jsonl` so extra events in `transcript_full` are preserved.
  - Strict `SKILL.md` suffix matching (rejects `SKILL.md.bak`), `status="failed"` excluded
    from successful loads, nested `payload` support, BOM safety, bad-line tolerance.
  - Normalized pagination spans supporting both `(StartLine, EndLine, ByteOffset)` and
    `(offset, limit)`.
  - Duplicate-name skills tracked by canonical path; external explicit paths never
    misattributed to a local skill sharing the same folder name.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .scanner import SkillInfo

# Match `/<folder>/SKILL.md` strictly at end of path (rejects `SKILL.md.bak`)
SKILL_PATH_RE = re.compile(r"[/\\]([^/\\]+)[/\\]SKILL\.md$", re.IGNORECASE)
READ_TOOL_ALLOWLIST = {
    "read_file",
    "view_file",
    "read",
    "load_skill",
    "invoke_skill",
    "skill",
}
GENERIC_SHARD_DIRS = {".system_generated", "logs", "sessions", "transcript_full", "transcript"}


@dataclass
class ProfileSummary:
    status: str  # "valid" | "insufficient_data"
    input_files: int
    valid_lines: int
    parse_errors: int
    recognized_events: int
    sessions_scanned: int
    total_skill_reads: int
    failed_attempts: int
    unknown_outcome_attempts: int
    ambiguous_reads: int
    deduped_events: int
    ambiguous_dedup_events: int
    skipped_shadow_logs: int
    time_range: dict[str, str | None]
    load_counts: dict[str, int]
    load_counts_by_path: dict[str, int]
    unobserved_skills: list[str]
    unobserved_skill_paths: list[str]
    unobserved_resident_tokens: int
    duplicate_reads: list[dict[str, Any]]
    co_loaded_pairs: list[dict[str, Any]]
    unmatched_skill_reads: dict[str, int]
    total_unmatched_reads: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_path(raw: str) -> str:
    cleaned = raw.strip().strip('"').strip("'")
    if cleaned.lower().startswith("file:///"):
        cleaned = cleaned[8:]
    elif cleaned.lower().startswith("file://"):
        cleaned = cleaned[7:]
    cleaned = cleaned.replace("\\", "/")
    # Collapse redundant slashes / `./` without touching filesystem for synthetic paths
    cleaned = os.path.normpath(cleaned).replace("\\", "/")
    return cleaned.lower() if os.name == "nt" else cleaned


def _resolve_skill(
    raw_path: str,
    known_by_path: dict[str, SkillInfo],
    known_by_name: dict[str, list[SkillInfo]],
    is_name_only: bool = False,
) -> tuple[str | None, str | None, str]:
    """Return (skill_name, canonical_path, resolution_state).

    `resolution_state` is one of: "matched", "ambiguous", "unmatched", "ignored".
    """
    cleaned = raw_path.strip()
    if not cleaned:
        return None, None, "ignored"

    if is_name_only and "/" not in cleaned and "\\" not in cleaned:
        matches = known_by_name.get(cleaned.lower())
        if not matches:
            return cleaned, None, "unmatched"
        if len(matches) == 1:
            return matches[0].name, matches[0].path, "matched"
        return cleaned, None, "ambiguous"

    # Explicit path must end strictly with `/SKILL.md` (rejects `.bak`, etc.)
    norm = _norm_path(cleaned)
    if not norm.lower().endswith("/skill.md") and norm.lower() != "skill.md":
        return None, None, "ignored"

    if norm in known_by_path:
        s = known_by_path[norm]
        return s.name, s.path, "matched"

    # Explicit external path that does NOT exist in known_by_path must NOT impersonate local skill!
    m = SKILL_PATH_RE.search(cleaned.replace("\\", "/"))
    if m:
        return m.group(1), None, "unmatched"
    return cleaned, None, "unmatched"


def _canonical_session_id(path: Path) -> str:
    """Derive a collision-resistant session ID from parent session directory path."""
    parts = list(path.parent.parts)
    while parts and parts[-1].lower() in GENERIC_SHARD_DIRS:
        parts.pop()
    if parts:
        # Include last 2 parent segments when available to avoid collisions across dirs
        return "/".join(parts[-2:])
    return f"{path.parent.name}/{path.stem}"


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str) and val.strip().lstrip("-").isdigit():
        return int(val.strip())
    return None


def _normalize_span(args: dict[str, Any]) -> tuple[str, int | None, int | None]:
    """Normalize pagination args (`StartLine`/`EndLine`/`ByteOffset` or `offset`/`limit`)."""
    sl = _safe_int(args.get("StartLine"))
    el = _safe_int(args.get("EndLine"))
    bo = _safe_int(args.get("ByteOffset"))
    if sl is not None or el is not None or bo is not None:
        return ("lines", sl, el if el is not None else bo)

    off = _safe_int(args.get("offset"))
    lim = _safe_int(args.get("limit"))
    if off is not None or lim is not None:
        end = (off + lim) if (off is not None and lim is not None) else None
        return ("offset", off, end)

    return ("unknown_or_full", None, None)


def _extract_events_from_obj(
    obj: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """Return (extracted_events, parse_errors_count)."""
    events: list[dict[str, Any]] = []
    errors = 0

    record_status = str(obj.get("status") or "").lower().strip()
    record_ts = obj.get("timestamp") or obj.get("ts") or obj.get("time")

    def _inspect_call(tc: Any, fallback_status: str) -> None:
        nonlocal errors
        if not isinstance(tc, dict):
            errors += 1
            return
        fn_obj = tc.get("function")
        if "function" in tc and fn_obj is None:
            errors += 1
            return
        fn_name = str(
            tc.get("name")
            or (fn_obj.get("name") if isinstance(fn_obj, dict) else "")
            or ""
        ).lower().strip()
        if fn_name not in READ_TOOL_ALLOWLIST:
            return

        raw_args = (
            tc.get("args")
            or tc.get("arguments")
            or tc.get("input")
            or (fn_obj.get("arguments") if isinstance(fn_obj, dict) else None)
            or {}
        )
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                errors += 1
                return
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            errors += 1
            return

        if not isinstance(args, dict):
            errors += 1
            return

        is_skill_tool = fn_name in ("load_skill", "invoke_skill", "skill")
        pval = args.get("Path") or args.get("path") or args.get("file_path") or args.get("skill") or ""
        if not isinstance(pval, str):
            errors += 1
            return

        status = str(tc.get("status") or fallback_status or "").lower().strip()
        call_id = tc.get("id") or tc.get("call_id") or obj.get("call_id") or obj.get("id")
        events.append(
            {
                "raw_target": pval,
                "is_name_only": is_skill_tool and ("/" not in pval and "\\" not in pval),
                "span": _normalize_span(args),
                "status": status,
                "call_id": str(call_id) if call_id is not None else None,
                "timestamp": str(record_ts) if isinstance(record_ts, str) else None,
            }
        )

    # Check tool call containers (even if `skills_loaded` is also present!)
    for key in ("tool_calls", "calls", "function_calls"):
        tc_list = obj.get(key)
        if isinstance(tc_list, list):
            for tc in tc_list:
                _inspect_call(tc, record_status)

    # Nested `payload` wrapper (I09)
    payload = obj.get("payload")
    if isinstance(payload, dict) and isinstance(payload.get("name"), str):
        _inspect_call(payload, record_status)

    # Flat tool-call record
    if isinstance(obj.get("name"), str):
        _inspect_call(obj, record_status)

    return events, errors


def _parse_jsonl_file(
    path: Path,
    known_by_path: dict[str, SkillInfo],
    known_by_name: dict[str, list[SkillInfo]],
) -> dict[str, Any]:
    default_sid = _canonical_session_id(path)
    valid_lines = 0
    parse_errors = 0
    recognized_events = 0
    sessions_seen: set[str] = set()
    events_out: list[dict[str, Any]] = []
    timestamps: list[str] = []

    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                parse_errors += 1
                continue
            if not isinstance(obj, dict):
                parse_errors += 1
                continue

            valid_lines += 1
            sid = str(obj.get("session_id") or obj.get("conversation_id") or default_sid)
            ts = obj.get("timestamp") or obj.get("ts") or obj.get("time")
            if isinstance(ts, str):
                timestamps.append(ts)

            # Generic JSONL explicit session marker (even if `skills_loaded: []` is empty!)
            if isinstance(obj.get("skills_loaded"), list):
                sessions_seen.add(sid)
                for sname in obj["skills_loaded"]:
                    if isinstance(sname, str) and sname.strip():
                        rname, rpath, rstate = _resolve_skill(
                            sname.strip(), known_by_path, known_by_name, is_name_only=True
                        )
                        if rname:
                            recognized_events += 1
                            events_out.append(
                                {
                                    "session_id": sid,
                                    "skill_name": rname,
                                    "canonical_path": rpath,
                                    "state": rstate,
                                    "span": ("unknown_or_full", None, None),
                                    "status": "ok",
                                    "call_id": None,
                                    "timestamp": str(ts) if isinstance(ts, str) else None,
                                    "source_file": str(path),
                                }
                            )

            # Also inspect tool calls on the same line (I09)
            raw_lower = stripped.lower()
            if (
                "skill.md" in raw_lower
                or "load_skill" in raw_lower
                or "invoke_skill" in raw_lower
                or '"skill"' in raw_lower
                or "function" in raw_lower
                or "startline" in raw_lower
            ):
                extracted, call_errs = _extract_events_from_obj(obj)
                parse_errors += call_errs
                for ev in extracted:
                    rname, rpath, rstate = _resolve_skill(
                        ev["raw_target"],
                        known_by_path,
                        known_by_name,
                        is_name_only=ev["is_name_only"],
                    )
                    if rstate == "ignored" or not rname:
                        continue
                    sessions_seen.add(sid)
                    recognized_events += 1
                    events_out.append(
                        {
                            "session_id": sid,
                            "skill_name": rname,
                            "canonical_path": rpath,
                            "state": rstate,
                            "span": ev["span"],
                            "status": ev["status"],
                            "call_id": ev["call_id"],
                            "timestamp": ev["timestamp"],
                            "source_file": str(path),
                        }
                    )

    return {
        "valid_lines": valid_lines,
        "parse_errors": parse_errors,
        "recognized_events": recognized_events,
        "sessions_seen": sessions_seen,
        "events": events_out,
        "timestamps": timestamps,
    }


def _collect_jsonl_files(log_paths: list[Path]) -> tuple[list[Path], list[str]]:
    """Collect .jsonl files while flagging missing explicit paths."""
    all_files: list[Path] = []
    missing: list[str] = []
    for p in log_paths:
        if not p.exists():
            missing.append(str(p))
            continue
        if p.is_file() and p.suffix.lower() == ".jsonl":
            all_files.append(p.resolve())
        elif p.is_dir():
            all_files.extend(sorted(fp.resolve() for fp in p.rglob("*.jsonl")))
        else:
            missing.append(str(p))
    return sorted(set(all_files)), missing


def profile_logs(log_paths: list[Path], skills: list[SkillInfo]) -> ProfileSummary:
    known_by_path = {_norm_path(s.path): s for s in skills}
    known_by_name: dict[str, list[SkillInfo]] = {}
    for s in skills:
        known_by_name.setdefault(s.name.lower(), []).append(s)

    files, _ = _collect_jsonl_files(log_paths)

    valid_lines = 0
    parse_errors = 0
    recognized_events = 0
    sessions_seen: set[str] = set()
    all_events: list[dict[str, Any]] = []
    all_timestamps: list[str] = []

    for fp in files:
        parsed = _parse_jsonl_file(fp, known_by_path, known_by_name)
        valid_lines += parsed["valid_lines"]
        parse_errors += parsed["parse_errors"]
        recognized_events += parsed["recognized_events"]
        sessions_seen.update(parsed["sessions_seen"])
        all_events.extend(parsed["events"])
        all_timestamps.extend(parsed["timestamps"])

    # Event-level deduplication (I10): keep unique `(session_id, call_id)` across shadow files
    deduped_events = 0
    ambiguous_dedup = 0
    seen_call_ids: set[tuple[str, str]] = set()
    clean_events: list[dict[str, Any]] = []
    # Also track shadow log files where transcript_full adds zero unique events
    shadow_files_seen: dict[str, int] = {}

    for ev in all_events:
        cid = ev["call_id"]
        if cid is not None:
            key = (ev["session_id"], cid)
            if key in seen_call_ids:
                deduped_events += 1
                shadow_files_seen[ev["source_file"]] = shadow_files_seen.get(ev["source_file"], 0) + 1
                continue
            seen_call_ids.add(key)
        elif Path(ev["source_file"]).name.lower() == "transcript_full.jsonl":
            sib = Path(ev["source_file"]).parent / "transcript.jsonl"
            if sib.exists():
                ambiguous_dedup += 1
                shadow_files_seen[ev["source_file"]] = shadow_files_seen.get(ev["source_file"], 0) + 1
                continue
        clean_events.append(ev)

    # Count skipped shadow copies whose events were fully superseded
    by_dir_files: dict[Path, set[str]] = {}
    for fp in files:
        by_dir_files.setdefault(fp.parent, set()).add(fp.name.lower())
    skipped_shadow_logs = sum(
        1
        for fp in files
        if fp.name.lower() == "transcript_full.jsonl"
        and "transcript.jsonl" in by_dir_files.get(fp.parent, set())
        and not any(ev["source_file"] == str(fp) for ev in clean_events)
    )

    load_counts: Counter[str] = Counter()
    load_counts_by_path: Counter[str] = Counter()
    unmatched_reads: Counter[str] = Counter()
    failed_attempts = 0
    unknown_outcome_attempts = 0
    ambiguous_reads = 0
    duplicate_reads: list[dict[str, Any]] = []
    co_load_counter: Counter[tuple[str, str]] = Counter()
    total_skill_reads = 0

    events_by_session: dict[str, list[dict[str, Any]]] = {}
    for ev in clean_events:
        events_by_session.setdefault(ev["session_id"], []).append(ev)

    for sid, sevents in events_by_session.items():
        # Key duplicate reads by (canonical_path or target name, normalized span)
        span_counts: Counter[tuple[str, tuple[str, int | None, int | None]]] = Counter()
        session_skills: set[str] = set()

        for ev in sevents:
            status = ev["status"]
            if status in ("failed", "error", "denied"):
                failed_attempts += 1
                continue
            if status not in ("", "ok", "success", "completed"):
                unknown_outcome_attempts += 1

            total_skill_reads += 1
            if ev["state"] == "matched":
                load_counts[ev["skill_name"]] += 1
                if ev["canonical_path"]:
                    load_counts_by_path[ev["canonical_path"]] += 1
                session_skills.add(ev["skill_name"])
            elif ev["state"] == "ambiguous":
                ambiguous_reads += 1
            else:
                unmatched_reads[ev["skill_name"]] += 1

            target_key = ev["canonical_path"] or ev["skill_name"]
            span_counts[(target_key, ev["span"])] += 1

        for (target_key, span), cnt in span_counts.items():
            if cnt > 1:
                duplicate_reads.append(
                    {
                        "session_id": sid,
                        "skill": Path(target_key).parent.name if "/" in target_key or "\\" in target_key else target_key,
                        "target": target_key,
                        "reads": cnt,
                        "range_kind": span[0],
                        "range": [span[1], span[2]],
                    }
                )

        uniq = sorted(session_skills)
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                co_load_counter[(uniq[i], uniq[j])] += 1

    # F03: When zero valid sessions exist, return `insufficient_data` and NEVER flag skills unobserved
    obs_status = "valid" if len(sessions_seen) > 0 else "insufficient_data"
    if obs_status == "valid":
        unobserved_paths = [s.path for s in skills if load_counts_by_path.get(s.path, 0) == 0]
        # Only report a skill *name* as unobserved if NO copy of that name was observed
        observed_names_lower = {k.lower() for k, v in load_counts.items() if v > 0}
        unobserved_names = sorted({s.name for s in skills if s.name.lower() not in observed_names_lower})
        unobserved_resident = sum(
            s.resident_tokens for s in skills if load_counts_by_path.get(s.path, 0) == 0
        )
    else:
        unobserved_paths = []
        unobserved_names = []
        unobserved_resident = 0

    co_loaded_pairs = [
        {"skill_a": a, "skill_b": b, "co_occurrence_sessions": cnt}
        for (a, b), cnt in co_load_counter.most_common(15)
    ]

    time_range = {
        "earliest": min(all_timestamps) if all_timestamps else None,
        "latest": max(all_timestamps) if all_timestamps else None,
    }

    return ProfileSummary(
        status=obs_status,
        input_files=len(files),
        valid_lines=valid_lines,
        parse_errors=parse_errors,
        recognized_events=recognized_events,
        sessions_scanned=len(sessions_seen),
        total_skill_reads=total_skill_reads,
        failed_attempts=failed_attempts,
        unknown_outcome_attempts=unknown_outcome_attempts,
        ambiguous_reads=ambiguous_reads,
        deduped_events=deduped_events,
        ambiguous_dedup_events=ambiguous_dedup,
        skipped_shadow_logs=skipped_shadow_logs,
        time_range=time_range,
        load_counts=dict(load_counts.most_common()),
        load_counts_by_path=dict(load_counts_by_path.most_common()),
        unobserved_skills=unobserved_names,
        unobserved_skill_paths=unobserved_paths,
        unobserved_resident_tokens=unobserved_resident,
        duplicate_reads=duplicate_reads,
        co_loaded_pairs=co_loaded_pairs,
        unmatched_skill_reads=dict(unmatched_reads.most_common(20)),
        total_unmatched_reads=sum(unmatched_reads.values()),
    )
