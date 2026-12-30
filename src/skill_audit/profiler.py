"""Dynamic runtime profiler for Agent conversation transcripts.

Guarantees (P0-03, P0-04, P1-03):
  - Correlates tool-call requests and status-only/result-only receipts by
    `(session_id, call_id)` regardless of arrival order.
  - Only confirmed terminal `ok`/`success`/`completed` outcomes (or explicit
    `skills_loaded` records) enter successful load & co-occurrence counts.
  - Pure requests missing a terminal result are reported as `unconfirmed_events`
    (never silently counted as confirmed success).
  - Contradictory terminal outcomes (`ok` and `failed` for the same call) are
    recorded in `status_conflicts` and excluded from confirmed successes.
  - Orphan status receipts (no matching skill read request) are counted in
    `orphan_results` and never fabricate loads.
  - Default session IDs use the full relative path from each source root (never
    truncating to the last 2 segments); same-directory shards merge regardless of
    whether passed as a directory or explicit file arguments.
  - Distinguishes message ID from per-call ID so multi-call messages preserve
    all child calls without dropping or double-counting replays.
  - 1-to-1 signature cancellation between sibling `transcript.jsonl` and
    `transcript_full.jsonl` when `call_id` is absent.
  - Safe integer parsing (rejects >20-digit strings before `int()`), explicit
    `content_version` precedence, and POSIX vs Windows `file://` URI handling.
  - Strict separation between `log_valid`, `valid_empty_sessions`, and
    `local_coverage_sufficient` (zero confirmed local reads suppresses idle claims).
"""

from __future__ import annotations

import json
import os
import posixpath
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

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
GENERIC_SHARD_DIRS = {".system_generated", "logs", "transcript_full", "transcript"}
_SHARD_STEM_RE = re.compile(r"^(.*?)(?:[._-](?:part|shard)\d+)$", re.IGNORECASE)
_INT_RE = re.compile(r"^-?\d+$")
_MAX_INT_DIGITS = 20
_TERMINAL_OK = {"ok", "success", "completed"}
_TERMINAL_FAIL = {"failed", "error", "denied"}
_WIN_DRIVE_URI_RE = re.compile(r"^/[A-Za-z]:/")
_WIN_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[/\\]")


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
    matched_local_reads: int = 0
    local_coverage_sufficient: bool = False
    coverage_warning: str = ""
    valid_empty_sessions: int = 0
    log_valid: bool = False
    orphan_results: int = 0
    status_conflicts: list[dict[str, Any]] = field(default_factory=list)
    field_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    unconfirmed_events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_path(raw: str) -> str:
    cleaned = raw.strip().strip('"').strip("'")
    is_posix_uri = False
    if cleaned.lower().startswith("file://"):
        try:
            parsed = urlparse(cleaned)
            uri_path = unquote(parsed.path or "")
        except ValueError:
            return ""
        if parsed.netloc and parsed.netloc.lower() not in ("localhost", "127.0.0.1"):
            # Never treat non-local file:// hosts as local skill paths (P0-4)
            return f"remote://{parsed.netloc.lower()}{posixpath.normpath(uri_path) if uri_path else ''}"
        if _WIN_DRIVE_URI_RE.match(uri_path):
            cleaned = uri_path[1:]
        else:
            cleaned = uri_path
            is_posix_uri = uri_path.startswith("/")

    cleaned = cleaned.replace("\\", "/")
    if is_posix_uri or (cleaned.startswith("/") and not _WIN_DRIVE_PATH_RE.match(cleaned)):
        norm = posixpath.normpath(cleaned)
        if not norm.startswith("/"):
            norm = "/" + norm
        return norm
    if _WIN_DRIVE_PATH_RE.match(cleaned):
        return os.path.normpath(cleaned).replace("\\", "/").lower()
    norm = os.path.normpath(cleaned).replace("\\", "/")
    return norm.lower() if os.name == "nt" else norm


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
    if not norm:
        return None, None, "ignored"
    if norm.startswith("remote://"):
        m = SKILL_PATH_RE.search(norm)
        return (m.group(1), None, "unmatched") if m else (norm, None, "unmatched")
    if not norm.lower().endswith("/skill.md") and norm.lower() != "skill.md":
        return None, None, "ignored"

    if norm in known_by_path:
        s = known_by_path[norm]
        return s.name, s.path, "matched"

    # External explicit path must NOT impersonate local skill sharing the folder name!
    m = SKILL_PATH_RE.search(cleaned.replace("\\", "/"))
    if m:
        return m.group(1), None, "unmatched"
    return cleaned, None, "unmatched"


def _canon_dir_key(p: Path) -> str:
    return os.path.normcase(str(p.resolve()))


def _canonical_session_id(rel_path: Path) -> str:
    """Derive a collision-resistant session ID using the FULL relative path (P0-2/P0-04).

    Distinguishes `dir:` transcript folders (`foo/transcript.jsonl`) from `file:`
    logs (`foo.jsonl`) so they never collide. Strips `[._-](part|shard)N` suffixes
    on file stems so true shards merge.
    """
    stem = rel_path.stem.lower()
    parts = list(rel_path.parent.parts)
    if stem in ("transcript", "transcript_full"):
        while parts and parts[-1].lower() in GENERIC_SHARD_DIRS:
            parts.pop()
        return "dir:" + ("/".join(parts) if parts else ".")
    m = _SHARD_STEM_RE.match(stem)
    eff_stem = m.group(1) if (m and m.group(1)) else stem
    if parts:
        return "file:" + "/".join(parts + [eff_stem])
    return f"file:{eff_stem}"


def _safe_int(val: Any) -> tuple[int | None, bool]:
    """Parse bounded integer safely. Returns (int_or_none, is_invalid)."""
    if val is None:
        return None, False
    if isinstance(val, bool):
        return None, True
    if isinstance(val, int):
        return val, False
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None, True
        if len(s) > _MAX_INT_DIGITS:
            return None, True
        if _INT_RE.fullmatch(s):
            try:
                return int(s), False
            except ValueError:
                return None, True
        return None, True
    return None, True


def _normalize_span(
    args: dict[str, Any],
    *,
    source_file: str,
    line_no: int,
) -> tuple[tuple[Any, ...], list[dict[str, Any]]]:
    """Normalize pagination args while separating line/byte/offset units and flagging bad fields."""
    diags: list[dict[str, Any]] = []
    parsed: dict[str, int | None] = {}
    any_invalid = False
    for key in ("StartLine", "EndLine", "ByteOffset", "offset", "limit"):
        raw = args.get(key)
        val, bad = _safe_int(raw)
        if bad:
            any_invalid = True
            diags.append({"file": source_file, "line": line_no, "field": key, "reason": "invalid_integer"})
        parsed[key] = val

    if any_invalid:
        return ("invalid_range", None, None), diags

    sl, el, bo = parsed["StartLine"], parsed["EndLine"], parsed["ByteOffset"]
    has_lines = sl is not None or el is not None
    has_bytes = bo is not None
    if has_lines and has_bytes:
        return ("bytes_lines", sl, el, bo), diags
    if has_bytes:
        return ("bytes", bo, None), diags
    if has_lines:
        return ("lines", sl, el), diags

    off, lim = parsed["offset"], parsed["limit"]
    if off is not None or lim is not None:
        end = (off + lim) if (off is not None and lim is not None) else None
        return ("offset", off, end), diags

    return ("unknown_or_full", None, None), diags


def _extract_content_version(args: dict[str, Any], tc: dict[str, Any], obj: dict[str, Any]) -> str:
    """Extract content version with explicit precedence (P1-03):
    content_version > content_hash > file_hash > version > etag.
    """
    for key in ("content_version", "content_hash", "file_hash", "version", "etag"):
        for container in (args, tc, obj):
            val = container.get(key)
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    return ""


def _extract_events_from_obj(
    obj: dict[str, Any],
    *,
    source_file: str,
    line_no: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, list[dict[str, Any]]]:
    """Return (read_events, status_receipts, parse_errors_count, field_diagnostics)."""
    events: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    errors = 0
    field_diags: list[dict[str, Any]] = []

    record_status = str(obj.get("status") or "").lower().strip()
    record_ts = obj.get("timestamp") or obj.get("ts") or obj.get("time")
    msg_id = obj.get("id") or obj.get("message_id")
    saw_tool_container = False

    def _inspect_call(tc: Any, fallback_status: str, container_idx: int | None) -> None:
        nonlocal errors
        if not isinstance(tc, dict):
            errors += 1
            field_diags.append({"file": source_file, "line": line_no, "field": "tool_call", "reason": "not_object"})
            return
        fn_obj = tc.get("function")
        if "function" in tc and fn_obj is None:
            errors += 1
            field_diags.append({"file": source_file, "line": line_no, "field": "function", "reason": "null_function"})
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
            except (json.JSONDecodeError, ValueError):
                errors += 1
                field_diags.append({"file": source_file, "line": line_no, "field": "arguments", "reason": "invalid_json"})
                return
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            errors += 1
            field_diags.append({"file": source_file, "line": line_no, "field": "arguments", "reason": "invalid_type"})
            return

        if not isinstance(args, dict):
            errors += 1
            field_diags.append({"file": source_file, "line": line_no, "field": "arguments", "reason": "not_object"})
            return

        is_skill_tool = fn_name in ("load_skill", "invoke_skill", "skill")
        pval = args.get("Path") or args.get("path") or args.get("file_path") or args.get("skill") or ""
        if not isinstance(pval, str):
            errors += 1
            field_diags.append({"file": source_file, "line": line_no, "field": "path", "reason": "not_string"})
            return

        # Inner failure/status strictly overrides outer container `fallback_status` (P0-2)
        inner_status = str(tc.get("status") or "").lower().strip()
        if not inner_status and tc.get("error"):
            inner_status = "failed"
        res_obj = tc.get("result")
        if not inner_status and isinstance(res_obj, dict):
            inner_status = str(res_obj.get("status") or "").lower().strip()
            if not inner_status and res_obj.get("error"):
                inner_status = "failed"
        if inner_status in _TERMINAL_FAIL:
            status = inner_status
        elif fallback_status in _TERMINAL_FAIL:
            status = fallback_status
        else:
            status = inner_status or fallback_status or ""

        explicit_cid = tc.get("call_id") or tc.get("tool_call_id") or tc.get("id")
        if explicit_cid is not None:
            call_id = str(explicit_cid)
        elif container_idx is not None:
            if obj.get("call_id") is not None:
                call_id = f"{obj['call_id']}#tc{container_idx}"
            elif msg_id is not None:
                call_id = f"{msg_id}#tc{container_idx}"
            else:
                call_id = None
        else:
            raw_obj_cid = obj.get("call_id") or obj.get("tool_call_id") or obj.get("id")
            call_id = str(raw_obj_cid) if raw_obj_cid is not None else None

        # If target path is blank but call_id + status exist, record as a status receipt
        # so failed receipts with `name` (no repeated path) are never dropped (P0-2).
        if not pval.strip():
            if call_id is not None and status:
                receipts.append(
                    {
                        "call_id": call_id,
                        "status": status,
                        "timestamp": str(record_ts) if isinstance(record_ts, str) else None,
                        "line_no": line_no,
                    }
                )
            return

        span, sdiags = _normalize_span(args, source_file=source_file, line_no=line_no)
        if sdiags:
            errors += len(sdiags)
            field_diags.extend(sdiags)

        events.append(
            {
                "raw_target": pval,
                "is_name_only": is_skill_tool and ("/" not in pval and "\\" not in pval),
                "span": span,
                "content_version": _extract_content_version(args, tc, obj),
                "status": status,
                "call_id": call_id,
                "has_reliable_id": call_id is not None,
                "timestamp": str(record_ts) if isinstance(record_ts, str) else None,
                "line_no": line_no,
            }
        )

    # Check tool call containers (even if `skills_loaded` is also present)
    for key in ("tool_calls", "calls", "function_calls"):
        tc_list = obj.get(key)
        if isinstance(tc_list, list):
            saw_tool_container = True
            for idx, tc in enumerate(tc_list):
                _inspect_call(tc, record_status, idx)

    # Nested `payload` wrapper
    payload = obj.get("payload")
    if isinstance(payload, dict) and isinstance(payload.get("name"), str):
        saw_tool_container = True
        _inspect_call(payload, record_status, None)

    # Flat tool-call record
    if isinstance(obj.get("name"), str):
        saw_tool_container = True
        _inspect_call(obj, record_status, None)

    # Status-only / result-only receipt line (P0-2/P0-03): also fires if `name` is present without path
    if not events and not receipts:
        r_cid = obj.get("call_id") or obj.get("tool_call_id")
        if r_cid is None and isinstance(payload, dict):
            r_cid = payload.get("call_id") or payload.get("tool_call_id")
        r_status = record_status
        if not r_status and isinstance(payload, dict):
            r_status = str(payload.get("status") or "").lower().strip()
        if not r_status and obj.get("error"):
            r_status = "failed"
        if r_cid is not None and r_status:
            receipts.append(
                {
                    "call_id": str(r_cid),
                    "status": r_status,
                    "timestamp": str(record_ts) if isinstance(record_ts, str) else None,
                    "line_no": line_no,
                }
            )

    return events, receipts, errors, field_diags


def _parse_jsonl_file(
    path: Path,
    known_by_path: dict[str, SkillInfo],
    known_by_name: dict[str, list[SkillInfo]],
    *,
    source_ns: str = "",
    rel_path: Path | None = None,
) -> dict[str, Any]:
    default_sid = _canonical_session_id(rel_path if rel_path is not None else Path(path.name))
    valid_lines = 0
    parse_errors = 0
    recognized_events = 0
    sessions_seen: set[str] = set()
    empty_sessions: set[str] = set()
    events_out: list[dict[str, Any]] = []
    receipts_out: list[dict[str, Any]] = []
    field_diags_out: list[dict[str, Any]] = []
    timestamps: list[str] = []

    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                parse_errors += 1
                field_diags_out.append({"file": str(path), "line": line_no, "field": "json", "reason": "invalid_json"})
                continue
            if not isinstance(obj, dict):
                parse_errors += 1
                field_diags_out.append({"file": str(path), "line": line_no, "field": "json", "reason": "not_object"})
                continue

            valid_lines += 1
            raw_sid = obj.get("session_id") or obj.get("conversation_id")
            if raw_sid is not None:
                base_sid = f"explicit:{raw_sid}"
            else:
                base_sid = f"path:{default_sid}"
            sid = f"{source_ns}:{base_sid}" if source_ns else base_sid
            ts = obj.get("timestamp") or obj.get("ts") or obj.get("time")
            if isinstance(ts, str):
                timestamps.append(ts)

            # Explicit session marker (even if `skills_loaded: []` is empty)
            if isinstance(obj.get("skills_loaded"), list):
                sessions_seen.add(sid)
                if len(obj["skills_loaded"]) == 0:
                    empty_sessions.add(sid)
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
                                    "content_version": "",
                                    "status": "ok",
                                    "call_id": None,
                                    "has_reliable_id": False,
                                    "timestamp": str(ts) if isinstance(ts, str) else None,
                                    "source_file": str(path),
                                    "line_no": line_no,
                                    "source_kind": "skills_loaded",
                                }
                            )

            # Inspect tool calls AND status-only result receipts
            raw_lower = stripped.lower()
            if (
                "skill.md" in raw_lower
                or "load_skill" in raw_lower
                or "invoke_skill" in raw_lower
                or '"skill"' in raw_lower
                or "tool_calls" in raw_lower
                or "read_file" in raw_lower
                or "view_file" in raw_lower
                or "function" in raw_lower
                or "startline" in raw_lower
                or "call_id" in raw_lower
                or "tool_call_id" in raw_lower
            ):
                extracted, receipts, call_errs, fdiags = _extract_events_from_obj(
                    obj, source_file=str(path), line_no=line_no
                )
                parse_errors += call_errs
                field_diags_out.extend(fdiags)
                for rc in receipts:
                    receipts_out.append(
                        {
                            "session_id": sid,
                            "call_id": rc["call_id"],
                            "status": rc["status"],
                            "timestamp": rc["timestamp"],
                            "source_file": str(path),
                            "line_no": rc["line_no"],
                        }
                    )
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
                            "content_version": ev.get("content_version", ""),
                            "status": ev["status"],
                            "call_id": ev["call_id"],
                            "has_reliable_id": ev["has_reliable_id"],
                            "timestamp": ev["timestamp"],
                            "source_file": str(path),
                            "line_no": ev["line_no"],
                            "source_kind": "tool_call",
                        }
                    )

    return {
        "valid_lines": valid_lines,
        "parse_errors": parse_errors,
        "recognized_events": recognized_events,
        "sessions_seen": sessions_seen,
        "empty_sessions": empty_sessions,
        "events": events_out,
        "receipts": receipts_out,
        "field_diagnostics": field_diags_out,
        "timestamps": timestamps,
    }


def _collect_jsonl_files_with_sources(
    log_paths: list[Path],
) -> tuple[list[tuple[Path, str, Path]], list[str]]:
    """Collect (resolved_jsonl_path, source_root_key, rel_path_from_root) triples.

    Using the file's parent directory as `source_root_key` when passed as a file
    argument ensures shards in the same directory share one namespace whether
    passed as a directory or individual file arguments.
    """
    seen_files: dict[Path, tuple[str, Path]] = {}
    missing: list[str] = []
    for p in log_paths:
        if not p.exists():
            missing.append(str(p))
            continue
        if p.is_file() and p.suffix.lower() == ".jsonl":
            rp = p.resolve()
            root_key = _canon_dir_key(rp.parent)
            seen_files.setdefault(rp, (root_key, Path(rp.name)))
        elif p.is_dir():
            root_dir = p.resolve()
            root_key = _canon_dir_key(root_dir)
            for fp in sorted(f.resolve() for f in root_dir.rglob("*.jsonl")):
                rel = fp.relative_to(root_dir)
                seen_files.setdefault(fp, (root_key, rel))
        else:
            missing.append(str(p))

    distinct_roots = sorted({rk for rk, _ in seen_files.values()})
    use_ns = len(distinct_roots) > 1
    root_ns = {rk: f"src{i}" for i, rk in enumerate(distinct_roots)}

    items = [
        (fp, root_ns[rk] if use_ns else "", rel)
        for fp, (rk, rel) in sorted(seen_files.items(), key=lambda kv: str(kv[0]))
    ]
    return items, missing


def _collect_jsonl_files(log_paths: list[Path]) -> tuple[list[Path], list[str]]:
    """Collect .jsonl files while flagging missing explicit paths."""
    items, missing = _collect_jsonl_files_with_sources(log_paths)
    return [p for p, _, _ in items], missing


def _status_category(status: str) -> str:
    if status in _TERMINAL_FAIL:
        return "fail"
    if status in _TERMINAL_OK:
        return "ok"
    return "unconfirmed"


def _event_sig(ev: dict[str, Any]) -> tuple[Any, ...]:
    return (
        ev["session_id"],
        ev["canonical_path"] or ev["skill_name"],
        ev["span"],
        ev["content_version"],
        ev["status"],
        ev["timestamp"],
    )


def profile_logs(log_paths: list[Path], skills: list[SkillInfo]) -> ProfileSummary:
    known_by_path = {_norm_path(s.path): s for s in skills}
    known_by_name: dict[str, list[SkillInfo]] = {}
    for s in skills:
        known_by_name.setdefault(s.name.lower(), []).append(s)

    file_items, _ = _collect_jsonl_files_with_sources(log_paths)
    files = [fp for fp, _, _ in file_items]

    valid_lines = 0
    parse_errors = 0
    recognized_events = 0
    sessions_seen: set[str] = set()
    explicit_empty_sessions: set[str] = set()
    all_events: list[dict[str, Any]] = []
    all_receipts: list[dict[str, Any]] = []
    field_diagnostics: list[dict[str, Any]] = []
    all_timestamps: list[str] = []

    for fp, ns, rel in file_items:
        parsed = _parse_jsonl_file(fp, known_by_path, known_by_name, source_ns=ns, rel_path=rel)
        valid_lines += parsed["valid_lines"]
        parse_errors += parsed["parse_errors"]
        recognized_events += parsed["recognized_events"]
        sessions_seen.update(parsed["sessions_seen"])
        explicit_empty_sessions.update(parsed["empty_sessions"])
        all_events.extend(parsed["events"])
        all_receipts.extend(parsed["receipts"])
        field_diagnostics.extend(parsed["field_diagnostics"])
        all_timestamps.extend(parsed["timestamps"])

    # 1) Correlate requests & status receipts by `(session_id, call_id)` regardless of order (P0-03)
    deduped_events = 0
    ambiguous_dedup = 0
    by_call_id: dict[tuple[str, str], dict[str, Any]] = {}
    call_terminal_cats: dict[tuple[str, str], set[str]] = {}
    call_target_conflicts: set[tuple[str, str]] = set()
    call_order: list[tuple[str, str]] = []
    unkeyed_events: list[dict[str, Any]] = []

    def _record_status(key: tuple[str, str], status: str) -> None:
        cat = _status_category(status)
        if cat in ("ok", "fail"):
            call_terminal_cats.setdefault(key, set()).add(cat)

    for ev in all_events:
        cid = ev["call_id"]
        if cid is not None:
            key = (ev["session_id"], cid)
            _record_status(key, ev["status"])
            if key in by_call_id:
                deduped_events += 1
                existing = by_call_id[key]
                old_target = existing["canonical_path"] or existing["skill_name"]
                new_target = ev["canonical_path"] or ev["skill_name"]
                if old_target != new_target:
                    call_target_conflicts.add(key)
                # Upgrade blank/pending status if new event carries a terminal status
                if _status_category(existing["status"]) == "unconfirmed" and _status_category(ev["status"]) in ("ok", "fail"):
                    existing["status"] = ev["status"]
            else:
                by_call_id[key] = dict(ev)
                call_order.append(key)
        else:
            unkeyed_events.append(ev)

    orphan_results = 0
    for rc in all_receipts:
        key = (rc["session_id"], rc["call_id"])
        if key not in by_call_id:
            orphan_results += 1
            continue
        deduped_events += 1
        _record_status(key, rc["status"])
        existing = by_call_id[key]
        if _status_category(existing["status"]) == "unconfirmed" and _status_category(rc["status"]) in ("ok", "fail"):
            existing["status"] = rc["status"]

    status_conflicts: list[dict[str, Any]] = []
    clean_events: list[dict[str, Any]] = []
    for key in call_order:
        ev = by_call_id[key]
        cats = call_terminal_cats.get(key, set())
        if key in call_target_conflicts:
            status_conflicts.append(
                {
                    "session_id": ev["session_id"],
                    "call_id": ev["call_id"],
                    "skill": ev["skill_name"],
                    "reason": "call_id_target_mismatch",
                }
            )
            ev["status"] = "conflict"
        elif "ok" in cats and "fail" in cats:
            status_conflicts.append(
                {
                    "session_id": ev["session_id"],
                    "call_id": ev["call_id"],
                    "skill": ev["skill_name"],
                    "reason": "conflicting_terminal_statuses",
                }
            )
            ev["status"] = "conflict"
        elif "fail" in cats:
            ev["status"] = "failed"
        elif "ok" in cats:
            ev["status"] = "ok"
        clean_events.append(ev)

    # 2) 1-to-1 shadow dedup for unkeyed events in `transcript_full.jsonl` (P1-03)
    main_sig_counts: dict[tuple[Path, str], Counter[tuple[Any, ...]]] = {}
    for ev in unkeyed_events:
        sf = Path(ev["source_file"])
        if sf.name.lower() == "transcript.jsonl":
            main_sig_counts.setdefault((sf.parent, ev["session_id"]), Counter())[_event_sig(ev)] += 1

    for ev in unkeyed_events:
        sf = Path(ev["source_file"])
        if sf.name.lower() == "transcript_full.jsonl" and (sf.parent / "transcript.jsonl").exists():
            bucket = main_sig_counts.get((sf.parent, ev["session_id"]))
            sig = _event_sig(ev)
            if bucket and bucket.get(sig, 0) > 0:
                bucket[sig] -= 1
                ambiguous_dedup += 1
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
    unconfirmed_events: list[dict[str, Any]] = []
    ambiguous_reads = 0
    duplicate_reads: list[dict[str, Any]] = []
    co_load_counter: Counter[tuple[str, str]] = Counter()
    total_skill_reads = 0
    matched_local_reads = 0
    sessions_with_confirmed_events: set[str] = set()

    events_by_session: dict[str, list[dict[str, Any]]] = {}
    for ev in clean_events:
        events_by_session.setdefault(ev["session_id"], []).append(ev)

    for sid, sevents in events_by_session.items():
        span_counts: Counter[tuple[str, tuple[Any, ...], str]] = Counter()
        session_skills: set[str] = set()

        for ev in sevents:
            status = ev["status"]
            if status == "conflict":
                unknown_outcome_attempts += 1
                unconfirmed_events.append(
                    {
                        "session_id": sid,
                        "skill": ev["skill_name"],
                        "status": "conflict",
                        "reason": "conflicting_terminal_statuses",
                        "call_id": ev["call_id"],
                        "source_file": ev["source_file"],
                    }
                )
                continue
            if status in _TERMINAL_FAIL:
                failed_attempts += 1
                continue
            if status not in _TERMINAL_OK:
                unknown_outcome_attempts += 1
                unconfirmed_events.append(
                    {
                        "session_id": sid,
                        "skill": ev["skill_name"],
                        "status": status or "missing_result",
                        "reason": "missing_result" if not status else "non_terminal_status",
                        "call_id": ev["call_id"],
                        "source_file": ev["source_file"],
                    }
                )
                continue

            total_skill_reads += 1
            sessions_with_confirmed_events.add(sid)
            if ev["state"] == "matched":
                matched_local_reads += 1
                load_counts[ev["skill_name"]] += 1
                if ev["canonical_path"]:
                    load_counts_by_path[ev["canonical_path"]] += 1
                session_skills.add(ev["skill_name"])
            elif ev["state"] == "ambiguous":
                ambiguous_reads += 1
            else:
                unmatched_reads[ev["skill_name"]] += 1

            # Never treat invalid ranges as duplicate reads (P1-03)
            if ev["span"][0] != "invalid_range":
                target_key = ev["canonical_path"] or ev["skill_name"]
                span_counts[(target_key, ev["span"], ev.get("content_version", ""))] += 1

        for (target_key, span, _cver), cnt in span_counts.items():
            if cnt > 1:
                duplicate_reads.append(
                    {
                        "session_id": sid,
                        "skill": Path(target_key).parent.name if "/" in target_key or "\\" in target_key else target_key,
                        "target": target_key,
                        "reads": cnt,
                        "range_kind": span[0],
                        "range": list(span[1:]),
                    }
                )

        uniq = sorted(session_skills)
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                co_load_counter[(uniq[i], uniq[j])] += 1

    valid_empty_sessions = len(explicit_empty_sessions - sessions_with_confirmed_events)
    log_valid = len(sessions_seen) > 0

    # P1-03: Separate `log_valid` / `valid_empty_sessions` from `local_coverage_sufficient`.
    # Zero confirmed local observations MUST suppress unobserved/idle claims.
    local_coverage_sufficient = matched_local_reads > 0
    if local_coverage_sufficient:
        obs_status = "valid"
        coverage_warning = ""
        unobserved_paths = [s.path for s in skills if load_counts_by_path.get(s.path, 0) == 0]
        observed_names_lower = {k.lower() for k, v in load_counts.items() if v > 0}
        unobserved_names = sorted({s.name for s in skills if s.name.lower() not in observed_names_lower})
        unobserved_resident = sum(
            s.resident_tokens for s in skills if load_counts_by_path.get(s.path, 0) == 0
        )
    else:
        obs_status = "insufficient_data"
        if valid_empty_sessions > 0:
            coverage_warning = (
                f"Log structure is valid ({valid_empty_sessions} empty session(s)), "
                "but zero confirmed local skill loads were observed; unobserved/idle claims suppressed."
            )
        else:
            coverage_warning = (
                "Zero confirmed local skill observations (all-external, all-failed, empty, or unconfirmed logs); "
                "unobserved/idle claims suppressed."
            )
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
        matched_local_reads=matched_local_reads,
        local_coverage_sufficient=local_coverage_sufficient,
        coverage_warning=coverage_warning,
        valid_empty_sessions=valid_empty_sessions,
        log_valid=log_valid,
        orphan_results=orphan_results,
        status_conflicts=status_conflicts,
        field_diagnostics=field_diagnostics,
        unconfirmed_events=unconfirmed_events,
    )
