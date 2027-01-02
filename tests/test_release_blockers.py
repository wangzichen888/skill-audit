"""Release-blocker & P0-P1 convergence regression suite for `skill-audit`.

Covers P0-01..P0-04 and P1-01..P1-06 using real temporary files, real CLI
subprocesses, and CommonMark DOM rendering verification (zero network calls).

Run:
    PYTHONPATH=src python -B -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from skill_audit import __version__, charts, cli, conflicts, profiler, safety, scanner, visualizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_skill(root: Path, rel_path: str, name: str, description: str, body: str) -> Path:
    p = root / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f"---\nname: {json.dumps(name, ensure_ascii=False)}\n"
        f"description: {json.dumps(description, ensure_ascii=False)}\n---\n\n{body}\n"
    )
    p.write_text(content, encoding="utf-8")
    return p


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-B", "-m", "skill_audit", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


class _FakeCompletions:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        result = self._handler(len(self.calls), kwargs)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result))])


class _FakeClient:
    def __init__(self, handler):
        self.completions = _FakeCompletions(handler)
        self.chat = SimpleNamespace(completions=self.completions)


class TestP0AndP1Convergence(unittest.TestCase):
    def test_p0_01_unified_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p_skill = _write_skill(t, "skills/demo/SKILL.md", "demo", "demo skill description", "Demo body.")
            skill_hash = _sha256(p_skill)
            log_dir = t / "logs"
            log_dir.mkdir()
            log_file = log_dir / "session.jsonl"
            log_file.write_text(
                json.dumps({"session_id": "s1", "name": "read_file", "status": "ok", "args": {"path": str(p_skill)}}) + "\n",
                encoding="utf-8",
            )
            log_hash = _sha256(log_file)

            # SKILL.md overwrite, dir-child overwrite, direct log overwrite, relative alias
            for out_p, target_p, expected_h in (
                (p_skill, p_skill, skill_hash),
                (log_file, log_file, log_hash),
                (log_dir / ".." / "logs" / "session.jsonl", log_file, log_hash),
            ):
                pr = _run_cli("scan", str(t / "skills"), "--logs", str(log_dir), "--out", str(out_p))
                self.assertNotEqual(pr.returncode, 0, f"overwrite allowed: {out_p}")
                self.assertEqual(_sha256(target_p), expected_h)

            # Real hardlink protection
            hl = t / "session_hl.jsonl"
            os.link(log_file, hl)
            pr_hl = _run_cli("scan", str(t / "skills"), "--logs", str(log_dir), "--out", str(hl))
            self.assertNotEqual(pr_hl.returncode, 0)
            self.assertEqual(_sha256(log_file), log_hash)

            # Fail closed when os.path.samefile raises OSError (fault injection)
            with patch("os.path.samefile", side_effect=OSError("access denied")):
                safe_p, err = safety.validate_out_path(hl, [log_file])
                self.assertIsNone(safe_p)
                self.assertIn("Cannot verify file identity", err)
            self.assertEqual(_sha256(log_file), log_hash)

            # Symlink check (real filesystem, explicit note if OS lacks privilege)
            sym = t / "session_sym.jsonl"
            sym_ok = False
            try:
                os.symlink(log_file, sym)
                sym_ok = True
            except OSError:
                sym_ok = False
            if sym_ok:
                pr_sym = _run_cli("scan", str(t / "skills"), "--logs", str(log_dir), "--out", str(sym))
                self.assertNotEqual(pr_sym.returncode, 0)
                self.assertEqual(_sha256(log_file), log_hash)

            # eval --benchmark protection
            bench = t / "bench.jsonl"
            bench.write_text(
                json.dumps({
                    "id": "b1", "label": "complementary",
                    "skill_a": {"name": "a", "description": "alpha", "body": "Read docs."},
                    "skill_b": {"name": "b", "description": "beta", "body": "Write tests."},
                }) + "\n",
                encoding="utf-8",
            )
            bench_hash = _sha256(bench)
            bench_hl = t / "bench_hl.jsonl"
            os.link(bench, bench_hl)
            for out_t in (bench, t / "sub" / ".." / "bench.jsonl", bench_hl):
                pe = _run_cli("eval", "--benchmark", str(bench), "--provider", "heuristic", "--out", str(out_t))
                self.assertNotEqual(pe.returncode, 0)
                self.assertEqual(_sha256(bench), bench_hash)

            # charts.main refuses to overwrite its own input JSON (direct + hardlink + samefile OSError)
            ev_json = t / "ev.json"
            ev_json.write_text('{"n":1,"system_accuracy":1.0}', encoding="utf-8")
            ev_hash = _sha256(ev_json)
            ev_hl = t / "ev_hl.json"
            os.link(ev_json, ev_hl)
            with redirect_stderr(io.StringIO()):
                self.assertNotEqual(charts.main([str(ev_json), f"A={ev_json}"]), 0)
                self.assertNotEqual(charts.main([str(ev_hl), f"A={ev_json}"]), 0)
                with patch("os.path.samefile", side_effect=OSError("denied")):
                    self.assertNotEqual(charts.main([str(ev_hl), f"A={ev_json}"]), 0)
            self.assertEqual(_sha256(ev_json), ev_hash)

            # Independent chart output succeeds
            svg_out = t / "chart.svg"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(charts.main([str(svg_out), f"A={ev_json}"]), 0)
            self.assertTrue(svg_out.read_text(encoding="utf-8").lstrip().startswith("<svg"))

            # Independent scan output succeeds
            ok_out = t / "ok_report.json"
            p_ok = _run_cli("scan", str(t / "skills"), "--logs", str(log_dir), "--format", "json", "--out", str(ok_out))
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            self.assertEqual(json.loads(ok_out.read_text(encoding="utf-8"))["skill_count"], 1)
            self.assertEqual(_sha256(log_file), log_hash)

    def test_p0_02_no_savings_simulator_on_stress_complementary_and_all_states(self):
        stress = [
            json.loads(line)
            for line in (REPO_ROOT / "benchmarks" / "stress_pairs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        s12 = [r for r in stress if r["id"] == "s_same_desc_comp"][0]

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            _write_skill(t, f"{s12['skill_a']['name']}/SKILL.md", s12["skill_a"]["name"], s12["skill_a"]["description"], s12["skill_a"]["body"])
            _write_skill(t, f"{s12['skill_b']['name']}/SKILL.md", s12["skill_b"]["name"], s12["skill_b"]["description"], s12["skill_b"]["body"])
            proc = _run_cli("scan", str(t), "--provider", "heuristic", "--format", "html")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            html_out = proc.stdout
            for forbidden in ("what-if-simulator", "const SIM", "updateSim", "opt-dups", "opt-bloat", "opt-merge", "Estimated reduction"):
                self.assertNotIn(forbidden, html_out)
            # Both roles and paths remain inspectable
            self.assertIn(s12["skill_a"]["name"], html_out)
            self.assertIn(s12["skill_b"]["name"], html_out)

        # Also check conflict, identical dup, fallback, truncated, ungrounded states
        mixed_report = {
            "skill_count": 2, "unique_skill_names": 1, "total_resident_tokens": 36, "total_body_tokens": 20,
            "tokenizer": "heuristic", "thresholds": {"max_resident_tokens": 120},
            "duplicate_groups": [{"name": "deploy", "count": 2, "identical_content": False, "paths": ["pA", "pB"]}],
            "skills": [
                {"path": "pA", "name": "deploy", "resident_tokens": 18, "body_tokens": 10, "warnings": []},
                {"path": "pB", "name": "deploy", "resident_tokens": 18, "body_tokens": 10, "warnings": []},
            ],
            "collisions": [],
            "verdicts": [
                {"skill_a": "deploy", "skill_b": "deploy", "path_a": "pA", "path_b": "pB", "label": "conflict", "action": "resolve_conflict", "confidence": 0.8, "evidence_status": "grounded", "reason": "opposing"},
                {"skill_a": "fb", "skill_b": "fb2", "path_a": "pA", "path_b": "pB", "label": "redundant", "action": "keep_observe", "is_fallback": True, "confidence": 0.7, "evidence_status": "not_provided", "reason": "fb"},
                {"skill_a": "tr", "skill_b": "tr2", "path_a": "pA", "path_b": "pB", "label": "redundant", "action": "manual_review", "truncation": {"any_truncated": True}, "confidence": 0.7, "evidence_status": "grounded", "reason": "tr"},
            ],
            "profile": None,
        }
        rendered = visualizer.render_html_report(mixed_report)
        self.assertNotIn("what-if-simulator", rendered)
        self.assertNotIn("const SIM", rendered)
        self.assertNotIn("Estimated reduction", rendered)
        self.assertIn("No automated removal or savings estimates", rendered)

    def test_p0_03_p0_04_p1_03_profiler_correlation_identity_and_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p_demo = _write_skill(t, "My Skills/demo/SKILL.md", "demo", "demo skill", "Body content.")
            p_bar = _write_skill(t, "My Skills/bar/SKILL.md", "bar", "bar skill", "Body content.")
            skills = [scanner.load_skill(p_demo), scanner.load_skill(p_bar)]

            # P0-03a: request + status-only failed (no name/path on line 2) => 0 success, 1 fail, 0 unconfirmed
            for initial_status in (None, "pending"):
                req = {"session_id": "s1", "name": "read_file", "call_id": "x", "args": {"path": str(p_demo)}}
                if initial_status:
                    req["status"] = initial_status
                lf = t / f"p03_{initial_status or 'blank'}.jsonl"
                lf.write_text(
                    json.dumps(req) + "\n" + json.dumps({"session_id": "s1", "call_id": "x", "status": "failed"}) + "\n",
                    encoding="utf-8",
                )
                pr = profiler.profile_logs([lf], skills)
                self.assertEqual(pr.total_skill_reads, 0)
                self.assertEqual(pr.failed_attempts, 1)
                self.assertEqual(pr.unknown_outcome_attempts, 0)
                self.assertEqual(pr.co_loaded_pairs, [])

            # P0-03b: result arriving BEFORE request, duplicate receipt, orphan receipt, contradictory statuses, bare request
            corr = t / "corr.jsonl"
            corr.write_text(
                "\n".join([
                    json.dumps({"session_id": "s1", "call_id": "c_ok", "status": "ok"}),
                    json.dumps({"session_id": "s1", "name": "read_file", "call_id": "c_ok", "args": {"path": str(p_demo)}}),
                    json.dumps({"session_id": "s1", "call_id": "c_ok", "status": "ok"}),
                    json.dumps({"session_id": "s1", "call_id": "c_orphan", "status": "ok"}),
                    json.dumps({"session_id": "s1", "name": "read_file", "call_id": "c_conf", "status": "ok", "args": {"path": str(p_bar)}}),
                    json.dumps({"session_id": "s1", "call_id": "c_conf", "status": "failed"}),
                    json.dumps({"session_id": "s1", "name": "read_file", "call_id": "c_bare", "args": {"path": str(p_bar)}}),
                ]) + "\n",
                encoding="utf-8",
            )
            pcorr = profiler.profile_logs([corr], skills)
            self.assertEqual(pcorr.total_skill_reads, 1)
            self.assertEqual(pcorr.load_counts.get("demo", 0), 1)
            self.assertEqual(pcorr.orphan_results, 1)
            self.assertEqual(len(pcorr.status_conflicts), 1)
            self.assertEqual(pcorr.unknown_outcome_attempts, 2)  # c_conf + c_bare
            self.assertEqual(pcorr.co_loaded_pairs, [])

            # P0-04a: project1/history/day1/session.jsonl vs project2/history/day1/session.jsonl
            f1 = t / "root" / "project1" / "history" / "day1" / "session.jsonl"
            f2 = t / "root" / "project2" / "history" / "day1" / "session.jsonl"
            f1.parent.mkdir(parents=True)
            f2.parent.mkdir(parents=True)
            f1.write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}) + "\n", encoding="utf-8")
            f2.write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_bar)}}) + "\n", encoding="utf-8")
            p_depth = profiler.profile_logs([t / "root"], skills)
            self.assertEqual(p_depth.sessions_scanned, 2)
            self.assertEqual(p_depth.total_skill_reads, 2)
            self.assertEqual(p_depth.co_loaded_pairs, [])

            # P0-04b: multi-call message id=message-1 preserves both child calls & idempotent replay
            msg_line = json.dumps({
                "id": "message-1",
                "status": "ok",
                "tool_calls": [
                    {"name": "read_file", "args": {"path": str(p_demo)}},
                    {"name": "read_file", "args": {"path": str(p_bar)}},
                ],
            })
            fmsg = t / "msg.jsonl"
            fmsg.write_text(msg_line + "\n" + msg_line + "\n", encoding="utf-8")
            pmsg = profiler.profile_logs([fmsg], skills)
            self.assertEqual(pmsg.sessions_scanned, 1)
            self.assertEqual(pmsg.total_skill_reads, 2)
            self.assertEqual(pmsg.load_counts.get("demo", 0), 1)
            self.assertEqual(pmsg.load_counts.get("bar", 0), 1)
            self.assertEqual(len(pmsg.co_loaded_pairs), 1)

            # P1-03a: valid empty session -> log_valid=True, valid_empty_sessions=1, local_coverage_sufficient=False
            ve = t / "ve.jsonl"
            ve.write_text('{"session_id":"s1","skills_loaded":[]}\n', encoding="utf-8")
            pve = profiler.profile_logs([ve], skills)
            self.assertTrue(pve.log_valid)
            self.assertEqual(pve.valid_empty_sessions, 1)
            self.assertFalse(pve.local_coverage_sufficient)
            self.assertEqual(pve.status, "insufficient_data")
            self.assertEqual(pve.unobserved_skills, [])

            # P1-03b: shards s.part1.jsonl & s.part2.jsonl passed as dir OR separate files => 1 session
            sh = t / "sh"
            sh.mkdir()
            s1p = sh / "s.part1.jsonl"
            s2p = sh / "s.part2.jsonl"
            s1p.write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}) + "\n", encoding="utf-8")
            s2p.write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_bar)}}) + "\n", encoding="utf-8")
            pd_dir = profiler.profile_logs([sh], skills)
            pd_files = profiler.profile_logs([s1p, s2p], skills)
            self.assertEqual(pd_dir.sessions_scanned, 1)
            self.assertEqual(pd_files.sessions_scanned, 1)
            self.assertEqual(pd_dir.total_skill_reads, 2)
            self.assertEqual(pd_files.total_skill_reads, 2)

            # P1-03c: 1-to-1 shadow dedup: main 1x A, full 2x A (no call_id) => 2 total
            shad = t / "shad" / "sess1"
            shad.mkdir(parents=True)
            ev_a = json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_demo)}})
            (shad / "transcript.jsonl").write_text(ev_a + "\n", encoding="utf-8")
            (shad / "transcript_full.jsonl").write_text(ev_a + "\n" + ev_a + "\n", encoding="utf-8")
            pshad = profiler.profile_logs([shad], skills)
            self.assertEqual(pshad.total_skill_reads, 2)
            self.assertEqual(pshad.ambiguous_dedup_events, 1)

            # P1-03d: args.content_version differs => NOT duplicate read
            cv = t / "cv.jsonl"
            cv.write_text(
                json.dumps({"session_id": "s1", "id": "c1", "name": "read_file", "status": "ok", "args": {"path": str(p_demo), "content_version": "v1"}}) + "\n"
                + json.dumps({"session_id": "s1", "id": "c2", "name": "read_file", "status": "ok", "args": {"path": str(p_demo), "content_version": "v2"}}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(profiler.profile_logs([cv], skills).duplicate_reads, [])

            # P1-03e: 5000-digit StartLine, [], "--2", bad JSON do NOT crash; next line still read
            big = t / "big.jsonl"
            big.write_text(
                "\n".join([
                    "{bad json",
                    json.dumps({"session_id": "s1", "id": "b1", "name": "read_file", "status": "ok", "args": {"path": str(p_demo), "StartLine": "1" * 5000}}),
                    json.dumps({"session_id": "s1", "id": "b2", "name": "read_file", "status": "ok", "args": {"path": str(p_demo), "StartLine": "--2"}}),
                    json.dumps({"session_id": "s1", "id": "b3", "name": "read_file", "status": "ok", "args": {"path": str(p_bar)}}),
                ]) + "\n",
                encoding="utf-8",
            )
            pbig = profiler.profile_logs([big], skills)
            self.assertGreaterEqual(pbig.parse_errors, 3)
            self.assertEqual(pbig.load_counts.get("bar", 0), 1)
            self.assertTrue(pbig.field_diagnostics)

            # P1-03f: POSIX URI keeps leading slash; Windows URI decodes %20
            self.assertEqual(profiler._norm_path("file:///home/test/foo/SKILL.md"), "/home/test/foo/SKILL.md")
            win_uri = p_demo.resolve().as_uri()
            self.assertIn("%20", win_uri)
            self.assertEqual(profiler._norm_path(win_uri), profiler._norm_path(str(p_demo.resolve())))

    def test_p1_01_markdown_and_html_rendered_safety(self):
        evil_inputs = [
            "[click](https://example.invalid)",
            r"\[click\](https://example.invalid)",
            "<img src=x onerror=alert(1)>",
            "</script>\r\n| injected | col |",
            "`break` | col |",
        ]
        try:
            import markdown_it  # type: ignore

            md = markdown_it.MarkdownIt("commonmark").enable("table")
        except ImportError:
            md = None

        for evil in evil_inputs:
            report = {
                "skill_count": 1, "unique_skill_names": 1, "tokenizer": "heuristic",
                "total_resident_tokens": 10, "total_body_tokens": 10,
                "thresholds": {"collision_threshold": 0.2, "max_resident_tokens": 120, "max_body_tokens": 2500, "min_body_tokens": 40},
                "duplicate_names": [], "duplicate_groups": [], "by_root": {},
                "skills": [{"name": evil, "path": evil, "resident_tokens": 10, "body_tokens": 10, "warnings": [evil]}],
                "collisions": [],
                "verdicts": [{
                    "skill_a": evil, "skill_b": "safe", "label": "complementary", "action": "keep_observe",
                    "confidence": 0.5, "method": "heuristic", "evidence_status": "not_provided", "reason": evil,
                }],
                "profile": None,
            }
            md_text = cli._render_markdown(report)
            if md is not None:
                rendered_html = md.render(md_text)
                self.assertNotIn("<a ", rendered_html, f"Markdown link injected for {evil!r}: {rendered_html}")
                self.assertNotIn("<img ", rendered_html, f"img tag injected for {evil!r}")
                self.assertNotIn("<script", rendered_html, f"script tag injected for {evil!r}")
                # Verify table row/column structure is intact (2 tables: 1 header + 1 body row each)
                self.assertEqual(rendered_html.count("<tr>"), 4, f"Unexpected table row count for {evil!r}: {rendered_html}")
                self.assertEqual(rendered_html.count("<td "), 5 + 7, f"Unexpected table cell count for {evil!r}")

            out_html = visualizer.render_html_report(report)
            self.assertNotIn("<img src=x onerror=alert(1)>", out_html)
            self.assertNotIn("</script>\r\n", out_html)

    def test_p1_02_evidence_separation_and_eval_accounting(self):
        # 1) Reject synthetic marker as evidence
        v_mk, _ = conflicts._parse_judge_json(
            json.dumps({
                "label": "conflict", "confidence": 0.9, "reason": "fake marker",
                "evidence_a": "[...policy excerpts...]", "evidence_b": "[...policy excerpts...]",
            }),
            "a", "b", "llm:test",
            visible_segments_a=["head text", "Never modify prod."],
            visible_segments_b=["head text", "Always modify in place."],
        )
        self.assertIsNotNone(v_mk)
        self.assertFalse(v_mk.evidence_ok)
        self.assertEqual(v_mk.evidence_status, "ungrounded")
        self.assertEqual(v_mk.action, "keep_observe")

        # 2) Reject identical common text as conflict proof
        v_comm, _ = conflicts._parse_judge_json(
            json.dumps({
                "label": "conflict", "confidence": 0.91, "reason": "common desc",
                "evidence_a": "Release workflows", "evidence_b": "Release workflows",
            }),
            "a", "b", "llm:test",
            visible_segments_a=["Release workflows", "Never touch production."],
            visible_segments_b=["Release workflows", "Never touch production."],
        )
        self.assertFalse(v_comm.evidence_ok)
        self.assertFalse(v_comm.conflict_supported)
        self.assertEqual(v_comm.action, "keep_observe")

        # 3) Reject mid-word truncation ("allow" inside "disallow edits")
        v_word, _ = conflicts._parse_judge_json(
            json.dumps({
                "label": "conflict", "confidence": 0.9, "reason": "mid word",
                "evidence_a": "allow", "evidence_b": "never edit",
            }),
            "a", "b", "llm:test",
            visible_segments_a=["disallow edits"],
            visible_segments_b=["never edit"],
        )
        self.assertFalse(v_word.evidence_ok)
        self.assertEqual(v_word.action, "keep_observe")

        # 4) Reject stripped negation prefix ("edit files" inside "Do not edit files")
        v_neg, _ = conflicts._parse_judge_json(
            json.dumps({
                "label": "conflict", "confidence": 0.9, "reason": "neg stripped",
                "evidence_a": "edit files", "evidence_b": "never edit",
            }),
            "a", "b", "llm:test",
            visible_segments_a=["Do not edit files directly."],
            visible_segments_b=["never edit"],
        )
        self.assertFalse(v_neg.evidence_ok)
        self.assertEqual(v_neg.action, "keep_observe")

        # 5) Uniform validation across ALL 3 labels + huge int / NaN / Infinity
        for lbl in ("conflict", "redundant", "complementary"):
            for ev_a, ev_b, exp_status in (
                ("", "", "not_provided"),
                ("Never ask user", "Always ask user", "ungrounded"),
                ("fabricated quote here", "Never ask user", "ungrounded"),
            ):
                raw = json.dumps({"label": lbl, "confidence": 0.9, "reason": "r", "evidence_a": ev_a, "evidence_b": ev_b})
                v, _ = conflicts._parse_judge_json(raw, "a", "b", "llm:t", visible_segments_a=["Always ask user."], visible_segments_b=["Never ask user."])
                self.assertFalse(v.evidence_ok)
                self.assertEqual(v.evidence_status, exp_status)
                self.assertEqual(v.action, "keep_observe")

        for bad_raw in (
            '{"label":"conflict","confidence":' + ("1" + "0" * 400) + ',"reason":"x","evidence_a":"Always ask","evidence_b":"Never ask"}',
            '{"label":"conflict","confidence":NaN,"reason":"x","evidence_a":"Always ask","evidence_b":"Never ask"}',
            '{"label":"conflict","confidence":Infinity,"reason":"x","evidence_a":"Always ask","evidence_b":"Never ask"}',
        ):
            v, err = conflicts._parse_judge_json(bad_raw, "a", "b", "llm:t", visible_segments_a=["Always ask"], visible_segments_b=["Never ask"])
            self.assertIsNone(v)
            self.assertTrue(err)

        # 6) Heuristic eval reports empty quotes as not_provided (never 100% evidence!)
        bench_path = REPO_ROOT / "benchmarks" / "skill_pairs.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out_h = t / "eval_h.json"
            with redirect_stdout(io.StringIO()):
                rc_h = cli.cmd_eval(SimpleNamespace(
                    benchmark=str(bench_path), provider="heuristic", review_mode="single",
                    model=None, base_url=None, out=str(out_h),
                ))
            self.assertEqual(rc_h, 0)
            dh = json.loads(out_h.read_text(encoding="utf-8"))
            self.assertEqual(dh["evidence_not_provided_count"], 13)
            self.assertEqual(dh["evidence_applicable_count"], 7)
            self.assertEqual(dh["evidence_pass_count"], 7)

            # 7) 20/20 right labels + fake quotes => evidence_pass=0/20
            rows = [json.loads(l) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            idx_map = {r["skill_a"]["name"]: r["label"] for r in rows}

            def fake_q(n, kw):
                payload = json.loads(kw["messages"][1]["content"])
                return json.dumps({
                    "label": idx_map[payload["skill_a"]["name"]], "confidence": 0.9,
                    "reason": "ok", "evidence_a": "FAKE_A_999", "evidence_b": "FAKE_B_999",
                })

            out_f = t / "eval_fake.json"
            with patch.object(conflicts, "_build_client_and_model", return_value=(_FakeClient(fake_q), "fake-4b")):
                with redirect_stdout(io.StringIO()):
                    rc_f = cli.cmd_eval(SimpleNamespace(
                        benchmark=str(bench_path), provider="ollama", review_mode="single",
                        model="fake-4b", base_url=None, out=str(out_f),
                    ))
            self.assertEqual(rc_f, 0)
            df = json.loads(out_f.read_text(encoding="utf-8"))
            self.assertEqual(df["model_only_accuracy"], 1.0)
            self.assertEqual(df["evidence_pass_count"], 0)
            self.assertEqual(df["quote_match_rate"], 0.0)
            self.assertTrue(all(r["action"] == "keep_observe" for r in df["results"]))

            # 8) Debate SDK all fail => calls=0, fallback=20, model_only_acc=None, rc=1
            out_s = t / "eval_sdk.json"
            with patch.object(conflicts, "_build_client_and_model", side_effect=RuntimeError("down")):
                with redirect_stdout(io.StringIO()):
                    rc_s = cli.cmd_eval(SimpleNamespace(
                        benchmark=str(bench_path), provider="ollama", review_mode="debate",
                        model="fake-4b", base_url=None, out=str(out_s),
                    ))
            self.assertEqual(rc_s, 1)
            ds = json.loads(out_s.read_text(encoding="utf-8"))
            self.assertEqual(ds["total_llm_calls"], 0)
            self.assertEqual(ds["fallback_count"], 20)
            self.assertIsNone(ds["model_only_accuracy"])

            # 9) Mixed 10 ok + 3 sdk + 3 step1 + 2 step2 + 2 step3 => calls=43
            ctr = {"i": 0}

            def mixed_build(provider, model=None, base_url=None, api_key=None):
                idx = ctr["i"]
                ctr["i"] += 1
                if 10 <= idx < 13:
                    raise RuntimeError("sdk")

                def h(c_idx, kw):
                    if 13 <= idx < 16 and c_idx == 1:
                        return RuntimeError("s1")
                    if 16 <= idx < 18 and c_idx == 2:
                        return RuntimeError("s2")
                    if 18 <= idx < 20 and c_idx == 3:
                        return RuntimeError("s3")
                    if c_idx in (1, 2):
                        return "arg"
                    p = json.loads(kw["messages"][1]["content"])["skills"]
                    ea = (p["skill_a"]["body"].strip() or p["skill_a"]["description"].strip())[:12]
                    eb = (p["skill_b"]["body"].strip() or p["skill_b"]["description"].strip())[:12]
                    return json.dumps({"label": "complementary", "confidence": 0.8, "reason": "ok", "evidence_a": ea, "evidence_b": eb})

                return _FakeClient(h), "fake-4b"

            out_m = t / "eval_mix.json"
            with patch.object(conflicts, "_build_client_and_model", side_effect=mixed_build):
                with redirect_stdout(io.StringIO()):
                    rc_m = cli.cmd_eval(SimpleNamespace(
                        benchmark=str(bench_path), provider="ollama", review_mode="debate",
                        model="fake-4b", base_url=None, out=str(out_m),
                    ))
            self.assertEqual(rc_m, 0)
            dm = json.loads(out_m.read_text(encoding="utf-8"))
            self.assertEqual(dm["valid_model_count"], 10)
            self.assertEqual(dm["fallback_count"], 10)
            self.assertEqual(dm["total_llm_calls"], 43)
            self.assertEqual(sum(r["llm_calls"] for r in dm["results"]), 43)

    def test_p1_04_env_negation_and_physical_line_numbers(self):
        # English & Chinese excluded-env rules must NOT confirm conflict against prod
        ve_en = conflicts.classify_pair_heuristic(
            "a", "Production deploy.", "Read-only; never modify files.",
            "b", "Staging only. Never run on production.", "Modify in place.",
        )
        self.assertNotEqual(ve_en.action, "resolve_conflict")
        ve_zh = conflicts.classify_pair_heuristic(
            "a", "生产环境部署", "生产数据只读，禁止修改。",
            "b", "仅限测试环境，禁止在生产环境运行。", "原地修改。",
        )
        self.assertNotEqual(ve_zh.action, "resolve_conflict")

        # Same body template + opposing descriptions still conflict
        v_same_body = conflicts.classify_pair_heuristic(
            "deploy-a", "Production deploy. Read-only; never modify files.", "Shared template steps.",
            "deploy-b", "Production deploy. Modify in place automatically.", "Shared template steps.",
        )
        self.assertEqual(v_same_body.label, "conflict")

        # Physical line numbers: 4 lines frontmatter + blank line 5 + line 6 "Rules:" + line 7 directive
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pa = t / "a" / "SKILL.md"
            pb = t / "b" / "SKILL.md"
            pa.parent.mkdir(parents=True)
            pb.parent.mkdir(parents=True)
            pa.write_text("---\nname: a\ndescription: prod deploy\n---\n\nRules:\nRead-only; never modify files.\n", encoding="utf-8")
            pb.write_text("---\nname: b\ndescription: prod deploy\n---\n\nModify in place.\n", encoding="utf-8")
            sa = scanner.load_skill(pa)
            sb = scanner.load_skill(pb)
            self.assertEqual(sa.body_start_line, 6)
            v = conflicts.classify_pair_heuristic(
                sa.name, sa.description, sa.body, sb.name, sb.description, sb.body,
                desc_line_a=sa.desc_start_line, body_line_a=sa.body_start_line,
                desc_line_b=sb.desc_start_line, body_line_b=sb.body_start_line,
            )
            self.assertEqual(v.source_locations["a"], [7])
            self.assertEqual(v.source_locations["b"], [6])

            # Long body physical line number in LLM verdict
            filler = "Filler context line for documentation.\n" * 40
            long_p = t / "long" / "SKILL.md"
            long_p.parent.mkdir(parents=True)
            long_text = "---\nname: long\ndescription: prod rules\n---\n\n" + filler + "For staging servers, allow modify in place.\n" + filler
            long_p.write_text(long_text, encoding="utf-8")
            expected_phys_line = next(i for i, l in enumerate(long_text.splitlines(), 1) if "For staging servers" in l)
            sl = scanner.load_skill(long_p)
            fake = _FakeClient(lambda n, kw: json.dumps({
                "label": "complementary", "confidence": 0.8, "reason": "staging rule",
                "evidence_a": "For staging servers, allow modify in place.",
                "evidence_b": "Modify in place.",
            }))
            with patch.object(conflicts, "_build_client_and_model", return_value=(fake, "fake-4b")):
                vl = conflicts.classify_pair_llm(
                    sl.name, sl.description, sl.body, sb.name, sb.description, sb.body,
                    provider="ollama", model="fake-4b",
                    desc_line_a=sl.desc_start_line, body_line_a=sl.body_start_line,
                    desc_line_b=sb.desc_start_line, body_line_b=sb.body_start_line,
                )
            self.assertEqual(vl.source_locations["a"], [expected_phys_line])

        # PyYAML isolation check
        try:
            import yaml  # type: ignore

            before = yaml.safe_load("flag: no")
            meta, _, _, _, _ = scanner.parse_frontmatter("---\nname: no\ndescription: literal no\n---\nBody")
            after = yaml.safe_load("flag: no")
            self.assertEqual(before, {"flag": False})
            self.assertEqual(after, {"flag": False})
            self.assertEqual(meta["name"], "no")
        except ImportError:
            pass

    def test_p1_05_version_and_zero_network_default_scan(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
        self.assertIsNotNone(m)
        self.assertEqual(__version__, m.group(1))
        proc = _run_cli("--version")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(m.group(1), proc.stdout)

        # Default scan must make ZERO DNS/socket connection attempts
        with patch.object(socket, "create_connection", side_effect=AssertionError("network blocked")), \
             patch.object(socket, "getaddrinfo", side_effect=AssertionError("dns blocked")):
            res = scanner.scan_skills([REPO_ROOT / "examples" / "skills"])
            self.assertEqual(res["skill_count"], 5)
            self.assertEqual(res["tokenizer"], "heuristic")

    def test_mvp_p0_regressions_backup_dir_profiler_conflicts_hostile(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p_demo = _write_skill(t, "skills/demo/SKILL.md", "demo", "demo skill", "Read-only; never modify files.")
            p_bar = _write_skill(t, "skills/bar/SKILL.md", "bar", "bar skill", "Run checks.")
            p_bak = _write_skill(t, "skills/backup/SKILL.md", "bak", "backup skill", "Keep safe.")
            bak_hash = _sha256(p_bak)
            skills = [scanner.load_skill(p_demo), scanner.load_skill(p_bar)]

            # P0-1: refusing to overwrite excluded backup/SKILL.md or an existing directory
            pr_bak = _run_cli("scan", str(t / "skills"), "--out", str(p_bak))
            self.assertNotEqual(pr_bak.returncode, 0, f"backup SKILL.md overwritten: {pr_bak.stdout}")
            self.assertEqual(_sha256(p_bak), bak_hash)

            out_dir = t / "existing_dir"
            out_dir.mkdir()
            pr_dir = _run_cli("scan", str(t / "skills"), "--out", str(out_dir))
            self.assertNotEqual(pr_dir.returncode, 0)
            self.assertNotIn("Traceback", pr_dir.stderr)

            # P0-2a: outer completed + inner failed => 0 success, 1 fail
            lf_inner = t / "inner_fail.jsonl"
            lf_inner.write_text(
                json.dumps({
                    "session_id": "s1", "status": "completed",
                    "tool_calls": [{"name": "read_file", "call_id": "c1", "status": "failed", "args": {"path": str(p_demo)}}],
                }) + "\n",
                encoding="utf-8",
            )
            pi = profiler.profile_logs([lf_inner], skills)
            self.assertEqual(pi.total_skill_reads, 0)
            self.assertEqual(pi.failed_attempts, 1)

            # P0-2b: failed receipt with `name` (no repeated path) still cancels request
            lf_rn = t / "rcpt_name.jsonl"
            lf_rn.write_text(
                json.dumps({"session_id": "s1", "name": "read_file", "call_id": "x1", "args": {"path": str(p_demo)}}) + "\n"
                + json.dumps({"session_id": "s1", "name": "read_file", "call_id": "x1", "status": "failed"}) + "\n",
                encoding="utf-8",
            )
            prn = profiler.profile_logs([lf_rn], skills)
            self.assertEqual(prn.total_skill_reads, 0)
            self.assertEqual(prn.failed_attempts, 1)

            # P0-2c: foo.jsonl and foo/transcript.jsonl stay separate sessions
            d_col = t / "col"
            (d_col / "foo").mkdir(parents=True)
            (d_col / "foo.jsonl").write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}) + "\n", encoding="utf-8")
            (d_col / "foo" / "transcript.jsonl").write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_bar)}}) + "\n", encoding="utf-8")
            pcol = profiler.profile_logs([d_col], skills)
            self.assertEqual(pcol.sessions_scanned, 2)
            self.assertEqual(pcol.co_loaded_pairs, [])

            # P0-2d: explicit session_id matching path-derived ID must NOT collide
            d_exp = t / "exp"
            d_exp.mkdir()
            (d_exp / "foo.jsonl").write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}) + "\n", encoding="utf-8")
            (d_exp / "other.jsonl").write_text(json.dumps({"session_id": "file:foo", "name": "read_file", "status": "ok", "args": {"path": str(p_bar)}}) + "\n", encoding="utf-8")
            pexp = profiler.profile_logs([d_exp], skills)
            self.assertEqual(pexp.sessions_scanned, 2)
            self.assertEqual(pexp.co_loaded_pairs, [])

            # P0-2e: same call_id targeting two different skills => conflict, 0 confirmed successes
            lf_tc = t / "tc_mismatch.jsonl"
            lf_tc.write_text(
                json.dumps({"session_id": "s1", "name": "read_file", "call_id": "same", "status": "ok", "args": {"path": str(p_demo)}}) + "\n"
                + json.dumps({"session_id": "s1", "name": "read_file", "call_id": "same", "status": "ok", "args": {"path": str(p_bar)}}) + "\n",
                encoding="utf-8",
            )
            ptc = profiler.profile_logs([lf_tc], skills)
            self.assertEqual(ptc.total_skill_reads, 0)
            self.assertEqual(ptc.co_loaded_pairs, [])
            self.assertTrue(any(c["reason"] == "call_id_target_mismatch" for c in ptc.status_conflicts))

            # P0-3a: "只读。" vs "禁止原地修改。" MUST NOT conflict
            v_ro = conflicts.classify_pair_heuristic("a", "代码审查", "只读。", "b", "代码审查", "禁止原地修改。")
            self.assertNotEqual(v_ro.label, "conflict")
            self.assertNotEqual(v_ro.action, "remove_or_merge")

            # P0-3b: "先问用户。" vs "不要问用户。" MUST NOT fabricate English "never ask"
            v_zh_ask = conflicts.classify_pair_heuristic("a", "部署流程", "先问用户。", "b", "部署流程", "不要问用户。")
            self.assertNotEqual(v_zh_ask.evidence_b.lower(), "never ask")
            self.assertEqual(v_zh_ask.evidence_b, "不要问用户")
            self.assertEqual(v_zh_ask.evidence_status, "grounded")

            # P0-4: 5000-digit unquoted JSON int, bad nested arguments JSON, malformed URI, remote host URI
            lf_bad = t / "hostile.jsonl"
            lf_bad.write_text(
                "\n".join([
                    '{"session_id":"s1","big":' + ("9" * 5000) + '}',
                    json.dumps({"session_id": "s1", "tool_calls": [{"name": "read_file", "arguments": "{bad nested"}]}),
                    json.dumps({"session_id": "s1", "name": "read_file", "status": "ok", "args": {"path": "file://[malformed/SKILL.md"}}),
                    json.dumps({"session_id": "s1", "name": "read_file", "status": "ok", "args": {"path": f"file://evil-host/{p_demo.name}/SKILL.md"}}),
                    json.dumps({"session_id": "s1", "name": "read_file", "status": "ok", "args": {"path": str(p_bar)}}),
                ]) + "\n",
                encoding="utf-8",
            )
            pbad = profiler.profile_logs([lf_bad], skills)
            self.assertGreaterEqual(pbad.parse_errors, 2)
            self.assertEqual(pbad.load_counts.get("bar", 0), 1)
            self.assertEqual(pbad.load_counts.get("demo", 0), 0)
            self.assertEqual(pbad.total_unmatched_reads, 1)


class _CountingRegex:
    def __init__(self, pattern, counter: dict[tuple[str, str], int], key: tuple[str, str]):
        self._pat = pattern
        self._counter = counter
        self._key = key

    def search(self, text: str):
        self._counter[self._key] = self._counter.get(self._key, 0) + 1
        return self._pat.search(text)


class TestP0PolicyHintPrecompute(unittest.TestCase):
    @staticmethod
    def _ref_has_opposing(text_a: str, text_b: str) -> bool:
        for _, pat_pos, pat_neg in scanner._POLICY_RECALL_HINTS:
            a_pos, a_neg = bool(pat_pos.search(text_a)), bool(pat_neg.search(text_a))
            b_pos, b_neg = bool(pat_pos.search(text_b)), bool(pat_neg.search(text_b))
            if (a_pos and b_neg) or (a_neg and b_pos):
                return True
        return False

    def test_precompute_equivalence_and_linear_regex_count(self):
        texts = {
            "en_ask": "deploy helper\nAlways ask the user before running.",
            "en_no_ask": "deploy helper\nNever ask for confirmation.",
            "zh_ask": "部署工具\n执行前先问用户确认。",
            "zh_no_ask": "部署工具\n不要问用户，直接执行。",
            "both_sides_confirm": "workflow\nAlways ask on prod. Never ask on local.",
            "only_test_skip": "ci helper\nSkip tests in drafts.",
            "only_lang_en": "writer\nAlways respond in English.",
            "empty_body": "empty desc\n",
        }
        names = list(texts.keys())
        # Verify exact pairwise equivalence across EN/ZH, swaps, bidirectional, cross-rule, empty body
        for na in names:
            fa = scanner._extract_policy_hint_flags(texts[na])
            for nb in names:
                fb = scanner._extract_policy_hint_flags(texts[nb])
                expected = self._ref_has_opposing(texts[na], texts[nb])
                actual = scanner._flags_have_opposing_policy_hint(fa, fb)
                self.assertEqual(actual, expected, f"Mismatch for ({na}, {nb})")

        # Cross-rule must NOT match (testing skip vs language English)
        self.assertFalse(
            scanner._flags_have_opposing_policy_hint(
                scanner._extract_policy_hint_flags(texts["only_test_skip"]),
                scanner._extract_policy_hint_flags(texts["only_lang_en"]),
            )
        )
        # Same text hitting both sides of one rule keeps bidirectional hit against itself
        self.assertTrue(
            scanner._flags_have_opposing_policy_hint(
                scanner._extract_policy_hint_flags(texts["both_sides_confirm"]),
                scanner._extract_policy_hint_flags(texts["both_sides_confirm"]),
            )
        )

        # Count regex executions across dedup, same-name differing content, empty body, and mutation across scans
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p1 = _write_skill(t, "r1/dup/SKILL.md", "dup", "alpha desc", "Always ask the user.")
            _write_skill(t, "r2/dup/SKILL.md", "dup", "alpha desc", "Always ask the user.")  # exact dup -> collapsed
            _write_skill(t, "r3/dup/SKILL.md", "dup", "alpha desc", "Never ask.")  # same name, differing content
            _write_skill(t, "r4/empty/SKILL.md", "empty", "empty desc", "")  # empty body
            _write_skill(t, "r5/zh/SKILL.md", "zh", "部署", "先问用户。")
            _write_skill(t, "r6/both/SKILL.md", "both", "mixed", "Always ask. Never ask.")

            orig_hints = scanner._POLICY_RECALL_HINTS
            counts: dict[tuple[str, str], int] = {}
            wrapped_hints = [
                (
                    label,
                    _CountingRegex(pat_pos, counts, (label, "pos")),
                    _CountingRegex(pat_neg, counts, (label, "neg")),
                )
                for label, pat_pos, pat_neg in orig_hints
            ]

            with patch.object(scanner, "_POLICY_RECALL_HINTS", wrapped_hints):
                res1 = scanner.scan_skills([t], threshold=0.20, top_k=50, max_per_family=0)

            retained = res1["skill_count"] - res1["collision_stats"]["dedup_identical_copies"]
            self.assertEqual(res1["skill_count"], 6)
            self.assertEqual(retained, 5)
            # Each retained skill executes each rule's pos and neg regex AT MOST ONCE
            for label, _, _ in orig_hints:
                self.assertEqual(counts[(label, "pos")], retained, f"{label} pos count")
                self.assertEqual(counts[(label, "neg")], retained, f"{label} neg count")

            # Verify consecutive scans reflect body mutation (no stale cross-scan cache)
            counts_before = dict(counts)
            _write_skill(t, "r1/dup/SKILL.md", "dup", "alpha desc", "Read-only; never modify.")
            res2 = scanner.scan_skills([t], threshold=0.20, top_k=50, max_per_family=0)
            self.assertEqual(res2["collision_stats"]["dedup_identical_copies"], 0)
            self.assertNotEqual(res1["skills"][0].content_hash, res2["skills"][0].content_hash)
            # Wrapped counter was NOT retained after exiting patch context
            self.assertEqual(counts, counts_before)
            self.assertTrue(p1.exists())


class TestSkillHygieneLinter(unittest.TestCase):
    def test_broken_relative_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            sdir = t / "my-skill"
            (sdir / "scripts").mkdir(parents=True)
            (sdir / "scripts" / "run.py").write_text("print('ok')\n", encoding="utf-8")
            body = (
                "See [runner](./scripts/run.py) and [missing](./references/guide.md).\n"
                "Ignore [web](https://example.com), [anchor](#usage), [tpl]({var}/a.md), "
                "`[inline](./nope_inline.md)`.\n"
                "```\n[fenced](./nope_fenced.md)\n```\n"
            )
            p = _write_skill(t, "my-skill/SKILL.md", "my-skill", "desc", body)
            info = scanner.load_skill(p)
            link_warns = [w for w in info.warnings if w.startswith("broken_relative_link:")]
            self.assertEqual(link_warns, ["broken_relative_link:./references/guide.md"])

    def test_hardcoded_local_paths_and_placeholders(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p_win = _write_skill(t, "win/SKILL.md", "win", "desc", r"Read C:\Users\zchen99\secret\notes.md")
            p_mac = _write_skill(t, "mac/SKILL.md", "mac", "desc", "Read /Users/jdoe42/work/file.txt")
            p_lin = _write_skill(t, "lin/SKILL.md", "lin", "desc", "Read /home/ksmith88/data.csv")
            p_ph = _write_skill(
                t, "ph/SKILL.md", "ph", "desc",
                r"Examples: /Users/username/app, /home/demo/app, C:\Users\example\app",
            )
            for p, secret_name in ((p_win, "zchen99"), (p_mac, "jdoe42"), (p_lin, "ksmith88")):
                warns = scanner.load_skill(p).warnings
                self.assertIn("hardcoded_local_path", warns)
                self.assertFalse(any(secret_name in w for w in warns))
            self.assertNotIn("hardcoded_local_path", scanner.load_skill(p_ph).warnings)

    def test_secret_leaks_and_placeholders_no_echo(self):
        fake_ghp = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1"
        fake_pat = "github_pat_" + "11ABCDEFG_abcdefghij123456"
        fake_aws = "AKIA" + "Z9Y8X7W6V5U4T3S2"
        fake_sk = "sk-" + "AbCdEfGhIjKlMnOpQrStUvWxYz12"
        ph_sk = "sk-" + "xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
        ph_test = "sk-" + "test_1234567890abcdefghijklmn"
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p_bad = _write_skill(
                t, "bad/SKILL.md", "bad", "desc",
                f"Tokens: {fake_ghp} {fake_pat} {fake_aws} {fake_sk}",
            )
            p_ok = _write_skill(t, "ok/SKILL.md", "ok", "desc", f"Placeholders: {ph_sk} {ph_test}")
            warns_bad = scanner.load_skill(p_bad).warnings
            for expected in (
                "possible_secret_leak:github_token",
                "possible_secret_leak:github_pat",
                "possible_secret_leak:aws_access_key",
                "possible_secret_leak:api_key",
            ):
                self.assertIn(expected, warns_bad)
            # Secret values MUST NOT be echoed into warnings
            joined = " ".join(warns_bad)
            for raw_sec in (fake_ghp, fake_pat, fake_aws, fake_sk):
                self.assertNotIn(raw_sec, joined)
            warns_ok = scanner.load_skill(p_ok).warnings
            self.assertFalse(any(w.startswith("possible_secret_leak:") for w in warns_ok))


if __name__ == "__main__":
    unittest.main()
