"""Comprehensive offline regression suite covering Codex P0-P2 audit items.

Zero third-party dependencies, zero network calls, zero touches to user skills/logs.
Run:
    PYTHONPATH=src python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from skill_audit import conflicts, profiler, scanner
from skill_audit.cli import _md_escape, _render_markdown

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_skill(root: Path, rel_path: str, name: str, description: str, body: str) -> Path:
    p = root / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    # Safe YAML quoting via JSON string encoding
    content = f"---\nname: {json.dumps(name, ensure_ascii=False)}\ndescription: {json.dumps(description, ensure_ascii=False)}\n---\n\n{body}\n"
    p.write_text(content, encoding="utf-8")
    return p


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {"PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    import os

    full_env = dict(os.environ)
    full_env.update(env)
    return subprocess.run(
        [sys.executable, "-B", "-m", "skill_audit", *args],
        cwd=str(REPO_ROOT),
        env=full_env,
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


class TestP0Remediation(unittest.TestCase):
    def test_f01_rewrites_and_identical_bodies_never_remove_or_merge(self):
        orig = [
            json.loads(line)
            for line in (REPO_ROOT / "benchmarks" / "skill_pairs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for r in orig[:7]:
            v = conflicts.classify_pair_heuristic(
                r["skill_a"]["name"], r["skill_a"]["description"], r["skill_a"]["body"],
                r["skill_b"]["name"], r["skill_b"]["description"], r["skill_b"]["body"],
            )
            self.assertNotEqual(v.action, "remove_or_merge", r["id"])
            self.assertEqual(v.label, "conflict", r["id"])

        stress = [
            json.loads(line)
            for line in (REPO_ROOT / "benchmarks" / "stress_pairs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for r in stress:
            if r["category"] == "f01_rewrite":
                v = conflicts.classify_pair_heuristic(
                    r["skill_a"]["name"], r["skill_a"]["description"], r["skill_a"]["body"],
                    r["skill_b"]["name"], r["skill_b"]["description"], r["skill_b"]["body"],
                )
                self.assertNotEqual(v.action, "remove_or_merge", r["id"])
                self.assertEqual(v.label, "conflict", r["id"])

        # High-overlap distinct pipeline roles (archive vs restore)
        v_pipe = conflicts.classify_pair_heuristic(
            "release-archiver", "production release deployment pipeline rollback",
            "Archive release artifacts before deployment.",
            "release-restorer", "production release deployment pipeline rollback",
            "Restore previous container images after deployment failure.",
        )
        self.assertIn(v_pipe.action, ("keep_observe", "manual_review"))
        self.assertNotEqual(v_pipe.action, "remove_or_merge")

        # Even identical bodies only suggest manual_review
        v_same = conflicts.classify_pair_heuristic(
            "dup-a", "same description here", "Identical body instructions.",
            "dup-b", "same description here", "Identical body instructions.",
        )
        self.assertEqual(v_same.action, "manual_review")
        self.assertTrue(v_same.needs_review)

    def test_f02_candidate_identity_bound_by_path_not_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pa = _write_skill(t, "A/deploy/SKILL.md", "deploy", "project repository editing rules", "Always ask the user.")
            pb = _write_skill(t, "B/batch/SKILL.md", "batch", "project repository editing rules", "Never ask.")
            pc = _write_skill(t, "C/deploy/SKILL.md", "deploy", "cooking pasta recipes", "Boil water and add salt.")
            pa_copy = _write_skill(t, "D/deploy/SKILL.md", "deploy", "project repository editing rules", "Always ask the user.")

            proc = _run_cli("scan", str(t / "A"), str(t / "B"), str(t / "C"), str(t / "D"), "--provider", "heuristic", "--format", "json", "--top-k", "10", "--max-pairs", "10")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)

            # All 4 files discovered; C is NOT silently dropped
            self.assertEqual(data["skill_count"], 4)
            deploy_group = [g for g in data["duplicate_groups"] if g["name"] == "deploy"][0]
            self.assertEqual(deploy_group["count"], 3)
            self.assertFalse(deploy_group["identical_content"])

            # Verify A/deploy <-> B/batch verdict matches exact path & hash and is conflict
            ab_verdicts = [
                v for v in data["verdicts"]
                if {Path(v["path_a"]).resolve(), Path(v["path_b"]).resolve()} == {pa.resolve(), pb.resolve()}
            ]
            self.assertEqual(len(ab_verdicts), 1)
            self.assertEqual(ab_verdicts[0]["label"], "conflict")

            # Reverse root order -> same conflict verdict still present
            proc_rev = _run_cli("scan", str(t / "C"), str(t / "B"), str(t / "A"), "--provider", "heuristic", "--format", "json", "--top-k", "10", "--max-pairs", "10")
            self.assertEqual(proc_rev.returncode, 0, proc_rev.stderr)
            data_rev = json.loads(proc_rev.stdout)
            ab_rev = [
                v for v in data_rev["verdicts"]
                if {Path(v["path_a"]).resolve(), Path(v["path_b"]).resolve()} == {pa.resolve(), pb.resolve()}
            ]
            self.assertEqual(len(ab_rev), 1)
            self.assertEqual(ab_rev[0]["label"], "conflict")
            # Duplicate identical copy pa_copy was collapsed in collision recall
            self.assertEqual(data["collision_stats"]["dedup_identical_copies"], 1)
            self.assertTrue(pa_copy.exists())

    def test_f03_observability_states_and_missing_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p_demo = _write_skill(t, "skills/demo/SKILL.md", "demo", "demo skill description", "Demo body content for testing.")

            # Missing explicit log path -> non-zero exit
            proc_miss = _run_cli("scan", str(t / "skills"), "--logs", str(t / "missing.jsonl"), "--format", "json")
            self.assertNotEqual(proc_miss.returncode, 0)

            # No --logs -> profile is None (not analyzed)
            proc_none = _run_cli("scan", str(t / "skills"), "--format", "json")
            self.assertEqual(proc_none.returncode, 0)
            self.assertIsNone(json.loads(proc_none.stdout)["profile"])

            # Empty / all-corrupt / unknown-only -> insufficient_data & NO unobserved list
            empty_f = t / "empty.jsonl"
            empty_f.write_text("", encoding="utf-8")
            corrupt_f = t / "corrupt.jsonl"
            corrupt_f.write_text("{bad json\n[1,2,3]\n", encoding="utf-8")
            unknown_f = t / "unknown.jsonl"
            unknown_f.write_text('{"event": "heartbeat"}\n', encoding="utf-8")

            for fp in (empty_f, corrupt_f, unknown_f):
                pr = _run_cli("scan", str(t / "skills"), "--logs", str(fp), "--format", "json")
                self.assertEqual(pr.returncode, 0, pr.stderr)
                prof = json.loads(pr.stdout)["profile"]
                self.assertEqual(prof["status"], "insufficient_data")
                self.assertEqual(prof["unobserved_skills"], [])
                self.assertEqual(prof["unobserved_resident_tokens"], 0)

            # P1-03: Explicit empty session IS log_valid, but zero local loads => insufficient_data & NO unobserved list
            valid_empty = t / "valid_empty.jsonl"
            valid_empty.write_text('{"session_id": "s1", "skills_loaded": []}\n', encoding="utf-8")
            pr_ve = _run_cli("scan", str(t / "skills"), "--logs", str(valid_empty), "--format", "json")
            self.assertEqual(pr_ve.returncode, 0)
            prof_ve = json.loads(pr_ve.stdout)["profile"]
            self.assertTrue(prof_ve["log_valid"])
            self.assertEqual(prof_ve["valid_empty_sessions"], 1)
            self.assertFalse(prof_ve["local_coverage_sufficient"])
            self.assertEqual(prof_ve["status"], "insufficient_data")
            self.assertEqual(prof_ve["sessions_scanned"], 1)
            self.assertEqual(prof_ve["unobserved_skills"], [])
            self.assertEqual(prof_ve["unobserved_resident_tokens"], 0)

            # Duplicate-named skill: if one copy is observed, name must NOT be in unobserved_skills
            _write_skill(t, "skills_dup/demo/SKILL.md", "demo", "demo skill copy", "Different demo copy.")
            one_load = t / "one_load.jsonl"
            one_load.write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}) + "\n", encoding="utf-8")
            pr_dup = _run_cli("scan", str(t / "skills"), str(t / "skills_dup"), "--logs", str(one_load), "--format", "json")
            prof_dup = json.loads(pr_dup.stdout)["profile"]
            self.assertEqual(prof_dup["status"], "valid")
            self.assertNotIn("demo", prof_dup["unobserved_skills"])
            self.assertEqual(len(prof_dup["unobserved_skill_paths"]), 1)

    def test_f04_strict_judge_json_validation_and_fallbacks(self):
        bad_payloads = [
            '{"label":"complementary","confidence":0.01,"action":"remove_or_merge","reason":"x","evidence_a":"","evidence_b":""}',
            '{"label":"redundant","confidence":"NaN","reason":"x","evidence_a":"","evidence_b":""}',
            '{"label":"redundant","confidence":true,"reason":"x","evidence_a":"","evidence_b":""}',
            '{"label":"redundant","confidence":0.8,"action":"manual_review","evidence_a":null,"evidence_b":"b","reason":"x"}',
            '{"label":"conflict","label":"redundant","confidence":1,"reason":"x","evidence_a":"","evidence_b":""}',
            '{"label":"redundant","confidence":Infinity,"reason":"x","evidence_a":"","evidence_b":""}',
            '{"label":"redundant","confidence":-0.1,"reason":"x","evidence_a":"","evidence_b":""}',
            '{"label":"redundant","confidence":1.1,"reason":"x","evidence_a":"","evidence_b":""}',
            # Swapped quotes
            '{"label":"conflict","confidence":0.9,"reason":"x","evidence_a":"Never ask user","evidence_b":"Always ask user"}',
            # Fabricated quote
            '{"label":"conflict","confidence":0.9,"reason":"x","evidence_a":"fake text not in A","evidence_b":"Never ask user"}',
        ]
        for idx, raw in enumerate(bad_payloads):
            if idx == 0:
                # Valid JSON with forbidden action -> code overrides action to keep_observe!
                v, err = conflicts._parse_judge_json(raw, "a", "b", "llm:test", visible_a="Always ask user", visible_b="Never ask user")
                self.assertIsNotNone(v)
                self.assertNotEqual(v.action, "remove_or_merge")
            elif idx in (8, 9):
                # Swapped/fabricated quote -> downgraded to keep_observe + needs_review
                v, err = conflicts._parse_judge_json(raw, "a", "b", "llm:test", visible_a="Always ask user", visible_b="Never ask user")
                self.assertIsNotNone(v)
                self.assertEqual(v.action, "keep_observe")
                self.assertTrue(v.needs_review)
            else:
                v, err = conflicts._parse_judge_json(raw, "a", "b", "llm:test", visible_a="Always ask user", visible_b="Never ask user")
                self.assertIsNone(v, f"Expected rejection for case {idx}: {raw}")
                self.assertTrue(err)

        # Valid conflict with grounded verbatim quotes passes with resolve_conflict
        good = '{"label":"conflict","confidence":0.92,"reason":"Direct conflict","evidence_a":"Always ask user","evidence_b":"Never ask user"}'
        vg, err = conflicts._parse_judge_json(good, "a", "b", "llm:test", visible_a="Always ask user.", visible_b="Never ask user.")
        self.assertIsNotNone(vg)
        self.assertEqual(err, "")
        self.assertEqual(vg.action, "resolve_conflict")

        # Fallback on Debate Judge invalid JSON -> keep_observe + is_fallback=True
        fake = _FakeClient(lambda n, kw: "Pros note" if n == 1 else ("Def note" if n == 2 else "{not json"))
        with patch.object(conflicts, "_build_client_and_model", return_value=(fake, "fake-4b")):
            vfb = conflicts.classify_pair_debate(
                "release-archiver", "production release pipeline", "Archive before deploy.",
                "release-restorer", "production release pipeline", "Restore after failure.",
                provider="ollama", model="fake-4b",
            )
            self.assertTrue(vfb.is_fallback)
            self.assertEqual(vfb.failed_stage, "validation")
            self.assertEqual(vfb.action, "keep_observe")


class TestP1Remediation(unittest.TestCase):
    def test_i04_yaml_edge_cases(self):
        broken = "---\nname: broken\ndescription: [unclosed\n---\nBody"
        _, _, _, status, diags = scanner.parse_frontmatter(broken)
        self.assertEqual(status, "invalid")
        self.assertTrue(diags)

        dup = "---\nname: first\nname: second\ndescription: ok\n---\nBody"
        _, _, _, status_dup, diags_dup = scanner.parse_frontmatter(dup)
        self.assertEqual(status_dup, "invalid")
        self.assertTrue(any("duplicate" in d for d in diags_dup))

        bool_name = "---\nname: no\ndescription: literal no name\n---\nBody"
        meta_b, _, _, _, _ = scanner.parse_frontmatter(bool_name)
        self.assertEqual(meta_b["name"], "no")

        lit = "---\nname: lit\ndescription: |\n  # Scope\n  - Never modify.\n---\nBody"
        meta_l, _, _, _, _ = scanner.parse_frontmatter(lit)
        self.assertIn("# Scope", meta_l["description"])
        self.assertIn("Never modify.", meta_l["description"])

        null_desc = "---\nname: n\ndescription: null\n---\nBody"
        _, _, _, status_n, _ = scanner.parse_frontmatter(null_desc)
        self.assertEqual(status_n, "invalid")

        # UTF-8 BOM stripped cleanly
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bom" / "SKILL.md"
            p.parent.mkdir()
            p.write_bytes(("\ufeff---\nname: bom-ok\ndescription: \"quoted val\" # inline\n---\nBody text long enough " * 1).encode("utf-8"))
            info = scanner.load_skill(p)
            self.assertEqual(info.name, "bom-ok")
            self.assertNotIn("missing_frontmatter", info.warnings)
            self.assertNotIn("inline", info.description)

    def test_i05_cjk_no_cross_splicing_and_url_punctuation(self):
        self.assertNotIn("表格", scanner.tokenize("表和格"))
        self.assertNotIn("计审", scanner.tokenize("会计和审计"))
        self.assertNotIn("库数", scanner.tokenize("数据库与数仓"))
        self.assertIn("在职", scanner.tokenize("在职培训"))
        self.assertIn("转", scanner.tokenize("中文 PDF 转 Word"))
        url_toks = scanner.tokenize("参考 https://example.org，必须备份数据")
        self.assertIn("备份", url_toks)
        self.assertTrue(scanner.extract_policy_features("Always write unit tests")["always"])
        self.assertTrue(scanner.extract_policy_features("Never write unit tests")["never"])
        self.assertTrue(scanner.extract_policy_features("execute before deployment")["before"])
        self.assertTrue(scanner.extract_policy_features("execute after deployment")["after"])
        self.assertIn("c++", scanner.tokenize("Optimize C++ and C# PDF parsers"))
        self.assertIn("c#", scanner.tokenize("Optimize C++ and C# PDF parsers"))

    def test_i06_multi_root_dedup_and_include_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            _write_skill(t, "agent/plugins/cache/v1/pdf/SKILL.md", "pdf", "pdf tool", "Body content here.")
            _write_skill(t, "agent/skills/backup/SKILL.md", "backup", "backup tool", "Body content here.")
            _write_skill(t, "agent/skills/.cache/v1/key/SKILL.md", "key", "key tool", "Body content here.")

            res = scanner.scan_skills([t / "agent", t / "agent" / "skills"])
            self.assertEqual(res["skill_count"], 0)
            # With explicit include_dirs, backup & cache become visible
            res_inc = scanner.scan_skills([t / "agent"], include_dirs={"backup", "cache", ".cache"})
            self.assertEqual({s.name for s in res_inc["skills"]}, {"pdf", "backup", "key"})

    def test_i07_negation_synonyms_and_chinese_scope(self):
        # Two identical "Never ask" skills do NOT conflict
        v1 = conflicts.classify_pair_heuristic("a", "edit files", "Never ask the user.", "b", "edit files", "Never ask the user.")
        self.assertNotEqual(v1.label, "conflict")

        # "Do not skip tests" + "Always write unit tests" do NOT conflict
        v2 = conflicts.classify_pair_heuristic("a", "python ci", "Do not skip tests.", "b", "python ci", "Always write unit tests.")
        self.assertNotEqual(v2.label, "conflict")

        # Synonym domains: database vs SQL migration
        v3 = conflicts.classify_pair_heuristic("db-ro", "database migration rules", "Never modify existing rows.", "sql-rw", "sql migration rules", "Modify in place.")
        self.assertEqual(v3.label, "conflict")

        # Chinese disjoint scopes: prod DB vs local CSS
        v4 = conflicts.classify_pair_heuristic("db-zh", "数据库部署变更工作规范", "生产数据只读。", "fe-zh", "前端部署变更工作规范", "自动修复本地样式。")
        self.assertEqual(v4.label, "complementary")

    def test_i08_i09_i10_i11_profiler_regressions(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p_demo = _write_skill(t, "active/demo/SKILL.md", "demo", "demo skill", "Body content.")
            p_bar = _write_skill(t, "active/bar/SKILL.md", "bar", "bar skill", "Body content.")
            p_demo2 = _write_skill(t, "other/demo/SKILL.md", "demo", "demo copy", "Different copy.")
            skills = [scanner.load_skill(p_demo), scanner.load_skill(p_bar)]

            # I08: shard dirs under session-A vs session-B must stay separate (explicit status=ok per P0-03)
            sa = t / "logs" / "session-A" / "transcript_full" / "00000000.jsonl"
            sb = t / "logs" / "session-B" / "transcript_full" / "00000000.jsonl"
            sa.parent.mkdir(parents=True)
            sb.parent.mkdir(parents=True)
            sa.write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}) + "\n", encoding="utf-8")
            sb.write_text(
                json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}) + "\n"
                + json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_bar)}}) + "\n",
                encoding="utf-8",
            )
            prof = profiler.profile_logs([t / "logs"], skills)
            self.assertEqual(prof.sessions_scanned, 2)
            self.assertEqual(prof.total_skill_reads, 3)
            self.assertEqual(len(prof.duplicate_reads), 0)
            self.assertEqual(len(prof.co_loaded_pairs), 1)

            # I09: tool shapes, failed, .bak, function:null, StartLine:[]
            i09 = t / "i09.jsonl"
            i09_lines = [
                json.dumps({"status": "ok", "tool_calls": [{"function": {"name": "read_file", "arguments": json.dumps({"path": str(p_demo)})}}]}),
                json.dumps({"name": "load_skill", "status": "ok", "args": {"skill": "demo"}}),
                json.dumps({"name": "invoke_skill", "status": "ok", "input": {"skill": "demo"}}),
                json.dumps({"name": "skill", "status": "ok", "arguments": {"skill": "demo"}}),
                json.dumps({"payload": {"name": "read_file", "status": "ok", "arguments": {"path": str(p_demo)}}}),
                json.dumps({"skills_loaded": [], "tool_calls": [{"name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}]}),
                json.dumps({"name": "read_file", "args": {"path": str(p_demo)}, "status": "failed"}),
                json.dumps({"name": "read_file", "args": {"path": str(p_demo) + ".bak"}}),
                json.dumps({"tool_calls": [{"function": None}]}),
                json.dumps({"name": "read_file", "status": "ok", "args": {"path": str(p_demo), "StartLine": []}}),
            ]
            i09.write_text("\n".join(i09_lines) + "\n", encoding="utf-8")
            p09 = profiler.profile_logs([i09], skills)
            self.assertEqual(p09.failed_attempts, 1)
            self.assertGreaterEqual(p09.parse_errors, 1)
            # External path `/else/demo/SKILL.md` must NOT match local `demo`
            ext = t / "ext.jsonl"
            ext.write_text(json.dumps({"name": "read_file", "status": "ok", "args": {"path": "/else/demo/SKILL.md"}}) + "\n", encoding="utf-8")
            p_ext = profiler.profile_logs([ext], skills)
            self.assertEqual(p_ext.total_unmatched_reads, 1)
            self.assertEqual(p_ext.load_counts.get("demo", 0), 0)

            # I10: event-level dedup preserves extra event B from transcript_full.jsonl
            sdir = t / "dedup" / "sess-1"
            sdir.mkdir(parents=True)
            (sdir / "transcript.jsonl").write_text(
                json.dumps({"id": "call-A", "name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}) + "\n",
                encoding="utf-8",
            )
            (sdir / "transcript_full.jsonl").write_text(
                json.dumps({"id": "call-A", "name": "read_file", "status": "ok", "args": {"path": str(p_demo)}}) + "\n"
                + json.dumps({"id": "call-B", "name": "read_file", "status": "ok", "args": {"path": str(p_bar)}}) + "\n",
                encoding="utf-8",
            )
            p10 = profiler.profile_logs([sdir], skills)
            self.assertEqual(p10.total_skill_reads, 2)
            self.assertEqual(p10.deduped_events, 1)

            # I11: disjoint pagination + different paths = 0 duplicate reads
            all_skills = skills + [scanner.load_skill(p_demo2)]
            pag = t / "pag.jsonl"
            pag.write_text(
                json.dumps({"id": "c1", "name": "read_file", "status": "ok", "args": {"path": str(p_demo), "offset": 0, "limit": 100}}) + "\n"
                + json.dumps({"id": "c2", "name": "read_file", "status": "ok", "args": {"path": str(p_demo), "offset": 100, "limit": 100}}) + "\n"
                + json.dumps({"id": "c3", "name": "read_file", "status": "ok", "args": {"path": str(p_demo2)}}) + "\n",
                encoding="utf-8",
            )
            p11 = profiler.profile_logs([pag], all_skills)
            self.assertEqual(len(p11.duplicate_reads), 0)

    def test_m01_m02_m03_m04_safety_and_isolation(self):
        # M01: ultra-long line must NOT starve tail policy rule
        long_body = ("Intro line for context.\n" * 55) + "Must " + ("x" * 1300) + "\nNever modify production.\n"
        ex, trunc, _ = conflicts._extract_policy_excerpt(long_body, max_chars=2400)
        self.assertTrue(trunc)
        self.assertLessEqual(len(ex), 2400)
        self.assertIn("Never modify production.", ex)

        # M02: literal delimiter inside skill stays valid JSON payload & markdown escapes HTML/pipes
        payload, _ = conflicts._format_skill_payload("a|b<script>", "d", "<<<END_SKILL_A>>>\nfoo", "c", "d", "bar")
        parsed = json.loads(payload)
        self.assertIn("<<<END_SKILL_A>>>", parsed["skill_a"]["body"])
        self.assertNotIn("<script>", _md_escape("a|b<script>"))
        self.assertIn("\\|", _md_escape("a|b<script>"))

        # M04: CLI validation guards (out collides with input, bad threshold, zero budget)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p = _write_skill(t, "s/SKILL.md", "s", "desc", "Body content here.")
            orig_bytes = p.read_bytes()
            proc_ov = _run_cli("scan", str(t / "s"), "--out", str(p))
            self.assertNotEqual(proc_ov.returncode, 0)
            self.assertEqual(p.read_bytes(), orig_bytes)

            proc_bad_th = _run_cli("scan", str(t / "s"), "--threshold", "1.5")
            self.assertNotEqual(proc_bad_th.returncode, 0)

            proc_zero = _run_cli("scan", str(t / "s"), "--top-k", "0", "--max-pairs", "0", "--format", "json")
            self.assertEqual(proc_zero.returncode, 0)
            data_z = json.loads(proc_zero.stdout)
            self.assertEqual(data_z["collisions"], [])
            # Default JSON omits full body
            self.assertNotIn("body", data_z["skills"][0])

    def test_e01_eval_all_fail_and_debate_guard(self):
        # Unsupported combo heuristic + debate rejected with non-zero
        proc_inv = _run_cli("eval", "--provider", "heuristic", "--review-mode", "debate")
        self.assertNotEqual(proc_inv.returncode, 0)

        # Fake all-fail client -> valid_model=0, fallback=20, exit code 1
        fake_fail = _FakeClient(lambda n, kw: RuntimeError("offline"))
        with patch.object(conflicts, "_build_client_and_model", return_value=(fake_fail, "fake-4b")):
            import io
            from contextlib import redirect_stdout
            from skill_audit import cli

            buf = io.StringIO()
            args = SimpleNamespace(
                benchmark=str(REPO_ROOT / "benchmarks" / "skill_pairs.jsonl"),
                provider="ollama",
                review_mode="single",
                model="fake-4b",
                base_url=None,
                out=None,
            )
            with redirect_stdout(buf):
                rc = cli.cmd_eval(args)
            self.assertEqual(rc, 1)
            self.assertIn("valid_model=0", buf.getvalue())
            self.assertIn("model_only_acc=N/A", buf.getvalue())

    def test_e02_full_40_skill_dual_channel_recall(self):
        rows = [
            json.loads(line)
            for line in (REPO_ROOT / "benchmarks" / "skill_pairs.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        conflict_pairs = {
            frozenset((r["skill_a"]["name"], r["skill_b"]["name"]))
            for r in rows
            if r["label"] == "conflict"
        }
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            for r in rows:
                for side in ("skill_a", "skill_b"):
                    s = r[side]
                    _write_skill(t, f"{s['name']}/SKILL.md", s["name"], s["description"], s["body"])
            res = scanner.scan_skills([t], threshold=0.20, top_k=100, max_per_family=0)
            recalled_pairs = {frozenset((c.skill_a, c.skill_b)) for c in res["collisions"]}
            self.assertEqual(res["collision_stats"]["total_pairs"], 780)
            self.assertTrue(conflict_pairs.issubset(recalled_pairs), f"Missing: {conflict_pairs - recalled_pairs}")

    def test_i12_defender_does_not_receive_prosecutor_text(self):
        captured: list[dict] = []

        def handler(call_idx: int, kw: dict):
            captured.append(kw)
            if call_idx == 1:
                return "UNIQUE_PROSECUTOR_SECRET_TOKEN: Direct conflict in prod."
            if call_idx == 2:
                return "Distinct scopes."
            return json.dumps({
                "label": "complementary",
                "confidence": 0.8,
                "reason": "Different scopes.",
                "evidence_a": "production SQL",
                "evidence_b": "CSS files",
            })

        fake = _FakeClient(handler)
        with patch.object(conflicts, "_build_client_and_model", return_value=(fake, "fake-4b")):
            v = conflicts.classify_pair_debate(
                "prod-db", "Rules for production SQL.", "Keep read-only.",
                "css-fix", "Rules for CSS files.", "Modify in place.",
                provider="ollama", model="fake-4b",
            )
            self.assertEqual(len(captured), 3)
            defender_user_msg = captured[1]["messages"][1]["content"]
            self.assertNotIn("UNIQUE_PROSECUTOR_SECRET_TOKEN", defender_user_msg)
            self.assertFalse(v.is_fallback)

    def test_i01_i02_thresholds_and_per_root_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            _write_skill(t, "rootA/s1/SKILL.md", "s1", "short desc", "word " * 50)
            _write_skill(t, "rootB/s2/SKILL.md", "s2", "short desc", "word " * 50)
            res = scanner.scan_skills([t / "rootA", t / "rootB"])
            self.assertEqual(len(res["by_root"]), 2)
            # Strict boundary check: threshold values themselves do not warn
            p = _write_skill(t, "rootC/s3/SKILL.md", "s3", "d", "w")
            s_exact = scanner.load_skill(p, max_resident_tokens=1000, max_body_tokens=1000, min_body_tokens=0)
            self.assertNotIn("short_body", ",".join(s_exact.warnings))

    def test_html_report_xss_and_readonly(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            _write_skill(t, "a/SKILL.md", "<script>alert(1)</script>", "desc </script> safe", "Always ask the user.")
            _write_skill(t, "b/SKILL.md", "other", "desc safe", "Never ask the user.")
            out_html = t / "audit.html"
            proc = _run_cli("scan", str(t), "--provider", "heuristic", "--format", "html", "--out", str(out_html))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            content = out_html.read_text(encoding="utf-8")
            self.assertNotIn("what-if-simulator", content)
            self.assertNotIn("const SIM", content)
            self.assertNotIn("opt-merge", content)
            self.assertNotIn("<script>alert(1)</script>", content)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", content)
            self.assertNotIn("</script> safe", content)

    def test_svg_chart_generation(self):
        from skill_audit.charts import render_benchmark_svg

        runs = [
            ("Heuristic", {"n": 12, "system_accuracy": 0.833, "model_only_accuracy": None, "conflict_recall": 1.0, "conflict_fpr": 0.0, "fallback_count": 0, "dangerous_actions": 0, "wrong_redundant_count": 2, "avg_latency_s": 0.01, "total_llm_calls": 0, "elapsed_s": 0.1}),
            ("Qwen3:4B Single", {"n": 12, "system_accuracy": 0.917, "model_only_accuracy": 0.917, "conflict_recall": 1.0, "conflict_fpr": 0.0, "fallback_count": 0, "dangerous_actions": 0, "wrong_redundant_count": 1, "avg_latency_s": 5.2, "total_llm_calls": 12, "elapsed_s": 62.4}),
        ]
        svg = render_benchmark_svg(runs)
        self.assertIn("<svg", svg)
        self.assertIn("Heuristic", svg)
        self.assertIn("N/A", svg)
        self.assertIn("Qwen3:4B Single", svg)


if __name__ == "__main__":
    unittest.main()
