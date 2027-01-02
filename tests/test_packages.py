"""Offline package checks and uncapped findings across all report formats."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from skill_audit import resources, scanner
from skill_audit.cli import _render_markdown
from skill_audit.visualizer import render_html_report

SRC = Path(__file__).resolve().parents[1] / "src"


class PackageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def skill(self, folder, body="", name="convert", description="Convert sheets"):
        entry = self.root / folder / "SKILL.md"
        entry.parent.mkdir(parents=True, exist_ok=True)
        text = f"---\nname: {name}\ndescription: {description}\n---\n\n{body}"
        entry.write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode())
        return entry

    def scan(self, fmt):
        cmd = [sys.executable, "-B", "-m", "skill_audit", "scan", str(self.root), "--format", fmt]
        env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONIOENCODING="utf-8")
        p = subprocess.run(cmd, env=env, capture_output=True, encoding="utf-8")
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout

    def test_same_instructions_different_scripts_and_missing_resource(self):
        entries = [self.skill(x, "See [run](scripts/run.py).") for x in ("a", "b", "c")]
        for i, entry in enumerate(entries):
            for folder in resources.RESOURCE_DIRS:
                base = entry.parent / folder / "nested"
                base.mkdir(parents=True)
                (base / "data.bin").write_bytes(b"\0\xff")
            if i < 2:
                (entry.parent / "scripts/run.py").write_text(f"raise RuntimeError({i})")
        (entries[1].parent / "assets/nested/data.bin").write_bytes(b"changed")
        data = json.loads(self.scan("json"))
        group = data["duplicate_groups"][0]
        self.assertTrue(group["identical_content"])
        package = group["package"]
        self.assertEqual(package["status"], "different")
        self.assertEqual(package["skipped"], [])
        assets, script = package["differences"]
        self.assertEqual(assets["path"], "assets/nested/data.bin")
        self.assertEqual(assets["copies"][0], assets["copies"][2])
        self.assertEqual(script["path"], "scripts/run.py")
        self.assertEqual(script["copies"][2], "missing")
        self.assertNotEqual(script["copies"][0], script["copies"][1])
        self.assertEqual(data["skills"][2]["warning_lines"]["broken_relative_link:scripts/run.py"], 6)
        for fmt in ("md", "html"):
            out = self.scan(fmt)
            self.assertIn("scripts/run.py", out)
            self.assertIn("#3 missing", out)
            self.assertIn("different", out)
            self.assertNotIn("RuntimeError", out)

    def test_identical_then_changed_then_partial(self):
        entries = [self.skill(x) for x in ("a", "b")]
        for entry in entries:
            (entry.parent / "agents").mkdir()
            (entry.parent / "agents/openai.yaml").write_bytes(b"same")
        self.assertEqual(resources.compare_packages(entries)["status"], "identical")
        with patch.object(resources, "_MAX_BYTES", 1):
            result = resources.compare_packages(entries)
            self.assertEqual(result["status"], "incomplete")
            self.assertTrue(all(s["reason"] == "byte_limit" for s in result["skipped"]))
        with patch.object(resources, "_MAX_ENTRIES", 2):
            self.assertEqual(resources.compare_packages(entries)["status"], "incomplete")
        entries[1].write_bytes(entries[1].read_bytes() + b"\n")
        self.assertEqual(resources.compare_packages(entries)["differences"][0]["path"], "SKILL.md")

    def test_unreadable_is_never_missing_or_identical(self):
        entries = [self.skill(x) for x in ("a", "b")]
        for entry in entries:
            (entry.parent / "assets").mkdir()
            (entry.parent / "assets/file.bin").write_bytes(b"same")
        original = Path.open

        def guarded(path, *args, **kwargs):
            if path == entries[1].parent / "assets/file.bin":
                raise PermissionError()
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", guarded):
            result = resources.compare_packages(entries)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["differences"], [])
        self.assertEqual(result["skipped"], [{"copy": 2, "path": "assets/file.bin", "reason": "unreadable"}])

    def test_hardlinked_entries_can_have_distinct_resources(self):
        a = self.skill("a")
        b = self.root / "b/SKILL.md"
        b.parent.mkdir()
        os.link(a, b)
        (a.parent / "references").mkdir()
        (a.parent / "references/guide.md").write_bytes(b"guide")
        result = resources.compare_packages([a, b])
        self.assertEqual(result["shared_entry_files"], [[1, 2]])
        self.assertEqual(result["status"], "different")

    def test_resource_directory_link_is_not_followed(self):
        entries = [self.skill(x) for x in ("a", "b")]
        target = self.root / "outside"
        target.mkdir()
        (target / "file.txt").write_bytes(b"private")
        try:
            (entries[0].parent / "assets").symlink_to(target, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Cannot create directory symlink on this host: {exc}")
        self.assertEqual(resources.check_reference(entries[0].parent, "assets/file.txt"), "unchecked")
        result = resources.compare_packages(entries)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["skipped"][0]["reason"], "link")
        self.assertNotIn("file.txt", str(result))

    @unittest.skipUnless(os.name == "nt", "Windows junction")
    def test_windows_junction_during_discovery_and_comparison(self):
        import _winapi

        a = self.skill("a", "See [guide](references/guide.md).")
        b = self.skill("b")
        outside = self.skill("outside", name="unrelated").parent
        junction = a.parent / "references"
        _winapi.CreateJunction(str(outside), str(junction))
        self.addCleanup(junction.rmdir)
        result = scanner.scan_skills([a.parent, b.parent])
        self.assertEqual(result["skill_count"], 2)
        self.assertIn("unchecked_reference:references/guide.md", result["skills"][0].warnings)
        package = result["duplicate_groups"][0]["package"]
        self.assertEqual(package["skipped"], [{"copy": 1, "path": "references", "reason": "link"}])
        self.assertEqual([item["path"] for item in package["differences"]], ["SKILL.md"])

    def test_only_local_references_and_inline_hints(self):
        entry = self.skill("demo", (
            "[plugin](plugin://example/sub) [tool](custom+v1:abc) [web](//example.org/path)\n"
            "Run `scripts/run.py`.\n"
            "Examples: `assets/not-bundled.png`\n"
            "[a](references/absent.md?user=PRIVATE#part) [b](assets/a%20b.pdf)\n"
            "~~~markdown\n[demo](not-real.md)\n~~~\n"
            "[outside](%2E%2E/other/file.md) [unc](%5C%5Chost/share)\n"
            "`[ignore](inline.md)`\n"
            "```\n`scripts/example.py`\n```"
        ))
        (entry.parent / "assets").mkdir()
        (entry.parent / "assets/a b.pdf").write_bytes(b"test")
        result = scanner.load_skill(entry)
        self.assertEqual(result.warning_lines, {
            "unresolved_inline_path:scripts/run.py": 7,
            "broken_relative_link:references/absent.md": 9,
            "unchecked_reference:%2E%2E/other/file.md": 13,
        })
        self.assertNotIn("PRIVATE", str(result.to_dict()))

    def test_all_warnings_outside_top_fifteen(self):
        for i in range(15):
            self.skill(str(i), name=f"large-{i}", description="Large catalog entry " * 4)
        self.skill("small", "\n".join(f"[x](assets/missing{i}.pdf)" for i in range(8)))
        for fmt in ("md", "html", "json"):
            output = self.scan(fmt)
            for i in range(8):
                self.assertIn(f"assets/missing{i}.pdf", output)
            if fmt != "json":
                self.assertIn("SKILL.md:13", output)
                self.assertLess(output.index("assets/missing7.pdf"), output.index("Top Skills"))

    def test_rendering_new_untrusted_fields(self):
        evil = "a|`[go](https://example.invalid)\n<img src=x onerror=1>"
        data = dict(skill_count=1, unique_skill_names=1, tokenizer="heuristic", total_resident_tokens=0,
                    total_body_tokens=0, duplicate_names=[], duplicate_groups=[
                        dict(name=evil, count=2, paths=[evil, "b"], identical_content=True,
                             package=dict(status="different", differences=[dict(path=evil, copies=["missing", "abc"])]))
                    ], skills=[dict(name="demo", path="a", resident_tokens=1, body_tokens=1,
                                    warnings=["broken_relative_link:" + evil])], collisions=[], verdicts=[])
        html = render_html_report(data)
        self.assertNotIn("<img ", html)
        md = _render_markdown(data)
        self.assertNotIn("<img ", md)
        try:
            from markdown_it import MarkdownIt
        except ImportError:
            return
        rendered = MarkdownIt("commonmark").enable("table").render(md)
        self.assertNotIn("<a ", rendered)
        self.assertNotIn("<img ", rendered)


if __name__ == "__main__":
    unittest.main()
