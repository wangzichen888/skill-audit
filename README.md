# skill-audit

Find missing local resources and compare copies of Agent Skills across directories. This offline, read-only CLI checks `SKILL.md` metadata and shows which files differ between installations.

Version `0.3.0` requires **Python 3.10+** and has **zero mandatory third-party dependencies**.

## Install

```bash
git clone https://github.com/wangzichen888/skill-audit.git
cd skill-audit
python -m pip install .
```

To run from a source checkout without installing:

```bash
# Windows PowerShell
$env:PYTHONPATH = "src"
python -B -m skill_audit --version

# macOS / Linux
PYTHONPATH=src python3 -B -m skill_audit --version
```

## Quick Start

Scan the 5 bundled example skills (all have unique names, no logs or model services required):

```bash
skill-audit scan examples/skills
skill-audit scan examples/skills --format json
```

The summary shows separate counts for items to review, advisory notes and same-name groups. Open the findings first. Each rule lists all affected files even when the token ranking only shows 15. Without optional PyYAML, the fallback parser also adds a validation advisory.

## Comparing two installations

```bash
skill-audit scan ./project-skills ./global-skills
```

For example, suppose both copies of `convert` have the same instructions, but only the first contains the linked script. The report would include these lines (paths and hash abbreviated).

```text
### convert — package different (SKILL.md text same)
- #1 project-skills/convert/SKILL.md
- #2 global-skills/convert/SKILL.md
- scripts/run.py (missing in some copies) — #1 8cde…, #2 missing
```

Check the second installation against its source before replacing anything. Two packages can match and still share a broken link.

- **Comparison scope.** For same-name groups, the CLI compares file paths and bytes of `SKILL.md` and regular files under `scripts/`, `references/`, `assets/` and `agents/`. It skips `.git` and `__pycache__`. Empty directories, permissions, dependencies and other top-level files are outside this comparison. The scanner never runs packaged scripts.
- **Coverage.** Each copy has a 10,000-entry and 256 MiB comparison budget. Resource links, junctions, special files, unreadable files and budget limits produce explicit skips. A confirmed difference takes precedence over skips. Check both the status and the skipped list.
- **References.** Simple relative Markdown links in the body are checked within the package. Custom URI schemes, absolute targets and fenced examples are ignored. Parent paths and linked targets are unverified. A missing literal inline path such as `scripts/run.py` is advisory because it may describe a generated file. These checks do not parse arbitrary commands or resolve all Markdown syntax.
- **JSON.** `duplicate_groups[].identical_content` still compares normalized entry text. Use `package.status` (`identical`, `different` or `incomplete`) for the scoped byte comparison. `package.differences[].copies` follows the group’s `paths` order and contains SHA-256 hashes, `missing` or `unchecked`. `package.skipped` and `package.shared_entry_files` use one-based copy numbers. Each skill's `warning_lines` maps distinct body warnings to their first physical line.
- **Privacy.** JSON omits full bodies by default (`--include-body` opts in). Reports contain local paths and metadata. Review them before sharing.

## What the Core CLI Does

- **Multi-root inventory**: scans one or more directories while skipping common backup, cache, and marketplace folders by default (override with `--include-backups` or `--include-dir`).
- **Duplicate copy comparison**: groups same-name entries, identifies shared entry files and compares bundled resources separately from the instructions.
- **Metadata & hygiene diagnostics**: checks YAML frontmatter, duplicate keys, missing `name` or `description`, configurable length warnings (`120` / `2500` / `40`), broken relative Markdown links, hardcoded personal home paths, and high-confidence secret leaks (without echoing usernames or secret values).
- **Safe read-only outputs**: Markdown (`--format md`, default) and JSON (`--format json`) to stdout or `--out`. Input overwrite protection blocks writing over any input file, any existing file inside protected input directories (including excluded subdirectories like `backup/`), existing directories, and hardlinks, failing closed on identity-check errors.
- **Default offline behavior**: default `--tokenizer heuristic` performs pure-local token estimation with zero downloads; default `--provider none` lists candidate pairs without calling any classifier or model.

## Optional & Experimental Features

All entries below are kept for compatibility and are **not** required for static inventory:

- **Heuristic conflict review (`--provider heuristic`)**: optional local rule-based review on selected candidates (default `--provider none` still computes candidates but emits no `verdicts`).
- **Standalone HTML viewer (`--format html`)**: single-file, zero-CDN read-only report for browsing inventory and candidates locally.
- **Dynamic JSONL log profiling (`--logs <path>`)**: experimental observation of read attempts, call-level status correlation, duplicate reads, and coverage gaps. Log schemas vary across agents.
- **Single-pass LLM review (`--provider ollama` or `--provider openai`)**: strictly opt-in (`pip install ".[llm]"`). **Payload disclosure:** sends `name`, `description` (up to `600` chars), and body excerpts (up to `2400` chars); **for short skills under `2400` characters, the full skill body is sent to the configured endpoint.**
- **Frozen / experimental**: `--review-mode debate` is retained only for historical traceability and is not recommended.
- **Optional `PyYAML` & `tiktoken`**: `pip install ".[yaml]"` enables strict PyYAML parsing; `pip install ".[tiktoken]"` allows opt-in `--tokenizer tiktoken` only when a local cache directory is already populated.
- **Developer utilities**: `skill-audit eval` runs heuristic or LLM evaluations on JSONL benchmarks; `python -m skill_audit.charts` renders grouped SVG comparison charts from eval JSON files.

## Scope & Limitations

- **Discovered != enabled**: files found on disk may include disabled plugins, archives, or workspace-scoped skills not active in your current session.
- **Estimated tokens != bill**: length estimates are rough inventory figures across discovered roots, not a guaranteed single-turn prompt cost or savings forecast.
- **Zero reads != safe to delete**: rare safety, recovery, or migration skills may not appear in a short log window.
- **Candidates have false positives and false negatives**: text overlap and opposing-policy recall are sorting heuristics, not definitive conflict judgments. Heuristic verdicts only emit `resolve_conflict`, `manual_review`, or `keep_observe` — never automatic deletion or merging.
- **Small pre-paired diagnostic tests**: `benchmarks/skill_pairs.jsonl` (`18/20` heuristic) and `benchmarks/stress_pairs.jsonl` (`10/12` heuristic, `0` dangerous actions) evaluate pre-paired synthetic cases only and do **not** measure full-directory candidate screening or real-world accuracy. See [docs/assets/benchmark_comparison.svg](docs/assets/benchmark_comparison.svg) for an archived historical reference chart.
- **Other known limits**: multi-line YAML `description` line mapping may be offset; non-adjacent negations exceed simple regex rules; Markdown escaping keeps literal backslashes on Windows paths for CommonMark safety. Primarily tested on Windows (CP936 and UTF-8); Linux runtime testing, non-elevated Windows symlinks, and installed `tiktoken` cold/warm caches are not yet verified.

## Testing

GitHub Actions (`.github/workflows/ci.yml`) runs the offline test suite and an isolated install smoke test across **Ubuntu, macOS, and Windows** on Python **3.10, 3.12, and 3.13**.

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -v
```

On Windows, verify both default CP936 and UTF-8 modes:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -X utf8=0 -B -m unittest discover -s tests -v
python -X utf8 -B -m unittest discover -s tests -v
```

## License

MIT License. See [LICENSE](LICENSE) for full terms.
