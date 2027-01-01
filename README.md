# skill-audit

An offline, read-only CLI for listing Agent Skills, comparing same-name copies, and checking `SKILL.md` metadata across directories.

Version `0.2.1` requires **Python 3.10+** and has **zero mandatory third-party dependencies**.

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

Actual output from `skill-audit scan examples/skills`:

```markdown
# Skill Audit Report

## Summary
- **Discovered skill files**: `5` (unique names: `5`, tokenizer: `heuristic`)
- **Estimated resident catalog inventory**: `106` tok (sum across discovered roots — NOT a guaranteed single-turn bill)
- **Estimated on-demand body inventory**: `149` tok
- **Thresholds**: collision=`0.2`, resident>`120`, body>`2500` / <`40`
- **Candidate funnel**: `10` pairs -> `1` recalled (text=`1`, policy=`1`) -> `1` selected (family_capped=`0`, top_k_capped=`0`)
- **Log analysis status**: `not_analyzed` (`--logs` not provided)

## Top Skills by Resident Catalog Cost
| Skill | Resident Tok | Body Tok | Loads (by path) | Warnings |
| :--- | ---: | ---: | ---: | :--- |
| `conventional-commits` | 24 | 32 | - | short\_body\(32tok&lt;40\) |
| `python-linter-check` | 23 | 29 | - | short\_body\(29tok&lt;40\) |
| `git-commit-helper` | 22 | 30 | - | short\_body\(30tok&lt;40\) |
| `paper-pdf-digest` | 20 | 29 | - | short\_body\(29tok&lt;40\) |
| `pdf-reader` | 17 | 29 | - | short\_body\(29tok&lt;40\) |

## Candidate Pairs (Text Overlap + Opposing Policy Recall)
| Pair | Score | Channels | Desc Cos | Desc Jac | Shared Keywords |
| :--- | ---: | :--- | ---: | ---: | :--- |
| `conventional-commits` <-> `git-commit-helper` | 0.273 | `text_overlap,opposing_policy` | 0.276 | 0.214 | git, commit, messages |
```

With `--format json`, the default output omits full `SKILL.md` bodies (pass `--include-body` to include them).

## What the Core CLI Does

- **Multi-root inventory**: scans one or more directories while skipping common backup, cache, and marketplace folders by default (override with `--include-backups` or `--include-dir`).
- **Duplicate copy comparison**: groups same-name `SKILL.md` files across paths with content hashes and reports `identical_content: true` vs diverging copies.
- **Metadata diagnostics**: checks YAML frontmatter, duplicate keys, missing `name` or `description`, and configurable length warnings (`120` / `2500` / `40`).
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
