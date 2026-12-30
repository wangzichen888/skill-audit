# skill-audit

> **Early Preview / Experimental (`v0.2.0`)** — A lightweight, local-first CLI for auditing Agent `SKILL.md` collections, detecting duplicate copies, inspecting token inventory, and surfacing potential instruction conflicts.

`skill-audit` helps you inventory dozens or hundreds of `SKILL.md` files offline, spot identical and diverging same-name copies across directories, check frontmatter hygiene, and narrow down pairs that deserve manual conflict review — without modifying your files or making network calls.

*Note: `skill-audit` does **not** automatically optimize agents, guarantee reduced runtime token bills, or decide which skills are safe to delete. Discovered file counts do not necessarily equal registered or active runtime skills.*

## When to Use It

- You installed many Agent Skills from different sources and want one local inventory.
- You maintain multiple skill directories (global, plugin, workspace) and want to find duplicate names or diverging copies.
- You want to inspect description sizes, missing YAML fields, and candidate instruction conflicts before reviewing them manually.
- You want deterministic, machine-readable JSON or Markdown output for another script or AI agent.

## Core Features

- **Multi-root discovery & filtering**: scans one or more directories while skipping common backup, cache, and marketplace directories by default (configurable with `--include-backups` / `--include-dir`).
- **Frontmatter & field diagnostics**: checks YAML parsing, duplicate keys, missing `name`/`description`, and physical line offsets (optional strict `PyYAML` support).
- **Duplicate copy detection**: groups same-name skills across paths, reports content hashes, and separates `identical_content: true` copies from diverging versions.
- **Per-root token inventory**: estimates resident catalog (`name` + `description`) and on-demand body sizes with configurable warning thresholds (`120` / `2500` / `40` by default). Uses pure-local heuristic estimation by default.
- **Dual-channel conflict candidate recall**: pairs bilingual (English/Chinese) text similarity with opposing-policy hints, outputting verbatim quotes and physical source line references where available.
- **Safe read-only outputs**: Markdown, JSON (omits full `SKILL.md` bodies unless `--include-body`), and a standalone read-only HTML viewer.
- **Overwrite protection**: refuses to overwrite any input file, any existing file inside protected input directories (including excluded subdirectories like `backup/`), existing directories, or hardlinks, failing closed on identity-check errors.

## Installation

Requires **Python 3.10+**. The core CLI has **zero mandatory third-party dependencies**.

### Install from source checkout (wheel / editable)

```bash
git clone https://github.com/wangzichen888/skill-audit.git
cd skill-audit
python -m pip install .
```

### Run directly from source (no install required)

```bash
# Windows PowerShell
$env:PYTHONPATH = "src"
python -B -m skill_audit --version

# macOS / Linux
PYTHONPATH=src python3 -B -m skill_audit --version
```

### Optional extras

```bash
python -m pip install ".[yaml]"      # Strict PyYAML frontmatter parsing
python -m pip install ".[tiktoken]"  # Opt-in cl100k_base counting (local cache only)
python -m pip install ".[llm]"       # Opt-in single-pass LLM review (ollama / openai-compatible)
```

## Quick Start (3 Minutes, Bundled Examples)

The repository includes 5 sanitized example skills under `examples/skills/` and a matching sample log at `examples/sample_sessions.jsonl`.

### After installing (`skill-audit` command)

```bash
# Check version and help
skill-audit --version
skill-audit scan --help

# 1. Markdown report (offline, heuristic baseline)
skill-audit scan examples/skills --logs examples/sample_sessions.jsonl --provider heuristic --format md

# 2. Machine-readable JSON report
skill-audit scan examples/skills --logs examples/sample_sessions.jsonl --provider heuristic --format json

# 3. Standalone read-only HTML viewer (saved outside input dirs)
skill-audit scan examples/skills --logs examples/sample_sessions.jsonl --provider heuristic --format html --out audit.html
```

### From a source checkout without installing

Replace `skill-audit` with `python -B -m skill_audit` (with `PYTHONPATH=src` set).

## Example Output

Actual output from `python -B -m skill_audit scan examples/skills --logs examples/sample_sessions.jsonl --provider heuristic --format md`:

```markdown
# Skill Audit Report

## Summary
- **Discovered skill files**: `5` (unique names: `5`, tokenizer: `heuristic`)
- **Estimated resident catalog inventory**: `106` tok (sum across discovered roots — NOT a guaranteed single-turn bill)
- **Estimated on-demand body inventory**: `149` tok
- **Thresholds**: collision=`0.2`, resident>`120`, body>`2500` / <`40`
- **Candidate funnel**: `10` pairs -> `1` recalled (text=`1`, policy=`1`) -> `1` selected (family_capped=`0`, top_k_capped=`0`)
- **Log analysis status**: `valid` (sessions_with_events=`4`, skill_reads=`9`, deduped_events=`0`, skipped_shadow_logs=`0`, failed_attempts=`0`, unconfirmed=`0`, orphan_results=`0`, status_conflicts=`0`, ambiguous_reads=`0`)
- **Unobserved skill files**: `0` / `5` (unobserved unique names: `0`, resident inventory: `0` tok — never auto-delete based on 0 loads)
- **Same-range duplicate reads**: `1`

## Top Skills by Resident Catalog Cost
| Skill | Resident Tok | Body Tok | Loads (by path) | Warnings |
| :--- | ---: | ---: | ---: | :--- |
| `conventional-commits` | 24 | 32 | 1 | short\_body\(32tok&lt;40\) |
| `python-linter-check` | 23 | 29 | 2 | short\_body\(29tok&lt;40\) |
| `git-commit-helper` | 22 | 30 | 2 | short\_body\(30tok&lt;40\) |
| `paper-pdf-digest` | 20 | 29 | 1 | short\_body\(29tok&lt;40\) |
| `pdf-reader` | 17 | 29 | 3 | short\_body\(29tok&lt;40\) |

## Candidate Pairs (Text Overlap + Opposing Policy Recall)
| Pair | Score | Channels | Desc Cos | Desc Jac | Shared Keywords |
| :--- | ---: | :--- | ---: | ---: | :--- |
| `conventional-commits` <-> `git-commit-helper` | 0.273 | `text_overlap,opposing_policy` | 0.276 | 0.214 | commit, git, messages |

## Semantic Conflict / Redundancy Verdicts
| Pair | Verdict | Action | Conf | Method | Evidence | Reason |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| <code>conventional-commits</code> <-> <code>git-commit-helper</code> | **`conflict`** | `resolve_conflict` | 0.72 | <code>heuristic</code> | grounded (A:L6 B:L3,L6) | Opposing confirmation\_policy directives in overlapping scope |
```

## Output Formats

| Format | Flag | Purpose |
| :--- | :--- | :--- |
| Markdown | `--format md` (default) | Human-readable summary, duplicate groups, top catalog entries, candidates, verdicts, and optional log notes. |
| JSON | `--format json` | Structured output for scripts and agents. Omits full `SKILL.md` bodies unless `--include-body` is explicitly passed. |
| HTML | `--format html` | Single-file, zero-CDN read-only report viewer for local browsing. No savings simulator or removal toggles. |

Actions emitted by verdicts are strictly `resolve_conflict`, `manual_review`, or `keep_observe` — never automatic deletion or merging.

## Experimental & Optional Features

The following features are **experimental** and not required for core static auditing:

- **Dynamic JSONL log profiling (`--logs`)**: correlates tool requests and status receipts, separates `valid` log structure from `local_coverage_sufficient`, and suppresses `unobserved_skills` when zero confirmed local reads are present. Log schemas vary across agents, so treat counts as observational hints.
- **Single-pass LLM semantic review (`--provider ollama` or `--provider openai`)**: strictly opt-in. **Payload disclosure:** `skill-audit` sends `name`, `description`, and body excerpts (capped at `2400` chars per skill body and `600` chars per description). **For short skills under `2400` characters, the entire skill body is sent to the configured endpoint.** Review your endpoint privacy terms before using remote APIs.
- **Optional `tiktoken` counting (`--tokenizer tiktoken`)**: only attempts to load `cl100k_base` when explicitly requested **and** a local cache directory already contains data. Default scanning always uses local `heuristic` estimation with zero network calls.
- **Frozen / experimental**: `--review-mode debate` is retained only for historical comparison and is not recommended for regular use.
- **Developer utilities**: `python -m skill_audit eval` evaluates heuristic/LLM detectors on JSONL benchmarks; `python -m skill_audit.charts` renders grouped SVG comparison charts from eval JSON files.

## Benchmarks (Small Diagnostic Sets)

Current heuristic baselines run with `python -B -m skill_audit eval`:

| Benchmark | Pairs (`n`) | System Acc | Quote Matched | Conflict Prec / Rec / FPR | Dangerous Actions |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `benchmarks/skill_pairs.jsonl` | 20 | 90.0% (18/20) | 7/7 (`not_provided`: 13) | 100.0% / 100.0% / 0.0% | 0 |
| `benchmarks/stress_pairs.jsonl` | 12 | 83.3% (10/12) | 8/8 (`not_provided`: 4) | 100.0% / 100.0% / 0.0% | 0 |

*Limitations:* Both sets are small synthetic diagnostic benchmarks (`stress_pairs.jsonl` contains 7 rewrites and 0 redundant positives; 2 complementary pairs are currently mislabeled `redundant` by the heuristic overlap rule). Do not treat these numbers as real-world population accuracy. An archived historical SVG comparison is kept at [docs/assets/benchmark_comparison.svg](docs/assets/benchmark_comparison.svg) for reference only.

## Privacy & Local Execution

- Default scanning, profiling, Markdown/JSON/HTML generation, and `eval --provider heuristic` run **100% locally and offline** with Python stdlib.
- No telemetry, no external CDNs, no automatic downloads, and no writes to your skill directories or logs.
- Optional LLM review is never invoked unless you explicitly pass `--provider ollama` or `--provider openai`.

## Known Limitations

- **Multi-line YAML descriptions**: physical line mapping for quotes inside folded/literal multi-line YAML `description` blocks may be offset.
- **Non-adjacent negations & complex semantics**: heuristic rules cover common English/Chinese opposing policy phrases and direct negations, not general natural-language reasoning.
- **External path duplicate reads**: duplicate-read counts on unmatched external paths are observational hints only.
- **Markdown escaping on Windows paths**: defensive escaping for CommonMark safety can render backslashes/punctuation literally in prose cells.
- **Platform & optional-dependency verification**: tested primarily on Windows (CP936 and UTF-8 modes). Real Linux runtime testing, Windows symlink creation (without elevated privileges), and installed `tiktoken` cold/warm cache verification are not yet completed.
- **No automatic conflict resolution or savings prediction**: findings require human review.

## Roadmap (Feedback-Driven)

1. Gather real-world usage feedback on static inventory and duplicate reporting.
2. Expand real, anonymized agent log fixtures only where users actively need dynamic profiling.
3. Improve multi-line YAML line mapping and Markdown readability based on reported issues.
4. Decide on formal licensing and PyPI packaging once the CLI interface stabilizes.

## Testing & Contributing

Run the offline test suite (no third-party dependencies or network required):

```bash
# Source checkout
PYTHONPATH=src python -B -m unittest discover -s tests -v

# On Windows (verify both CP936 and UTF-8)
python -X utf8=0 -B -m unittest discover -s tests -v
python -X utf8 -B -m unittest discover -s tests -v
```

Please open an issue with a minimal sanitized `SKILL.md` or JSONL sample before proposing larger changes. Keep changes focused, preserve offline stdlib compatibility for the core CLI, and do not commit private logs or API keys.

## License

No `LICENSE` file is bundled in this early preview repository yet. Please contact the maintainer before redistributing or incorporating this code into other projects.
