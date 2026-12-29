# skill-audit

A read-only, local-first **static linter + dynamic runtime profiler** for Agent `SKILL.md` packs.

As developers install dozens of skills from marketplaces, three practical problems appear:
1. **Catalog bloat**: Even with lazy loading, each registered skill keeps its `name` + `description` resident in the prompt catalog.
2. **Trigger collisions & duplicate copies**: Overlapping descriptions and same-name copies across plugin folders make selection noisier and can trigger duplicate loads.
3. **Rule conflicts**: Contradicting instructions loaded together (e.g. *always ask* vs *fully autonomous* on the same target) reduce agent reliability.

`skill-audit` audits local `skills/` directories (and optional JSONL session logs) to produce **per-root token inventory**, **dual-channel candidate recall** (text overlap + opposing policy hints), **event-deduplicated log observations**, and **grounded conflict review** (`heuristic`, single-pass LLM, or independent Stage 3 Prosecutor/Defender/Judge debate).

## Architecture

```mermaid
flowchart LR
    S["SKILL.md roots"] --> A["Stage 1: Static Scanner<br/>(BOM/YAML, CJK 2-gram, dual-channel recall)"]
    L["Optional local JSONL logs"] --> P["Stage 2: Runtime Profiler<br/>(valid vs insufficient_data, event dedup, spans)"]
    A -->|"Top-K by canonical path"| C["Stage 3: Conflict Review<br/>(heuristic / LLM / independent debate)"]
    P --> R["Read-Only Report (MD / JSON)"]
    C --> R
```

- **Read-only & local-first**: Default scanning and log profiling run 100% offline with Python stdlib — zero network calls and no automatic deletion of user skills.
- **No silent overwrites or disguised fallbacks**: `--out` refuses to overwrite any input path; strict JSON validation rejects duplicate keys, `NaN`/`Infinity`, booleans as confidence, and swapped/fabricated quotes; all LLM/SDK failures downgrade explicitly to `is_fallback=true` + `keep_observe`.
- **Safe action separation**: Similarity alone never emits destructive `remove_or_merge` suggestions. Actions are strictly `resolve_conflict`, `manual_review`, or `keep_observe`.

## Installation (Clean Environment)

```bash
# Core offline CLI (zero mandatory third-party deps)
python -m pip install -e .

# Optional extras
python -m pip install -e ".[yaml]"      # Strict PyYAML frontmatter parsing
python -m pip install -e ".[tiktoken]"  # Cached cl100k_base token counting
python -m pip install -e ".[llm]"       # Ollama / OpenAI-compatible judge
python -m pip install -e ".[all]"
```

## Quick Start

```bash
# 1. Pure offline scan + sample log profile
PYTHONPATH=src python -m skill_audit scan ./path/to/skills --logs examples/sample_sessions.jsonl --provider heuristic --format md

# 2. Scan with local Ollama semantic judge (100% offline)
PYTHONPATH=src python -m skill_audit scan ./path/to/skills --provider ollama --model qwen3:4b --review-mode debate --out reports/audit.md

# 3. Run the offline regression suite (no LLM or private logs required)
PYTHONPATH=src python -m unittest discover -s tests -v

# 4. Evaluate on the original 20-pair diagnostic set
PYTHONPATH=src python -m skill_audit eval --benchmark benchmarks/skill_pairs.jsonl --provider heuristic
```

## Benchmark History (Kept Strictly Separate)

| Version | Detector | Set | n | Accuracy | Conflict Prec / Rec / FPR | Notes |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Historical v0.1 | `heuristic` | `skill_pairs.jsonl` | 20 | 80.0% (16/20) | 77.8% / 100.0% / 15.4% | Pre-scope-gating |
| Historical v0.1 | `ollama/qwen3:4b` (single) | `skill_pairs.jsonl` | 20 | 100.0% (20/20) | 100.0% / 100.0% / 0.0% | Historical single-pass run (circular starter set) |
| Audit baseline | `heuristic` | `skill_pairs.jsonl` | 20 | 90.0% (18/20) | 100.0% / 100.0% / 0.0% | Missed `p08`/`p13`; F01 rewrites broke 7/7 |
| **Current v0.2** | `heuristic` | `skill_pairs.jsonl` | 20 | **90.0%** (18/20) | **100.0% / 100.0% / 0.0%** | **0 `remove_or_merge` actions**; verified via unit + CLI tests |

*Honest limitation*: `benchmarks/skill_pairs.jsonl` (`n=20`) is a small, English-only starter diagnostic set. Real-world holdout evaluation with live `qwen3:4b` Single vs Debate on `n=100+` independent pairs (`E03`) has not been executed yet.

## Privacy & Output Safety
- Default JSON output omits full `SKILL.md` bodies unless `--include-body` is explicitly passed.
- Markdown tables escape `|`, `` ` ``, newlines, and HTML brackets in untrusted skill content.
- `unobserved_skills` reflects 0 loads in the scanned window only — never a claim that a skill is safe to delete.
