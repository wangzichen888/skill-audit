# skill-audit

A local-first **static linter + dynamic runtime profiler** for Agent `SKILL.md` packs.

As developers install dozens of skills from marketplaces, three real problems appear:
1. **Catalog bloat**: Even with lazy loading, every skill keeps its `name` + `description` resident on *every* turn.
2. **Trigger collisions & duplicate reads**: Overlapping descriptions cause agents to load the wrong skill or read multiple redundant skills in one session.
3. **Contradicting instructions**: Conflicting rules loaded together (e.g. *always ask* vs *fully autonomous*) degrade agent reliability.

`skill-audit` audits your local `skills/` directory (and optional local session logs) to measure **resident vs on-demand tokens**, catch **zombies & duplicate reads**, and classify suspect pairs into **`conflict` / `redundant` / `complementary`** with scope-aware evidence.

## How It Works

```mermaid
flowchart LR
    S["SKILL.md dirs"] --> A["Static Scanner<br/>(resident vs body tokens + TF-IDF overlap)"]
    L["Optional local logs<br/>(Antigravity / JSONL)"] --> P["Runtime Profiler<br/>(zombies, duplicate reads, co-loads)"]
    A -->|"Top-K suspect pairs only"| C["Conflict Classifier<br/>(heuristic / Ollama / OpenAI)"]
    P --> R["Audit Report (Markdown / JSON)"]
    C --> R
```

- **Local-first & privacy-safe**: Default scanning and log profiling run 100% offline in Python — no data leaves your machine. When using `--provider ollama` (e.g. local `qwen3:4b`), semantic conflict judging stays completely offline too. When using a cloud `--provider openai`, only short skill rule excerpts are sent (never full chat logs or user code).
- **Two-stage efficiency**: Only Top-K overlapping candidate pairs are sent to the semantic judge, saving ~90% of unnecessary LLM calls.
- **Dual format**: Works as a standalone Python CLI (`pyproject.toml`) **and** as a reusable Agent Skill ([SKILL.md](SKILL.md)).

## Real Scan Example (44 local `SKILL.md` files)

Tested read-only on a real local Antigravity skill setup (`44` skills discovered):
- **Resident catalog tokens (paid every turn)**: **`3,555 tokens`** (vs `89,035` total on-demand body tokens)
- **Duplicate skill names found**: `swarm` (×3), `twg-setup` (×2)
- **Bloated descriptions flagged**: `chrome-extensions` (`220 tok` resident / `6,337 tok` body), `modern-web-guidance` (`220 tok`), `plugin` (`160 tok` / `5,405 tok`)
- **Top trigger collision clusters**:
  - `hyperframes-to-invideo` ↔ `remotion-to-invideo` (score `0.792`, desc Jaccard `0.882`)
  - `higgsfield-to-invideo` ↔ `runway-to-invideo` (score `0.776`, desc Jaccard `0.867`)
  - `magnific-to-invideo` ↔ `runway-to-invideo` (score `0.773`, desc Jaccard `0.867`)

## Conflict Detector Benchmark (`benchmarks/skill_pairs.jsonl`, `n=20`)

The starter benchmark includes 7 `conflict`, 6 `redundant`, and 7 `complementary` pairs — including **scope-trap false-positive tests** (`p14`: read-only production DB vs auto-fix CSS; `p17`: skip tests in HTML prototype vs mandatory tests in backend auth).

| Detector | Model | n | Accuracy | Conflict Precision | Conflict Recall | Conflict FPR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `heuristic` (offline rules) | — | 20 | **80.0%** (16/20) | **77.8%** | **100.0%** | **15.4%** |
| `ollama` (local LLM judge) | `qwen3:4b` | 20 | **100.0%** (20/20) | **100.0%** | **100.0%** | **0.0%** |

*Honest note: `n=20` is a starter diagnostic set. Expanding to 100+ messy real-world GitHub skill pairs is the next priority to stress-test edge cases.*

## Quick Start

```bash
# Install locally (or run with PYTHONPATH=src)
uv pip install -e .

# 1. Pure offline scan + runtime profiling on sample logs
python -m skill_audit scan ./path/to/skills --logs examples/sample_sessions.jsonl --provider heuristic --format md

# 2. Scan with local Ollama semantic conflict judge (100% offline)
python -m skill_audit scan ./path/to/skills --provider ollama --model qwen3:4b --out reports/audit.md

# 3. Run the 20-pair conflict benchmark
python -m skill_audit eval --benchmark benchmarks/skill_pairs.jsonl --provider heuristic
python -m skill_audit eval --benchmark benchmarks/skill_pairs.jsonl --provider ollama --model qwen3:4b
```

### Generic Log Format (`.jsonl`)
```json
{"session_id": "demo_01", "skills_loaded": ["pdf-reader", "pdf-reader", "python-linter-check"]}
```
Antigravity `transcript.jsonl` files (containing `read_file` calls targeting `SKILL.md`) are also parsed automatically.

## Roadmap
- [x] Static `SKILL.md` scanner (resident vs on-demand tokens, TF-IDF + Jaccard trigger collision)
- [x] Dynamic transcript profiler (Antigravity + generic JSONL: zombies, duplicate reads, co-loads)
- [x] Two-stage conflict detector (`heuristic`, `ollama`, `openai`) + 20-pair benchmark
- [x] Verified on 44 real local skills (`3,555` resident tok/turn, real duplicate & collision clusters)
- [ ] Add log adapters for Claude Code & Codex session histories
- [ ] Expand labeled conflict benchmark from 20 to 100+ real-world GitHub skill pairs
