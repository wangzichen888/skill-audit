---
name: skill-audit
description: Check Agent Skills for missing local resources, compare same-name packages across installations and review SKILL.md metadata offline.
---

# skill-audit (`0.3.0`)

Run offline, read-only inventory checks on Agent `SKILL.md` directories. Never auto-delete, modify, or overwrite user skills or logs.

## Workflow
1. Run the core static scan (zero network calls, heuristic tokenizer, `--provider none` by default):
   ```bash
   skill-audit scan <skills_dir>
   skill-audit scan <skills_dir> --format json
   ```
   Optional extras: pass `--provider heuristic` for local rule-based verdicts, or `--logs <logs_dir>` for experimental JSONL log profiling.
2. Review output carefully:
   - **Discovered != enabled**: directory counts include any `SKILL.md` outside excluded backup/cache folders, not necessarily active runtime skills.
   - **Findings**: start with Review, then check Advisory. Use `warning_lines` to locate body warnings. An inline path may be an example or a generated output.
   - **Duplicate groups**: `identical_content` covers normalized SKILL.md text only. Inspect `package.status`, `differences` and `skipped` alongside the numbered paths. Byte comparisons cover the entry and files in scripts, references, assets and agents. Matching packages may both have missing dependencies.
   - **Token estimates != bill**: catalog and body estimates are inventory figures, not guaranteed prompt costs or savings forecasts.
   - **Candidates & verdicts**: heuristics have both false positives and false negatives; actions (`resolve_conflict`, `manual_review`, `keep_observe`) require human review.
   - **Zero reads != safe to delete**: when using experimental `--logs`, verify `local_coverage_sufficient` and never treat 0 observed reads as deletion advice.
3. Optional single-pass LLM review (`--provider ollama` or `--provider openai`) is strictly opt-in and sends `name`, `description` (up to `600` chars), and body excerpts (up to `2400` chars) — **for short skills under `2400` characters, the full body is sent**. `--review-mode debate` is frozen/experimental.
