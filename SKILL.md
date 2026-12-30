---
name: skill-audit
description: Lightweight read-only offline CLI for auditing Agent SKILL.md collections, detecting duplicate copies, inspecting token inventory, and surfacing potential instruction conflicts.
---

# skill-audit (Early Preview `0.2.0`)

Run read-only local health checks on Agent `SKILL.md` directories. Never auto-delete, modify, or overwrite user skills or logs.

## Workflow
1. Run the offline CLI (zero network calls, heuristic tokenizer by default):
   ```bash
   python -B -m skill_audit scan <skills_dir> --provider heuristic --format md
   ```
   Optional experimental log profiling: append `--logs <logs_dir>`.
2. Review output sections carefully:
   - **Inventory by source root**: estimated catalog vs on-demand body tokens (discovered file count != registered/active skills; not a guaranteed single-turn bill).
   - **Duplicate skill name groups**: inspect exact paths, content hashes, and `identical_content` before making manual changes.
   - **Log analysis status (experimental)**: verify `local_coverage_sufficient` and `coverage_warning`. Zero confirmed local reads suppresses `unobserved_skills`.
   - **Unobserved skills**: 0 loads in a short window never implies a skill is safe to delete.
   - **Candidates & verdicts**: `resolve_conflict`, `manual_review`, and `keep_observe` are inspection aids with physical line numbers where available — not token-saving predictions or automated removal advice.
3. Optional single-pass LLM review (`--provider ollama` or `--provider openai`) is strictly opt-in. It sends `name`, `description` (up to `600` chars), and body excerpts (up to `2400` chars) — **for short skills, the entire skill body is sent**. `--review-mode debate` is frozen/experimental and not recommended.
