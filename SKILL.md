---
name: skill-audit
description: Audit installed Agent SKILL.md packs and optional local session transcripts to estimate resident vs on-demand token inventory, trigger collisions, duplicate names/reads, unobserved skills, and rule conflicts. Use when reviewing, organizing, or debugging overlapping Agent skills.
---

# skill-audit

Run read-only local health checks on the user's Agent `SKILL.md` directories. Never auto-delete or modify user skills.

## Workflow
1. Run the local CLI (purely offline by default — no data leaves the machine):
   ```bash
   python -m skill_audit scan <skills_dir> --logs <optional_logs_dir> --provider heuristic --format md
   ```
2. Review the output sections carefully:
   - **Inventory by source root**: estimated catalog vs on-demand body tokens (not a guaranteed single-turn bill).
   - **Duplicate skill name groups**: inspect exact paths and `identical_content` before removing duplicates.
   - **Log analysis status**: check whether status is `valid`, `insufficient_data`, or `not_analyzed`.
   - **Unobserved skills**: 0 loads in the scanned window does *not* imply safe deletion (rare safety/migration skills may simply not appear in short windows).
   - **Same-range duplicate reads / session co-occurrence**: verify context compaction or pipeline roles before treating as waste.
3. For optional semantic conflict checks (`--provider ollama` or `--provider openai`), only policy-rich excerpts are sent (never full chat logs or user code). Use `--review-mode debate` for independent Prosecutor/Defender/Judge review on ambiguous pairs.
4. Always present actionable findings as manual review recommendations (`resolve_conflict`, `manual_review`, or `keep_observe`).
