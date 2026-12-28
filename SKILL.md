---
name: skill-audit
description: Audit installed Agent SKILL.md packs and optional local session transcripts to measure resident vs on-demand token bloat, trigger collisions, zombie skills, duplicate reads, and semantic rule conflicts. Use when cleaning up, optimizing, or debugging overlapping Agent skills.
---

# skill-audit

Run deterministic local health checks on the user's Agent `SKILL.md` directories before making cleanup or merge recommendations.

## Workflow
1. Run the local CLI (purely offline by default — no data leaves the machine):
   ```bash
   python -m skill_audit scan <skills_dir> --logs <optional_logs_dir> --provider heuristic --format md
   ```
2. Review the output sections:
   - **Resident catalog tokens**: cost paid on *every* turn.
   - **On-demand body tokens**: cost paid only when triggered.
   - **Zombie skills**: installed skills with 0 reads across scanned sessions.
   - **Duplicate reads / co-loaded pairs**: real runtime token waste.
   - **Trigger collisions & conflicts**: inspect flagged pairs carefully before recommending deletion.
3. Only send short skill rule excerpts (never full chat logs or user code) to an LLM if running `--provider ollama` or `--provider openai`.
4. Present a concise cleanup plan distinguishing **safe-to-remove zombies**, **merge candidates (`redundant`)**, **true rule clashes (`conflict`)**, and **distinct-scope pairs (`complementary`)**.
