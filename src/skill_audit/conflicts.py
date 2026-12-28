"""Semantic conflict & redundancy classifier for candidate SKILL.md pairs.

Two modes:
  - heuristic: Zero-LLM rule-based baseline (fast, offline, deterministic).
  - ollama / openai: Calls an OpenAI-compatible chat endpoint ONLY on candidate
    pairs surfaced by static/dynamic analysis (never sends full chat transcripts
    or user source code).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any

from .scanner import tokenize

# Opposing directive patterns for the offline heuristic baseline
OPPOSING_PATTERNS: list[tuple[str, re.Pattern[str], re.Pattern[str]]] = [
    (
        "confirmation_policy",
        re.compile(r"\b(always ask|ask the user|confirm before|wait for approval|never run automatically)\b|先问用户|征求同意|确认后再", re.I),
        re.compile(r"\b(never ask|do not ask|without asking|fully autonomous|proceed automatically|auto-execute)\b|不要问用户|直接执行|全自动", re.I),
    ),
    (
        "verbosity_vs_tests",
        re.compile(r"\b(minimal code|skip tests|no tests|keep it minimal|no extra comments|zero boilerplate)\b|极简代码|不写测试|跳过测试", re.I),
        re.compile(r"\b(always write unit tests|full test coverage|mandatory tests|comprehensive tests|strict type annotations)\b|必须写单测|完整测试", re.I),
    ),
    (
        "tool_preference",
        re.compile(r"\b(never use curl|never run shell|avoid bash|do not use cli)\b|禁用 curl|不要用终端", re.I),
        re.compile(r"\b(always use curl|prefer cli|use bash directly|run shell command)\b|优先用 curl|直接用命令行", re.I),
    ),
    (
        "editing_policy",
        re.compile(r"\b(read-only|never modify|do not edit|never overwrite)\b|只读|不要修改|禁止覆盖", re.I),
        re.compile(r"\b(overwrite directly|modify in place|edit files automatically|auto-fix)\b|直接覆盖|原地修改|自动修复", re.I),
    ),
    (
        "comment_language",
        re.compile(r"\b(always respond in english|english only|write comments in english)\b|只用英文", re.I),
        re.compile(r"\b(always respond in chinese|chinese only|reply in chinese)\b|只用中文|中文回复", re.I),
    ),
]

SCOPE_DIFF_RE = re.compile(
    r"\b(frontend|backend|ui|css|html|database|sql|docker|k8s|kubernetes|python|rust|go|mobile|android|ios|pdf|video|audio|security|test-only|production|staging|prototype)\b",
    re.I,
)


@dataclass
class ConflictVerdict:
    skill_a: str
    skill_b: str
    label: str  # "conflict" | "redundant" | "complementary"
    confidence: float
    reason: str
    evidence_a: str = ""
    evidence_b: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def classify_pair_heuristic(
    name_a: str,
    desc_a: str,
    body_a: str,
    name_b: str,
    desc_b: str,
    body_b: str,
) -> ConflictVerdict:
    text_a = f"{desc_a}\n{body_a}"
    text_b = f"{desc_b}\n{body_b}"

    # Check explicit opposing rules
    for policy, pat_pos, pat_neg in OPPOSING_PATTERNS:
        m_a_pos, m_b_neg = pat_pos.search(text_a), pat_neg.search(text_b)
        m_a_neg, m_b_pos = pat_neg.search(text_a), pat_pos.search(text_b)
        if m_a_pos and m_b_neg:
            return ConflictVerdict(
                skill_a=name_a,
                skill_b=name_b,
                label="conflict",
                confidence=0.72,
                reason=f"Opposing {policy} directives detected",
                evidence_a=m_a_pos.group(0),
                evidence_b=m_b_neg.group(0),
            )
        if m_a_neg and m_b_pos:
            return ConflictVerdict(
                skill_a=name_a,
                skill_b=name_b,
                label="conflict",
                confidence=0.72,
                reason=f"Opposing {policy} directives detected",
                evidence_a=m_a_neg.group(0),
                evidence_b=m_b_pos.group(0),
            )

    # Check if descriptions clearly target different scopes -> complementary
    scopes_a = {m.group(0).lower() for m in SCOPE_DIFF_RE.finditer(desc_a)}
    scopes_b = {m.group(0).lower() for m in SCOPE_DIFF_RE.finditer(desc_b)}
    desc_sim = _jaccard(f"{name_a.replace('-', ' ')} {desc_a}", f"{name_b.replace('-', ' ')} {desc_b}")

    if desc_sim >= 0.40 and (not (scopes_a ^ scopes_b) or len(scopes_a & scopes_b) >= 1):
        return ConflictVerdict(
            skill_a=name_a,
            skill_b=name_b,
            label="redundant",
            confidence=round(min(0.95, 0.55 + desc_sim * 0.5), 2),
            reason=f"High description overlap (Jaccard={desc_sim:.2f}) with same scope",
        )

    return ConflictVerdict(
        skill_a=name_a,
        skill_b=name_b,
        label="complementary",
        confidence=0.65,
        reason=f"No opposing directive found and low scope overlap (Jaccard={desc_sim:.2f})",
    )


JUDGE_PROMPT = """You are an AI Agent Skill auditor. Compare two SKILL.md specs and classify their relationship into EXACTLY ONE label:
- "conflict": They give directly contradicting instructions/policies for the SAME task/scope (e.g., always ask vs never ask; never modify vs overwrite directly; skip tests vs always require tests; English only vs Chinese only).
- "redundant": They do NOT contradict, but heavily overlap in purpose/triggers and should be merged or deduplicated to save tokens and avoid trigger collisions.
- "complementary": They operate in different domains/scopes/stages (even if phrased strictly), OR are safe to keep together without interfering.

Important: Avoid false positives! Two strict rules in DIFFERENT scopes (e.g. "read-only" for production DB vs "auto-fix" for local formatting) are "complementary", NOT "conflict".

Respond ONLY with a valid JSON object:
{{"label": "conflict|redundant|complementary", "confidence": 0.0-1.0, "reason": "one short sentence", "evidence_a": "short quote from A", "evidence_b": "short quote from B"}}

SKILL A ({name_a}):
Description: {desc_a}
Body excerpt: {body_a}

SKILL B ({name_b}):
Description: {desc_b}
Body excerpt: {body_b}
"""


def classify_pair_llm(
    name_a: str,
    desc_a: str,
    body_a: str,
    name_b: str,
    desc_b: str,
    body_b: str,
    provider: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> ConflictVerdict:
    from openai import OpenAI

    if provider == "ollama":
        url = base_url or "http://127.0.0.1:11434/v1"
        key = api_key or "ollama"
        mdl = model or "qwen3:4b"
        os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
        os.environ.setdefault("no_proxy", "localhost,127.0.0.1")
    else:
        url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        key = api_key or os.getenv("OPENAI_API_KEY", "")
        mdl = model or "gpt-4o-mini"

    client = OpenAI(base_url=url, api_key=key)
    prompt = JUDGE_PROMPT.format(
        name_a=name_a,
        desc_a=desc_a[:400],
        body_a=body_a[:700],
        name_b=name_b,
        desc_b=desc_b[:400],
        body_b=body_b[:700],
    )
    resp = client.chat.completions.create(
        model=mdl,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    raw = (resp.choices[0].message.content or "").strip()
    try:
        data = json.loads(raw)
        label = str(data.get("label", "complementary")).lower().strip()
        if label not in ("conflict", "redundant", "complementary"):
            label = "complementary"
        return ConflictVerdict(
            skill_a=name_a,
            skill_b=name_b,
            label=label,
            confidence=float(data.get("confidence", 0.5)),
            reason=str(data.get("reason", ""))[:200],
            evidence_a=str(data.get("evidence_a", ""))[:120],
            evidence_b=str(data.get("evidence_b", ""))[:120],
        )
    except Exception:
        return classify_pair_heuristic(name_a, desc_a, body_a, name_b, desc_b, body_b)
