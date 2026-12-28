"""Static parser, token accountant, and trigger-collision detector for SKILL.md files."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Lightweight multilingual stopword list for cleaner overlap signals
STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "to", "of", "in", "on", "with", "by",
    "is", "are", "be", "as", "at", "from", "that", "this", "it", "if", "when",
    "use", "using", "used", "skill", "skills", "tool", "tools", "user", "users",
    "agent", "agents", "you", "your", "can", "will", "not", "do", "dont", "don't",
    "also", "only", "all", "any", "into", "over", "after", "before", "such", "than",
    "more", "most", "should", "must", "need", "needs", "help", "helps", "task", "tasks",
    "file", "files", "run", "make", "create", "build", "work", "based", "via", "like",
    "的", "了", "和", "与", "在", "是", "或", "对", "为", "使用", "用于", "以及", "一个",
}

FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?", re.DOTALL)
WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_+-]{1,}|[\u4e00-\u9fff]{2,}")


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count accurately without mandatory network/tokenizer downloads.

    Uses `tiktoken` (`cl100k_base`) if installed; otherwise uses a CJK-aware heuristic
    (~1.5 chars per token for CJK, ~4 chars per token for ASCII/code).
    """
    if not text:
        return 0
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        non_cjk = len(text) - cjk
        return max(1, math.ceil(cjk / 1.5 + non_cjk / 4.0))


def parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML frontmatter (`key: value`, including multiline folded/block values)."""
    m = FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw

    fm_text = m.group(1)
    body = raw[m.end() :]
    meta: dict[str, str] = {}
    current_key: str | None = None
    buf: list[str] = []

    def flush() -> None:
        nonlocal current_key, buf
        if current_key is not None:
            meta[current_key] = " ".join(s.strip() for s in buf if s.strip()).strip().strip('"').strip("'")
        current_key = None
        buf = []

    for line in fm_text.splitlines():
        if re.match(r"^[A-Za-z0-9_-]+\s*:", line):
            flush()
            key, val = line.split(":", 1)
            current_key = key.strip().lower()
            val = val.strip()
            if val not in (">", "|", ">-", "|-", ""):
                buf.append(val)
        elif current_key is not None:
            buf.append(line.strip())
    flush()
    return meta, body


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in WORD_RE.findall(text) if t.lower() not in STOPWORDS]


@dataclass
class SkillInfo:
    name: str
    path: str
    description: str
    body: str
    resident_tokens: int
    body_tokens: int
    total_tokens: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CollisionPair:
    skill_a: str
    skill_b: str
    desc_cosine: float
    desc_jaccard: float
    body_cosine: float
    score: float
    shared_keywords: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_skill_files(dirs: list[Path]) -> list[Path]:
    found: dict[str, Path] = {}
    for root in dirs:
        if not root.exists():
            continue
        if root.is_file() and root.name.lower() == "skill.md":
            found[str(root.resolve()).lower()] = root.resolve()
            continue
        for p in root.rglob("SKILL.md"):
            found[str(p.resolve()).lower()] = p.resolve()
    return sorted(found.values(), key=lambda x: str(x).lower())


def load_skill(path: Path) -> SkillInfo:
    raw = path.read_text(encoding="utf-8", errors="replace")
    meta, body = parse_frontmatter(raw)
    name = meta.get("name") or path.parent.name
    description = meta.get("description", "")

    # Resident cost = what stays in the system prompt catalog every turn (lazy-loading header)
    resident_line = f"- {name}: {description}"
    resident_tokens = estimate_tokens(resident_line)
    body_tokens = estimate_tokens(body)

    warnings: list[str] = []
    if not description:
        warnings.append("missing_description")
    elif resident_tokens > 120:
        warnings.append(f"bloated_description({resident_tokens}tok)")
    if body_tokens > 2500:
        warnings.append(f"large_body({body_tokens}tok)")
    if body_tokens < 40:
        warnings.append("very_short_body")

    return SkillInfo(
        name=name,
        path=str(path),
        description=description,
        body=body.strip(),
        resident_tokens=resident_tokens,
        body_tokens=body_tokens,
        total_tokens=resident_tokens + body_tokens,
        warnings=warnings,
    )


def _tfidf_vectors(docs: list[list[str]]) -> list[dict[str, float]]:
    n = len(docs)
    df: Counter[str] = Counter()
    for tokens in docs:
        for t in set(tokens):
            df[t] += 1
    vecs: list[dict[str, float]] = []
    for tokens in docs:
        tf = Counter(tokens)
        vec: dict[str, float] = {}
        for t, count in tf.items():
            idf = math.log((n + 1) / (df[t] + 1)) + 1.0
            vec[t] = (1.0 + math.log(count)) * idf
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vecs.append({k: v / norm for k, v in vec.items()})
    return vecs


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def detect_collisions(
    skills: list[SkillInfo],
    threshold: float = 0.20,
    top_k: int = 12,
) -> list[CollisionPair]:
    """Rank pairs by trigger-collision & content-overlap risk."""
    if len(skills) < 2:
        return []

    desc_tokens = [tokenize(f"{s.name.replace('-', ' ').replace('_', ' ')} {s.description}") for s in skills]
    body_tokens = [tokenize(s.body[:3000]) for s in skills]
    desc_vecs = _tfidf_vectors(desc_tokens)
    body_vecs = _tfidf_vectors(body_tokens)

    pairs: list[CollisionPair] = []
    for i in range(len(skills)):
        for j in range(i + 1, len(skills)):
            d_cos = _cosine(desc_vecs[i], desc_vecs[j])
            b_cos = _cosine(body_vecs[i], body_vecs[j])
            set_a, set_b = set(desc_tokens[i]), set(desc_tokens[j])
            union = set_a | set_b
            inter = set_a & set_b
            d_jac = len(inter) / len(union) if union else 0.0

            # Trigger collisions matter most (description overlap > body overlap)
            score = round(0.60 * d_cos + 0.20 * d_jac + 0.20 * b_cos, 4)
            if score >= threshold:
                shared = sorted(inter)[:8]
                pairs.append(
                    CollisionPair(
                        skill_a=skills[i].name,
                        skill_b=skills[j].name,
                        desc_cosine=round(d_cos, 4),
                        desc_jaccard=round(d_jac, 4),
                        body_cosine=round(b_cos, 4),
                        score=score,
                        shared_keywords=shared,
                    )
                )

    pairs.sort(key=lambda p: p.score, reverse=True)
    return pairs[:top_k]


def scan_skills(dirs: list[Path], threshold: float = 0.20, top_k: int = 12) -> dict[str, Any]:
    files = discover_skill_files(dirs)
    skills = [load_skill(p) for p in files]
    collisions = detect_collisions(skills, threshold=threshold, top_k=top_k)

    # Detect duplicate skill names across directories
    name_counts = Counter(s.name for s in skills)
    dup_names = sorted(k for k, v in name_counts.items() if v > 1)

    total_resident = sum(s.resident_tokens for s in skills)
    total_body = sum(s.body_tokens for s in skills)

    return {
        "skill_count": len(skills),
        "total_resident_tokens": total_resident,
        "total_body_tokens": total_body,
        "duplicate_names": dup_names,
        "skills": skills,
        "collisions": collisions,
    }
