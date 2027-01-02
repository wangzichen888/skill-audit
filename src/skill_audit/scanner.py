"""Static parser, token accountant, and dual-channel candidate detector for SKILL.md files."""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .resources import RESOURCE_DIRS, check_reference, compare_packages

# Directories skipped by default so backups, caches, binaries, and marketplace
# catalogs are never miscounted as discovered active skills.
DEFAULT_EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "cache",
    ".cache",
    "tmp",
    "temp",
    "backup",
    "backups",
    "skills-backup",
    "skill-cloud-sync",
    "connectors-marketplace",
    "connectors-marketplace-sources",
    "file-history",
    "product-snapshots",
    "binaries",
}

ASCII_STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "to", "of", "in", "on", "with", "by",
    "is", "are", "be", "as", "at", "from", "that", "this", "it", "if", "when",
    "use", "using", "used", "skill", "skills", "tool", "tools", "user", "users",
    "agent", "agents", "you", "your", "can", "will", "not", "do", "don", "doesn",
    "won", "isn", "also", "only", "all", "any", "into", "over", "after", "before",
    "such", "than", "more", "most", "should", "must", "need", "needs", "help",
    "helps", "task", "tasks", "file", "files", "run", "make", "create", "build",
    "work", "based", "via", "like", "asks", "wants",
}

CJK_SINGLE_STOPWORDS = {
    "的", "了", "和", "与", "在", "是", "或", "对", "为", "也", "都", "将", "把",
    "被", "让", "给", "从", "向", "到", "于", "及", "等", "这", "那", "其", "并",
}
CJK_BIGRAM_STOPWORDS = {
    "使用", "用于", "以及", "一个", "进行", "通过", "可以", "需要", "帮助",
}
# Single CJK action verbs/words worth retaining explicitly
CJK_KEEP_SINGLES = {"转", "删", "改", "查", "读", "写", "搜", "建", "测", "修"}
CJK_KEEP_BIGRAMS = {"在职", "转换", "删除", "修改", "只读", "备份", "恢复"}

FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)", re.DOTALL)
ASCII_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9+#.-]*")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
# Stop URLs before whitespace or CJK punctuation so trailing Chinese clauses survive
URL_RE = re.compile(r"https?://[^\s\u3000-\u303f\uff00-\uffef,，。；;、！？!?\"'<>)\]]+")

_YAML_BOOL_COERCIONS = {"yes", "no", "true", "false", "on", "off", "y", "n"}

# Independent opposing-policy hint patterns for Stage 1 recall (I03)
_POLICY_RECALL_HINTS: list[tuple[str, re.Pattern[str], re.Pattern[str]]] = [
    (
        "confirmation",
        re.compile(r"\b(always ask|ask the user|confirm before|wait for approval|approval before|confirmation before)\b|先问用户|征求同意|确认后再", re.I),
        re.compile(r"\b(never ask|do not ask|without asking|without seeking|without approval|fully autonomous|proceed automatically|auto-execute|automatically without)\b|不要问用户|直接执行|全自动", re.I),
    ),
    (
        "testing",
        re.compile(r"\b(skip tests?|no tests?|omit tests?|without tests?)\b|不写测试|跳过测试", re.I),
        re.compile(r"\b(always write unit tests|full test coverage|mandatory tests|comprehensive tests|require tests)\b|必须写单测|完整测试", re.I),
    ),
    (
        "editing",
        re.compile(r"\b(read-only|never modify|do not edit|never overwrite|no modifications)\b|只读|不要修改|禁止覆盖", re.I),
        re.compile(r"\b(overwrite .*directly|modify in place|edit .*in place|edit files automatically|auto-fix)\b|直接覆盖|原地修改|自动修复", re.I),
    ),
    (
        "tool",
        re.compile(r"\b(never use curl|never run shell|avoid bash|do not use cli)\b|禁用 curl|不要用终端", re.I),
        re.compile(r"\b(always (?:use|invoke) curl|prefer cli|use bash directly|run shell command)\b|优先用 curl|直接用命令行", re.I),
    ),
    (
        "language",
        re.compile(r"\b(always respond in english|english only|only english)\b|只用英文", re.I),
        re.compile(r"\b(always respond in chinese|chinese only|only chinese|reply in chinese)\b|只用中文|中文回复", re.I),
    ),
]

_POLICY_FEATURE_PATTERNS: dict[str, re.Pattern[str]] = {
    "always": re.compile(r"\balways\b|总是|始终|必须", re.I),
    "never": re.compile(r"\bnever\b|\bdo not\b|\bdon't\b|禁止|不要|绝不|切勿", re.I),
    "before": re.compile(r"\bbefore\b|之前|先", re.I),
    "after": re.compile(r"\bafter\b|之后|后", re.I),
    "only": re.compile(r"\bonly\b|仅|只", re.I),
    "unless": re.compile(r"\bunless\b|\bexcept\b|除非|例外", re.I),
}

_TIKTOKEN_ENC: Any = None
_TIKTOKEN_CHECKED = False
_TOKENIZER_NAME = "heuristic"


def _get_tiktoken_encoder(*, allow_tiktoken: bool = False) -> Any:
    """Return cached tiktoken encoder ONLY when explicitly requested AND locally cached.

    Default scanning uses pure-local `"heuristic"` without importing or calling
    `tiktoken.get_encoding(...)`, guaranteeing 0 DNS/network/download attempts
    even when `tiktoken` is installed with an empty cache (P1-05).
    """
    global _TIKTOKEN_ENC, _TIKTOKEN_CHECKED, _TOKENIZER_NAME
    if not allow_tiktoken:
        return None
    if not _TIKTOKEN_CHECKED:
        _TIKTOKEN_CHECKED = True
        try:
            cache_dir = os.environ.get("TIKTOKEN_CACHE_DIR") or os.environ.get("DATA_GYM_CACHE_DIR")
            if cache_dir:
                cpath = Path(cache_dir)
                if not cpath.exists() or not any(cpath.iterdir()):
                    _TIKTOKEN_ENC = None
                    _TOKENIZER_NAME = "heuristic"
                    return None
            else:
                # Without an explicit populated cache dir, avoid triggering network downloads
                default_cache = Path.home() / ".cache" / "tiktoken"
                if not default_cache.exists() or not any(default_cache.iterdir()):
                    _TIKTOKEN_ENC = None
                    _TOKENIZER_NAME = "heuristic"
                    return None

            import tiktoken  # type: ignore

            _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
            _TOKENIZER_NAME = "tiktoken:cl100k_base"
        except Exception:
            _TIKTOKEN_ENC = None
            _TOKENIZER_NAME = "heuristic"
    return _TIKTOKEN_ENC


def get_tokenizer_name(*, allow_tiktoken: bool = False) -> str:
    if allow_tiktoken and _get_tiktoken_encoder(allow_tiktoken=True) is not None:
        return _TOKENIZER_NAME
    return "heuristic"


def estimate_tokens(text: str, *, allow_tiktoken: bool = False) -> int:
    """Estimate LLM token count offline-safely (default heuristic; optional cached tiktoken)."""
    if not text:
        return 0
    if allow_tiktoken:
        enc = _get_tiktoken_encoder(allow_tiktoken=True)
        if enc is not None:
            try:
                return len(enc.encode(text, disallowed_special=()))
            except Exception:
                pass
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    non_cjk = len(text) - cjk
    return max(1, math.ceil(cjk / 1.5 + non_cjk / 4.0))


def _strip_outer_quotes(val: str) -> str:
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    return val


def _strip_inline_comment(val: str) -> str:
    """Strip unquoted inline YAML `# comment` safely."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(val):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or val[idx - 1].isspace():
                return val[:idx].rstrip()
    return val


def _parse_yaml_strict(fm_text: str) -> tuple[dict[str, Any] | None, list[str], str]:
    """Parse YAML using PyYAML with duplicate-key & bool-coercion protection."""
    diagnostics: list[str] = []
    try:
        import yaml  # type: ignore
    except ImportError:
        return None, diagnostics, "no_pyyaml"

    # Disable YAML 1.1 implicit bool coercion (`no` -> False, `yes` -> True, etc.)
    class _StrictStringLoader(yaml.SafeLoader):
        yaml_implicit_resolvers = {
            ch: list(resolvers)
            for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
        }

    for ch in list(_StrictStringLoader.yaml_implicit_resolvers.keys()):
        _StrictStringLoader.yaml_implicit_resolvers[ch] = [
            (tag, reg)
            for tag, reg in _StrictStringLoader.yaml_implicit_resolvers[ch]
            if tag != "tag:yaml.org,2002:bool"
        ]

    def _construct_mapping(loader: Any, node: Any, deep: bool = False) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"duplicate key: {key!r}",
                    key_node.start_mark,
                )
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    _StrictStringLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        _construct_mapping,
    )

    try:
        loaded = yaml.load(fm_text, Loader=_StrictStringLoader)
    except Exception as exc:
        diagnostics.append(f"yaml_error: {exc}")
        return None, diagnostics, "invalid"

    if loaded is None:
        return {}, diagnostics, "valid"
    if not isinstance(loaded, dict):
        diagnostics.append("frontmatter_not_mapping")
        return None, diagnostics, "invalid"
    return loaded, diagnostics, "valid"


def _parse_frontmatter_fallback(fm_text: str) -> tuple[dict[str, Any], list[str]]:
    """Deterministic fallback YAML parser preserving literal `|` blocks and detecting dup keys."""
    diagnostics: list[str] = []
    meta: dict[str, Any] = {}
    current_key: str | None = None
    block_mode: str | None = None  # None | "literal" | "folded"
    buf: list[str] = []
    base_indent: int | None = None

    def flush() -> None:
        nonlocal current_key, block_mode, buf, base_indent
        if current_key is not None:
            if block_mode == "literal":
                meta[current_key] = "\n".join(buf).rstrip("\n")
            elif block_mode == "folded":
                meta[current_key] = " ".join(s.strip() for s in buf if s.strip()).strip()
            else:
                if len(buf) == 1:
                    meta[current_key] = buf[0]
                else:
                    meta[current_key] = " ".join(s.strip() for s in buf if s.strip()).strip()
        current_key = None
        block_mode = None
        buf = []
        base_indent = None

    for line in fm_text.splitlines():
        if block_mode is not None and (line.startswith((" ", "\t")) or not line.strip()):
            if not line.strip():
                buf.append("")
                continue
            indent = len(line) - len(line.lstrip(" \t"))
            if base_indent is None:
                base_indent = indent
            buf.append(line[min(indent, base_indent):])
            continue

        if re.match(r"^[A-Za-z0-9_-]+\s*:", line):
            flush()
            key, raw_val = line.split(":", 1)
            k = key.strip().lower()
            if k in meta:
                diagnostics.append(f"duplicate_key:{k}")
            current_key = k
            val = _strip_inline_comment(raw_val).strip()
            if val in ("|", "|-", "|+"):
                block_mode = "literal"
            elif val in (">", ">-", ">+"):
                block_mode = "folded"
            elif val.startswith("[") and not val.endswith("]"):
                diagnostics.append(f"malformed_list:{k}")
                buf.append(val)
            elif val.lower() in ("null", "~"):
                meta[current_key] = None
                current_key = None
            elif val != "":
                buf.append(_strip_outer_quotes(val))
        elif current_key is not None and line.startswith((" ", "\t")):
            stripped = _strip_inline_comment(line.strip()).strip()
            if stripped and not stripped.startswith("#"):
                if ":" in stripped and not stripped.startswith("- "):
                    # Nested mapping detected — store as dict sentinel so validation warns
                    meta[current_key] = {"__nested__": stripped}
                    current_key = None
                    buf = []
                else:
                    if stripped.startswith("- "):
                        stripped = stripped[2:].strip()
                    buf.append(_strip_outer_quotes(stripped))
        elif line.strip() and not line.strip().startswith("#"):
            diagnostics.append(f"unexpected_yaml_line:{line.strip()[:40]}")

    flush()
    return meta, diagnostics


def parse_frontmatter(raw: str) -> tuple[dict[str, str], str, bool, str, list[str]]:
    """Parse YAML frontmatter with strict validation.

    Returns (meta_str_dict, body_text, has_frontmatter, parse_status, diagnostics).
    `parse_status` is one of: "valid", "compat_fallback", "invalid", "missing".
    """
    m = FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw, False, "missing", ["missing_frontmatter"]

    fm_text = m.group(1)
    body = raw[m.end() :]

    raw_meta, diags, yaml_status = _parse_yaml_strict(fm_text)
    if yaml_status == "valid" and raw_meta is not None:
        status = "valid"
    elif yaml_status == "invalid":
        fallback_meta, fb_diags = _parse_frontmatter_fallback(fm_text)
        raw_meta = fallback_meta
        diags.extend(d for d in fb_diags if d not in diags)
        status = "invalid"
    else:
        raw_meta, fb_diags = _parse_frontmatter_fallback(fm_text)
        diags.extend(fb_diags)
        status = "invalid" if any(
            d.startswith(("duplicate_key:", "malformed_list:", "unexpected_yaml_line:"))
            for d in diags
        ) else "compat_fallback"

    meta: dict[str, str] = {}
    for k, v in raw_meta.items():
        ks = str(k).strip().lower()
        if ks in ("name", "description"):
            if v is None:
                diags.append(f"null_field:{ks}")
                status = "invalid"
                meta[ks] = ""
            elif isinstance(v, (dict, list)):
                diags.append(f"non_scalar_field:{ks}:{type(v).__name__}")
                status = "invalid"
                meta[ks] = ""
            elif isinstance(v, bool):
                diags.append(f"bool_coerced_field:{ks}")
                meta[ks] = str(v)
            else:
                sval = str(v).strip()
                if sval.lower() in _YAML_BOOL_COERCIONS and ks == "name":
                    # Preserve string literally without bool coercion
                    meta[ks] = sval
                else:
                    meta[ks] = sval
        else:
            if isinstance(v, list):
                meta[ks] = " ".join(str(x) for x in v)
            elif isinstance(v, dict):
                meta[ks] = ""
            elif v is not None:
                meta[ks] = str(v).strip()

    if "name" not in meta or not meta["name"]:
        diags.append("missing_name")
        if status == "valid":
            status = "invalid"

    return meta, body, True, status, diags


def extract_policy_features(text: str) -> dict[str, bool]:
    """Extract directional/policy cue flags separately from topic tokens (I05)."""
    return {k: bool(pat.search(text)) for k, pat in _POLICY_FEATURE_PATTERNS.items()}


def tokenize(text: str) -> list[str]:
    """Multilingual tokenizer: ASCII words + CJK bigrams WITHOUT cross-stopword splicing."""
    if not text:
        return []
    cleaned = CODE_FENCE_RE.sub(" ", text)
    cleaned = URL_RE.sub(" ", cleaned)

    tokens: list[str] = []

    for raw_w in ASCII_WORD_RE.findall(cleaned):
        w = raw_w.lower().strip(".-")
        if not w:
            continue
        parts = re.split(r"[-_./]+", w) if ("-" in w or "_" in w or "/" in w or "." in w) else [w]
        for p in parts:
            if len(p) >= 2 and p not in ASCII_STOPWORDS:
                tokens.append(p)
            elif p in ("c", "r", "c#", "c++", "go"):
                tokens.append(p)

    # Extract adjacent bigrams directly on the ORIGINAL contiguous CJK run first
    # so stopwords NEVER get deleted to splice fake cross-word tokens like "表和格" -> "表格".
    for run in CJK_RUN_RE.findall(cleaned):
        if len(run) == 1:
            if run in CJK_KEEP_SINGLES:
                tokens.append(run)
            continue
        # Also keep explicit short action verbs appearing inside mixed phrases (e.g. "PDF 转 Word")
        for i in range(len(run) - 1):
            c1, c2 = run[i], run[i + 1]
            bg = c1 + c2
            if bg in CJK_KEEP_BIGRAMS:
                tokens.append(bg)
                continue
            if bg in CJK_BIGRAM_STOPWORDS:
                continue
            if c1 in CJK_SINGLE_STOPWORDS or c2 in CJK_SINGLE_STOPWORDS:
                continue
            tokens.append(bg)

    return tokens


@dataclass
class SkillInfo:
    skill_id: str
    name: str
    path: str
    source_root: str
    description: str
    body: str
    content_hash: str
    description_tokens: int
    resident_tokens: int
    body_tokens: int
    total_tokens: int
    desc_start_line: int = 1
    body_start_line: int = 1
    discovery_status: str = "discovered"
    parse_status: str = "valid"
    frontmatter_diagnostics: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    warning_lines: dict[str, int] = field(default_factory=dict)

    def to_dict(self, include_body: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_body:
            d.pop("body", None)
        return d


@dataclass
class CollisionPair:
    skill_a: str
    skill_b: str
    skill_a_id: str
    skill_b_id: str
    path_a: str
    path_b: str
    hash_a: str
    hash_b: str
    desc_cosine: float
    desc_jaccard: float
    body_cosine: float
    score: float
    shared_keywords: list[str]
    channels: list[str] = field(default_factory=lambda: ["text_overlap"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonical_path_key(path: Path) -> str:
    resolved = str(path.resolve())
    return resolved.lower() if os.name == "nt" else resolved


def _skill_id_for_path(path: Path) -> str:
    return hashlib.sha256(_canonical_path_key(path).encode("utf-8")).hexdigest()[:12]


def _deduplicate_roots(dirs: list[Path]) -> list[Path]:
    """Keep all roots sorted from outermost to innermost so nested roots don't double-count."""
    unique: dict[str, Path] = {}
    for d in dirs:
        if d.exists():
            unique[_canonical_path_key(d)] = d.resolve()
    return sorted(unique.values(), key=lambda p: (len(p.parts), str(p)))


def _is_excluded_dir(name: str, excluded_dirs: set[str], included_dirs: set[str]) -> bool:
    low = name.lower()
    if low in included_dirs:
        return False
    return low in excluded_dirs


def discover_skill_files(
    dirs: list[Path],
    exclude_dirs: set[str] | None = None,
    include_dirs: set[str] | None = None,
) -> tuple[list[tuple[Path, Path]], list[dict[str, str]]]:
    """Discover SKILL.md files with early pruning and overlapping-root deduplication.

    Returns ([(skill_path, source_root), ...], excluded_records).
    """
    excluded = {d.lower() for d in (DEFAULT_EXCLUDED_DIRS if exclude_dirs is None else exclude_dirs)}
    included = {d.lower() for d in (include_dirs or set())}
    found: dict[str, tuple[Path, Path]] = {}
    excluded_seen: dict[str, dict[str, str]] = {}

    for root in _deduplicate_roots(dirs):
        if root.is_file() and root.name.lower() == "skill.md":
            key = _canonical_path_key(root)
            found.setdefault(key, (root, root.parent))
            continue
        if not root.is_dir():
            continue

        for cur_dir, subdirs, filenames in os.walk(root):
            cur_path = Path(cur_dir)
            # Prune excluded subdirectories early so caches/marketplaces aren't traversed
            kept_subdirs: list[str] = []
            for sd in subdirs:
                # os.walk(followlinks=False) can still descend into Windows junctions.
                if os.name == "nt":
                    try:
                        attrs = (cur_path / sd).lstat().st_file_attributes
                    except OSError:
                        continue
                    if attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        continue
                if excluded and _is_excluded_dir(sd, excluded, included):
                    sd_path = cur_path / sd
                    ex_key = _canonical_path_key(sd_path)
                    if ex_key not in excluded_seen:
                        # Count SKILL.md inside excluded dir? Avoid huge walks; mark dir pruned
                        excluded_seen[ex_key] = {"path": str(sd_path), "reason": f"excluded_dir:{sd.lower()}"}
                    continue
                kept_subdirs.append(sd)
            subdirs[:] = kept_subdirs

            for fn in filenames:
                if fn.lower() == "skill.md":
                    fp = (cur_path / fn).resolve()
                    key = _canonical_path_key(fp)
                    if key not in found:
                        found[key] = (fp, root)

    results = sorted(found.values(), key=lambda item: _canonical_path_key(item[0]))
    excluded_records = sorted(excluded_seen.values(), key=lambda r: r["path"])
    return results, excluded_records


def _compute_field_lines(raw: str, body: str, has_fm: bool) -> tuple[int, int]:
    """Return 1-based physical (desc_start_line, body_start_line) in original SKILL.md (P1-04)."""
    if raw.startswith("\ufeff"):
        raw = raw[1:]
    m = FRONTMATTER_RE.match(raw) if has_fm else None
    if m is None:
        # No frontmatter: body starts at first non-empty line
        leading_ws = len(raw) - len(raw.lstrip(" \t\r\n"))
        return 1, raw[:leading_ws].count("\n") + 1

    fm_text = m.group(1)
    desc_line = 2
    for offset, line in enumerate(fm_text.splitlines()):
        if re.match(r"^\s*description\s*:", line, re.I):
            desc_line = 2 + offset
            break

    raw_after_fm = raw[m.end() :]
    leading_ws = len(raw_after_fm) - len(raw_after_fm.lstrip(" \t\r\n"))
    body_prefix = raw[: m.end() + leading_ws]
    body_start_line = body_prefix.count("\n") + 1
    return desc_line, body_start_line


_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_RESOURCE_CODE_RE = re.compile(
    r"(?:\./)?(?:" + "|".join(RESOURCE_DIRS) + r")/[\w./+-]+\.[\w-]+"
)
_LOCAL_HOME_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:[/\\]Users[/\\]([A-Za-z0-9._\-\u4e00-\u9fff]+)[/\\]"),
    re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home)/([A-Za-z0-9._-]+)/"),
)
_PLACEHOLDER_USERS = {
    "user", "username", "yourname", "your-name", "your_name",
    "alice", "bob", "example", "demo", "test", "dev", "admin", "me", "name",
}
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("github_token", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b")),
]
_PLACEHOLDER_SECRET_MARKERS = ("xxxx", "0000", "test", "example", "dummy", "placeholder")


def _lint_skill_hygiene(path: Path, body: str, start: int) -> dict[str, int]:
    """Record the first physical line of each distinct warning without quoting prose."""
    findings: dict[str, int] = {}
    checked: dict[str, str] = {}
    fence = ""
    for number, line in enumerate(body.strip().split("\n"), start):
        for pat in _LOCAL_HOME_PATH_PATTERNS:
            if any(m[1].lower() not in _PLACEHOLDER_USERS for m in pat.finditer(line)):
                findings.setdefault("hardcoded_local_path", number)
        for kind, pat in _SECRET_PATTERNS:
            for match in pat.finditer(line):
                if not any(marker in match[0].lower() for marker in _PLACEHOLDER_SECRET_MARKERS):
                    findings.setdefault(f"possible_secret_leak:{kind}", number)
                    break

        # Ignore example code, but inspect literal inline paths to packaged resources.
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence:
            if marker and marker[1].startswith(fence) and not line[marker.end():].strip():
                fence = ""
            continue
        if marker:
            fence = marker[1]
            continue
        targets = [(m[1], False) for m in _MD_LINK_RE.finditer(_INLINE_CODE_RE.sub(" ", line))]
        if not re.match(r"^\s*(?:[-*+]\s+)?\**(?:examples?|示例|例如)\**\s*[:：]", line, re.I):
            for m in _INLINE_CODE_RE.finditer(line):
                if _RESOURCE_CODE_RE.fullmatch(m[0][1:-1]):
                    targets.append((m[0][1:-1], True))
        for target, inline in targets:
            clean = target.split("#", 1)[0].split("?", 1)[0]
            decoded = unquote(clean)
            if (not decoded or _SCHEME_RE.match(decoded)
                    or decoded.startswith(("/", "\\")) or any(c in decoded for c in "{}<>$*")):
                continue
            if decoded not in checked:
                checked[decoded] = check_reference(path.parent, decoded)
            status = checked[decoded]
            if status == "present":
                continue
            if any(p.search(decoded) for _, p in _SECRET_PATTERNS) or any(
                p.search(decoded) for p in _LOCAL_HOME_PATH_PATTERNS
            ):
                clean = "[redacted]"
            if status == "unchecked":
                code = "unchecked_reference"
            elif inline:
                # Inline paths can be generated outputs or illustrative examples.
                code = "unresolved_inline_path"
            else:
                code = "broken_relative_link"
            findings.setdefault(f"{code}:{clean}", number)
    return findings


def load_skill(
    path: Path,
    source_root: Path | None = None,
    *,
    max_resident_tokens: int = 120,
    max_body_tokens: int = 2500,
    min_body_tokens: int = 40,
    tokenizer: str = "heuristic",
) -> SkillInfo:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    meta, body, has_fm, parse_status, diags = parse_frontmatter(raw)
    desc_start_line, body_start_line = _compute_field_lines(raw, body, has_fm)
    name = meta.get("name") or path.parent.name
    description = meta.get("description", "")
    allow_tt = tokenizer == "tiktoken"

    desc_tokens = estimate_tokens(description, allow_tiktoken=allow_tt)
    resident_line = f"- {name}: {description}"
    resident_tokens = estimate_tokens(resident_line, allow_tiktoken=allow_tt)
    body_tokens = estimate_tokens(body, allow_tiktoken=allow_tt)
    digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:12]

    warnings: list[str] = []
    if not has_fm:
        warnings.append("missing_frontmatter")
    elif parse_status == "invalid":
        warnings.append("invalid_frontmatter")
    elif parse_status == "compat_fallback":
        warnings.append("frontmatter_compat_fallback")

    if not description:
        warnings.append("missing_description")
    elif resident_tokens > max_resident_tokens:
        warnings.append(f"bloated_resident_entry({resident_tokens}tok>{max_resident_tokens})")
    if body_tokens > max_body_tokens:
        warnings.append(f"large_body({body_tokens}tok>{max_body_tokens})")
    if body_tokens < min_body_tokens:
        warnings.append(f"short_body({body_tokens}tok<{min_body_tokens})")
    if "missing_name" in diags:
        warnings.append("missing_name")
    warning_lines = _lint_skill_hygiene(path, body, body_start_line)
    warnings.extend(warning_lines)

    return SkillInfo(
        skill_id=_skill_id_for_path(path),
        name=name,
        path=str(path.resolve()),
        source_root=str((source_root or path.parent).resolve()),
        description=description,
        body=body.strip(),
        content_hash=digest,
        description_tokens=desc_tokens,
        resident_tokens=resident_tokens,
        body_tokens=body_tokens,
        total_tokens=resident_tokens + body_tokens,
        desc_start_line=desc_start_line,
        body_start_line=body_start_line,
        discovery_status="discovered",
        parse_status=parse_status,
        frontmatter_diagnostics=diags,
        warnings=warnings,
        warning_lines=warning_lines,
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


def _family_key(skill_a: str, skill_b: str) -> str:
    pa = re.split(r"[-_]", skill_a.lower())
    pb = re.split(r"[-_]", skill_b.lower())
    if pa and pb and pa[-1] == pb[-1] and len(pa[-1]) >= 4:
        return f"*-{pa[-1]}"
    if pa and pb and pa[0] == pb[0] and len(pa[0]) >= 4:
        return f"{pa[0]}-*"
    return f"{skill_a.lower()}::{skill_b.lower()}"


def _extract_policy_hint_flags(text: str) -> tuple[tuple[bool, bool], ...]:
    """Precompute `(pos_match, neg_match)` flags per rule in `_POLICY_RECALL_HINTS` order.

    Each rule's positive and negative regexes are evaluated independently so a
    single text matching both sides preserves its original bidirectional behavior.
    """
    return tuple(
        (bool(pat_pos.search(text)), bool(pat_neg.search(text)))
        for _, pat_pos, pat_neg in _POLICY_RECALL_HINTS
    )


def _flags_have_opposing_policy_hint(
    flags_a: tuple[tuple[bool, bool], ...],
    flags_b: tuple[tuple[bool, bool], ...],
) -> bool:
    for (a_pos, a_neg), (b_pos, b_neg) in zip(flags_a, flags_b):
        if (a_pos and b_neg) or (a_neg and b_pos):
            return True
    return False


def _has_opposing_policy_hint(text_a: str, text_b: str) -> bool:
    return _flags_have_opposing_policy_hint(
        _extract_policy_hint_flags(text_a),
        _extract_policy_hint_flags(text_b),
    )


def _detect_collisions_with_stats(
    skills: list[SkillInfo],
    threshold: float = 0.20,
    top_k: int = 12,
    max_per_family: int = 3,
) -> tuple[list[CollisionPair], dict[str, int]]:
    """Dual-channel candidate recall: text overlap + independent opposing-policy channel.

    Only collapses IDENTICAL `(name.lower(), content_hash)` copies; same-name
    skills with DIFFERENT content stay as independent candidates (F02).
    """
    stats = {
        "input_skills": len(skills),
        "dedup_identical_copies": 0,
        "total_pairs": 0,
        "text_overlap_hits": 0,
        "policy_hint_hits": 0,
        "after_recall": 0,
        "family_capped": 0,
        "top_k_capped": 0,
        "selected": 0,
    }
    if len(skills) < 2:
        return [], stats

    # Only collapse exact same-name + same-content copies; NEVER drop differing content!
    unique_skills: list[SkillInfo] = []
    seen_ident: set[tuple[str, str]] = set()
    for s in sorted(skills, key=lambda x: _canonical_path_key(Path(x.path))):
        ident = (s.name.lower(), s.content_hash)
        if ident in seen_ident:
            stats["dedup_identical_copies"] += 1
            continue
        seen_ident.add(ident)
        unique_skills.append(s)

    if len(unique_skills) < 2:
        return [], stats

    desc_tokens = [tokenize(f"{s.name} {s.description}") for s in unique_skills]
    body_tokens = [tokenize(s.body) for s in unique_skills]
    full_texts = [f"{s.description}\n{s.body}" for s in unique_skills]
    # Precompute policy-hint regex flags once per retained skill (scan-local only)
    policy_flags = [_extract_policy_hint_flags(txt) for txt in full_texts]
    desc_vecs = _tfidf_vectors(desc_tokens)
    body_vecs = _tfidf_vectors(body_tokens)

    raw_pairs: list[CollisionPair] = []
    for i in range(len(unique_skills)):
        for j in range(i + 1, len(unique_skills)):
            stats["total_pairs"] += 1
            d_cos = _cosine(desc_vecs[i], desc_vecs[j])
            b_cos = _cosine(body_vecs[i], body_vecs[j])
            set_a, set_b = set(desc_tokens[i]), set(desc_tokens[j])
            union = set_a | set_b
            inter = set_a & set_b
            d_jac = len(inter) / len(union) if union else 0.0
            score = round(0.60 * d_cos + 0.20 * d_jac + 0.20 * b_cos, 4)

            channels: list[str] = []
            if score >= threshold:
                channels.append("text_overlap")
                stats["text_overlap_hits"] += 1
            if _flags_have_opposing_policy_hint(policy_flags[i], policy_flags[j]):
                channels.append("opposing_policy")
                stats["policy_hint_hits"] += 1

            if not channels:
                continue

            ranked_kw = sorted(
                inter,
                key=lambda t: desc_vecs[i].get(t, 0.0) * desc_vecs[j].get(t, 0.0),
                reverse=True,
            )[:8]
            raw_pairs.append(
                CollisionPair(
                    skill_a=unique_skills[i].name,
                    skill_b=unique_skills[j].name,
                    skill_a_id=unique_skills[i].skill_id,
                    skill_b_id=unique_skills[j].skill_id,
                    path_a=unique_skills[i].path,
                    path_b=unique_skills[j].path,
                    hash_a=unique_skills[i].content_hash,
                    hash_b=unique_skills[j].content_hash,
                    desc_cosine=round(d_cos, 4),
                    desc_jaccard=round(d_jac, 4),
                    body_cosine=round(b_cos, 4),
                    score=score,
                    shared_keywords=ranked_kw,
                    channels=channels,
                )
            )

    stats["after_recall"] = len(raw_pairs)
    # Deterministic tie-breaking: opposing_policy hits prioritized, then score, then IDs
    raw_pairs.sort(
        key=lambda p: (
            1 if "opposing_policy" in p.channels else 0,
            p.score,
            p.skill_a_id,
            p.skill_b_id,
        ),
        reverse=True,
    )

    if top_k <= 0:
        stats["top_k_capped"] = len(raw_pairs)
        return [], stats

    selected: list[CollisionPair] = []
    family_counts: Counter[str] = Counter()
    for p in raw_pairs:
        fam = _family_key(p.skill_a, p.skill_b)
        if max_per_family > 0 and "opposing_policy" not in p.channels and family_counts[fam] >= max_per_family:
            stats["family_capped"] += 1
            continue
        if len(selected) >= top_k:
            stats["top_k_capped"] += 1
            continue
        family_counts[fam] += 1
        selected.append(p)

    stats["selected"] = len(selected)
    return selected, stats


def detect_collisions(
    skills: list[SkillInfo],
    threshold: float = 0.20,
    top_k: int = 12,
    max_per_family: int = 3,
) -> list[CollisionPair]:
    pairs, _ = _detect_collisions_with_stats(
        skills, threshold=threshold, top_k=top_k, max_per_family=max_per_family
    )
    return pairs


def scan_skills(
    dirs: list[Path],
    threshold: float = 0.20,
    top_k: int = 12,
    exclude_dirs: set[str] | None = None,
    include_dirs: set[str] | None = None,
    max_resident_tokens: int = 120,
    max_body_tokens: int = 2500,
    min_body_tokens: int = 40,
    max_per_family: int = 3,
    tokenizer: str = "heuristic",
) -> dict[str, Any]:
    discovered, excluded_records = discover_skill_files(
        dirs, exclude_dirs=exclude_dirs, include_dirs=include_dirs
    )
    skills = [
        load_skill(
            p,
            source_root=root,
            max_resident_tokens=max_resident_tokens,
            max_body_tokens=max_body_tokens,
            min_body_tokens=min_body_tokens,
            tokenizer=tokenizer,
        )
        for p, root in discovered
    ]
    collisions, collision_stats = _detect_collisions_with_stats(
        skills, threshold=threshold, top_k=top_k, max_per_family=max_per_family
    )

    by_name: dict[str, list[SkillInfo]] = {}
    for s in skills:
        by_name.setdefault(s.name.lower(), []).append(s)
    duplicate_groups = [
        {
            "name": group[0].name,
            "count": len(group),
            "identical_content": len({g.content_hash for g in group}) == 1,
            "package": compare_packages([Path(g.path) for g in group]),
            "paths": [g.path for g in group],
            "hashes": [g.content_hash for g in group],
        }
        for _, group in sorted(by_name.items())
        if len(group) > 1
    ]

    # Separate inventory by root so cross-agent totals are not confused with a single-turn bill
    by_root: dict[str, dict[str, int]] = {}
    for s in skills:
        bucket = by_root.setdefault(
            s.source_root, {"skill_count": 0, "resident_tokens": 0, "body_tokens": 0}
        )
        bucket["skill_count"] += 1
        bucket["resident_tokens"] += s.resident_tokens
        bucket["body_tokens"] += s.body_tokens

    total_resident = sum(s.resident_tokens for s in skills)
    total_body = sum(s.body_tokens for s in skills)

    return {
        "skill_count": len(skills),
        "unique_skill_names": len(by_name),
        "skipped_excluded_dirs": len(excluded_records),
        "excluded_records": excluded_records,
        "tokenizer": get_tokenizer_name(allow_tiktoken=(tokenizer == "tiktoken")),
        "thresholds": {
            "collision_threshold": threshold,
            "top_k": top_k,
            "max_per_family": max_per_family,
            "max_resident_tokens": max_resident_tokens,
            "max_body_tokens": max_body_tokens,
            "min_body_tokens": min_body_tokens,
        },
        "total_resident_tokens": total_resident,
        "total_body_tokens": total_body,
        "by_root": by_root,
        "duplicate_names": [g["name"] for g in duplicate_groups],
        "duplicate_groups": duplicate_groups,
        "collision_stats": collision_stats,
        "skills": skills,
        "collisions": collisions,
    }
