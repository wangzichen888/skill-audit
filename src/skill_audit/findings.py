"""Group all skill warnings independently of the token ranking."""

from __future__ import annotations

from typing import Any

_GUIDANCE = {
    "possible_secret_leak": "Check the suspected credential locally before sharing.",
    "broken_relative_link": "Restore the missing resource or correct its path.",
    "hardcoded_local_path": "Check portability and replace personal paths where appropriate.",
    "invalid_frontmatter": "Check YAML syntax, field types and duplicate keys.",
    "missing_frontmatter": "Add a YAML header with name and description.",
    "missing_name": "Specify a name instead of relying on the folder name.",
    "missing_description": "Describe when the skill should be used.",
    "unchecked_reference": "Outside the checked scope, linked or unreadable. Verify manually.",
    "unresolved_inline_path": "Check whether the path is an input, example or generated output.",
    "bloated_resident_entry": "Review the catalog entry for unnecessary detail.",
    "large_body": "Consider moving optional detail into references.",
    "short_body": "Check whether the instructions are sufficient.",
    "frontmatter_compat_fallback": "Use optional PyYAML if strict validation is needed.",
}
_ADVISORY = {
    "bloated_resident_entry", "large_body", "short_body", "frontmatter_compat_fallback",
    "unchecked_reference", "unresolved_inline_path",
}


def grouped_findings(skills: list[dict[str, Any]]) -> list[tuple[str, str, str, list[str]]]:
    """Return (priority, rule, guidance, locations) in a stable review order."""
    groups: dict[str, list[str]] = {}
    for skill in skills:
        for warning in skill.get("warnings", []):
            code = warning.partition(":")[0].partition("(")[0]
            location = skill["path"]
            line = skill.get("warning_lines", {}).get(warning)
            if line:
                location += f":{line}"
            detail = warning[len(code):].lstrip(":")
            groups.setdefault(code, []).append(f"{location} — {detail}" if detail else location)
    return [
        ("Advisory" if key in _ADVISORY else "Review", key, _GUIDANCE.get(key, "Review this warning."), groups[key])
        for key in dict.fromkeys([*_GUIDANCE, *groups]) if key in groups
    ]
